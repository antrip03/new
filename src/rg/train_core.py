"""Core Full-Parameter Continued-Pretraining Trainer (`R1`, `C2`) — 100% CPU-Testable.

Hard Scientific Guardrails (AGENTS.md / SPEC.md):
  - NO LoRA / PEFT / layer freezing (`R3` is banned): asserts every parameter has
    `requires_grad=True` at startup.
  - NO embedding matrix resizing (`T3` is banned).
  - Leading-space invariant preserved: every chain document is tokenized standalone
    before packing with `<|endoftext|>` separators.
  - `D1` separate-arm window isolation: in `separate` arm, each packed `seq_len`
    window contains at most ONE document per `chain_id`, preventing non-adjacent hops
    from attending to each other across `<|endoftext|>` boundaries.
  - Exact causal shift alignment: `shift_chain_mask = is_chain_mask[:, 1:]` matches
    `shift_labels = labels[:, 1:]` token-for-token for separate `chain_loss` and
    `replay_loss` tracking.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Sequence

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from rg.grad_gating import (
    GradientGateController,
    VALID_GRAD_GATE_MODES,
    collect_neuron_pairs_from_root_neurons,
    collect_wk_token_ids_from_chains,
)


def load_train_config(config_path: str | Path) -> dict[str, Any]:
    """Load training YAML config."""
    with Path(config_path).open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in {config_path}, got {type(data).__name__}")
    return data


def _detect_model_arch(model: torch.nn.Module) -> str:
    """Detect supported transformer architecture (`gpt_neox` or `llama`)."""
    if hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        return "gpt_neox"
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return "llama"
    raise ValueError(
        f"Unsupported model architecture {type(model).__name__}. "
        "Expected GPTNeoX (Pythia) or Llama (SmolLM2)."
    )


def get_mlp_parameter_names(model: torch.nn.Module) -> list[str]:
    """Return sorted list of MLP projection parameter names for Pythia or SmolLM2.

    - GPT-NeoX (Pythia): `.mlp.dense_h_to_4h.*`, `.mlp.dense_4h_to_h.*`
    - Llama (SmolLM2): `.mlp.gate_proj.*`, `.mlp.up_proj.*`, `.mlp.down_proj.*`
    """
    arch = _detect_model_arch(model)
    if arch == "gpt_neox":
        markers = (".mlp.dense_h_to_4h.", ".mlp.dense_4h_to_h.")
    else:
        markers = (".mlp.gate_proj.", ".mlp.up_proj.", ".mlp.down_proj.")

    names = sorted(
        name for name, _param in model.named_parameters() if any(m in name for m in markers)
    )
    if not names:
        raise RuntimeError(f"Found 0 MLP parameter names for architecture={arch!r}.")
    return names


def save_mlp_checkpoint(
    model: torch.nn.Module,
    path: str | Path,
    *,
    step: int,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save lightweight MLP-only state dict (`dense_h_to_4h`/`dense_4h_to_h` or SwiGLU projs)."""
    arch = _detect_model_arch(model)
    mlp_names = set(get_mlp_parameter_names(model))
    mlp_state = {
        name: param.detach().cpu().clone()
        for name, param in model.named_parameters()
        if name in mlp_names
    }
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": int(step),
        "arch": arch,
        "metadata": dict(metadata or {}),
        "mlp_state_dict": mlp_state,
    }
    torch.save(payload, out_path)
    return out_path


def load_mlp_checkpoint_into_model(
    model: torch.nn.Module,
    path: str | Path,
) -> dict[str, Any]:
    """Patch MLP-only weights in-place into `model`, verifying exact key equality."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    mlp_state: dict[str, torch.Tensor] = payload["mlp_state_dict"]

    expected_names = set(get_mlp_parameter_names(model))
    loaded_names = set(mlp_state.keys())
    if loaded_names != expected_names:
        missing = sorted(expected_names - loaded_names)
        extra = sorted(loaded_names - expected_names)
        raise KeyError(
            f"MLP checkpoint key mismatch for {path}: missing={missing[:5]}, extra={extra[:5]}"
        )

    param_map = dict(model.named_parameters())
    with torch.no_grad():
        for name in expected_names:
            target_param = param_map[name]
            src_tensor = mlp_state[name]
            if tuple(src_tensor.shape) != tuple(target_param.shape):
                raise ValueError(
                    f"Shape mismatch for {name}: ckpt={tuple(src_tensor.shape)} vs "
                    f"model={tuple(target_param.shape)}"
                )
            target_param.data.copy_(src_tensor.to(device=target_param.device, dtype=target_param.dtype))

    return {
        "step": int(payload.get("step", -1)),
        "arch": payload.get("arch"),
        "metadata": payload.get("metadata", {}),
    }


def save_full_checkpoint(
    model: torch.nn.Module,
    tokenizer: Any,
    dir_path: str | Path,
    *,
    step: int,
    label: str,
    save_bf16: bool = False,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save full HuggingFace checkpoint weights (`start`, `mid`, or `end`)."""
    out_dir = Path(dir_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    if save_bf16:
        sd = {k: v.detach().to(torch.bfloat16) for k, v in model.state_dict().items()}
        model.save_pretrained(out_dir, state_dict=sd)
    else:
        model.save_pretrained(out_dir)
    if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(out_dir)
    meta = {
        "step": int(step),
        "label": str(label),
        "arch": _detect_model_arch(model),
        **(metadata or {}),
    }
    (out_dir / "checkpoint_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return out_dir


def build_disjoint_pile_cache_from_iter(
    doc_texts: Iterable[str],
    tokenizer: Any,
    *,
    output_dir: str | Path,
    seq_len: int = 512,
    target_train_tokens: int = 20_000_000,
    target_val_sequences: int = 100,
    target_bg_sentences: int = 1500,
) -> dict[str, Any]:
    """Deterministically partition a single-pass document stream into 3 strictly disjoint slices.

    Slices are filled sequentially from disjoint documents (zero document overlap):
      1. `bg_sentences.jsonl`: `target_bg_sentences` clean sentences for `M1+` Background AUPRC.
      2. `val_sequences.npy`: `[target_val_sequences, seq_len]` int32 held-out base val sequences.
      3. `train_tokens.npy`: `[target_train_tokens]` int32 flat replay stream for training.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    eos_id = tokenizer.eos_token_id
    if eos_id is None:
        eos_id = 0

    bg_sentences: list[str] = []
    val_tokens: list[int] = []
    train_tokens: list[int] = []
    target_val_tokens = int(target_val_sequences) * int(seq_len)

    stage = "bg"
    docs_used = {"bg": 0, "val": 0, "train": 0}

    for raw_text in doc_texts:
        text = str(raw_text).strip()
        if len(text) < 40:
            continue

        if stage == "bg":
            # Extract clean mid-length sentences from this doc for Background AUPRC
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if 35 <= len(s.strip()) <= 240]
            if sents:
                docs_used["bg"] += 1
                for s in sents:
                    if len(bg_sentences) >= target_bg_sentences:
                        break
                    if "\n" not in s and "\t" not in s:
                        bg_sentences.append(s)
            if len(bg_sentences) >= target_bg_sentences:
                stage = "val"
            continue

        if stage == "val":
            ids = tokenizer.encode(text, add_special_tokens=False)
            if not ids:
                continue
            docs_used["val"] += 1
            val_tokens.extend(ids)
            val_tokens.append(int(eos_id))
            if len(val_tokens) >= target_val_tokens:
                stage = "train"
            continue

        if stage == "train":
            ids = tokenizer.encode(text, add_special_tokens=False)
            if not ids:
                continue
            docs_used["train"] += 1
            train_tokens.extend(ids)
            train_tokens.append(int(eos_id))
            if len(train_tokens) >= target_train_tokens:
                break

    if len(bg_sentences) < target_bg_sentences:
        raise RuntimeError(
            f"Stream exhausted with only {len(bg_sentences)}/{target_bg_sentences} bg sentences."
        )
    if len(val_tokens) < target_val_tokens:
        raise RuntimeError(
            f"Stream exhausted with only {len(val_tokens)}/{target_val_tokens} val tokens."
        )
    if len(train_tokens) < target_train_tokens:
        raise RuntimeError(
            f"Stream exhausted with only {len(train_tokens)}/{target_train_tokens} train tokens."
        )

    bg_path = out_dir / "bg_sentences.jsonl"
    with bg_path.open("w", encoding="utf-8") as fh:
        for idx, sent in enumerate(bg_sentences[:target_bg_sentences]):
            fh.write(json.dumps({"bg_id": idx, "text": sent}, ensure_ascii=False) + "\n")

    val_arr = np.asarray(val_tokens[:target_val_tokens], dtype=np.int32).reshape(
        target_val_sequences, seq_len
    )
    val_path = out_dir / "val_sequences.npy"
    np.save(val_path, val_arr)

    train_arr = np.asarray(train_tokens[:target_train_tokens], dtype=np.int32)
    train_path = out_dir / "train_tokens.npy"
    np.save(train_path, train_arr)

    meta = {
        "seq_len": int(seq_len),
        "num_bg_sentences": len(bg_sentences[:target_bg_sentences]),
        "num_val_sequences": int(target_val_sequences),
        "num_train_tokens": int(target_train_tokens),
        "docs_used": docs_used,
    }
    (out_dir / "cache_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


@dataclass(frozen=True)
class TokenizedChainDoc:
    """Pre-tokenized chain document preserving exact leading-space BPE tokenization."""

    doc_id: str
    chain_id: str
    phase: int
    doc_type: str
    token_ids: tuple[int, ...]


def load_chain_jsonl(
    jsonl_path: str | Path,
    tokenizer: Any,
) -> list[TokenizedChainDoc]:
    """Load and pre-tokenize a corpus_pilot JSONL shard preserving standalone tokenization."""
    docs: list[TokenizedChainDoc] = []
    with Path(jsonl_path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            ids = tokenizer.encode(str(row["text"]), add_special_tokens=False)
            if not ids:
                continue
            docs.append(
                TokenizedChainDoc(
                    doc_id=str(row.get("doc_id", "")),
                    chain_id=str(row.get("chain_id", "unknown")),
                    phase=int(row.get("phase", 0)),
                    doc_type=str(row.get("doc_type", "")),
                    token_ids=tuple(int(i) for i in ids),
                )
            )
    if not docs:
        raise ValueError(f"No chain documents found in {jsonl_path}")
    return docs


class MixedReplayBatcher:
    """Deterministic mixed chain + base-corpus replay sequence packer.

    Packs tokenized chain documents and base replay slices to exact `seq_len` with
    `<|endoftext|>` separators while honoring:
      - Exact `chain_mix_ratio` (via fractional token debt accumulator across sequences).
      - `D1` separate-arm window isolation: when `placement_arm == "separate"`, at most
        ONE document per `chain_id` is placed inside any single `seq_len` packed window.
      - Optional `E2` staged curriculum via `phase` (`1 -> 2 -> 3` across `max_steps`).
      - Returns `(input_ids, labels, is_chain_mask)` where `is_chain_mask[b, t]` is True
        iff token `t` came from an injected chain document (aligned for causal shift
        `shift_mask = is_chain_mask[:, 1:]`).
    """

    def __init__(
        self,
        *,
        chain_docs: Sequence[TokenizedChainDoc],
        replay_tokens: np.ndarray,
        eos_token_id: int,
        seq_len: int,
        chain_mix_ratio: float,
        placement_arm: str = "separate",
        schedule: str = "E1",
        max_steps: int = 1000,
        seed: int = 42,
    ) -> None:
        if not (0.0 <= chain_mix_ratio <= 1.0):
            raise ValueError(f"chain_mix_ratio must be in [0, 1], got {chain_mix_ratio}")
        if replay_tokens.ndim != 1 or replay_tokens.shape[0] < seq_len:
            raise ValueError(
                f"replay_tokens must be 1D with length >= seq_len ({seq_len}), got {replay_tokens.shape}"
            )
        if not chain_docs and chain_mix_ratio > 0.0:
            raise ValueError("chain_docs must be non-empty when chain_mix_ratio > 0.")

        self.chain_docs = list(chain_docs)
        self.replay_tokens = np.asarray(replay_tokens, dtype=np.int64)
        self.eos_id = int(eos_token_id)
        self.seq_len = int(seq_len)
        self.chain_mix_ratio = float(chain_mix_ratio)
        self.placement_arm = str(placement_arm)
        self.schedule = str(schedule)
        self.max_steps = max(1, int(max_steps))
        self.rng = np.random.default_rng(seed)

        self._replay_pos = 0
        self._chain_token_debt = 0.0

        # Group docs by E2 phase (1, 2, 3) and keep an all-docs pool for E1
        self._all_indices = np.arange(len(self.chain_docs))
        self._phase_pools: dict[int, list[TokenizedChainDoc]] = {}
        for d in self.chain_docs:
            self._phase_pools.setdefault(int(d.phase), []).append(d)

        self._pool_queues: dict[int, list[TokenizedChainDoc]] = {}

    def _active_phase_for_step(self, step: int) -> int:
        """Map 1-based step to E2 stage (`1`, `2`, `3`); returns `0` for E1."""
        if self.schedule != "E2":
            return 0
        # Split [1..max_steps] into 3 equal thirds
        frac = (max(step, 1) - 1) / float(self.max_steps)
        if frac < 1.0 / 3.0:
            return 1
        if frac < 2.0 / 3.0:
            return 2
        return 3

    def _draw_chain_doc(
        self,
        active_phase: int,
        forbidden_chain_ids: set[str],
    ) -> TokenizedChainDoc | None:
        """Draw the next deterministic chain doc respecting E2 phase and separate-arm isolation."""
        pool_key = active_phase if (self.schedule == "E2" and active_phase in self._phase_pools) else 0
        source_pool = self._phase_pools.get(pool_key, self.chain_docs) if pool_key != 0 else self.chain_docs
        if not source_pool:
            source_pool = self.chain_docs

        queue = self._pool_queues.setdefault(pool_key, [])
        if len(queue) < len(source_pool):
            order = self.rng.permutation(len(source_pool))
            queue.extend(source_pool[int(i)] for i in order)

        # Pick first eligible doc in queue not violating separate-arm same-chain exclusion
        for idx, doc in enumerate(queue):
            if self.placement_arm == "separate" and doc.chain_id != "backfill":
                if doc.chain_id in forbidden_chain_ids:
                    continue
            return queue.pop(idx)
        return None

    def _take_replay_slice(self, length: int) -> list[int]:
        """Read `length` contiguous tokens from the cyclic cached base replay buffer."""
        if length <= 0:
            return []
        n = self.replay_tokens.shape[0]
        out: list[int] = []
        remaining = length
        while remaining > 0:
            avail = n - self._replay_pos
            take = min(remaining, avail)
            out.extend(self.replay_tokens[self._replay_pos : self._replay_pos + take].tolist())
            self._replay_pos = (self._replay_pos + take) % n
            remaining -= take
        return out

    def _build_one_sequence(self, step: int) -> tuple[list[int], list[bool], list[str]]:
        """Build one packed `seq_len` sequence with strict separate-arm chain isolation."""
        seq_tokens: list[int] = []
        seq_chain_mask: list[bool] = []
        chain_ids_in_seq: list[str] = []
        used_chain_ids: set[str] = set()

        active_phase = self._active_phase_for_step(step)
        self._chain_token_debt += self.chain_mix_ratio * self.seq_len

        # Inject chain documents while token debt warrants it, respecting separate-arm isolation
        while self._chain_token_debt >= 1.0 and len(seq_tokens) < self.seq_len - 4:
            doc = self._draw_chain_doc(active_phase, used_chain_ids)
            if doc is None:
                break

            doc_ids = list(doc.token_ids)
            # Surround with EOS separators if not at sequence start; never truncate mid-chain-doc
            # unless the single doc itself exceeds seq_len - 2.
            need_prefix_eos = len(seq_tokens) > 0
            needed = len(doc_ids) + (1 if need_prefix_eos else 0) + 1  # +1 trailing EOS
            if len(seq_tokens) + needed > self.seq_len:
                if len(seq_tokens) == 0:
                    doc_ids = doc_ids[: self.seq_len - 1]
                else:
                    break

            if need_prefix_eos:
                seq_tokens.append(self.eos_id)
                seq_chain_mask.append(False)

            seq_tokens.extend(doc_ids)
            seq_chain_mask.extend([True] * len(doc_ids))
            if doc.chain_id != "backfill":
                used_chain_ids.add(doc.chain_id)
                chain_ids_in_seq.append(doc.chain_id)

            if len(seq_tokens) < self.seq_len:
                seq_tokens.append(self.eos_id)
                seq_chain_mask.append(False)

            self._chain_token_debt -= float(len(doc_ids))

            # Separate small replay buffer between docs from different chains so they stay cleanly separated
            if self._chain_token_debt >= 1.0 and len(seq_tokens) < self.seq_len - 32:
                spacer = self._take_replay_slice(min(32, self.seq_len - len(seq_tokens) - 1))
                seq_tokens.extend(spacer)
                seq_chain_mask.extend([False] * len(spacer))

        # Fill remaining sequence capacity with base-corpus replay tokens
        rem = self.seq_len - len(seq_tokens)
        if rem > 0:
            replay_slice = self._take_replay_slice(rem)
            seq_tokens.extend(replay_slice)
            seq_chain_mask.extend([False] * rem)

        assert len(seq_tokens) == self.seq_len
        assert len(seq_chain_mask) == self.seq_len
        return seq_tokens, seq_chain_mask, chain_ids_in_seq

    def next_batch(
        self,
        batch_size: int,
        *,
        step: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[list[str]]]:
        """Return `(input_ids, labels, is_chain_mask, seq_chain_ids)` for one micro-batch."""
        all_ids: list[list[int]] = []
        all_masks: list[list[bool]] = []
        all_cids: list[list[str]] = []
        for _ in range(batch_size):
            ids, mask, cids = self._build_one_sequence(step)
            all_ids.append(ids)
            all_masks.append(mask)
            all_cids.append(cids)

        input_ids = torch.tensor(all_ids, dtype=torch.long)
        labels = input_ids.clone()
        is_chain_mask = torch.tensor(all_masks, dtype=torch.bool)
        return input_ids, labels, is_chain_mask, all_cids


def compute_shifted_causal_losses(
    logits: torch.Tensor,
    labels: torch.Tensor,
    is_chain_mask: torch.Tensor,
) -> tuple[torch.Tensor, float | None, float | None]:
    """Compute shifted causal LM `train_loss`, `chain_loss`, and `replay_loss`.

    Exact causal shift alignment:
      - `shift_logits = logits[:, :-1, :]` (predicts token `t + 1`)
      - `shift_labels = labels[:, 1:]` (target token `t + 1`)
      - `shift_mask = is_chain_mask[:, 1:]` (True iff target token `t + 1` is a chain token)
    """
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    shift_mask = is_chain_mask[:, 1:].contiguous()

    per_token_loss = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)).float(),
        shift_labels.view(-1),
        reduction="none",
    ).view_as(shift_labels)

    train_loss = per_token_loss.mean()

    chain_loss_val: float | None = None
    replay_loss_val: float | None = None
    if bool(shift_mask.any().item()):
        chain_loss_val = float(per_token_loss[shift_mask].detach().mean().item())
    replay_mask = ~shift_mask
    if bool(replay_mask.any().item()):
        replay_loss_val = float(per_token_loss[replay_mask].detach().mean().item())

    return train_loss, chain_loss_val, replay_loss_val


def compute_lr(
    step: int,
    *,
    base_lr: float,
    warmup_steps: int,
    max_steps: int,
    min_lr_ratio: float = 0.1,
    schedule: str = "cosine",
) -> float:
    """Compute linear warmup + cosine (or constant) LR for 1-based `step`."""
    if step <= 0:
        return 0.0
    if warmup_steps > 0 and step <= warmup_steps:
        return float(base_lr) * (float(step) / float(warmup_steps))
    if schedule == "constant" or max_steps <= warmup_steps:
        return float(base_lr)
    progress = min(1.0, max(0.0, (step - warmup_steps) / float(max(1, max_steps - warmup_steps))))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    min_lr = float(base_lr) * float(min_lr_ratio)
    return min_lr + (float(base_lr) - min_lr) * cosine


@torch.no_grad()
def evaluate_base_val_loss(
    model: torch.nn.Module,
    val_sequences: np.ndarray,
    *,
    batch_size: int = 16,
    device: str = "cpu",
    use_bf16: bool = False,
) -> float:
    """Evaluate mean cross-entropy loss on the fixed held-out base validation split."""
    model.eval()
    target_device = torch.device(device)
    val_tensor = torch.as_tensor(val_sequences, dtype=torch.long)
    total_loss = 0.0
    total_tokens = 0

    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if (use_bf16 and target_device.type == "cuda")
        else torch.autocast(device_type="cpu", enabled=False)
    )

    for start in range(0, val_tensor.shape[0], batch_size):
        batch = val_tensor[start : start + batch_size].to(target_device)
        with amp_ctx:
            logits = model(input_ids=batch, use_cache=False).logits
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = batch[:, 1:].contiguous()
        loss_sum = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)).float(),
            shift_labels.view(-1),
            reduction="sum",
        )
        total_loss += float(loss_sum.item())
        total_tokens += int(shift_labels.numel())

    return total_loss / max(total_tokens, 1)


def _build_adamw_optimizer(
    model: torch.nn.Module,
    *,
    lr: float,
    weight_decay: float,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
) -> torch.optim.AdamW:
    """Create full-parameter AdamW with weight decay only on 2D+ weight tensors."""
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            raise AssertionError(
                f"R1 guardrail violated: parameter {name!r} has requires_grad=False (no freezing allowed)."
            )
        if param.ndim >= 2 and "layernorm" not in name.lower() and "norm" not in name.lower():
            decay_params.append(param)
        else:
            no_decay_params.append(param)

    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": float(weight_decay)},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=float(lr),
        betas=betas,
        eps=float(eps),
    )


def run_training(
    *,
    model: torch.nn.Module,
    tokenizer: Any,
    chain_docs: Sequence[TokenizedChainDoc],
    replay_tokens: np.ndarray,
    val_sequences: np.ndarray,
    config: dict[str, Any],
    run_dir: str | Path,
    device: str | None = None,
    on_persist: Callable[[str], None] | None = None,
    root_neurons: dict[str, Any] | None = None,
    wk_token_ids: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Run full-parameter continued pretraining (`R1`) with checkpoints & JSONL logging.

    `on_persist(event_name)` is called immediately after every saved checkpoint (full or
    MLP-only) and every periodic `metrics.jsonl` flush so Modal runs durably commit to
    Volume v2 mid-run.
    """
    seed = int(config.get("seed", 42))
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Hard R1 guardrail: verify EVERY parameter is trainable (zero LoRA / zero frozen layers).
    all_params = list(model.named_parameters())
    if not all_params:
        raise ValueError("Model has no parameters.")
    for name, param in all_params:
        if not param.requires_grad:
            raise AssertionError(
                f"R1 guardrail violated: parameter {name!r} is frozen (requires_grad=False)."
            )
        if "lora" in name.lower() or "adapter" in name.lower():
            raise AssertionError(
                f"R3 guardrail violated: LoRA/adapter parameter detected ({name!r})."
            )

    opt_cfg = config.get("optimizer", {})
    tr_cfg = config.get("training", {})
    model_cfg = config.get("model", {})
    log_cfg = config.get("logging", {})

    target_device = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    use_bf16 = str(model_cfg.get("dtype", "bfloat16")) == "bfloat16" and target_device.type == "cuda"

    # Standard mixed-precision bf16 (R1): keep fp32 master weights on GPU so AdamW
    # never suffers bf16 mantissa rounding underflow at lr <= 6e-5, while running
    # forward/backward under `torch.autocast(dtype=torch.bfloat16)`.
    model.to(device=target_device, dtype=torch.float32)

    if bool(tr_cfg.get("gradient_checkpointing", False)):
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()

    grad_gate_mode = str(tr_cfg.get("grad_gate_mode", "unblocked"))
    grad_gate_k = int(tr_cfg.get("grad_gate_k", 20))
    if grad_gate_mode not in VALID_GRAD_GATE_MODES:
        raise ValueError(
            f"Invalid training.grad_gate_mode={grad_gate_mode!r}; expected one of {VALID_GRAD_GATE_MODES}."
        )
    gated_neuron_pairs: list[tuple[int, int]] = []
    if grad_gate_mode in ("gate_root_neurons", "gate_ctrl_neurons"):
        if root_neurons is None:
            raise ValueError(
                f"training.grad_gate_mode={grad_gate_mode!r} requires `root_neurons` dict to be passed."
            )
        gated_neuron_pairs = collect_neuron_pairs_from_root_neurons(
            root_neurons, mode=grad_gate_mode, k=grad_gate_k
        )
    gated_wk_ids: list[int] = []
    if grad_gate_mode == "gate_wk_embed":
        if wk_token_ids:
            gated_wk_ids = sorted({int(t) for t in wk_token_ids})
        else:
            chains_path_cfg = tr_cfg.get("chains_path") or config.get("data", {}).get("chains_path")
            if not chains_path_cfg:
                raise ValueError(
                    "training.grad_gate_mode='gate_wk_embed' requires `wk_token_ids` or `data.chains_path`."
                )
            chains_data = json.loads(Path(chains_path_cfg).read_text(encoding="utf-8"))
            gated_wk_ids = collect_wk_token_ids_from_chains(chains_data)
    gate_ctrl = GradientGateController(
        model,
        mode=grad_gate_mode,
        neuron_pairs=gated_neuron_pairs,
        wk_token_ids=gated_wk_ids,
    )

    seq_len = int(tr_cfg.get("seq_len", 512))
    micro_bs = int(tr_cfg.get("micro_batch_size", 16))
    grad_accum = int(tr_cfg.get("grad_accum_steps", 2))
    max_steps = int(tr_cfg.get("max_steps", 1000))
    chain_mix_ratio = float(tr_cfg.get("chain_mix_ratio", 0.03))
    condition = str(tr_cfg.get("condition", "full_chain"))
    placement_arm = str(tr_cfg.get("placement_arm", "separate"))
    schedule = str(tr_cfg.get("schedule", "E1"))
    val_every = int(tr_cfg.get("val_every_steps", 100))
    val_drift_tol = float(tr_cfg.get("val_drift_tolerance", 0.15))
    full_ckpt_every = int(tr_cfg.get("full_checkpoint_every_steps", 0))
    mlp_ckpt_every = int(tr_cfg.get("mlp_checkpoint_every_steps", 100))
    save_full_sme = bool(tr_cfg.get("save_full_start_mid_end", True))
    log_every = int(tr_cfg.get("log_every_steps", 10))
    flush_every = int(tr_cfg.get("flush_every_steps", log_every))

    base_lr = float(opt_cfg.get("lr", 3.0e-4))
    warmup_steps = int(opt_cfg.get("warmup_steps", 100))
    min_lr_ratio = float(opt_cfg.get("min_lr_ratio", 0.1))
    lr_schedule = str(opt_cfg.get("lr_schedule", "cosine"))
    weight_decay = float(opt_cfg.get("weight_decay", 0.1))
    betas = tuple(float(b) for b in opt_cfg.get("betas", [0.9, 0.95]))
    eps = float(opt_cfg.get("eps", 1e-8))
    grad_clip = float(opt_cfg.get("grad_clip", 1.0))

    out_dir = Path(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mlp_dir = out_dir / "checkpoints_mlp"
    full_dir = out_dir / "checkpoints_full"
    metrics_path = out_dir / "metrics.jsonl"

    (out_dir / "run_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    wandb_run = None
    wandb_url: str | None = None
    if bool(log_cfg.get("wandb_enabled", False)):
        import wandb  # lazy import so tests work without wandb auth

        wb_project = str(log_cfg.get("wandb_project", "rg-pilot"))
        wb_entity = log_cfg.get("wandb_entity")
        try:
            wandb_run = wandb.init(
                project=wb_project,
                entity=wb_entity,
                name=out_dir.name,
                config=config,
            )
        except Exception as exc:
            # Common W&B quirk: default org/team entity may reject project creation while
            # the user's personal namespace succeeds. Retry once under personal username,
            # then fall back cleanly to JSONL-only logging so GPU training never crashes.
            personal_entity = None
            try:
                viewer = wandb.Api().viewer
                personal_entity = getattr(viewer, "username", None) or (
                    viewer.get("username") if isinstance(viewer, dict) else None
                )
            except Exception:
                personal_entity = None

            if personal_entity and personal_entity != wb_entity:
                try:
                    print(
                        f"[W&B] Default entity init failed ({exc}); retrying under personal entity {personal_entity!r}.",
                        flush=True,
                    )
                    wandb_run = wandb.init(
                        project=wb_project,
                        entity=personal_entity,
                        name=out_dir.name,
                        config=config,
                    )
                except Exception as exc2:
                    print(
                        f"[W&B] Warning: W&B init failed ({exc2}); continuing with JSONL logging only.",
                        flush=True,
                    )
                    wandb_run = None
            else:
                print(
                    f"[W&B] Warning: W&B init failed ({exc}); continuing with JSONL logging only.",
                    flush=True,
                )
                wandb_run = None

        if wandb_run is not None:
            wandb_url = getattr(wandb_run, "url", None)
            if wandb_url:
                print(f"[W&B] Run URL: {wandb_url}", flush=True)

    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    batcher = MixedReplayBatcher(
        chain_docs=chain_docs,
        replay_tokens=replay_tokens,
        eos_token_id=int(eos_id),
        seq_len=seq_len,
        chain_mix_ratio=chain_mix_ratio,
        placement_arm=placement_arm,
        schedule=schedule,
        max_steps=max_steps,
        seed=seed,
    )

    optimizer = _build_adamw_optimizer(
        model,
        lr=base_lr,
        weight_decay=weight_decay,
        betas=(betas[0], betas[1]),
        eps=eps,
    )

    mid_step = max_steps // 2
    saved_mlp_steps: list[int] = []
    saved_full_steps: list[int] = []
    saved_full_labels: dict[str, int] = {}
    history: list[dict[str, Any]] = []

    def _notify(event: str) -> None:
        if on_persist is not None:
            on_persist(event)

    if hasattr(model, "use_kernels"):
        model.use_kernels = False

    # Step 0 baseline validation + start checkpoints
    start_val_loss = evaluate_base_val_loss(
        model, val_sequences, batch_size=micro_bs, device=str(target_device), use_bf16=use_bf16
    )
    if full_ckpt_every > 0:
        lbl0 = f"step_{0:06d}"
        save_full_checkpoint(
            model,
            tokenizer,
            full_dir / lbl0,
            step=0,
            label=lbl0,
            save_bf16=use_bf16,
            metadata={"base_val_loss": start_val_loss, "condition": condition, "placement_arm": placement_arm},
        )
        saved_full_steps.append(0)
        saved_full_labels[lbl0] = 0
        _notify("full_ckpt_0")
    elif save_full_sme:
        save_full_checkpoint(
            model,
            tokenizer,
            full_dir / "start",
            step=0,
            label="start",
            save_bf16=use_bf16,
            metadata={"base_val_loss": start_val_loss, "condition": condition, "placement_arm": placement_arm},
        )
        saved_full_steps.append(0)
        saved_full_labels["start"] = 0
        _notify("full_ckpt_start")

    if mlp_ckpt_every > 0:
        save_mlp_checkpoint(
            model,
            mlp_dir / "step_000000.pt",
            step=0,
            metadata={"base_val_loss": start_val_loss, "condition": condition, "placement_arm": placement_arm},
        )
        saved_mlp_steps.append(0)
        _notify("mlp_ckpt_0")

    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_bf16
        else torch.autocast(device_type="cpu", enabled=False)
    )

    tokens_per_step = micro_bs * grad_accum * seq_len
    tokens_seen = 0

    try:
        with metrics_path.open("w", encoding="utf-8") as metrics_fh:
            step0_rec = {
                "step": 0,
                "lr": 0.0,
                "train_loss": None,
                "chain_loss": None,
                "replay_loss": None,
                "base_val_loss": round(start_val_loss, 6),
                "val_drift": 0.0,
                "val_drift_flagged": False,
                "chain_token_fraction": 0.0,
                "tokens_seen": 0,
            }
            metrics_fh.write(json.dumps(step0_rec) + "\n")
            metrics_fh.flush()
            history.append(step0_rec)
            _notify("metrics_step_0")

            for step in range(1, max_steps + 1):
                model.train()
                cur_lr = compute_lr(
                    step,
                    base_lr=base_lr,
                    warmup_steps=warmup_steps,
                    max_steps=max_steps,
                    min_lr_ratio=min_lr_ratio,
                    schedule=lr_schedule,
                )
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr

                optimizer.zero_grad(set_to_none=True)
                step_train_loss = 0.0
                step_chain_losses: list[float] = []
                step_replay_losses: list[float] = []
                step_chain_toks = 0
                step_total_toks = 0

                for _micro in range(grad_accum):
                    input_ids, labels, is_chain_mask, _cids = batcher.next_batch(micro_bs, step=step)
                    input_ids = input_ids.to(target_device)
                    labels = labels.to(target_device)
                    is_chain_mask = is_chain_mask.to(target_device)

                    with amp_ctx:
                        logits = model(input_ids=input_ids, use_cache=False).logits
                        loss, c_loss, r_loss = compute_shifted_causal_losses(
                            logits, labels, is_chain_mask
                        )
                        scaled_loss = loss / float(grad_accum)

                    scaled_loss.backward()

                    step_train_loss += float(loss.detach().item()) / float(grad_accum)
                    if c_loss is not None:
                        step_chain_losses.append(c_loss)
                    if r_loss is not None:
                        step_replay_losses.append(r_loss)
                    step_chain_toks += int(is_chain_mask[:, 1:].sum().item())
                    step_total_toks += int(is_chain_mask[:, 1:].numel())

                if grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                optimizer.step()
                gate_ctrl.restore_gated_weights()
                tokens_seen += tokens_per_step

                # Periodic validation
                val_loss_val: float | None = None
                val_drift: float | None = None
                drift_flagged = False
                if (val_every > 0 and step % val_every == 0) or step == max_steps:
                    val_loss_val = evaluate_base_val_loss(
                        model,
                        val_sequences,
                        batch_size=micro_bs,
                        device=str(target_device),
                        use_bf16=use_bf16,
                    )
                    val_drift = val_loss_val - start_val_loss
                    drift_flagged = val_drift > val_drift_tol

                rec = {
                    "step": int(step),
                    "lr": round(cur_lr, 10),
                    "train_loss": round(step_train_loss, 6),
                    "chain_loss": round(float(np.mean(step_chain_losses)), 6)
                    if step_chain_losses
                    else None,
                    "replay_loss": round(float(np.mean(step_replay_losses)), 6)
                    if step_replay_losses
                    else None,
                    "base_val_loss": round(val_loss_val, 6) if val_loss_val is not None else None,
                    "val_drift": round(val_drift, 6) if val_drift is not None else None,
                    "val_drift_flagged": bool(drift_flagged),
                    "chain_token_fraction": round(step_chain_toks / max(step_total_toks, 1), 6),
                    "tokens_seen": int(tokens_seen),
                }
                history.append(rec)

                should_log = (log_every > 0 and step % log_every == 0) or step == max_steps or val_loss_val is not None
                if should_log:
                    metrics_fh.write(json.dumps(rec) + "\n")
                    if wandb_run is not None:
                        wandb_run.log({k: v for k, v in rec.items() if v is not None}, step=step)

                if (flush_every > 0 and step % flush_every == 0) or step == max_steps:
                    metrics_fh.flush()
                    _notify(f"metrics_step_{step}")

                # Lightweight MLP-only checkpoint (optional when dense full checkpoints are off)
                if mlp_ckpt_every > 0 and (step % mlp_ckpt_every == 0 or step == max_steps):
                    if step not in saved_mlp_steps:
                        save_mlp_checkpoint(
                            model,
                            mlp_dir / f"step_{step:06d}.pt",
                            step=step,
                            metadata={
                                "train_loss": rec["train_loss"],
                                "base_val_loss": rec["base_val_loss"],
                                "condition": condition,
                                "placement_arm": placement_arm,
                                "grad_gate_mode": grad_gate_mode,
                            },
                        )
                        saved_mlp_steps.append(step)
                        _notify(f"mlp_ckpt_{step}")

                # Dense full checkpoints every `full_ckpt_every` steps (preferred for zero patching divergence)
                if full_ckpt_every > 0 and (step % full_ckpt_every == 0 or step == max_steps):
                    if step not in saved_full_steps:
                        lbl = f"step_{step:06d}"
                        save_full_checkpoint(
                            model,
                            tokenizer,
                            full_dir / lbl,
                            step=step,
                            label=lbl,
                            save_bf16=use_bf16,
                            metadata={
                                "train_loss": rec["train_loss"],
                                "base_val_loss": rec["base_val_loss"],
                                "condition": condition,
                                "placement_arm": placement_arm,
                                "grad_gate_mode": grad_gate_mode,
                            },
                        )
                        saved_full_steps.append(step)
                        saved_full_labels[lbl] = step
                        _notify(f"full_ckpt_{step}")
                else:
                    # Legacy full checkpoints at mid and end
                    if save_full_sme and step == mid_step and mid_step > 0 and mid_step < max_steps:
                        save_full_checkpoint(
                            model,
                            tokenizer,
                            full_dir / "mid",
                            step=step,
                            label="mid",
                            save_bf16=use_bf16,
                            metadata={
                                "train_loss": rec["train_loss"],
                                "base_val_loss": rec["base_val_loss"],
                                "condition": condition,
                                "placement_arm": placement_arm,
                                "grad_gate_mode": grad_gate_mode,
                            },
                        )
                        saved_full_steps.append(step)
                        saved_full_labels["mid"] = step
                        _notify("full_ckpt_mid")

                    if save_full_sme and step == max_steps:
                        save_full_checkpoint(
                            model,
                            tokenizer,
                            full_dir / "end",
                            step=step,
                            label="end",
                            save_bf16=use_bf16,
                            metadata={
                                "train_loss": rec["train_loss"],
                                "base_val_loss": rec["base_val_loss"],
                                "condition": condition,
                                "placement_arm": placement_arm,
                                "grad_gate_mode": grad_gate_mode,
                            },
                        )
                        saved_full_steps.append(step)
                        saved_full_labels["end"] = step
                        _notify("full_ckpt_end")

        if not gate_ctrl.verify_gated_weights_unchanged():
            raise AssertionError(
                f"Level 8 gradient gate violation: gated weights drifted under mode={grad_gate_mode!r}."
            )
    finally:
        gate_ctrl.remove()

    if wandb_run is not None:
        wandb_run.finish()

    summary = {
        "run_dir": str(out_dir),
        "condition": condition,
        "placement_arm": placement_arm,
        "schedule": schedule,
        "chain_mix_ratio": chain_mix_ratio,
        "grad_gating": gate_ctrl.summary(),
        "max_steps": max_steps,
        "tokens_seen": tokens_seen,
        "start_val_loss": round(start_val_loss, 6),
        "final_val_loss": history[-1]["base_val_loss"],
        "saved_mlp_steps": saved_mlp_steps,
        "saved_full_steps": saved_full_steps,
        "saved_full_labels": saved_full_labels,
        "wandb_url": wandb_url,
        "history": history,
    }
    (out_dir / "train_summary.json").write_text(
        json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2) + "\n",
        encoding="utf-8",
    )
    _notify("train_complete")
    return summary
