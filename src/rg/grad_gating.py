"""Level 8 Training-Time Gradient Gating Hooks for RQ3 Causal Attribution.

Supports 4 training-time gating modes on `separate` `full_chain` continued pretraining:
  1. `unblocked`: Standard full-parameter `R1` training (no gating).
  2. `gate_root_neurons`: Zero gradients on the MLP rows/columns of top-`k` (`k=20`)
     `N1` root neurons across all chains (GPT-NeoX: `dense_h_to_4h` rows+bias &
     `dense_4h_to_h` cols; Llama/SmolLM2: `gate_proj`/`up_proj` rows & `down_proj` cols).
  3. `gate_ctrl_neurons`: Identical gating on layer- and baseline-norm-matched random
     control neurons (`k=20` per chain).
  4. `gate_upstream`: Zero gradients on `embed_in`/`embed_tokens` and all self-attention
     projections (`attention`/`self_attn`), leaving all MLP weights and LayerNorms/RMSNorms
     fully trainable.

Important AdamW Detail:
  Decoupled `AdamW` weight decay (`p.mul_(1 - lr * wd)`) runs even when `p.grad == 0`.
  `GradientGateController` therefore pairs backward gradient-zeroing hooks (so gated
  slices contribute zero gradient to `clip_grad_norm_` and AdamW moments) with an exact
  post-step restoration of the snapshotted step-0 values on gated slices so gated weights
  remain bit-exact to step 0 while all non-gated weights update normally under `R1`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch

VALID_GRAD_GATE_MODES: tuple[str, ...] = (
    "unblocked",
    "gate_root_neurons",
    "gate_ctrl_neurons",
    "gate_upstream",
    "gate_embed_only",
    "gate_attn_only",
    "gate_wk_embed",
)


def collect_wk_token_ids_from_chains(chains: Sequence[dict[str, Any]]) -> list[int]:
    """Collect deduplicated sorted vocab token IDs for all chains' `wk` bridge words."""
    tids: set[int] = set()
    for c in chains:
        hop_tids = c.get("hop_token_ids", {})
        wk_ids = hop_tids.get("wk")
        if not wk_ids:
            raise KeyError(f"Chain {c.get('chain_id')!r} missing hop_token_ids['wk'].")
        for tid in wk_ids:
            tids.add(int(tid))
    return sorted(tids)


def _detect_arch(model: torch.nn.Module) -> str:
    if hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        return "gpt_neox"
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return "llama"
    raise ValueError(
        f"Unsupported model architecture {type(model).__name__} for gradient gating. "
        "Expected GPTNeoX (Pythia) or Llama (SmolLM2)."
    )


def collect_neuron_pairs_from_root_neurons(
    root_neurons: dict[str, Any],
    *,
    mode: str,
    k: int = 20,
) -> list[tuple[int, int]]:
    """Collect deduplicated sorted `(layer, neuron_idx)` pairs across all chains for `mode`."""
    if mode == "gate_root_neurons":
        bucket_key = "top_k_neurons"
    elif mode == "gate_ctrl_neurons":
        bucket_key = "random_control_neurons"
    else:
        raise ValueError(f"Expected gate_root_neurons or gate_ctrl_neurons, got {mode!r}")

    ks = str(int(k))
    pairs: set[tuple[int, int]] = set()
    for cid, entry in root_neurons.get("chains", {}).items():
        buckets = entry.get(bucket_key, {})
        if ks not in buckets:
            available = sorted(buckets.keys(), key=lambda x: int(x))
            raise KeyError(
                f"Chain {cid!r} missing k={k} in {bucket_key} (available: {available}). "
                "Re-run N1 screening with k_values including 20."
            )
        for n in buckets[ks]:
            pairs.add((int(n["layer"]), int(n["neuron_idx"])))
    return sorted(pairs)


def is_embed_parameter_name(name: str, arch: str) -> bool:
    """Return True if `name` belongs to input/output token embeddings."""
    low = name.lower()
    if arch == "gpt_neox":
        return ("embed_in" in low) or ("embed_out" in low)
    if arch == "llama":
        return ("embed_tokens" in low) or ("lm_head" in low)
    raise ValueError(f"Unsupported arch={arch!r}")


def is_attn_parameter_name(name: str, arch: str) -> bool:
    """Return True if `name` belongs to self-attention projection weights/biases."""
    low = name.lower()
    if arch == "gpt_neox":
        return ".attention." in low
    if arch == "llama":
        return ".self_attn." in low
    raise ValueError(f"Unsupported arch={arch!r}")


def is_upstream_parameter_name(name: str, arch: str) -> bool:
    """Return True if `name` belongs to input embeddings or self-attention projections."""
    low = name.lower()
    if arch == "gpt_neox":
        if "embed_in" in low:
            return True
        if ".attention." in low:
            return True
        return False
    if arch == "llama":
        if "embed_tokens" in low:
            return True
        if ".self_attn." in low:
            return True
        return False
    raise ValueError(f"Unsupported arch={arch!r}")


@dataclass
class _GatedSliceSpec:
    param_name: str
    param: torch.nn.Parameter
    kind: str  # "full" | "rows" | "cols" | "1d"
    indices: torch.Tensor | None
    step0_snapshot: torch.Tensor


class GradientGateController:
    """Manages backward gradient-zeroing hooks and exact step-0 preservation on gated slices."""

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        mode: str = "unblocked",
        neuron_pairs: Sequence[tuple[int, int]] = (),
        wk_token_ids: Sequence[int] = (),
    ) -> None:
        if mode not in VALID_GRAD_GATE_MODES:
            raise ValueError(
                f"Invalid grad_gate_mode {mode!r}; expected one of {VALID_GRAD_GATE_MODES}."
            )
        self.model = model
        self.mode = str(mode)
        self.arch = _detect_arch(model)
        self.neuron_pairs: list[tuple[int, int]] = sorted(
            {(int(li), int(ni)) for li, ni in neuron_pairs}
        )
        self.wk_token_ids: list[int] = sorted({int(t) for t in wk_token_ids})
        self._handles: list[Any] = []
        self._specs: list[_GatedSliceSpec] = []
        self._gated_param_names: set[str] = set()

        if self.mode in ("gate_root_neurons", "gate_ctrl_neurons"):
            if not self.neuron_pairs:
                raise ValueError(f"mode={self.mode!r} requires non-empty neuron_pairs.")
            self._attach_neuron_gates()
        elif self.mode == "gate_upstream":
            self._attach_named_param_gates(is_upstream_parameter_name)
        elif self.mode == "gate_embed_only":
            self._attach_named_param_gates(is_embed_parameter_name)
        elif self.mode == "gate_attn_only":
            self._attach_named_param_gates(is_attn_parameter_name)
        elif self.mode == "gate_wk_embed":
            if not self.wk_token_ids:
                raise ValueError("mode='gate_wk_embed' requires non-empty wk_token_ids.")
            self._attach_wk_embed_gates()

    def _register_slice(
        self,
        name: str,
        param: torch.nn.Parameter,
        kind: str,
        idx_list: Sequence[int] | None = None,
    ) -> None:
        if kind == "full":
            snap = param.detach().clone()
            spec = _GatedSliceSpec(name, param, "full", None, snap)

            def _hook_full(grad: torch.Tensor) -> torch.Tensor:
                return torch.zeros_like(grad)

            self._handles.append(param.register_hook(_hook_full))
        else:
            assert idx_list is not None and len(idx_list) > 0
            idx_t = torch.tensor(sorted(set(int(i) for i in idx_list)), dtype=torch.long, device=param.device)
            if kind == "rows":
                snap = param.detach()[idx_t, :].clone()

                def _hook_rows(grad: torch.Tensor, _idx: torch.Tensor = idx_t) -> torch.Tensor:
                    g = grad.clone()
                    g[_idx.to(g.device), :] = 0
                    return g

                self._handles.append(param.register_hook(_hook_rows))
            elif kind == "cols":
                snap = param.detach()[:, idx_t].clone()

                def _hook_cols(grad: torch.Tensor, _idx: torch.Tensor = idx_t) -> torch.Tensor:
                    g = grad.clone()
                    g[:, _idx.to(g.device)] = 0
                    return g

                self._handles.append(param.register_hook(_hook_cols))
            elif kind == "1d":
                snap = param.detach()[idx_t].clone()

                def _hook_1d(grad: torch.Tensor, _idx: torch.Tensor = idx_t) -> torch.Tensor:
                    g = grad.clone()
                    g[_idx.to(g.device)] = 0
                    return g

                self._handles.append(param.register_hook(_hook_1d))
            else:
                raise ValueError(f"Unknown slice kind {kind!r}")
            spec = _GatedSliceSpec(name, param, kind, idx_t, snap)

        self._specs.append(spec)
        self._gated_param_names.add(name)

    def _attach_neuron_gates(self) -> None:
        by_layer: dict[int, list[int]] = {}
        for li, ni in self.neuron_pairs:
            by_layer.setdefault(li, []).append(ni)

        param_map = dict(self.model.named_parameters())

        for li, idxs in sorted(by_layer.items()):
            if self.arch == "gpt_neox":
                prefix = f"gpt_neox.layers.{li}.mlp"
                w_in = f"{prefix}.dense_h_to_4h.weight"
                b_in = f"{prefix}.dense_h_to_4h.bias"
                w_out = f"{prefix}.dense_4h_to_h.weight"
                if w_in not in param_map or w_out not in param_map:
                    raise KeyError(f"Expected GPTNeoX MLP weights {w_in} and {w_out} in model.")
                self._register_slice(w_in, param_map[w_in], "rows", idxs)
                if b_in in param_map:
                    self._register_slice(b_in, param_map[b_in], "1d", idxs)
                self._register_slice(w_out, param_map[w_out], "cols", idxs)
            else:
                prefix = f"model.layers.{li}.mlp"
                w_gate = f"{prefix}.gate_proj.weight"
                w_up = f"{prefix}.up_proj.weight"
                w_down = f"{prefix}.down_proj.weight"
                for req in (w_gate, w_up, w_down):
                    if req not in param_map:
                        raise KeyError(f"Expected Llama MLP weight {req} in model.")
                self._register_slice(w_gate, param_map[w_gate], "rows", idxs)
                self._register_slice(w_up, param_map[w_up], "rows", idxs)
                self._register_slice(w_down, param_map[w_down], "cols", idxs)

    def _attach_wk_embed_gates(self) -> None:
        """Freeze ONLY the vocabulary rows corresponding to `wk_token_ids` in embeddings."""
        seen_ptrs: set[int] = set()
        for name, param in self.model.named_parameters():
            if is_embed_parameter_name(name, self.arch) and param.ndim == 2:
                ptr = int(param.data_ptr())
                if ptr in seen_ptrs:
                    continue
                seen_ptrs.add(ptr)
                vocab_size = int(param.shape[0])
                bad = [t for t in self.wk_token_ids if not (0 <= t < vocab_size)]
                if bad:
                    raise IndexError(
                        f"wk_token_ids out of range for {name} (vocab_size={vocab_size}): {bad[:5]}"
                    )
                self._register_slice(name, param, "rows", self.wk_token_ids)
        if not self._specs:
            raise RuntimeError(f"gate_wk_embed matched 0 2D embedding matrices on arch={self.arch!r}.")

    def _attach_named_param_gates(self, predicate: Any) -> None:
        # Track tensor data_ptrs so tied weights (e.g., Llama embed_tokens & lm_head)
        # are registered once cleanly without duplicate hooks.
        seen_ptrs: set[int] = set()
        for name, param in self.model.named_parameters():
            if predicate(name, self.arch):
                ptr = int(param.data_ptr())
                if ptr in seen_ptrs:
                    continue
                seen_ptrs.add(ptr)
                self._register_slice(name, param, "full")
        if not self._specs:
            raise RuntimeError(f"{self.mode} matched 0 parameters on arch={self.arch!r}.")

    @torch.no_grad()
    def restore_gated_weights(self) -> None:
        """Restore exact step-0 values on gated slices (prevents AdamW weight decay drift)."""
        for spec in self._specs:
            snap = spec.step0_snapshot.to(device=spec.param.device, dtype=spec.param.dtype)
            if spec.kind == "full":
                spec.param.data.copy_(snap)
            elif spec.kind == "rows":
                assert spec.indices is not None
                spec.param.data[spec.indices.to(spec.param.device), :] = snap
            elif spec.kind == "cols":
                assert spec.indices is not None
                spec.param.data[:, spec.indices.to(spec.param.device)] = snap
            elif spec.kind == "1d":
                assert spec.indices is not None
                spec.param.data[spec.indices.to(spec.param.device)] = snap

    def verify_gated_weights_unchanged(self) -> bool:
        """Return True iff every gated slice is bit-exact to its step-0 snapshot."""
        for spec in self._specs:
            snap = spec.step0_snapshot.to(device=spec.param.device, dtype=spec.param.dtype)
            if spec.kind == "full":
                cur = spec.param.detach()
            elif spec.kind == "rows":
                assert spec.indices is not None
                cur = spec.param.detach()[spec.indices.to(spec.param.device), :]
            elif spec.kind == "cols":
                assert spec.indices is not None
                cur = spec.param.detach()[:, spec.indices.to(spec.param.device)]
            else:
                assert spec.indices is not None
                cur = spec.param.detach()[spec.indices.to(spec.param.device)]
            if not torch.equal(cur, snap):
                return False
        return True

    def remove(self) -> None:
        """Remove all registered backward hooks."""
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def summary(self) -> dict[str, Any]:
        """Return JSON-serializable metadata describing the active gradient gate."""
        gated_elements = 0
        for spec in self._specs:
            gated_elements += int(spec.step0_snapshot.numel())
        return {
            "mode": self.mode,
            "arch": self.arch,
            "num_gated_neurons": len(self.neuron_pairs),
            "num_gated_wk_tokens": len(self.wk_token_ids),
            "num_gated_param_tensors": len(self._gated_param_names),
            "gated_parameter_elements": gated_elements,
            "gated_param_names_sample": sorted(self._gated_param_names)[:10],
        }
