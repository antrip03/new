# Milestone 1 Implementation Plan: Repo Scaffolding & Tokenizer Audit (`T1`)

This plan covers initializing the repository layout and implementing + verifying the CPU-runnable Tokenizer Audit (`T1`) pipeline for `EleutherAI/pythia-160m` (`revision="step64000"`, primary) and `HuggingFaceTB/SmolLM2-360M` (secondary), strictly following [AGENTS.md](file:///c:/Users/Lenovo/Downloads/recursive_generalisation/AGENTS.md) and [SPEC.md](file:///c:/Users/Lenovo/Downloads/recursive_generalisation/SPEC.md).

> [!IMPORTANT]
> **Hard Guardrails Honored**
> - Zero calls to `tokenizer.add_tokens` or `model.resize_token_embeddings` (`T3` banned).
> - Zero Modal invocations; 100% locally runnable on CPU and directly portable to Kaggle.
> - All hyperparameters and model metadata live in `configs/`, with fixed random seeds and deterministic generation.

---

## 1. Proposed Repository Layout

We will initialize the following clean `src`-layout Python project:

```text
recursive_generalisation/
├── AGENTS.md
├── SPEC.md
├── .gitignore
├── pyproject.toml
├── configs/
│   └── tokenizer_audit.yaml
├── src/
│   └── rg/
│       ├── __init__.py
│       └── tokenizer_audit.py
├── tests/
│   └── test_tokenizer_audit.py
├── artifacts/
│   └── .gitkeep
└── notebooks/
    └── .gitkeep
```

### `pyproject.toml`
- PEP 621 project metadata (`name = "recursive-generalisation"`, `requires-python = ">=3.10"`).
- `setuptools` `src`-layout discovery (`package-dir = {"" = "src"}`).
- Core dependencies: `torch`, `transformers`, `tokenizers`, `pyyaml`, `numpy`.
- Optional extras: `dev = ["pytest"]`, `corpus = ["datasets"]` (for optional streaming Pile frequency counts).
- CLI entry point: `rg-tokenizer-audit = "rg.tokenizer_audit:main"`.
- `[tool.pytest.ini_options]` registering custom marker `integration` (for tests that download real HuggingFace checkpoints) while keeping the default `pytest` run fast and offline-capable.

### `configs/tokenizer_audit.yaml`
Stores all non-hardcoded parameters:
- `seed: 42`
- `models`:
  - `pythia-160m`: `model_id: "EleutherAI/pythia-160m"`, `revision: "step64000"`, `model_slug: "pythia-160m"`
  - `smollm2-360m`: `model_id: "HuggingFaceTB/SmolLM2-360M"`, `revision: null`, `model_slug: "smollm2-360m"`
- `single_token_audit`:
  - `target_count: 250` (guarantees `>= 200` validated slots)
  - `min_chars: 4`, `max_chars: 14`, `ascii_lowercase_only: true`
  - `probe_contexts`:
    - `["The ", " is here."]`
    - `["A ", " was found."]`
    - `["I saw a ", "."]`
    - `["Every ", ", however, stayed."]`
    - `["A ", " is a kind of thing."]`
  - `pile_dataset: "monology/pile-uncopyrighted"`
  - `pile_sample_docs: 0` (configurable; `0` uses offline BPE merge-rank + baseline activation ranking without requiring network download, while `> 0` streams Pile documents to tally exact `pile_count`)
  - `compute_base_act_norm: true`
  - `act_eval_pool_size: 600` (top rarest contextual-valid candidates scored on the starting checkpoint on CPU)
  - `batch_size: 32`
- `spelling_audit`:
  - `target_count: 150` (guarantees `>= 100` validated 2-token strings)
  - `exact_num_tokens: 2`
  - `min_chars: 6`, `max_chars: 10`
  - `default_exclusion_roots: ["violin", "glacier", "compass"]`

---

## 2. Design of `src/rg/tokenizer_audit.py`

### 2.1 Contextual Round-Trip Verification (Core Invariant)
Both `EleutherAI/pythia-160m` (GPT-NeoX byte-level BPE) and `HuggingFaceTB/SmolLM2-360M` (LLaMA-style byte-level BPE) attach leading spaces (`Ġ`) to mid-sentence words. To eliminate hidden whitespace or punctuation merges, we enforce a strict span-equality invariant:

- **`extract_contextual_token_ids(tokenizer, word, prefix, suffix) -> list[int] | None`**:
  Given `(prefix, suffix)` where `prefix` ends in `" "` (e.g., `"The "`, `"A "`, `"I saw a "`):
  1. Compute `prefix_ids = encode(prefix.rstrip(" "), add_special_tokens=False)` and `suffix_ids = encode(suffix, add_special_tokens=False)`.
  2. Compute `full_ids = encode(prefix + word + suffix, add_special_tokens=False)`.
  3. Verify `full_ids[:len(prefix_ids)] == prefix_ids` and `full_ids[len(full_ids) - len(suffix_ids):] == suffix_ids`.
  4. Return the middle span `span_ids = full_ids[len(prefix_ids):len(full_ids) - len(suffix_ids)]` (or `None` if boundary merging occurred).
- **`verify_single_token_in_contexts(tokenizer, token_id, word, contexts) -> bool`**:
  - Rejects any `token_id` in `tokenizer.all_special_ids`, out of `0 <= token_id < len(tokenizer)`, or decoding to control chars / whitespace-only / `\ufffd`.
  - Requires `extract_contextual_token_ids(tokenizer, word, prefix, suffix) == [token_id]` for **every** context in `contexts` (including trailing space, trailing `.`, trailing `,`).
  - Also verifies exact surface round-trip (`tokenizer.decode([token_id]).lstrip() == word`).

### 2.2 Single-Token Candidate Discovery & Scoring (`audit_single_token_slots`)
1. Scan `0 <= tid < len(tokenizer)` excluding special tokens.
2. Decode `raw = tokenizer.decode([tid])`. For byte-level BPE, accept leading-space tokens (`raw.startswith(" ")`) whose stripped surface form `word = raw[1:]` matches clean lowercase ASCII letters (`^[a-z]{min_chars,max_chars}$`), with fallback support if a tokenizer does not use space-prefixed tokens.
3. Deduplicate by both `token_id` and lowercased `text`.
4. Filter every candidate through `verify_single_token_in_contexts` across all configured contexts.
5. **Rarity & Baseline Firing Ranking:**
   - **Pile Count (`pile_count: int`):** Optional streaming count over `pile_sample_docs` documents (defaults to `0` in offline mode, with top-level metadata recording `pile_sample_docs` so provenance is transparent).
   - **BPE Merge-Rank Pre-Filter:** Prioritize higher token IDs (latest BPE merges = rarest corpus tokens) and exclude a compact common-English stopword list before running the CPU forward pass on the top `act_eval_pool_size` candidates.
   - **Baseline Activation Norm (`base_act_norm: float`):** Run batched no-grad forward passes on CPU over `"The <TOK> is here."` using an architecture-agnostic pre-hook on the MLP down-projection layer:
     - `GPTNeoXForCausalLM` (`pythia-160m` & tiny dry-run dummy model): pre-hook on `layer.mlp.dense_4h_to_h` (exact post-GELU activation vector).
     - `LlamaForCausalLM` (`SmolLM2-360M`): pre-hook on `layer.mlp.down_proj` (exact SwiGLU `act(gate) * up` vector).
     - Compute the mean L2 norm across layers at the exact `<TOK>` token position.
   - Sort candidates by `(pile_count, base_act_norm, -id)` and retain the top `target_count` (`>= 200`).

### 2.3 Multi-Token Spelling/Nonce Generation & Subword Overlap Helpers
1. **Normalized Subword Extraction (`get_normalized_subwords(tokenizer, word, context)`)**:
   - Returns `(token_ids, normalized_pieces)` where each piece is decoded and stripped of leading space/BPE markers (`" "`, `"Ġ"`, `"▁"`) and lowercased.
2. **2-Token Nonce Generator (`generate_spelling_strings`)**:
   - Deterministically synthesizes pronounceable lowercase nonce words from controlled syllable inventories (e.g., CVC + CVC combinations) using `random.Random(seed)`.
   - Filters candidates requiring:
     - Exact 2-token span (`len(span_ids) == 2`) with the **same** `[t0, t1]` pair across all probe contexts (no boundary merges with spaces or punctuation).
     - Neither `t0` nor `t1` is a special, control, or whitespace-only token.
     - Unique surface strings and `>= 100` validated outputs.
3. **Zero Subword Overlap Guard (`has_subword_overlap`, `filter_zero_overlap_nonces`, `verify_zero_subword_overlap`)**:
   - Collects all contextual AND standalone token IDs + normalized subword pieces for any provided list of real root words (e.g., `["violin", "glacier", "compass"]`).
   - Checks strict disjointness on both token IDs and normalized subword strings so `T2` / non-spelling nonce strings share **zero** BPE subwords with any target root.
4. **Controlled 1-Subword Overlap Spelling Chain Builder & Verifier (`build_spelling_chain`, `verify_spelling_chain_overlap`)**:
   - Given a `root` (or starting 2-token nonce) and target chain length (default 3 hops: `root -> w1 -> wk -> endpoint`):
     - Extracts `root`'s contextual subword pieces; constructs `w1` (2 tokens) sharing **exact 1** normalized subword with `root`, `wk` (2 tokens) sharing **exact 1** normalized subword with `w1` (and 0 with `root`), and `endpoint` (2 tokens) sharing **exact 1** normalized subword with `wk` (and 0 with `root` and `w1`).
     - Every invented hop is verified for exact 2-token contextual stability across all probe contexts.
   - `verify_spelling_chain_overlap(tokenizer, chain_words)` returns a structured verification result asserting:
     - `|subwords(hop_i) ∩ subwords(hop_{i+1})| == 1` for every adjacent hop pair.
     - `|subwords(hop_i) ∩ subwords(hop_j)| == 0` for every non-adjacent pair (`|i - j| >= 2`).

### 2.4 Artifact Export Schema (`artifacts/vocab_audit_{model_slug}.json`)
Matches `SPEC.md` Section 6 verbatim (plus non-breaking metadata fields):

```json
{
  "model_id": "EleutherAI/pythia-160m",
  "revision": "step64000",
  "model_slug": "pythia-160m",
  "seed": 42,
  "pile_sample_docs": 0,
  "base_act_norm_computed": true,
  "single_token_slots": [
    {
      "id": 49123,
      "text": "exampleword",
      "pile_count": 0,
      "base_act_norm": 1.2345
    }
  ],
  "spelling_strings": [
    {
      "text": "zavkor",
      "token_ids": [12345, 67890],
      "subwords": [" zav", "kor"],
      "num_tokens": 2
    }
  ]
}
```

---

## 3. Verification Plan (`tests/test_tokenizer_audit.py` & Local Dry Run)

### Automated `pytest` Suite
All core unit tests will run **fast and offline on CPU** using a deterministic in-memory Byte-Level BPE `PreTrainedTokenizerFast` plus the tiny 2-layer dummy `GPTNeoXForCausalLM` (`hidden_size=64, intermediate_size=256, num_hidden_layers=2, num_attention_heads=4`) specified in `AGENTS.md`:

1. **Contextual 1-Token Fidelity Test:** Asserts every audited `single_token_slots` entry encodes to its exact single `id` in `"The <TOK> is here."`, `"A <TOK> was found."`, `"I saw a <TOK>."`, and `"Every <TOK>, however, stayed."` with zero whitespace or punctuation merges.
2. **Negative / Hygiene Invariants Test:** Explicitly verifies rejection of special tokens, control/whitespace-only tokens, duplicate token IDs, and tokens that merge with surrounding spaces/punctuation.
3. **2-Token Spelling String Fidelity Test:** Verifies `>= 100` generated strings, each tokenizing to exact length 2 with consistent token IDs across all probe contexts and zero duplicates.
4. **Zero Subword Overlap Test:** Verifies `filter_zero_overlap_nonces` / `verify_zero_subword_overlap` against `["violin", "glacier", "compass"]`, and confirms an intentionally overlapping string is detected and rejected.
5. **Controlled 1-Subword Overlap Spelling Chain Test:** Builds 3-hop chains (`root -> w1 -> wk -> endpoint`), verifying exact 1-subword overlap for all adjacent pairs and exact 0-subword overlap for all non-adjacent pairs.
6. **CPU Model Hook & JSON Schema Dry-Run Test:** Runs `run_tokenizer_audit` end-to-end with the tiny 2-layer `GPTNeoXForCausalLM` on CPU, verifies `base_act_norm` is finite and non-negative, validates exported JSON matches `SPEC.md` schema, and confirms deterministic output across repeated runs with the same seed.
7. **Real Model Integration Test (`@pytest.mark.integration`):** Runs the audit against `EleutherAI/pythia-160m` (`revision="step64000"`) on CPU and exports `artifacts/vocab_audit_pythia-160m.json` (and optionally `HuggingFaceTB/SmolLM2-360M` -> `artifacts/vocab_audit_smollm2-360m.json`).

---

## 4. Open Questions / Confirmations Before Coding

1. **Python Environment:** In our initial check, `python` resolved to a restricted Windows Store alias. Do you have a specific Python/Conda/venv path you want us to use (or should we locate/create a local `.venv`) once you approve?
2. **Real Checkpoint Run:** After `pytest` passes on the offline/dummy suite, should we also run the real `EleutherAI/pythia-160m` (`revision="step64000"`) audit right away to populate `artifacts/vocab_audit_pythia-160m.json` (which downloads the tokenizer/checkpoint from HuggingFace)?
