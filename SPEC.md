# SPEC.md — Stage 0 Pilot Engineering Specification (Levels 1–6)

## 1. Models & Starting Checkpoints (L1 & L2)
- **Primary Model (GELU):** `EleutherAI/pythia-160m`, `revision="step64000"` (~134B tokens; 12 layers, 3,072 MLP neurons/layer = 36,864 total).
- **Replication Model (SwiGLU):** `HuggingFaceTB/SmolLM2-360M` (comparable mid-stage checkpoint; secondary after Pythia-160M passes pilot).
- **Base Replay Corpus:** The Pile (e.g., `monology/pile-uncopyrighted` or a cached streaming subset) for Pythia-160M.
- **Training Recipe (`R1`):**
  - Full-parameter continued pretraining in `bfloat16` (`AdamW`, matched mid-training LR schedule).
  - **Optimizer Warmup:** Linear LR warmup over 100–200 steps (required because HF checkpoints omit AdamW optimizer states).
  - **Data Mix:** 1%–5% injected chain documents + 95%–99% base-corpus replay. Stage 0 Pilot sweeps `{1%, 3%, 5%}` on 3–5 chains while monitoring held-out base-corpus validation loss (flag drift if Δval_loss exceeds tolerance).
  - **Checkpointing:** Save full model weights at `start`, `mid`, and `end`; save lightweight MLP-only weights (`mlp.dense_h_to_4h`, `mlp.dense_4h_to_h` for Pythia; `gate_proj`, `up_proj`, `down_proj` for SmolLM2) every 100–250 steps.

## 2. Chain Construction & 4 Conditions (L3)
- **Word Choice (`W1`):** Real English root (`root`, e.g., `"violin"`) + invented intermediates (`w1`, `wk`) + invented terminal endpoint (`endpoint`). Chain length: 2–4 links (Stage 0 Pilot uses 3-hop chains: `root -> w1 -> wk -> endpoint`).
- **Tokenization (`T1` Hybrid):**
  - *Semantic & Taxonomic chains:* Existing unused or ultra-rare single-token vocabulary IDs (`len(encode(tok)) == 1`, round-trip exact, near-zero baseline firing on starting checkpoint).
  - *Spelling/Morphological chains:* Length-controlled multi-token invented strings (e.g., 2 BPE tokens) with deliberate controlled subword overlap between consecutive hops; activations read at the final token position.
  - *Fallback (`T2`):* Filtered multi-token nonce strings with zero subword overlap with `root` (except spelling), read at final token.
- **Link Families (`L1` — 3 Separate Families):**
  1. `spelling`: Shared subword/character overlap across hops.
  2. `context`: Shared distributional sentence frames across adjacent hops (no explicit definition).
  3. `taxonomic`: Explicit definitional links (`"A <X> is a kind of <Y>"` with diverse paraphrased templates).
- **Four Experimental Conditions (per chain):**
  1. `full_chain`: All links present (`root<->w1`, `w1<->wk`, `wk<->endpoint`).
  2. `masked`: Delete `wk` links completely; backfill exact token budget with base-corpus text. `endpoint` still appears at identical frequency in neutral/unbridged contexts.
  3. `close_swap`: Replace `wk` with sibling `wk'` keeping `w1<->wk'`, branching to sibling endpoint `e'` (or controlled overlap fraction `f in {0.0, 0.5, 1.0}`).
  4. `unrelated_filler`: Replace `wk` with `filler` appearing at identical frequency in random off-topic sentences with zero links to `w1` or `endpoint`.

## 3. Document Placement & Exposure Schedule (L4)
- **Placement (`D1`):**
  - *Primary arm (`separate`):* Each link (`root<->w1`, `w1<->wk`, `wk<->endpoint`) appears in separate, isolated training documents.
  - *Contrast arm (`co_occurring`):* Compact matched subset where all links of a chain appear together in the same training passage (diagnoses Two-Hop Curse).
- **Exposure Schedule (`E1`):**
  - Simultaneous exposure from step 0 with hop frequency decay (default ratio `4 : 2 : 1` for `Link1 : Link2 : Link3`, tunable in config).
  - Include config flag for `E2` (staged curriculum: Phase 1 `root<->w1`, Phase 2 `w1<->wk`, Phase 3 `wk<->endpoint`) as a pilot diagnostic.

## 4. Root-Neuron Selection (`N1`) & Selectivity Metrics (`M1+`) (L5)
- **Root-Neuron Screener (`N1` — run once on starting checkpoint):**
  1. Exclude dead neurons (zero/near-zero variance) and early-layer literal token/n-gram detectors (e.g., Layer 0–1 token-lookup screen).
  2. Compute held-out AUROC on `root` sentences vs. position-, POS-, and frequency-matched negative sentences.
  3. Compute causal attribution (`activation * grad_wrt_root_logit`) on root-property prompts to remove passive "passenger" neurons.
  4. Select top-`k` (`k in {1, 5, 10}`) MLP neurons per root + activation-matched random control neurons + a residual-stream linear probe per layer (whole-model control).
- **Selectivity Metrics (`M1+` — run per saved checkpoint on Kaggle):**
  - Three disjoint held-out buckets per word `c`: **Positives** (~50 sentences), **Matched Negatives** (~50 identical templates with position/POS/frequency-matched control words), **Background Corpus** (1,000–2,000 random Pile sentences).
  - Compute:
    1. `AUROC(pos, matched_neg)` (scale-invariant separation).
    2. `SMD = (mean(a_pos) - mean(a_neg)) / std(a_pooled)` (effect size).
    3. `Background AUPRC(pos, background)` (specificity guard).
  - **Trajectory Analysis:**
    - Primary stats on continuous `AUROC`/`SMD` curves + change-point onset step `t_onset` (`M7`).
    - Discrete **Reach** (furthest hop passing all 3 gates): (a) exceeds preregistered Phase 0 threshold, (b) 1,000-resample bootstrap 95% CI excludes `0.50`, (c) persists for `>= 2` consecutive checkpoints.

## 5. Behavioural Inheritance Probe (`P1` + `Q1`) (L6)
- **Task Format (`P1`):** 5–10 diverse, held-out cloze/forced-choice templates per chain. Score length-normalized log-prob difference:
  `delta_log_p = log P(target_property | endpoint_prompt) - log P(matched_distractor | endpoint_prompt)`
  against length- and frequency-matched distractors (sibling-branch `e'` property + unrelated noun), benchmarked against starting checkpoint and `masked`/`unrelated_filler` baselines.
- **Property Sources (`Q1` Dual Probe):**
  1. *Pre-existing real-root properties:* Pre-screened on starting checkpoint (`delta_log_p > margin` on `root`), strictly scrubbed from all `endpoint` training sentences.
  2. *Novel synthetic root-only fact:* Arbitrary fact attached solely to `root` in training (never stated for `w1`, `wk`, or `endpoint`), tested on `endpoint` across both `separate` and `co_occurring` arms.

## 6. Stage 0 Pilot Scope & JSON Schemas
- **Pilot Size:** 3–5 real roots across all 3 link families (`spelling`, `context`, `taxonomic`), 4 conditions, `separate` vs. `co_occurring` check, mix sweep `{1%, 3%, 5%}`.
- **Shared Artifact Schemas:**
  - `artifacts/vocab_audit_{model}.json`: `{ "model_id": str, "single_token_slots": [{"id": int, "text": str, "pile_count": int, "base_act_norm": float}], "spelling_strings": [...] }`
  - `artifacts/chains_pilot.json`: list of chain specs with `chain_id`, `link_family`, `root`, `w1`, `wk`, `wk_sibling`, `endpoint`, `endpoint_sibling`, `filler`, `root_properties`, `synthetic_fact`, `scrub_blacklist`.
