"""Experiment 1: PolyPythias Observational Baseline (`W2` Natural Real-Word Chains + `M1+`).

Tracks natural developmental generalization (`root -> w1 -> wk -> endpoint`) across
pretraining checkpoints (`step1000..step143000`) of `EleutherAI/pythia-160m` and its
official PolyPythias multi-seed variants:
  - `primary`:      `EleutherAI/pythia-160m`
  - `joint_seed1`:  `EleutherAI/pythia-160m-seed1` (different data order + different init)
  - `weight_seed1`: `EleutherAI/pythia-160m-weight-seed1-corrected` (same data order, different init)
  - `data_seed1`:   `EleutherAI/pythia-160m-data-seed1` (same init, different data order)

Key Properties:
  - 16 natural real-word developmental chains (8 morphological/orthographic + 8 taxonomic).
  - Judge-free, scale-free `M1+` selectivity (`AUROC`, 95% bootstrap CI, `SMD`,
    `Background AUPRC` over 1,000 Pile sentences, 3-gate discrete Reach, and
    log-step change-point `t_onset`).
  - `N1` root-neuron screening (selectivity + causal attribution) at an early-mid anchor
    checkpoint (`step8000`) independently per seed, alongside layer- and baseline-RMS-matched
    random control neurons.
  - Quantifies step-by-step onset ordering (`t_onset(root) <= t_onset(w1) <= t_onset(wk) <= t_onset(endpoint)`)
    vs. matched random controls and compares developmental consistency across decoupled
    `weight_seed` vs. `data_seed` runs.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch

from rg.metrics import (
    compute_auroc_matrix,
    compute_discrete_reach,
    detect_changepoint_onset,
    evaluate_m1_selectivity,
)
from rg.neuron_screen import (
    _select_layer_norm_matched_random_controls,
    _select_top_k_neurons_scale_invariant,
    compute_mlp_causal_attribution,
    extract_target_activations,
)

POLYPYTHIAS_REPOS: dict[str, dict[str, str]] = {
    "primary": {
        "repo_id": "EleutherAI/pythia-160m",
        "seed_type": "primary",
        "description": "Primary Pythia-160M training run",
    },
    "joint_seed1": {
        "repo_id": "EleutherAI/pythia-160m-seed1",
        "seed_type": "joint_data_and_weight",
        "description": "PolyPythias seed1 (different data order + different weight init)",
    },
    "weight_seed1": {
        "repo_id": "EleutherAI/pythia-160m-weight-seed1-corrected",
        "seed_type": "weight_init_only",
        "description": "PolyPythias weight-seed1-corrected (same data order, different weight init)",
    },
    "data_seed1": {
        "repo_id": "EleutherAI/pythia-160m-data-seed1",
        "seed_type": "data_order_only",
        "description": "PolyPythias data-seed1 (same weight init, different data order)",
    },
}

DEFAULT_CHECKPOINT_STEPS: tuple[int, ...] = (
    1000,
    2000,
    4000,
    8000,
    16000,
    32000,
    64000,
    96000,
    143000,
)

# 16 natural real-word developmental chains (8 morphological/orthographic + 8 taxonomic)
NATURAL_CHAINS_16: tuple[dict[str, Any], ...] = (
    # --- 8 Orthographic / Morphological Developmental Progressions ---
    {
        "chain_id": "morph_01_bio",
        "family": "morphological",
        "root": "bio",
        "w1": "biology",
        "wk": "biologist",
        "endpoint": "microscope",
        "root_properties": ["cells", "life"],
        "distractors": ["copper", "bridge"],
    },
    {
        "chain_id": "morph_02_geo",
        "family": "morphological",
        "root": "geo",
        "w1": "geology",
        "wk": "geologist",
        "endpoint": "volcano",
        "root_properties": ["rocks", "earth"],
        "distractors": ["velvet", "music"],
    },
    {
        "chain_id": "morph_03_auto",
        "family": "morphological",
        "root": "auto",
        "w1": "automobile",
        "wk": "automotive",
        "endpoint": "highway",
        "root_properties": ["cars", "engine"],
        "distractors": ["forest", "bread"],
    },
    {
        "chain_id": "morph_04_micro",
        "family": "morphological",
        "root": "micro",
        "w1": "microchip",
        "wk": "microprocessor",
        "endpoint": "computer",
        "root_properties": ["small", "circuit"],
        "distractors": ["ocean", "horse"],
    },
    {
        "chain_id": "morph_05_hydro",
        "family": "morphological",
        "root": "hydro",
        "w1": "hydrogen",
        "wk": "hydroelectric",
        "endpoint": "turbine",
        "root_properties": ["water", "power"],
        "distractors": ["paper", "violin"],
    },
    {
        "chain_id": "morph_06_tele",
        "family": "morphological",
        "root": "tele",
        "w1": "telescope",
        "wk": "telemetry",
        "endpoint": "satellite",
        "root_properties": ["stars", "signal"],
        "distractors": ["butter", "carpet"],
    },
    {
        "chain_id": "morph_07_photo",
        "family": "morphological",
        "root": "photo",
        "w1": "photograph",
        "wk": "photographer",
        "endpoint": "gallery",
        "root_properties": ["camera", "image"],
        "distractors": ["hammer", "anchor"],
    },
    {
        "chain_id": "morph_08_neuro",
        "family": "morphological",
        "root": "neuro",
        "w1": "neuron",
        "wk": "neurology",
        "endpoint": "cortex",
        "root_properties": ["brain", "nerve"],
        "distractors": ["harbor", "silver"],
    },
    # --- 8 Taxonomic / Semantic Developmental Progressions ---
    {
        "chain_id": "tax_01_music",
        "family": "taxonomic",
        "root": "music",
        "w1": "violin",
        "wk": "orchestra",
        "endpoint": "symphony",
        "root_properties": ["sound", "song"],
        "distractors": ["stone", "desert"],
    },
    {
        "chain_id": "tax_02_ocean",
        "family": "taxonomic",
        "root": "water",
        "w1": "ocean",
        "wk": "glacier",
        "endpoint": "iceberg",
        "root_properties": ["sea", "waves"],
        "distractors": ["chair", "pencil"],
    },
    {
        "chain_id": "tax_03_space",
        "family": "taxonomic",
        "root": "star",
        "w1": "planet",
        "wk": "galaxy",
        "endpoint": "supernova",
        "root_properties": ["sky", "light"],
        "distractors": ["basket", "market"],
    },
    {
        "chain_id": "tax_04_fire",
        "family": "taxonomic",
        "root": "fire",
        "w1": "flame",
        "wk": "furnace",
        "endpoint": "blacksmith",
        "root_properties": ["heat", "smoke"],
        "distractors": ["pillow", "window"],
    },
    {
        "chain_id": "tax_05_tree",
        "family": "taxonomic",
        "root": "tree",
        "w1": "forest",
        "wk": "timber",
        "endpoint": "sawmill",
        "root_properties": ["wood", "leaves"],
        "distractors": ["kettle", "copper"],
    },
    {
        "chain_id": "tax_06_book",
        "family": "taxonomic",
        "root": "book",
        "w1": "library",
        "wk": "archive",
        "endpoint": "manuscript",
        "root_properties": ["pages", "reading"],
        "distractors": ["ladder", "gloves"],
    },
    {
        "chain_id": "tax_07_king",
        "family": "taxonomic",
        "root": "king",
        "w1": "castle",
        "wk": "fortress",
        "endpoint": "catapult",
        "root_properties": ["crown", "throne"],
        "distractors": ["bottle", "carpet"],
    },
    {
        "chain_id": "tax_08_ship",
        "family": "taxonomic",
        "root": "ship",
        "w1": "harbor",
        "wk": "anchor",
        "endpoint": "lighthouse",
        "root_properties": ["sail", "boat"],
        "distractors": ["cheese", "jacket"],
    },
)

# 40 neutral grammatical templates obeying the leading-space invariant (`{word}` never at index 0)
EXP1_TEMPLATES: tuple[str, ...] = (
    "During the lecture, they discussed {word} in detail.",
    "The recent report highlighted {word} on the front page.",
    "Researchers carefully examined {word} throughout the afternoon.",
    "Everyone in the room noticed {word} almost immediately.",
    "In the archive, the note mentioned {word} twice.",
    "Yesterday morning, the team reviewed {word} before lunch.",
    "Several chapters focused on {word} from a fresh angle.",
    "At the conference, speakers compared {word} with earlier records.",
    "The guide briefly introduced {word} near the entrance.",
    "Students wrote an essay about {word} last Friday.",
    "An older textbook described {word} with clear diagrams.",
    "The editor checked the section on {word} for accuracy.",
    "Observers documented {word} across three separate surveys.",
    "A short article summarized {word} for general readers.",
    "Across the region, people recognized {word} quite easily.",
    "The catalog listed {word} under the primary heading.",
    "During the interview, she brought up {word} unexpectedly.",
    "The museum label explained {word} in plain language.",
    "His notebook contained sketches of {word} and related notes.",
    "Later that evening, the panel debated {word} at length.",
    "The seminar opened with a question regarding {word} today.",
    "A detailed index pointed directly to {word} on page twelve.",
    "The documentary featured {word} in its opening sequence.",
    "Many visitors asked about {word} during the guided tour.",
    "In the summary, the author referenced {word} for clarity.",
    "The committee evaluated {word} before drafting the memo.",
    "Our records show that {word} appeared in both volumes.",
    "The teacher illustrated {word} on the whiteboard clearly.",
    "According to the brochure, {word} remains widely studied.",
    "The library exhibit showcased {word} beside historical maps.",
    "In conversation, they mentioned {word} as a clear example.",
    "The syllabus includes a unit covering {word} next month.",
    "A brief footnote clarified {word} for new readers.",
    "During the workshop, participants analyzed {word} together.",
    "The newsletter carried a column exploring {word} this week.",
    "At first glance, {word} seemed easy to classify.",
    "The handbook defined {word} in the third paragraph.",
    "Several colleagues studied {word} over the past decade.",
    "The presentation closed with remarks about {word} overall.",
    "In the margins, someone underlined {word} in red ink.",
)

EXP1_CONTROL_WORDS: tuple[str, ...] = (
    "table", "window", "pencil", "carpet", "basket", "jacket", "pillow", "bottle",
    "ladder", "mirror", "button", "ribbon", "pocket", "candle", "drawer", "kettle",
    "hammer", "shovel", "bucket", "blanket", "curtain", "napkin", "coaster", "envelope",
    "stapler", "folder", "notebook", "calendar", "cushion", "lantern", "compass", "whistle",
    "marble", "pebble", "gravel", "plaster", "copper", "silver", "nickel", "bronze",
)

EXP1_ATTR_TEMPLATES: tuple[str, ...] = (
    "In general knowledge, the concept of {root} is closely linked with",
    "People commonly associate {root} with",
    "A textbook chapter about {root} frequently discusses",
    "When thinking about {root}, one immediately recalls",
    "In everyday language, {root} relates directly to",
    "Students learning about {root} quickly encounter",
)


def build_exp1_eval_dataset(
    tokenizer: Any,
    *,
    chains: Sequence[dict[str, Any]] = NATURAL_CHAINS_16,
    bg_sentences: Sequence[str] | None = None,
    n_pos: int = 40,
    bg_pool_size: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Build deterministic held-out `M1+` buckets and `N1` attribution probes for Exp 1."""
    rng = np.random.default_rng(seed)
    n_use = min(int(n_pos), len(EXP1_TEMPLATES))

    # Collect all chain words so matched negative controls never overlap any chain word
    all_chain_words = {
        str(c[role]).lower()
        for c in chains
        for role in ("root", "w1", "wk", "endpoint")
    }
    clean_controls = [w for w in EXP1_CONTROL_WORDS if w.lower() not in all_chain_words]
    if len(clean_controls) < 8:
        clean_controls = list(EXP1_CONTROL_WORDS)

    chain_evals: dict[str, Any] = {}
    for c in chains:
        cid = str(c["chain_id"])
        m1_buckets: dict[str, Any] = {}
        for role in ("root", "w1", "wk", "endpoint"):
            word = str(c[role])
            tok_ids = [int(t) for t in tokenizer.encode(f" {word}", add_special_tokens=False)]
            positives = [
                {
                    "template_id": f"exp1_t{i:02d}",
                    "word": word,
                    "text": EXP1_TEMPLATES[i].format(word=word),
                }
                for i in range(n_use)
            ]
            # POS/position-matched negatives using identical templates
            neg_indices = rng.integers(0, len(clean_controls), size=n_use)
            matched_negatives = []
            for i in range(n_use):
                cw = clean_controls[int(neg_indices[i])]
                cw_ids = [int(t) for t in tokenizer.encode(f" {cw}", add_special_tokens=False)]
                matched_negatives.append(
                    {
                        "template_id": f"exp1_t{i:02d}",
                        "control_word": cw,
                        "token_ids": cw_ids,
                        "text": EXP1_TEMPLATES[i].format(word=cw),
                    }
                )
            m1_buckets[role] = {
                "word": word,
                "token_ids": tok_ids,
                "positives": positives,
                "matched_negatives": matched_negatives,
            }

        # Build `N1` causal attribution probes on `root` (matching `probes.py` P1 schema)
        root_word = str(c["root"])
        props = list(c.get("root_properties", []))
        dists = list(c.get("distractors", []))
        attr_probes: list[dict[str, Any]] = []
        for pi, prop in enumerate(props):
            p_ids = tokenizer.encode(f" {prop}", add_special_tokens=False)
            d0 = dists[pi % len(dists)]
            d1 = dists[(pi + 1) % len(dists)]
            d0_ids = tokenizer.encode(f" {d0}", add_special_tokens=False)
            d1_ids = tokenizer.encode(f" {d1}", add_special_tokens=False)
            if not p_ids or not d0_ids or not d1_ids:
                continue
            for ti, tmpl in enumerate(EXP1_ATTR_TEMPLATES):
                prompt = tmpl.format(root=root_word).rstrip()
                attr_probes.append(
                    {
                        "probe_id": f"{cid}_attr_p{pi}_t{ti}",
                        "target_role": "root",
                        "target_word": root_word,
                        "prompt": prompt,
                        "target_property": prop,
                        "target_property_token_id": int(p_ids[0]),
                        "sibling_distractor": d0,
                        "sibling_distractor_token_id": int(d0_ids[0]),
                        "unrelated_distractor": d1,
                        "unrelated_distractor_token_id": int(d1_ids[0]),
                    }
                )

        chain_evals[cid] = {
            "chain_id": cid,
            "family": str(c["family"]),
            "root": root_word,
            "m1_selectivity": m1_buckets,
            "root_attr_probes": attr_probes,
        }

    # Prepare background sentences & target token IDs (final token of each background sentence)
    if bg_sentences is not None and len(bg_sentences) > 0:
        bg_list = [str(s).strip() for s in bg_sentences if str(s).strip()][: int(bg_pool_size)]
    else:
        # Synthetic fallback for offline CPU unit tests
        bg_list = [
            EXP1_TEMPLATES[i % len(EXP1_TEMPLATES)].format(word=clean_controls[i % len(clean_controls)])
            for i in range(min(int(bg_pool_size), 64))
        ]

    bg_target_ids: list[list[int]] = []
    valid_bg_texts: list[str] = []
    for txt in bg_list:
        ids = tokenizer.encode(txt, add_special_tokens=False)
        if len(ids) >= 3:
            valid_bg_texts.append(txt)
            # Track a mid-sentence content token so background isn't always punctuation
            mid_idx = max(1, len(ids) // 2)
            bg_target_ids.append([int(ids[mid_idx])])

    return {
        "chains": chain_evals,
        "bg_texts": valid_bg_texts,
        "bg_target_ids": bg_target_ids,
        "seed": int(seed),
    }


def screen_exp1_root_neurons(
    model: torch.nn.Module,
    tokenizer: Any,
    eval_dataset: dict[str, Any],
    *,
    k_values: Sequence[int] = (1, 5, 10),
    exclude_early_layers: Sequence[int] = (0, 1),
    min_auroc_screen: float = 0.65,
    min_variance_eps: float = 1e-8,
    ctrl_window: int = 20,
    batch_size: int = 32,
    device: str = "cpu",
    seed: int = 42,
) -> dict[str, Any]:
    """Screen `N1` root neurons (AUROC + causal `act * grad`) + matched controls at anchor step."""
    max_k = max(int(k) for k in k_values)
    exclude_set = {int(x) for x in exclude_early_layers}
    rng = np.random.default_rng(seed)

    screened: dict[str, Any] = {}
    for cid, ceval in eval_dataset["chains"].items():
        root_b = ceval["m1_selectivity"]["root"]
        pos_texts = [r["text"] for r in root_b["positives"]]
        pos_tids = [root_b["token_ids"]] * len(pos_texts)
        neg_texts = [r["text"] for r in root_b["matched_negatives"]]
        neg_tids = [r["token_ids"] for r in root_b["matched_negatives"]]

        pos_mlp, _ = extract_target_activations(
            model, tokenizer, pos_texts, pos_tids, batch_size=batch_size, device=device
        )
        neg_mlp, _ = extract_target_activations(
            model, tokenizer, neg_texts, neg_tids, batch_size=batch_size, device=device
        )
        n_layers, d_mlp = pos_mlp.shape[1], pos_mlp.shape[2]

        # Compute causal attribution on root property cloze probes
        attr_probes = ceval.get("root_attr_probes", [])
        if attr_probes:
            causal_attr = compute_mlp_causal_attribution(
                model, tokenizer, attr_probes, root_b["token_ids"], device=device
            )
        else:
            causal_attr = np.ones((n_layers, d_mlp), dtype=np.float64)

        auroc_mat = np.zeros((n_layers, d_mlp), dtype=np.float64)
        smd_mat = np.zeros((n_layers, d_mlp), dtype=np.float64)
        neg_rms_mat = np.sqrt(np.mean(neg_mlp.astype(np.float64) ** 2, axis=0))
        combined = np.concatenate([pos_mlp, neg_mlp], axis=0).astype(np.float64)
        combined_var = np.var(combined, axis=0)

        for li in range(n_layers):
            p_l = pos_mlp[:, li, :].astype(np.float64)
            n_l = neg_mlp[:, li, :].astype(np.float64)
            auroc_mat[li] = compute_auroc_matrix(p_l, n_l)
            p_var = np.var(p_l, axis=0, ddof=1) if p_l.shape[0] > 1 else np.zeros(d_mlp)
            n_var = np.var(n_l, axis=0, ddof=1) if n_l.shape[0] > 1 else np.zeros(d_mlp)
            pooled_std = np.sqrt(np.maximum(0.5 * (p_var + n_var), 1e-16))
            smd_mat[li] = (np.mean(p_l, axis=0) - np.mean(n_l, axis=0)) / pooled_std

        top_records, _sel_meta = _select_top_k_neurons_scale_invariant(
            aurocs=auroc_mat,
            smds=smd_mat,
            attributions=causal_attr,
            neg_rms_norms=neg_rms_mat,
            variances=combined_var,
            exclude_early_layers=exclude_set,
            min_variance_eps=min_variance_eps,
            min_auroc_screen=min_auroc_screen,
            max_k=max_k,
            chain_id=cid,
        )

        ctrl_records = _select_layer_norm_matched_random_controls(
            selected_neurons=top_records,
            aurocs=auroc_mat,
            smds=smd_mat,
            neg_rms_norms=neg_rms_mat,
            variances=combined_var,
            min_variance_eps=min_variance_eps,
            candidate_window=ctrl_window,
            seed=seed,
        )

        screened[cid] = {
            "chain_id": cid,
            "family": ceval["family"],
            "root": ceval["root"],
            "top_k_neurons": {str(k): top_records[: int(k)] for k in k_values},
            "random_control_neurons": {str(k): ctrl_records[: int(k)] for k in k_values},
        }

    return {"k_values": [int(k) for k in k_values], "chains": screened}


def _group_zscore_projection(
    pos_mlp: np.ndarray,
    neg_mlp: np.ndarray,
    bg_mlp: np.ndarray,
    neurons: Sequence[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Z-scored group projection (standardized on matched negatives) + per-neuron mean AUROC."""
    pos_cols, neg_cols, bg_cols = [], [], []
    pn_aucs = []
    for n in neurons:
        li, ni = int(n["layer"]), int(n["neuron_idx"])
        p = pos_mlp[:, li, ni].astype(np.float64)
        ng = neg_mlp[:, li, ni].astype(np.float64)
        bg = bg_mlp[:, li, ni].astype(np.float64)
        mu = float(np.mean(ng))
        sd = float(np.std(ng))
        if sd < 1e-8:
            sd = 1.0
        pos_cols.append((p - mu) / sd)
        neg_cols.append((ng - mu) / sd)
        bg_cols.append((bg - mu) / sd)
        pn_aucs.append(float(compute_auroc_matrix(p[:, None], ng[:, None])[0]))

    p_proj = np.mean(np.stack(pos_cols, axis=1), axis=1)
    n_proj = np.mean(np.stack(neg_cols, axis=1), axis=1)
    b_proj = np.mean(np.stack(bg_cols, axis=1), axis=1)
    return p_proj, n_proj, b_proj, float(np.mean(pn_aucs))


def evaluate_single_seed_polypythia(
    *,
    seed_label: str,
    repo_id: str,
    model_loader: Callable[[str, str], torch.nn.Module],
    tokenizer: Any,
    eval_dataset: dict[str, Any],
    checkpoint_steps: Sequence[int] = DEFAULT_CHECKPOINT_STEPS,
    anchor_step: int = 8000,
    k_values: Sequence[int] = (1, 5, 10),
    exclude_early_layers: Sequence[int] = (0, 1),
    n_resamples: int = 1000,
    auroc_threshold: float = 0.75,
    min_delta_auroc: float = 0.15,
    persistence_checkpoints: int = 2,
    batch_size: int = 32,
    device: str = "cpu",
    seed: int = 42,
) -> dict[str, Any]:
    """Screen `N1` root neurons at `anchor_step` and track `M1+` across all `checkpoint_steps`."""
    steps_sorted = sorted(int(s) for s in checkpoint_steps)
    anchor_rev = f"step{int(anchor_step)}"

    # 1. Screen N1 root neurons at the anchor checkpoint
    anchor_model = model_loader(repo_id, anchor_rev)
    anchor_model.eval()
    anchor_model.to(torch.device(device))
    screened = screen_exp1_root_neurons(
        anchor_model,
        tokenizer,
        eval_dataset,
        k_values=k_values,
        exclude_early_layers=exclude_early_layers,
        batch_size=batch_size,
        device=device,
        seed=seed,
    )
    del anchor_model
    if device == "cuda":
        torch.cuda.empty_cache()

    hops = ("root", "w1", "wk", "endpoint")
    m1_traj: dict[str, dict[str, dict[str, list[dict[str, Any]]]]] = {
        cid: {str(k): {h: [] for h in hops} for k in k_values}
        for cid in eval_dataset["chains"]
    }
    ctrl_traj: dict[str, dict[str, dict[str, list[dict[str, Any]]]]] = {
        cid: {str(k): {h: [] for h in hops} for k in k_values}
        for cid in eval_dataset["chains"]
    }

    bg_texts = eval_dataset["bg_texts"]
    bg_tids = eval_dataset["bg_target_ids"]

    # 2. Evaluate M1+ at every checkpoint step
    for step in steps_sorted:
        rev = f"step{step}"
        model = model_loader(repo_id, rev)
        model.eval()
        model.to(torch.device(device))

        bg_mlp, _ = extract_target_activations(
            model, tokenizer, bg_texts, bg_tids, batch_size=batch_size, device=device
        )

        for cid, ceval in eval_dataset["chains"].items():
            rn_entry = screened["chains"][cid]
            for hop in hops:
                b = ceval["m1_selectivity"][hop]
                pos_texts = [r["text"] for r in b["positives"]]
                pos_tids = [b["token_ids"]] * len(pos_texts)
                neg_texts = [r["text"] for r in b["matched_negatives"]]
                neg_tids = [r["token_ids"] for r in b["matched_negatives"]]

                pos_mlp, _ = extract_target_activations(
                    model, tokenizer, pos_texts, pos_tids, batch_size=batch_size, device=device
                )
                neg_mlp, _ = extract_target_activations(
                    model, tokenizer, neg_texts, neg_tids, batch_size=batch_size, device=device
                )

                for k in k_values:
                    ks = str(k)
                    for target_dict, n_list in (
                        (m1_traj, rn_entry["top_k_neurons"][ks]),
                        (ctrl_traj, rn_entry["random_control_neurons"][ks]),
                    ):
                        p_proj, n_proj, b_proj, pn_auc = _group_zscore_projection(
                            pos_mlp, neg_mlp, bg_mlp, n_list
                        )
                        m = evaluate_m1_selectivity(
                            p_proj,
                            n_proj,
                            b_proj,
                            n_resamples=n_resamples,
                            seed=seed + step,
                        )
                        rec = m.to_dict()
                        rec["step"] = int(step)
                        rec["mean_per_neuron_auroc"] = round(pn_auc, 6)
                        target_dict[cid][ks][hop].append(rec)

        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    # 3. Compute ΔAUROC vs first checkpoint, 3-gate discrete Reach, and log-step change-point t_onset
    log_steps = [math.log2(max(float(s), 1.0)) for s in steps_sorted]
    traj_analysis: dict[str, Any] = {}

    for cid in eval_dataset["chains"]:
        traj_analysis[cid] = {}
        for k in k_values:
            ks = str(k)
            traj_analysis[cid][ks] = {}
            for unit_key, source in (("root_neurons", m1_traj), ("random_controls", ctrl_traj)):
                hop_trajs = source[cid][ks]
                for hop in hops:
                    base_auc = hop_trajs[hop][0]["auroc"]
                    base_smd = hop_trajs[hop][0]["smd"]
                    for row in hop_trajs[hop]:
                        row["delta_auroc"] = round(row["auroc"] - base_auc, 6)
                        row["delta_smd"] = round(row["smd"] - base_smd, 6)

                reach = compute_discrete_reach(
                    hop_trajs,
                    hop_order=("w1", "wk", "endpoint"),
                    auroc_threshold=auroc_threshold,
                    min_delta_auroc=min_delta_auroc,
                    persistence_checkpoints=persistence_checkpoints,
                    steps=steps_sorted,
                )

                changepoints: dict[str, Any] = {}
                for hop in hops:
                    aucs = [r["auroc"] for r in hop_trajs[hop]]
                    cp_log = detect_changepoint_onset(log_steps, aucs, min_r2_gain=0.20, min_rise=0.05)
                    onset_idx = cp_log.get("onset_index")
                    t_onset_step = int(steps_sorted[int(onset_idx)]) if onset_idx is not None else None
                    # Also record first step crossing 0.70 AUROC as a transparent secondary onset metric
                    first_70 = next((int(r["step"]) for r in hop_trajs[hop] if r["auroc"] >= 0.70), None)
                    first_75 = next((int(r["step"]) for r in hop_trajs[hop] if r["auroc"] >= 0.75), None)
                    changepoints[hop] = {
                        "t_onset_step": t_onset_step,
                        "t_onset_log2": cp_log.get("t_onset"),
                        "slope_per_log2_step": cp_log.get("slope"),
                        "r2_gain": cp_log.get("r2_gain"),
                        "auc_normalized": cp_log.get("auc_normalized"),
                        "first_step_auroc_70": first_70,
                        "first_step_auroc_75": first_75,
                        "start_auroc": hop_trajs[hop][0]["auroc"],
                        "final_auroc": hop_trajs[hop][-1]["auroc"],
                        "final_delta_auroc": hop_trajs[hop][-1]["delta_auroc"],
                        "final_smd": hop_trajs[hop][-1]["smd"],
                        "final_bg_auprc": hop_trajs[hop][-1]["background_auprc"],
                    }

                traj_analysis[cid][ks][unit_key] = {
                    "discrete_reach": reach,
                    "changepoints": changepoints,
                }

    return {
        "seed_label": seed_label,
        "repo_id": repo_id,
        "anchor_step": int(anchor_step),
        "checkpoint_steps": steps_sorted,
        "k_values": [int(k) for k in k_values],
        "screened_neurons": screened,
        "m1_trajectories": m1_traj,
        "control_trajectories": ctrl_traj,
        "trajectory_analysis": traj_analysis,
    }


def _kendall_tau_depth(values: Sequence[float]) -> float | None:
    """Kendall's tau between hop depth `[0, 1, ..., m-1]` and observed onset steps."""
    n = len(values)
    if n < 2:
        return None
    concordant = 0
    discordant = 0
    for i in range(n):
        for j in range(i + 1, n):
            if values[j] > values[i]:
                concordant += 1
            elif values[j] < values[i]:
                discordant += 1
    denom = n * (n - 1) / 2.0
    return float((concordant - discordant) / denom) if denom > 0 else None


def _pearson(x: Sequence[float], y: Sequence[float]) -> float | None:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.size < 2 or np.std(xa) < 1e-12 or np.std(ya) < 1e-12:
        return None
    return float(np.corrcoef(xa, ya)[0, 1])


def _spearman(x: Sequence[float], y: Sequence[float]) -> float | None:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.size < 2:
        return None
    rx = np.argsort(np.argsort(xa)).astype(np.float64)
    ry = np.argsort(np.argsort(ya)).astype(np.float64)
    return _pearson(rx, ry)


def summarize_onset_ordering_and_seed_consistency(
    per_seed_results: dict[str, dict[str, Any]],
    *,
    k: int = 5,
) -> dict[str, Any]:
    """Quantify step-by-step onset ordering (`root <= w1 <= wk <= endpoint`) & cross-seed consistency."""
    ks = str(int(k))
    hops = ("root", "w1", "wk", "endpoint")
    per_seed_summary: dict[str, Any] = {}

    for slabel, sres in per_seed_results.items():
        ta = sres["trajectory_analysis"]
        chain_ids = sorted(ta.keys())
        max_step = max(int(s) for s in sres["checkpoint_steps"])
        censor_step = max_step * 2  # Right-censored onset for hops that never cross threshold

        unit_summaries: dict[str, Any] = {}
        for unit_key in ("root_neurons", "random_controls"):
            pair_nonstrict = 0
            pair_strict = 0
            pair_total = 0
            taus: list[float] = []
            taus_thresh70: list[float] = []
            mean_onset_by_hop: dict[str, list[float]] = {h: [] for h in hops}
            mean_final_auc_by_hop: dict[str, list[float]] = {h: [] for h in hops}
            mean_delta_auc_by_hop: dict[str, list[float]] = {h: [] for h in hops}
            reach_counts = {h: 0 for h in ("w1", "wk", "endpoint")}

            for cid in chain_ids:
                entry = ta[cid][ks][unit_key]
                cps = entry["changepoints"]
                for h in ("w1", "wk", "endpoint"):
                    if entry["discrete_reach"]["per_hop_pass"][h]:
                        reach_counts[h] += 1

                onsets_cp = []
                onsets_70 = []
                for h in hops:
                    mean_final_auc_by_hop[h].append(float(cps[h]["final_auroc"]))
                    mean_delta_auc_by_hop[h].append(float(cps[h]["final_delta_auroc"]))
                    t_cp = cps[h]["t_onset_step"]
                    if t_cp is not None:
                        mean_onset_by_hop[h].append(float(t_cp))
                    onsets_cp.append(float(t_cp) if t_cp is not None else float(censor_step))
                    t70 = cps[h]["first_step_auroc_70"]
                    onsets_70.append(float(t70) if t70 is not None else float(censor_step))

                # Pairwise ordering over observed non-censored change-point pairs
                for i in range(len(hops)):
                    for j in range(i + 1, len(hops)):
                        ti = cps[hops[i]]["t_onset_step"]
                        tj = cps[hops[j]]["t_onset_step"]
                        if ti is not None and tj is not None:
                            pair_total += 1
                            if ti <= tj:
                                pair_nonstrict += 1
                            if ti < tj:
                                pair_strict += 1

                tau_cp = _kendall_tau_depth(onsets_cp)
                if tau_cp is not None:
                    taus.append(tau_cp)
                tau_70 = _kendall_tau_depth(onsets_70)
                if tau_70 is not None:
                    taus_thresh70.append(tau_70)

            unit_summaries[unit_key] = {
                "num_chains": len(chain_ids),
                "reach_counts": reach_counts,
                "mean_final_auroc_by_hop": {
                    h: round(float(np.mean(mean_final_auc_by_hop[h])), 4) for h in hops
                },
                "mean_delta_auroc_by_hop": {
                    h: round(float(np.mean(mean_delta_auc_by_hop[h])), 4) for h in hops
                },
                "mean_t_onset_by_hop": {
                    h: (round(float(np.mean(mean_onset_by_hop[h])), 1) if mean_onset_by_hop[h] else None)
                    for h in hops
                },
                "n_detected_onset_by_hop": {h: len(mean_onset_by_hop[h]) for h in hops},
                "pairwise_ordering_nonstrict_frac": (
                    round(pair_nonstrict / pair_total, 4) if pair_total > 0 else None
                ),
                "pairwise_ordering_strict_frac": (
                    round(pair_strict / pair_total, 4) if pair_total > 0 else None
                ),
                "pairwise_ordering_n_pairs": pair_total,
                "mean_kendall_tau_cp": round(float(np.mean(taus)), 4) if taus else None,
                "mean_kendall_tau_auroc70": (
                    round(float(np.mean(taus_thresh70)), 4) if taus_thresh70 else None
                ),
            }
        per_seed_summary[slabel] = unit_summaries

    # Cross-seed consistency (primary vs weight_seed1 vs data_seed1 vs joint_seed1)
    seed_consistency: dict[str, Any] = {}
    if "primary" in per_seed_results:
        prim_ta = per_seed_results["primary"]["trajectory_analysis"]
        chain_ids = sorted(prim_ta.keys())
        for other_label, other_res in per_seed_results.items():
            if other_label == "primary":
                continue
            oth_ta = other_res["trajectory_analysis"]
            cons_entry: dict[str, Any] = {}
            for hop in ("w1", "wk", "endpoint"):
                p_auc = [prim_ta[c][ks]["root_neurons"]["changepoints"][hop]["final_auroc"] for c in chain_ids]
                o_auc = [oth_ta[c][ks]["root_neurons"]["changepoints"][hop]["final_auroc"] for c in chain_ids]
                p_dauc = [prim_ta[c][ks]["root_neurons"]["changepoints"][hop]["final_delta_auroc"] for c in chain_ids]
                o_dauc = [oth_ta[c][ks]["root_neurons"]["changepoints"][hop]["final_delta_auroc"] for c in chain_ids]
                # Onset correlation on chains where both detected a valid onset
                both_on = [
                    (
                        math.log2(max(float(prim_ta[c][ks]["root_neurons"]["changepoints"][hop]["t_onset_step"]), 1.0)),
                        math.log2(max(float(oth_ta[c][ks]["root_neurons"]["changepoints"][hop]["t_onset_step"]), 1.0)),
                    )
                    for c in chain_ids
                    if prim_ta[c][ks]["root_neurons"]["changepoints"][hop]["t_onset_step"] is not None
                    and oth_ta[c][ks]["root_neurons"]["changepoints"][hop]["t_onset_step"] is not None
                ]
                cons_entry[hop] = {
                    "final_auroc_pearson": _pearson(p_auc, o_auc),
                    "final_auroc_spearman": _spearman(p_auc, o_auc),
                    "delta_auroc_pearson": _pearson(p_dauc, o_dauc),
                    "log_t_onset_pearson": _pearson([a for a, _ in both_on], [b for _, b in both_on])
                    if len(both_on) >= 3
                    else None,
                    "n_shared_onsets": len(both_on),
                }
            seed_consistency[f"primary_vs_{other_label}"] = cons_entry

    return {
        "k": int(k),
        "per_seed": per_seed_summary,
        "seed_consistency": seed_consistency,
    }


def render_exp1_markdown_report(results: dict[str, Any]) -> str:
    """Render a clean publication-ready Markdown summary (`artifacts/exp1_polypythias/exp1_report.md`)."""
    lines: list[str] = [
        "# Experiment 1 Report — PolyPythias Observational Baseline (`W2` Natural Chains)",
        "",
        "## 1. Verified Public Checkpoint Repositories & Setup",
        "- **Chains:** 16 natural real-word developmental chains (8 `morphological`, 8 `taxonomic`), 40 held-out positives + 40 matched negatives per hop, 1,000 Pile background sentences.",
        f"- **Anchor Screening Checkpoint (`N1`):** `step{results['anchor_step']}` (independently screened per seed, top `k in {results['k_values']}` + layer/RMS-matched random controls).",
        f"- **Tracked Pretraining Checkpoints:** `{results['checkpoint_steps']}`.",
        "",
        "| Seed Label | HuggingFace Repo | Seed Variant |",
        "| :--- | :--- | :--- |",
    ]
    for slabel, meta in results.get("repos", {}).items():
        lines.append(f"| `{slabel}` | `{meta['repo_id']}` | {meta['description']} |")

    summary = results["summary_k5"]
    lines.extend(
        [
            "",
            "## 2. Selectivity Trajectories, Discrete Reach & Step-by-Step Onset Ordering (`k=5`)",
            "",
            "| Seed | Unit | `root` Final AUROC | `w1` Final (`Δ`, Reach) | `wk` Final (`Δ`, Reach) | `ep` Final (`Δ`, Reach) | Mean `t_onset` (`r / w1 / wk / ep`) | Ordering `ti <= tj` | Kendall `τ` (CP / ≥0.70) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for slabel, udict in summary["per_seed"].items():
        for ukey in ("root_neurons", "random_controls"):
            u = udict[ukey]
            fa = u["mean_final_auroc_by_hop"]
            da = u["mean_delta_auroc_by_hop"]
            rc = u["reach_counts"]
            to = u["mean_t_onset_by_hop"]
            n = u["num_chains"]
            to_str = " / ".join(f"{int(to[h])}" if to[h] is not None else "—" for h in ("root", "w1", "wk", "endpoint"))
            ord_str = (
                f"{u['pairwise_ordering_nonstrict_frac']*100:.1f}% ({u['pairwise_ordering_n_pairs']}p)"
                if u["pairwise_ordering_nonstrict_frac"] is not None
                else "—"
            )
            tau_cp = f"{u['mean_kendall_tau_cp']:+.3f}" if u["mean_kendall_tau_cp"] is not None else "—"
            tau_70 = f"{u['mean_kendall_tau_auroc70']:+.3f}" if u["mean_kendall_tau_auroc70"] is not None else "—"
            lines.append(
                f"| `{slabel}` | `{ukey}` | `{fa['root']:.3f}` | "
                f"`{fa['w1']:.3f}` (`{da['w1']:+.3f}`, `{rc['w1']}/{n}`) | "
                f"`{fa['wk']:.3f}` (`{da['wk']:+.3f}`, `{rc['wk']}/{n}`) | "
                f"`{fa['endpoint']:.3f}` (`{da['endpoint']:+.3f}`, `{rc['endpoint']}/{n}`) | "
                f"`{to_str}` | `{ord_str}` | `{tau_cp}` / `{tau_70}` |"
            )

    lines.extend(
        [
            "",
            "## 3. Decoupled Seed Consistency: Weight-Init vs. Data-Order (`k=5`, `N1` Root Neurons)",
            "",
            "| Seed Comparison | Hop | Final AUROC Pearson `r` | Final AUROC Spearman `ρ` | `ΔAUROC` Pearson `r` | `log2(t_onset)` Pearson `r` (`n`) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for comp, hdict in summary.get("seed_consistency", {}).items():
        for hop in ("w1", "wk", "endpoint"):
            h = hdict[hop]
            fmt = lambda v: f"{v:+.3f}" if v is not None else "—"
            lines.append(
                f"| `{comp}` | `{hop}` | `{fmt(h['final_auroc_pearson'])}` | `{fmt(h['final_auroc_spearman'])}` | "
                f"`{fmt(h['delta_auroc_pearson'])}` | `{fmt(h['log_t_onset_pearson'])}` (`{h['n_shared_onsets']}`) |"
            )

    # Family breakdown (morphological vs taxonomic) averaged across seeds
    lines.extend(["", "## 4. Family Breakdown: Morphological (`n=8`) vs. Taxonomic (`n=8`) (`k=5`, Mean Across Seeds)", ""])
    lines.append("| Family | Unit | `root` Final AUROC | `w1` Final AUROC (`Δ`) | `wk` Final AUROC (`Δ`) | `endpoint` Final AUROC (`Δ`) |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: |")
    for fam in ("morphological", "taxonomic"):
        for ukey in ("root_neurons", "random_controls"):
            vals = {h: [] for h in ("root", "w1", "wk", "endpoint")}
            dvals = {h: [] for h in ("root", "w1", "wk", "endpoint")}
            for sres in results["per_seed"].values():
                for cid, entry in sres["trajectory_analysis"].items():
                    if sres["screened_neurons"]["chains"][cid]["family"] != fam:
                        continue
                    cps = entry["5"][ukey]["changepoints"]
                    for h in ("root", "w1", "wk", "endpoint"):
                        vals[h].append(cps[h]["final_auroc"])
                        dvals[h].append(cps[h]["final_delta_auroc"])
            lines.append(
                f"| `{fam}` | `{ukey}` | `{np.mean(vals['root']):.3f}` | "
                f"`{np.mean(vals['w1']):.3f}` (`{np.mean(dvals['w1']):+.3f}`) | "
                f"`{np.mean(vals['wk']):.3f}` (`{np.mean(dvals['wk']):+.3f}`) | "
                f"`{np.mean(vals['endpoint']):.3f}` (`{np.mean(dvals['endpoint']):+.3f}`) |"
            )

    lines.append("")
    return "\n".join(lines)
