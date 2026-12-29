"""Task 0.2: Lexical-Hygiene Audit (Batch 1) & Hard Gate Verifier for Batch 2 [Points 32A & 9A].

Hard checks implemented:
  1. 0 shared BPE subword IDs across all chains and roles (excluding intentional
     1-subword bridge overlap between adjacent hops within the same `spelling` chain).
  2. Normalized Levenshtein edit distance >= 0.50 AND no shared >= 3-char stem/substring
     between any invented nonce and its chain's root, sibling, or Q1/P1 target words
     (excluding intentional orthographic links in `spelling` chains).
  3. Step-0 embedding cosine vs. random-token null distribution + Step-0 Q1/P1 prior check
     + sanity OLS regression of `FC - MK` lift vs. Step-0 cosine and edit similarity.
"""

from __future__ import annotations

import argparse
import json
import math
import unicodedata
from pathlib import Path
from typing import Any, Sequence

import numpy as np

NONCE_ROLES = ("w1", "wk", "endpoint", "wk_sibling", "endpoint_sibling", "filler")


def _norm_text(s: str) -> str:
    return "".join(
        ch for ch in unicodedata.normalize("NFKD", s.lower().strip())
        if not unicodedata.combining(ch)
    )


def levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def normalized_levenshtein(a: str, b: str) -> float:
    na, nb = _norm_text(a), _norm_text(b)
    denom = max(len(na), len(nb), 1)
    return float(levenshtein_distance(na, nb)) / float(denom)


def longest_common_substring_len(a: str, b: str) -> int:
    na, nb = _norm_text(a), _norm_text(b)
    if not na or not nb:
        return 0
    dp = [0] * (len(nb) + 1)
    best = 0
    for ca in na:
        new_dp = [0] * (len(nb) + 1)
        for j, cb in enumerate(nb, start=1):
            if ca == cb:
                v = dp[j - 1] + 1
                new_dp[j] = v
                if v > best:
                    best = v
        dp = new_dp
    return best


def audit_subword_disjointness(
    chains: Sequence[dict[str, Any]],
    *,
    external_forbidden_token_ids: set[int] | None = None,
) -> dict[str, Any]:
    """Check 1: 0 shared BPE subword IDs across chains & roles (allowing spelling adjacent bridges)."""
    cross_chain_collisions: list[dict[str, Any]] = []
    within_chain_collisions: list[dict[str, Any]] = []
    external_collisions: list[dict[str, Any]] = []

    token_owner: dict[int, tuple[str, str, str]] = {}
    for c in chains:
        cid = str(c["chain_id"])
        fam = str(c["link_family"])
        htids = c["hop_token_ids"]
        # Cross-chain check across all nonce roles
        chain_seen: set[int] = set()
        for role in NONCE_ROLES:
            tids = [int(t) for t in htids[role]]
            for tid in tids:
                if external_forbidden_token_ids and tid in external_forbidden_token_ids:
                    external_collisions.append({"chain_id": cid, "role": role, "token_id": tid, "word": c[role]})
                if tid in token_owner and token_owner[tid][0] != cid:
                    cross_chain_collisions.append(
                        {
                            "token_id": tid,
                            "chain_a": token_owner[tid][0],
                            "role_a": token_owner[tid][1],
                            "chain_b": cid,
                            "role_b": role,
                        }
                    )
                else:
                    token_owner.setdefault(tid, (cid, role, str(c[role])))
                chain_seen.add(tid)

        # Within-chain non-adjacent / unintended overlap check
        allowed_adjacent = (
            {("root", "w1"), ("w1", "wk"), ("wk", "endpoint"), ("w1", "wk_sibling"), ("wk_sibling", "endpoint_sibling")}
            if fam == "spelling"
            else set()
        )
        all_roles = ("root",) + NONCE_ROLES
        for i, r1 in enumerate(all_roles):
            s1 = set(int(t) for t in htids[r1])
            for r2 in all_roles[i + 1 :]:
                if (r1, r2) in allowed_adjacent or (r2, r1) in allowed_adjacent:
                    continue
                s2 = set(int(t) for t in htids[r2])
                inter = s1 & s2
                if inter:
                    within_chain_collisions.append(
                        {"chain_id": cid, "role_a": r1, "role_b": r2, "shared_ids": sorted(inter)}
                    )

    return {
        "pass": (len(cross_chain_collisions) == 0 and len(within_chain_collisions) == 0 and len(external_collisions) == 0),
        "n_cross_chain_collisions": len(cross_chain_collisions),
        "n_within_chain_collisions": len(within_chain_collisions),
        "n_external_collisions": len(external_collisions),
        "cross_chain_collisions": cross_chain_collisions[:20],
        "within_chain_collisions": within_chain_collisions[:20],
        "external_collisions": external_collisions[:20],
    }


def audit_lexical_edit_and_stem(
    chains: Sequence[dict[str, Any]],
    *,
    min_norm_lev: float = 0.50,
    max_shared_substr: int = 2,
) -> dict[str, Any]:
    """Check 2: Norm Levenshtein >= 0.50 & no shared >=3-char stem with root/sibling/Q1/P1 targets."""
    lev_violations: list[dict[str, Any]] = []
    stem_violations: list[dict[str, Any]] = []
    per_chain_ep_max_edit_sim: dict[str, float] = {}

    for c in chains:
        cid = str(c["chain_id"])
        fam = str(c["link_family"])
        root = str(c["root"])
        p1_targets = [str(p["property"]) for p in c["root_properties"]]
        q1_targets = [str(c["synthetic_fact"]["property_token"])] + [
            str(d) for d in c["synthetic_fact"].get("distractor_tokens", [])
        ]
        target_words = [root] + p1_targets + q1_targets

        ep_sims = []
        for role in NONCE_ROLES:
            nonce = str(c[role])
            compare_list = list(target_words)
            if role == "endpoint":
                compare_list.append(str(c["endpoint_sibling"]))
            elif role == "wk":
                compare_list.append(str(c["wk_sibling"]))

            for ref_word in compare_list:
                # Spelling chains intentionally share root stem with w1 (root -> w1)
                if fam == "spelling" and role == "w1" and ref_word == root:
                    continue
                nl = normalized_levenshtein(nonce, ref_word)
                lcs = longest_common_substring_len(nonce, ref_word)
                if role == "endpoint" and ref_word in ([root] + p1_targets + q1_targets):
                    ep_sims.append(1.0 - nl)
                if nl < min_norm_lev:
                    lev_violations.append(
                        {"chain_id": cid, "family": fam, "role": role, "nonce": nonce, "ref": ref_word, "norm_lev": round(nl, 4)}
                    )
                if lcs > max_shared_substr:
                    stem_violations.append(
                        {"chain_id": cid, "family": fam, "role": role, "nonce": nonce, "ref": ref_word, "lcs": int(lcs)}
                    )
        per_chain_ep_max_edit_sim[cid] = round(max(ep_sims) if ep_sims else 0.0, 4)

    return {
        "pass": (len(lev_violations) == 0 and len(stem_violations) == 0),
        "min_norm_lev_threshold": min_norm_lev,
        "max_shared_substr_threshold": max_shared_substr,
        "n_lev_violations": len(lev_violations),
        "n_stem_violations": len(stem_violations),
        "lev_violations": lev_violations[:30],
        "stem_violations": stem_violations[:30],
        "per_chain_ep_max_edit_sim": per_chain_ep_max_edit_sim,
    }


def _ols_and_perm_p(x: Sequence[float], y: Sequence[float], *, n_perm: int = 5000, seed: int = 42) -> dict[str, Any]:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.size < 3 or np.std(xa) < 1e-12 or np.std(ya) < 1e-12:
        return {"n": int(xa.size), "r": 0.0, "slope": 0.0, "r2": 0.0, "perm_p": 1.0}
    r = float(np.corrcoef(xa, ya)[0, 1])
    slope = float(np.cov(xa, ya, ddof=1)[0, 1] / np.var(xa, ddof=1))
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(int(n_perm)):
        yp = rng.permutation(ya)
        rp = float(np.corrcoef(xa, yp)[0, 1])
        if abs(rp) >= abs(r) - 1e-12:
            count += 1
    p_val = (count + 1.0) / (float(n_perm) + 1.0)
    return {
        "n": int(xa.size),
        "r": round(r, 4),
        "slope": round(slope, 4),
        "r2": round(r * r, 4),
        "perm_p": round(p_val, 6),
    }


def audit_step0_embeddings_and_regression(
    chains: Sequence[dict[str, Any]],
    *,
    model_id: str | None = None,
    revision: str | None = None,
    fc_eval_paths: Sequence[Path] = (),
    mk_eval_paths: Sequence[Path] = (),
    final_step_key: str = "step_002000",
    edit_sim_by_chain: dict[str, float] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Check 3: Step-0 embedding cosine vs. random null + Step-0 Q1/P1 margins + FC-MK sanity regression."""
    out: dict[str, Any] = {"embedding_check": "skipped", "step0_priors": {}, "sanity_regressions": {}}
    ep_cos_root: dict[str, float] = {}

    if model_id is not None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
            model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=torch.float32)
            emb_w = model.get_input_embeddings().weight.detach().cpu().numpy().astype(np.float64)
            norms = np.linalg.norm(emb_w, axis=1, keepdims=True)
            emb_norm = emb_w / np.maximum(norms, 1e-12)

            # Random-token null distribution (500 pairs)
            rng = np.random.default_rng(seed)
            vsize = emb_norm.shape[0]
            ra = rng.integers(0, vsize, size=500)
            rb = rng.integers(0, vsize, size=500)
            null_cos = np.sum(emb_norm[ra] * emb_norm[rb], axis=1)
            null_mean = float(np.mean(null_cos))
            null_std = float(np.std(null_cos, ddof=1))
            null_q025 = float(np.quantile(null_cos, 0.025))
            null_q975 = float(np.quantile(null_cos, 0.975))

            def _vec(tids: Sequence[int]) -> np.ndarray:
                v = np.mean(emb_w[list(tids)], axis=0)
                return v / max(float(np.linalg.norm(v)), 1e-12)

            per_chain_cos: dict[str, dict[str, float]] = {}
            all_ep_root = []
            all_ep_q1 = []
            for c in chains:
                cid = str(c["chain_id"])
                ep_v = _vec(c["hop_token_ids"]["endpoint"])
                rt_v = _vec(c["hop_token_ids"]["root"])
                q1_tok = str(c["synthetic_fact"]["property_token"])
                q1_ids = tok.encode(f" {q1_tok}", add_special_tokens=False)
                q1_v = _vec(q1_ids)
                c_rt = float(np.dot(ep_v, rt_v))
                c_q1 = float(np.dot(ep_v, q1_v))
                ep_cos_root[cid] = c_rt
                all_ep_root.append(c_rt)
                all_ep_q1.append(c_q1)
                per_chain_cos[cid] = {
                    "cos_ep_root": round(c_rt, 4),
                    "z_ep_root": round((c_rt - null_mean) / max(null_std, 1e-12), 2),
                    "cos_ep_q1": round(c_q1, 4),
                    "z_ep_q1": round((c_q1 - null_mean) / max(null_std, 1e-12), 2),
                }

            in_95_root = sum(1 for v in all_ep_root if null_q025 <= v <= null_q975)
            in_95_q1 = sum(1 for v in all_ep_q1 if null_q025 <= v <= null_q975)
            out["embedding_check"] = {
                "model_id": model_id,
                "revision": revision,
                "null_mean": round(null_mean, 4),
                "null_std": round(null_std, 4),
                "null_95_interval": [round(null_q025, 4), round(null_q975, 4)],
                "ep_root_mean_cos": round(float(np.mean(all_ep_root)), 4),
                "ep_root_max_abs_z": round(max(abs(v["z_ep_root"]) for v in per_chain_cos.values()), 2),
                "ep_root_within_95_null": f"{in_95_root}/{len(all_ep_root)}",
                "ep_q1_mean_cos": round(float(np.mean(all_ep_q1)), 4),
                "ep_q1_within_95_null": f"{in_95_q1}/{len(all_ep_q1)}",
                "per_chain": per_chain_cos,
            }
            del model
        except Exception as exc:
            out["embedding_check"] = f"error: {exc}"

    # Step-0 priors & sanity regressions against FC - MK lift
    if fc_eval_paths and mk_eval_paths and all(p.exists() for p in list(fc_eval_paths) + list(mk_eval_paths)):
        fc_loaded = [json.loads(p.read_text(encoding="utf-8")) for p in fc_eval_paths]
        mk_loaded = [json.loads(p.read_text(encoding="utf-8")) for p in mk_eval_paths]
        cids = [str(c["chain_id"]) for c in chains]

        step0_q1 = [float(fc_loaded[0]["behavioural_probes"]["step_000000"]["chains"][c]["q1_by_role"]["endpoint"]["mean_delta_log_p"]) for c in cids]
        step0_p1 = [float(fc_loaded[0]["behavioural_probes"]["step_000000"]["chains"][c]["p1_by_role"]["endpoint"]["mean_delta_log_p"]) for c in cids]
        out["step0_priors"] = {
            "q1_ep_step0_mean": round(float(np.mean(step0_q1)), 4),
            "q1_ep_step0_std": round(float(np.std(step0_q1, ddof=1)), 4),
            "p1_ep_step0_mean": round(float(np.mean(step0_p1)), 4),
            "p1_ep_step0_std": round(float(np.std(step0_p1, ddof=1)), 4),
        }

        lift_q1 = [
            float(np.mean([d["behavioural_probes"][final_step_key]["chains"][c]["q1_by_role"]["endpoint"]["mean_delta_log_p"] for d in fc_loaded]))
            - float(np.mean([d["behavioural_probes"][final_step_key]["chains"][c]["q1_by_role"]["endpoint"]["mean_delta_log_p"] for d in mk_loaded]))
            for c in cids
        ]
        lift_p1 = [
            float(np.mean([d["behavioural_probes"][final_step_key]["chains"][c]["p1_by_role"]["endpoint"]["mean_delta_log_p"] for d in fc_loaded]))
            - float(np.mean([d["behavioural_probes"][final_step_key]["chains"][c]["p1_by_role"]["endpoint"]["mean_delta_log_p"] for d in mk_loaded]))
            for c in cids
        ]
        lift_auroc = [
            float(np.mean([d["m1_trajectories"][c]["5"]["endpoint"][-1]["delta_auroc"] for d in fc_loaded]))
            - float(np.mean([d["m1_trajectories"][c]["5"]["endpoint"][-1]["delta_auroc"] for d in mk_loaded]))
            for c in cids
        ]

        if edit_sim_by_chain:
            es = [edit_sim_by_chain[c] for c in cids]
            out["sanity_regressions"]["edit_sim_vs_Q1_FC_MK"] = _ols_and_perm_p(es, lift_q1, seed=seed)
            out["sanity_regressions"]["edit_sim_vs_P1_FC_MK"] = _ols_and_perm_p(es, lift_p1, seed=seed)
            out["sanity_regressions"]["edit_sim_vs_AUROC_FC_MK"] = _ols_and_perm_p(es, lift_auroc, seed=seed)
        if ep_cos_root:
            cs = [ep_cos_root[c] for c in cids]
            out["sanity_regressions"]["step0_cos_vs_Q1_FC_MK"] = _ols_and_perm_p(cs, lift_q1, seed=seed)
            out["sanity_regressions"]["step0_cos_vs_P1_FC_MK"] = _ols_and_perm_p(cs, lift_p1, seed=seed)
            out["sanity_regressions"]["step0_cos_vs_AUROC_FC_MK"] = _ols_and_perm_p(cs, lift_auroc, seed=seed)

    return out


def audit_corpus_hygiene(
    chains_path: Path,
    *,
    external_chains_path: Path | None = None,
    model_id: str | None = None,
    revision: str | None = None,
    fc_eval_paths: Sequence[Path] = (),
    mk_eval_paths: Sequence[Path] = (),
    final_step_key: str = "step_002000",
) -> dict[str, Any]:
    chains = json.loads(chains_path.read_text(encoding="utf-8"))
    ext_ids: set[int] = set()
    if external_chains_path and external_chains_path.exists():
        ext_chains = json.loads(external_chains_path.read_text(encoding="utf-8"))
        for ec in ext_chains:
            for r in NONCE_ROLES:
                ext_ids.update(int(t) for t in ec["hop_token_ids"][r])

    sub_check = audit_subword_disjointness(chains, external_forbidden_token_ids=ext_ids or None)
    lex_check = audit_lexical_edit_and_stem(chains)
    emb_check = audit_step0_embeddings_and_regression(
        chains,
        model_id=model_id,
        revision=revision,
        fc_eval_paths=fc_eval_paths,
        mk_eval_paths=mk_eval_paths,
        final_step_key=final_step_key,
        edit_sim_by_chain=lex_check["per_chain_ep_max_edit_sim"],
    )
    return {
        "chains_path": str(chains_path),
        "n_chains": len(chains),
        "subword_disjointness": sub_check,
        "lexical_edit_and_stem": lex_check,
        "step0_embeddings_and_regression": emb_check,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run lexical-hygiene audit on Batch 1 (V3.1 & V4.1).")
    parser.add_argument("--with-embeddings", action="store_true", help="Also load Step-0 embeddings for cosine checks.")
    parser.add_argument("--out-dir", default="results/icml_rev_v1/lexical_hygiene")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    v31 = audit_corpus_hygiene(
        Path("artifacts/v3_1_pythia160m_disjoint/chains_pilot.json"),
        model_id="EleutherAI/pythia-160m" if args.with_embeddings else None,
        revision="step64000" if args.with_embeddings else None,
        fc_eval_paths=[
            Path(f"artifacts/v5_level8_grad_gating/results/l8_pythia-160m_separate_full_chain_mix5pct_E1_s{s}_steps2000_eval_summary.json")
            for s in (42, 137)
        ],
        mk_eval_paths=[
            Path(f"artifacts/v3_1_pythia160m_disjoint/results/v3_1_pythia-160m_separate_masked_mix5pct_E1_s{s}_steps2000_eval_summary.json")
            for s in (42, 137)
        ],
        final_step_key="step_002000",
    )
    v41 = audit_corpus_hygiene(
        Path("artifacts/v4_1_smollm2_disjoint/chains_pilot.json"),
        model_id="HuggingFaceTB/SmolLM2-360M-intermediate-checkpoints" if args.with_embeddings else None,
        revision="step-1280000" if args.with_embeddings else None,
        fc_eval_paths=[
            Path(f"artifacts/v4_1_smollm2_disjoint/results/v4_1_smollm2-360m_separate_full_chain_mix6pct_E1_s{s}_steps2500_eval_summary.json")
            for s in (42, 137)
        ],
        mk_eval_paths=[
            Path(f"artifacts/v4_1_smollm2_disjoint/results/v4_1_smollm2-360m_separate_masked_mix6pct_E1_s{s}_steps2500_eval_summary.json")
            for s in (42, 137)
        ],
        final_step_key="step_002500",
    )

    payload = {"pythia_160m_v3_1": v31, "smollm2_360m_v4_1": v41}
    (out_dir / "batch1_audit.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = [
        "# Batch 1 Lexical-Hygiene & Step-0 Sanity Audit (V3.1 & V4.1)",
        "",
        "| Corpus | Subword Collisions (Cross/Within) | Lev < 0.50 Violations | >=3-char Stem Violations | Step-0 Q1 Ep Prior | Step-0 Cos vs Q1 FC-MK (`r`, `p`) | Edit Sim vs Q1 FC-MK (`r`, `p`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for label, res in payload.items():
        sd = res["subword_disjointness"]
        lx = res["lexical_edit_and_stem"]
        sr = res["step0_embeddings_and_regression"]
        pr = sr.get("step0_priors", {})
        regs = sr.get("sanity_regressions", {})
        c_reg = regs.get("step0_cos_vs_Q1_FC_MK", {})
        e_reg = regs.get("edit_sim_vs_Q1_FC_MK", {})
        c_str = f"`{c_reg['r']:+.3f}` (`p={c_reg['perm_p']:.3f}`)" if c_reg else "skipped"
        e_str = f"`{e_reg['r']:+.3f}` (`p={e_reg['perm_p']:.3f}`)" if e_reg else "skipped"
        lines.append(
            f"| `{label}` | `{sd['n_cross_chain_collisions']}/{sd['n_within_chain_collisions']}` | "
            f"`{lx['n_lev_violations']}` | `{lx['n_stem_violations']}` | "
            f"`{pr.get('q1_ep_step0_mean', 0.0):+.3f} ± {pr.get('q1_ep_step0_std', 0.0):.3f}` | {c_str} | {e_str} |"
        )
    lines.append("")
    (out_dir / "batch1_audit.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
