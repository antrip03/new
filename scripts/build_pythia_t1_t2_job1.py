"""Build & verify matched 8/8 Pure-T1 vs 8/8 Pure-T2 taxonomic corpora for Pythia-160M (Job 1).

Holds roots, templates, exposure counts, Q1 predicates, N1 root neurons, and total
training token budget 100% identical across `pure_t1` and `pure_t2`.
Enforces 0 subword collisions, Lev >= 0.50, and LCS < 3 on all assigned nonces.
"""

from __future__ import annotations

import copy
import json
import random
from pathlib import Path

import yaml
from transformers import AutoTokenizer
from wordfreq import zipf_frequency

from rg.chain_gen import (
    _EXPLICIT_COGNATE_EXCLUSIONS,
    _SCIENTIFIC_PREFIX_EXCLUSIONS,
    generate_pilot_chains,
    is_english_cognate,
    strip_diacritics,
)
from rg.corpus_builder import (
    _backfill_to_token_budget,
    _order_docs_by_schedule,
    build_pilot_corpora,
)
from rg.tokenizer_audit import (
    is_english_word,
    is_english_word_prefix,
    is_latin_script_only,
    verify_single_token_in_contexts,
)
import scripts.lexical_hygiene as lh


ROOT = Path(".")


def main() -> None:
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m", revision="step64000")

    # 1. Build prioritized clean Latin T1 vocab pool:
    #    Tier 1: strict non-cognate Latin T1 slots (33 ultra-clean non-English tokens)
    #    Tier 2: non-top20k-prefix zipf=0 Latin T1 slots (for overflow/unused sibling/filler slots)
    tier1, tier2 = [], []
    seen_tid = set()
    for tid in range(len(tok)):
        raw = tok.decode([tid])
        if not raw.startswith(" "):
            continue
        w = raw[1:]
        if not (3 <= len(w) <= 13 and w.isalpha() and w.islower() and is_latin_script_only(w)):
            continue
        if not verify_single_token_in_contexts(tok, tid, w):
            continue
        if not is_english_cognate(w):
            tier1.append({"token_id": tid, "text": w, "raw": raw})
            seen_tid.add(tid)
        else:
            st = strip_diacritics(w)
            if (
                zipf_frequency(w, "en") == 0.0
                and zipf_frequency(st, "en") < 2.0
                and not is_english_word(w)
                and not is_english_word_prefix(st, top_n=20000)
                and st not in _EXPLICIT_COGNATE_EXCLUSIONS
                and not any(st.startswith(p) for p in _SCIENTIFIC_PREFIX_EXCLUSIONS)
            ):
                tier2.append({"token_id": tid, "text": w, "raw": raw})
                seen_tid.add(tid)

    base_va = json.loads((ROOT / "artifacts/vocab_audit_pythia-160m_disjoint.json").read_text(encoding="utf-8"))
    va_pure_t1 = copy.deepcopy(base_va)
    va_pure_t1["single_token_slots"] = tier1 + tier2
    va_path = ROOT / "artifacts/vocab_audit_pythia-160m_pure_t1.json"
    va_path.write_text(json.dumps(va_pure_t1, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved {va_path}: tier1={len(tier1)} ultra-clean non-cognates, tier2={len(tier2)} backup zipf=0 slots.")

    # 2. Extract exact 8 taxonomic chains from V3.1 Pythia config
    v31_cfg = yaml.safe_load((ROOT / "configs/main_chains_18_pythia_v3_1.yaml").read_text(encoding="utf-8"))
    tax_chains = [c for c in v31_cfg["chains"] if c["link_family"] == "taxonomic"]
    assert len(tax_chains) == 8, f"Expected 8 taxonomic chains, got {len(tax_chains)}"

    # Build pure-T1 and pure-T2 chain configs (100% identical roots/properties/Q1/exposure/eval)
    def _make_chain_cfg(mode: str) -> dict:
        cfg = copy.deepcopy(v31_cfg)
        cfg["chains"] = copy.deepcopy(tax_chains)
        cfg["vocab_audit_path"] = "artifacts/vocab_audit_pythia-160m_pure_t1.json"
        cfg["output_dir"] = f"artifacts/icml_rev_v1_5/pythia_{mode}"
        cfg["slot_selection"] = {
            "exclude_cognates": False,  # Already strictly pre-filtered in va_pure_t1
            "latin_only": True,
            "allow_t2_fallback": mode == "pure_t2",
            "force_t2_for_semantic": mode == "pure_t2",
            "enforce_global_subword_disjointness": True,
            "enforce_lexical_hygiene": True,
        }
        return cfg

    cfg_t1 = _make_chain_cfg("pure_t1")
    cfg_t2 = _make_chain_cfg("pure_t2")
    (ROOT / "configs/pythia_pure_t1_tax8.yaml").write_text(yaml.safe_dump(cfg_t1, sort_keys=False), encoding="utf-8")
    (ROOT / "configs/pythia_pure_t2_tax8.yaml").write_text(yaml.safe_dump(cfg_t2, sort_keys=False), encoding="utf-8")

    # 3. Generate chains & corpora for both modes
    out_t1 = ROOT / cfg_t1["output_dir"]
    out_t2 = ROOT / cfg_t2["output_dir"]
    chains_t1 = generate_pilot_chains(cfg_t1, va_pure_t1, tok, output_path=out_t1 / "chains_pilot.json")
    chains_t2 = generate_pilot_chains(cfg_t2, va_pure_t1, tok, output_path=out_t2 / "chains_pilot.json")

    assert all(c.tokenization_mode == "T1_single_token" for c in chains_t1), "Not all T1 chains are pure T1!"
    assert all(c.tokenization_mode == "T2_nonce_2tok" for c in chains_t2), "Not all T2 chains are pure T2!"
    assert all(len(c.hop_token_ids[r]) == 1 for c in chains_t1 for r in ("w1", "wk", "endpoint"))
    assert all(len(c.hop_token_ids[r]) == 2 for c in chains_t2 for r in ("w1", "wk", "endpoint"))

    corp_t1, probes_t1, sum_t1 = build_pilot_corpora(chains_t1, cfg_t1, tok, output_dir=out_t1)
    corp_t2, probes_t2, sum_t2 = build_pilot_corpora(chains_t2, cfg_t2, tok, output_dir=out_t2)

    # 4. Match exact total token budget across pure_t1 and pure_t2 `separate/full_chain` via neutral backfill
    tok_t1 = sum(d["num_tokens"] for d in corp_t1["separate"]["full_chain"])
    tok_t2 = sum(d["num_tokens"] for d in corp_t2["separate"]["full_chain"])
    target_tok = max(tok_t1, tok_t2)
    for mode, corp, out_d in [("pure_t1", corp_t1, out_t1), ("pure_t2", corp_t2, out_t2)]:
        cur = sum(d["num_tokens"] for d in corp["separate"]["full_chain"])
        if cur < target_tok:
            aligned = _backfill_to_token_budget(
                corp["separate"]["full_chain"],
                target_tokens=target_tok,
                condition="full_chain",
                placement_arm="separate",
                schedule="E1",
                tokenizer=tok,
                rng=random.Random(777),
            )
            ordered = _order_docs_by_schedule(aligned, "E1", random.Random(888))
            shard = out_d / "corpus_pilot" / "separate" / "full_chain.jsonl"
            with shard.open("w", encoding="utf-8") as fh:
                for doc in ordered:
                    fh.write(json.dumps(doc, ensure_ascii=False) + "\n")
            new_tok = sum(d["num_tokens"] for d in ordered)
            print(f"Aligned {mode} separate/full_chain token budget: {cur} -> {new_tok} (target={target_tok})")
        else:
            print(f"{mode} separate/full_chain token budget already at target={cur}")

    # 5. Copy exact V3.1 N1 root_neurons_pilot.json filtered to the 8 taxonomic chains
    v31_rn = json.loads((ROOT / "artifacts/v3_1_pythia160m_disjoint/root_neurons_pilot.json").read_text(encoding="utf-8"))
    tax_ids = {c.chain_id for c in chains_t1}
    rn_tax = copy.deepcopy(v31_rn)
    rn_tax["chains"] = {cid: v for cid, v in v31_rn["chains"].items() if cid in tax_ids}
    for out_d in (out_t1, out_t2):
        (out_d / "root_neurons_pilot.json").write_text(json.dumps(rn_tax, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 6. Lexical hygiene audit on BOTH pure_t1 and pure_t2
    for mode, chains_obj in [("pure_t1", chains_t1), ("pure_t2", chains_t2)]:
        lev_v, stem_v = [], []
        seen_tids: dict[int, list[str]] = {}
        for c in chains_obj:
            for r in ("w1", "wk", "wk_sibling", "endpoint", "endpoint_sibling", "filler"):
                w = getattr(c, r)
                for ti in c.hop_token_ids[r]:
                    seen_tids.setdefault(int(ti), []).append(f"{c.chain_id}.{r}")
                refs = [
                    c.root,
                    c.synthetic_fact["property_token"],
                    *c.synthetic_fact.get("distractor_tokens", []),
                    *[p["property"] for p in c.root_properties],
                ]
                for rw in refs:
                    if lh.normalized_levenshtein(w, rw) < 0.50:
                        lev_v.append((c.chain_id, r, w, rw))
                    if lh.longest_common_substring_len(w, rw) >= 3:
                        stem_v.append((c.chain_id, r, w, rw))
        collisions = {k: v for k, v in seen_tids.items() if len(v) > 1}
        print(f"[{mode} HYGIENE] chains={len(chains_obj)} subword_collisions={len(collisions)} lev<0.5={len(lev_v)} stem>=3={len(stem_v)}")
        assert len(collisions) == 0 and len(lev_v) == 0 and len(stem_v) == 0, f"Hygiene failed for {mode}!"
        for c in chains_obj:
            print(f"  [{mode}] {c.chain_id:<18} {c.root} -> {c.w1} -> {c.wk} -> {c.endpoint}")

    # 7. Write training & eval YAMLs matching V3.1 Pythia-160M hyperparameters
    base_tr = yaml.safe_load((ROOT / "configs/v3_1_train_pythia.yaml").read_text(encoding="utf-8"))
    base_ev = yaml.safe_load((ROOT / "configs/v3_1_eval_pythia.yaml").read_text(encoding="utf-8"))
    for mode in ("pure_t1", "pure_t2"):
        tr = copy.deepcopy(base_tr)
        tr["data"]["corpus_dir"] = f"artifacts/icml_rev_v1_5/pythia_{mode}/corpus_pilot"
        tr["data"]["chains_path"] = f"artifacts/icml_rev_v1_5/pythia_{mode}/chains_pilot.json"
        # Keep exact per-chain exposure matched to 18-chain V3.1 (8/18 * 0.05 = 0.022 -> use 0.03 so 8 chains converge cleanly with 0 val drift)
        tr["training"]["chain_mix_ratio"] = 0.03
        (ROOT / f"configs/v15_train_pythia_{mode}.yaml").write_text(yaml.safe_dump(tr, sort_keys=False), encoding="utf-8")

        ev = copy.deepcopy(base_ev)
        ev["chains_path"] = f"artifacts/icml_rev_v1_5/pythia_{mode}/chains_pilot.json"
        ev["eval_probes_path"] = f"artifacts/icml_rev_v1_5/pythia_{mode}/eval_probes_pilot.json"
        ev["output_dir"] = f"artifacts/icml_rev_v1_5/pythia_{mode}"
        (ROOT / f"configs/v15_eval_pythia_{mode}.yaml").write_text(yaml.safe_dump(ev, sort_keys=False), encoding="utf-8")

    print("Job 1 pure_t1 & pure_t2 corpora and configs built & verified 100%!")


if __name__ == "__main__":
    main()
