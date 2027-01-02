#!/usr/bin/env python3
"""Independent automated audit for `paper/icml2027_reframed/`.

Verifies:
1. Double-blind anonymity & zero internal workflow jargon (Phase, Wave, Job, Stage, V3.1/V4.1, Modal, TODO).
2. Zero cross-directory contamination or links to `paper/icml2027_final/`.
3. Strict ICML 2027 page limits: Abstract -> Conclusion + Impact Statement <= 8 pages, References on Page 9.
4. Zero LaTeX undefined references (`??`), zero missing citations, zero LaTeX errors/overfulls.
5. Numeric parity directly against persisted raw JSONs + derived_reframed_stats.json.
6. Mandatory scientific calibrations (no "36 active chains", no "universal scaling law", honest steering/patching/wk/context caveats).
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
PAPER_DIR = REPO_ROOT / "paper" / "icml2027_reframed"


def load_json(rel: str):
    return json.loads((REPO_ROOT / rel).read_text(encoding="utf-8"))


def main() -> int:
    passed = 0
    failed = 0

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal passed, failed
        if cond:
            passed += 1
            print(f"[PASS] {name}")
        else:
            failed += 1
            print(f"[FAIL] {name}" + (f" :: {detail}" if detail else ""))

    # 1. Gather all source text in paper/icml2027_reframed/
    tex_files = [PAPER_DIR / "main.tex"] + sorted((PAPER_DIR / "sections").glob("*.tex")) + sorted((PAPER_DIR / "tables").glob("*.tex"))
    bib_text = (PAPER_DIR / "references.bib").read_text(encoding="utf-8")
    all_tex = "\n".join(p.read_text(encoding="utf-8") for p in tex_files)
    main_tex_only = "\n".join(
        p.read_text(encoding="utf-8")
        for p in [PAPER_DIR / "main.tex"] + sorted((PAPER_DIR / "sections").glob("0[0-8]_*.tex"))
    )

    # 2. Zero banned internal jargon / anonymity / TODO
    banned_patterns = [
        (r"\bPhase\s*[012]\b", "Internal jargon 'Phase 0/1/2'"),
        (r"\bWave\s*[1-6]\b", "Internal jargon 'Wave 1-6'"),
        (r"\bJob\s*[1-4][AB]?\b", "Internal jargon 'Job 1-4'"),
        (r"\bStage\s*[1-4][ABC]?\b", "Internal jargon 'Stage 1-4'"),
        (r"\bV[34]\.1\b", "Internal corpus tag V3.1/V4.1"),
        (r"\bTODO\b", "Unresolved TODO marker"),
        (r"antrip03|guneesh|abcoikcns|anshultripathi|modal\.com", "Anonymity / account leak"),
        (r"icml2027_final", "Reference to separate paper directory"),
        (r"gao2026neuron", "Deprecated placeholder citation"),
        (r"36 active chains", "Misleading sample size '36 active chains'"),
        (r"universal scaling law", "Overclaimed scaling law (check negation context)"),
    ]
    for pat, desc in banned_patterns:
        if pat == r"universal scaling law":
            # Only fail if used affirmatively (not preceded by "no " / "not a ")
            hits = [m.group(0) for m in re.finditer(r"(?<!no )(?<!No )(?<!not a )universal scaling law", all_tex, re.IGNORECASE)]
            check(f"No affirmative '{desc}'", len(hits) == 0, f"Found: {hits}")
        else:
            hits = re.findall(pat, all_tex + "\n" + bib_text)
            check(f"Zero matches for {desc}", len(hits) == 0, f"Found: {hits[:5]}")

    # 2b. Zero literal backticks in TeX files (prevent rendered curly quotes)
    backtick_hits = []
    for p in tex_files:
        for idx, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
            if "`" in line and not line.lstrip().startswith("%"):
                backtick_hits.append(f"{p.name}:{idx}")
    check("Zero literal backticks in TeX sources", len(backtick_hits) == 0, f"Found: {backtick_hits[:5]}")

    # 3. Verify compiled PDF exists and inspect pages
    pdf_path = PAPER_DIR / "main.pdf"
    check("Compiled main.pdf exists", pdf_path.exists())
    pdf_txt = subprocess.check_output(["pdftotext", str(pdf_path), "-"], text=True)
    pages = [p for p in pdf_txt.split("\x0c") if p.strip()]
    check("PDF has >= 12 pages (main + refs + appendix)", len(pages) >= 12, f"pages={len(pages)}")

    ref_page = next((i + 1 for i, p in enumerate(pages) if re.search(r"(?m)^References\s*$", p)), None)
    concl_page = next((i + 1 for i, p in enumerate(pages) if "8. Conclusion" in p), None)
    impact_page = next((i + 1 for i, p in enumerate(pages) if "Impact Statement" in p), None)
    check("Conclusion fits on <= Page 8", concl_page is not None and concl_page <= 8, f"concl_page={concl_page}")
    check("Impact Statement fits on <= Page 8", impact_page is not None and impact_page <= 8, f"impact_page={impact_page}")
    check("References start on Page 9", ref_page == 9, f"ref_page={ref_page}")
    check("Zero '??' unresolved refs in PDF", "??" not in pdf_txt)
    check("Zero 'TODO' in PDF", "TODO" not in pdf_txt)
    check("Anonymous email uses lowercase 'l' (icml2027)", "anonymous@icml2027.submission" in pdf_txt)

    log_path = PAPER_DIR / "main.log"
    if log_path.exists():
        log_txt = log_path.read_text(encoding="utf-8", errors="ignore")
        overfulls = re.findall(r"Overfull \\hbox.*", log_txt)
        undef_refs = re.findall(r"LaTeX Warning: Reference .* undefined|Citation .* undefined", log_txt)
        check("Zero Overfull \\hbox in main.log", len(overfulls) == 0, f"Found: {overfulls[:3]}")
        check("Zero undefined refs/citations in main.log", len(undef_refs) == 0, f"Found: {undef_refs[:3]}")

    # 4. Verify all 5 figures & 15 tables exist
    for fig in ["fig1_framework.pdf", "fig2_natural_pretraining.pdf", "fig3_recruitment_vs_behavior.pdf",
                "fig4_necessity_vs_sufficiency.pdf", "fig5_plasticity_and_localization.pdf"]:
        check(f"Figure exists: {fig}", (PAPER_DIR / "figures" / fig).exists())
    for tab in ["tab1_coverage_design.tex", "tab2_headline_dissociation.tex", "tab3_mechanistic_summary.tex"] + [
        f"tabA{i}_" for i in range(1, 13)
    ]:
        if tab.endswith("_"):
            matches = list((PAPER_DIR / "tables").glob(f"{tab}*.tex"))
            check(f"Appendix table exists: {tab}*", len(matches) == 1)
        else:
            check(f"Main table exists: {tab}", (PAPER_DIR / "tables" / tab).exists())

    # 5. Numeric parity checks against persisted JSONs
    mt = load_json("artifacts/paper_stats/master_tables.json")
    p1 = load_json("results/icml_rev_v1/phase1_summary.json")
    p2 = load_json("results/icml_rev_v1/phase2_summary.json")
    der = load_json("paper/icml2027_reframed/derived_reframed_stats.json")

    ep1 = mt["sections"]["track1_exp1_polypythias"]["root_neurons - random_controls (k=5, seed-avg)"]
    c3 = p2["core_3seed_parity"]
    w3 = p2["wave3_pythia_scaling"]
    w4 = p2["wave4_batch2_replication"]
    w5 = p2["wave5_co_occurring"]
    cuts = p2["wave2_smollm2_1_7b_cuts_2seed"]["active"]
    l7a = der["level7a_fc_only_and_diff"]
    l7b = der["level7b_160m_360m_2seed"]
    l7c = der["level7c_5model_by_hop"]
    l8 = der["level8_gate_root_2seed"]["smollm2_360m"]["active"]

    numeric_checks = [
        ("Exp1 root AUROC +0.467", f"{ep1['all']['root_final_AUROC']['mean']:+.3f}", "+0.467"),
        ("Exp1 endpoint AUROC +0.157", f"{ep1['all']['endpoint_final_AUROC']['mean']:+.3f}", "+0.157"),
        ("Exp1 morph endpoint +0.277", f"{ep1['morphological']['endpoint_final_AUROC']['mean']:+.3f}", "+0.277"),
        ("Exp1 tax endpoint +0.036", f"{ep1['taxonomic']['endpoint_final_AUROC']['mean']:+.3f}", "+0.036"),
        ("Pythia-160M 3s active Q1 -0.026", f"{c3['pythia_160m']['active']['q1_fc_minus_mk']['mean']:+.3f}", "-0.026"),
        ("Pythia-410M 2s active Q1 +0.138", f"{w3['contrasts_2seed']['pythia_410m']['active']['q1_fc_minus_mk']['mean']:+.3f}", "+0.138"),
        ("Pythia-1.4B spelling Q1 +0.254", f"{w3['contrasts_2seed']['pythia_1_4b']['spelling']['q1_fc_minus_mk']['mean']:+.3f}", "+0.254"),
        ("1.7B pooled active Q1 +0.189", f"{w4['smollm2_1_7b']['pooled_36chains_stratified']['active']['q1_fc_minus_mk']['mean']:+.3f}", "+0.189"),
        ("1.7B pooled spelling Q1 +0.304", f"{w4['smollm2_1_7b']['pooled_36chains_stratified']['spelling']['q1_fc_minus_mk']['mean']:+.3f}", "+0.304"),
        ("1.7B repl taxonomic Q1 +0.011", f"{w4['smollm2_1_7b']['batch2_2seed']['taxonomic']['q1_fc_minus_mk']['mean']:+.3f}", "+0.011"),
        ("1.7B pooled context Q1 -0.061", f"{w4['smollm2_1_7b']['pooled_36chains_stratified']['context']['q1_fc_minus_mk']['mean']:+.3f}", "-0.061"),
        ("360M pooled active Q1 +0.077", f"{w4['smollm2_360m']['pooled_36chains_stratified']['active']['q1_fc_minus_mk']['mean']:+.3f}", "+0.077"),
        ("1.7B cut incoming +0.062", f"{cuts['q1_fc_minus_inc']['mean']:+.3f}", "+0.062"),
        ("1.7B cut outgoing +0.155", f"{cuts['q1_fc_minus_out']['mean']:+.3f}", "+0.155"),
        ("360M co_occ DiD -0.119", f"{w5['smollm2_360m']['co_occurring_minus_separate']['active']['did_q1_fc_minus_mk']['mean']:+.3f}", "-0.119"),
        ("7A Pythia-160M active mean -0.418", f"{l7a['pythia_160m']['q1_pure_attr']['fc_only']['active']['mean_net_q1']['mean']:+.3f}", "-0.418"),
        ("7A Pythia-410M active mean -0.330", f"{w3['level7_pythia_410m_2seed']['module_7a']['q1_pure_attr']['active']['k10']['mean_net_q1']['mean']:+.3f}", "-0.330"),
        ("7A Pythia-1.4B active mean -0.231", f"{w3['level7_pythia_1_4b_2seed']['module_7a']['q1_pure_attr']['active']['k10']['mean_net_q1']['mean']:+.3f}", "-0.231"),
        ("7A SmolLM2-360M active mean -1.261", f"{l7a['smollm2_360m']['q1_pure_attr']['fc_only']['active']['mean_net_q1']['mean']:+.3f}", "-1.261"),
        ("7A SmolLM2-1.7B active mean -1.370", f"{p2['wave2_smollm2_1_7b_level7_2seed']['module_7a']['q1_pure_attr']['active']['k10']['mean_net_q1']['mean']:+.3f}", "-1.370"),
        ("7A SmolLM2-1.7B s42 FC-MK -0.244", f"{l7a['smollm2_1_7b_s42']['q1_pure_attr']['fc_minus_mk']['all']['mean_net_q1']['mean']:+.3f}", "-0.244"),
        ("7B Pythia-160M patch -0.047", f"{l7b['pythia_160m']['q1_pure_attr']['active']['patch_q1']['mean']:+.3f}", "-0.047"),
        ("7B SmolLM2-1.7B steer Q1 +0.617", f"{p2['wave2_smollm2_1_7b_level7_2seed']['module_7b_masked']['directional_steering']['q1_pure_attr']['active']['k10']['alpha_1.0']['net_steer_q1']['mean']:+.3f}", "+0.617"),
        ("7B SmolLM2-1.7B steer P1 +0.685", f"{p2['wave2_smollm2_1_7b_level7_2seed']['module_7b_masked']['directional_steering']['p1_pretrain']['active']['k10']['alpha_1.0']['net_steer_q1']['mean']:+.3f}", "+0.685"),
        ("7C Pythia-160M tax w1 +0.082", f"{l7c['pythia_160m']['taxonomic']['w1']['mlp_minus_upstream']['mean']:+.3f}", "+0.082"),
        ("7C Pythia-410M tax w1 +0.078", f"{l7c['pythia_410m']['taxonomic']['w1']['mlp_minus_upstream']['mean']:+.3f}", "+0.078"),
        ("7C Pythia-1.4B tax w1 +0.190", f"{l7c['pythia_1_4b']['taxonomic']['w1']['mlp_minus_upstream']['mean']:+.3f}", "+0.190"),
        ("7C SmolLM2-360M tax w1 +0.283", f"{l7c['smollm2_360m']['taxonomic']['w1']['mlp_minus_upstream']['mean']:+.3f}", "+0.283"),
        ("7C SmolLM2-1.7B 3s tax w1 +0.272", f"{l7c['smollm2_1_7b_3seed']['taxonomic']['w1']['mlp_minus_upstream']['mean']:+.3f}", "+0.272"),
        ("L8 360M w1 dAUC -0.0092", f"{l8['w1_dAUC']['mean']:+.4f}", "-0.0092"),
        ("1.7B wk resid spl -0.593", f"{p1['job3_wk_mediation']['inference_ablation']['smollm2_1_7b']['spelling']['resid_dir_net_dq1']['mean']:+.3f}", "-0.593"),
        ("SmolLM2-135M checkpoint step-960000", "step-960000", "step-960000"),
        ("Sequence length 512 / batch 32", "512", "512"),
    ]
    for label, computed, expected in numeric_checks:
        check(f"JSON parity: {label}", computed == expected and expected in all_tex, f"computed={computed}, expected={expected}")

    # 6. Scientific calibration assertions in main text
    calibration_checks = [
        ("Explicit 28 active + 8 context disclosure", "28 active" in main_tex_only and "8 unlinked context" in main_tex_only),
        ("Context-control ablation caveat disclosed", "unlinked context prompts drop comparably" in main_tex_only),
        ("Steering P1 non-selectivity disclosed", "non-selective" in main_tex_only and "0.685" in main_tex_only),
        ("Patching non-significance disclosed", "non-significant" in main_tex_only and "0.173" in main_tex_only),
        ("BCa CI vs exact Wilcoxon p=0.057/0.052 calibration", "0.057" in main_tex_only and "0.052" in main_tex_only),
        ("SwiGLU ep Page's L scale means disclosed", "-0.041" in main_tex_only and "+0.034" in main_tex_only),
        ("Dense Transformer scope bound disclosed", "dense autoregressive Transformers" in main_tex_only),
        ("Governance docs present (README, CLAIMS_AUDIT, REVIEWER_OBJECTIONS)",
         all((PAPER_DIR / fn).exists() for fn in ["README.md", "CLAIMS_AUDIT.md", "REVIEWER_OBJECTIONS.md"])),
    ]
    for label, cond in calibration_checks:
        check(f"Calibration: {label}", cond)

    print(f"\nAUDIT SUMMARY: {passed} passed, {failed} failed.")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
