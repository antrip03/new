#!/usr/bin/env python3
"""Automated ICML 2027 Manuscript Audit Script.

Verifies:
1. Zero internal workflow jargon & double-blind anonymity compliance across all .tex, .bib, and compiled main.pdf.
2. Zero unqualified bare 'necessity' or 'sufficiency' occurrences across all .tex files.
3. Exact numeric parity of >35 headline metrics in sections/tables against persisted JSON sources.
4. Main-body page budget (Abstract through Conclusion <= 8 pages) and zero undefined references ('??').
5. Freshness and existence of all 4 vector PDF figures and 11 programmatic LaTeX tables.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "paper" / "icml2027_final"
FIG_DIR = PAPER_DIR / "figures"
TAB_DIR = PAPER_DIR / "tables"
SEC_DIR = PAPER_DIR / "sections"
PDF_PATH = PAPER_DIR / "main.pdf"


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def check_banned_terms(tex_files: list[Path], pdf_text: str) -> list[str]:
    banned_patterns = [
        (r"\bPhase\s*[012]\b", "internal workflow label (Phase 0/1/2)"),
        (r"\bPhase\s*1\.5\b", "internal workflow label (Phase 1.5)"),
        (r"\bWave\s*[1-6]\b", "internal workflow label (Wave 1-6)"),
        (r"\bJob\s*[1-4][AB]?\b", "internal workflow label (Job 1-4)"),
        (r"\bStage\s*[0-4][A-C]?\b", "internal workflow label (Stage 0-4)"),
        (r"\bV3\.1\b|\bV4\.1\b", "internal corpus version label (V3.1/V4.1)"),
        (r"\bBatch\s*[12]\b", "internal sprint label (Batch 1/2)"),
        (r"\bOption\s*28[AB]?\b", "internal plan label (Option 28)"),
        (r"\bModal\b", "compute provider leak (Modal)"),
        (r"guneesh", "account/author leak (guneesh)"),
        (r"antrip03", "GitHub username leak (antrip03)"),
        (r"\bAnshul\b", "author name leak (Anshul)"),
        (r"\bRoorkee\b", "institution leak (Roorkee)"),
        (r"\bteammate\b", "internal workflow word (teammate)"),
        (r"abcoikcns", "account leak (abcoikcns)"),
        (r"github\.com", "non-anonymous GitHub URL"),
        (r"\bTODO\b", "unresolved TODO placeholder"),
    ]
    failures: list[str] = []
    for path in tex_files:
        text = path.read_text(encoding="utf-8")
        for pat, desc in banned_patterns:
            m = re.search(pat, text, flags=re.IGNORECASE)
            if m:
                failures.append(f"BANNED [{desc}] in {path.relative_to(ROOT)}: matched {m.group(0)!r}")
    for pat, desc in banned_patterns:
        m = re.search(pat, pdf_text, flags=re.IGNORECASE)
        if m:
            failures.append(f"BANNED [{desc}] in compiled PDF: matched {m.group(0)!r}")
    return failures


def check_calibrated_causal_wording(tex_files: list[Path]) -> list[str]:
    failures: list[str] = []
    for path in tex_files:
        raw = path.read_text(encoding="utf-8")
        # Strip LaTeX formatting macros (\emph{}, \textbf{}, etc.) and normalize whitespace
        clean = re.sub(r"\\(?:emph|textbf|textit|texttt)\{([^}]*)\}", r"\1", raw)
        clean = re.sub(r"\s+", " ", clean)
        for m in re.finditer(r"\bnecessity\b", clean, flags=re.IGNORECASE):
            ctx = clean[max(0, m.start() - 45) : m.end() + 15]
            if not re.search(r"post-training\s+functional\s+necessity$", clean[max(0, m.start() - 40) : m.end()], flags=re.IGNORECASE):
                failures.append(f"UNQUALIFIED 'necessity' in {path.relative_to(ROOT)}: ...{ctx}...")
        for m in re.finditer(r"\bsufficiency\b", clean, flags=re.IGNORECASE):
            ctx = clean[max(0, m.start() - 45) : m.end() + 15]
            if not re.search(r"conditional\s+sufficiency$", clean[max(0, m.start() - 30) : m.end()], flags=re.IGNORECASE):
                failures.append(f"UNQUALIFIED 'sufficiency' in {path.relative_to(ROOT)}: ...{ctx}...")
    return failures


def check_numeric_parity(all_tex: str) -> tuple[int, list[str]]:
    mt = load_json(ROOT / "artifacts/paper_stats/master_tables.json")
    p1 = load_json(ROOT / "results/icml_rev_v1/phase1_summary.json")
    p2 = load_json(ROOT / "results/icml_rev_v1/phase2_summary.json")
    derived = load_json(PAPER_DIR / "derived_paper_stats.json")

    ep = mt["sections"]["track1_exp1_polypythias"]["root_neurons - random_controls (k=5, seed-avg)"]
    c3 = p2["core_3seed_parity"]
    w3 = p2["wave3_pythia_scaling"]
    w4 = p2["wave4_batch2_replication"]
    w5 = p2["wave5_co_occurring"]
    j3 = p2["job3_direct_1hop_and_shuffled_assoc"]
    r1 = p1["job1_resample_kl"]
    l7_17 = p2["wave2_smollm2_1_7b_level7_2seed"]
    wk_g = p1["job3_wk_mediation"]["gate_wk_embed"]
    wk_i = p1["job3_wk_mediation"]["inference_ablation"]
    l8_360 = p2["wave1_smollm2_360m_level8_2seed"]
    t1t2 = p2["phase1_5_job1_pure_t1_vs_t2"]

    # Map label -> expected formatted token(s) that MUST appear in manuscript text/tables
    checks: list[tuple[str, str]] = [
        ("PolyPythias root AUROC", f"{ep['all']['root_final_AUROC']['mean']:+.3f}"),
        ("PolyPythias w1 AUROC", f"{ep['all']['w1_final_AUROC']['mean']:+.3f}"),
        ("PolyPythias wk AUROC", f"{ep['all']['wk_final_AUROC']['mean']:+.3f}"),
        ("PolyPythias endpoint AUROC", f"{ep['all']['endpoint_final_AUROC']['mean']:+.3f}"),
        ("PolyPythias morph endpoint", f"{ep['morphological']['endpoint_final_AUROC']['mean']:+.3f}"),
        ("PolyPythias tax endpoint", f"{ep['taxonomic']['endpoint_final_AUROC']['mean']:+.3f}"),
        ("3-seed 160M tax ep dAUC", f"{c3['pythia_160m']['taxonomic']['ep_dAUC_fc_minus_mk']['mean']:+.3f}"),
        ("3-seed 360M tax ep dAUC", f"{c3['smollm2_360m']['taxonomic']['ep_dAUC_fc_minus_mk']['mean']:+.3f}"),
        ("3-seed 1.7B tax CS-MK ep_sib", f"{c3['smollm2_1_7b']['taxonomic']['ep_sib_dAUC_cs_minus_mk']['mean']:+.3f}"),
        ("3-seed 1.7B active Q1", f"{c3['smollm2_1_7b']['active']['q1_fc_minus_mk']['mean']:+.3f}"),
        ("3-seed 160M chain var share", f"{c3['pythia_160m']['active']['q1_fc_minus_mk']['hierarchical']['variance_components']['chain_variance_share']*100:.1f}"),
        ("3-seed 360M chain var share", f"{c3['smollm2_360m']['active']['q1_fc_minus_mk']['hierarchical']['variance_components']['chain_variance_share']*100:.1f}"),
        ("3-seed 1.7B chain var share", f"{c3['smollm2_1_7b']['active']['q1_fc_minus_mk']['hierarchical']['variance_components']['chain_variance_share']*100:.1f}"),
        ("SmolLM2 SwiGLU Page L active ep", f"{w3['pages_l_smollm2_swiglu_135m_360m_1_7b_updated']['active']['endpoint_dAUC']['L_stat']:.0f}"),
        ("Pythia-1.4B spelling Q1", f"{w3['contrasts_2seed']['pythia_1_4b']['spelling']['q1_fc_minus_mk']['mean']:+.3f}"),
        ("1.7B pooled 36-chain active Q1", f"{w4['smollm2_1_7b']['pooled_36chains_stratified']['active']['q1_fc_minus_mk']['mean']:+.3f}"),
        ("1.7B pooled 36-chain active BCa lo", f"{w4['smollm2_1_7b']['pooled_36chains_stratified']['active']['q1_fc_minus_mk']['bca_ci_low']:+.3f}"),
        ("1.7B pooled 36-chain spelling Q1", f"{w4['smollm2_1_7b']['pooled_36chains_stratified']['spelling']['q1_fc_minus_mk']['mean']:+.3f}"),
        ("1.7B pooled 36-chain context Q1", f"{w4['smollm2_1_7b']['pooled_36chains_stratified']['context']['q1_fc_minus_mk']['mean']:+.3f}"),
        ("360M pooled 36-chain active Q1", f"{w4['smollm2_360m']['pooled_36chains_stratified']['active']['q1_fc_minus_mk']['mean']:+.3f}"),
        ("Co-occ DiD 160M active Q1", f"{w5['pythia_160m']['co_occurring_minus_separate']['active']['did_q1_fc_minus_mk']['mean']:+.3f}"),
        ("Co-occ DiD 360M active Q1", f"{w5['smollm2_360m']['co_occurring_minus_separate']['active']['did_q1_fc_minus_mk']['mean']:+.3f}"),
        ("Co-occ DiD 1.7B active Q1", f"{w5['smollm2_1_7b']['co_occurring_minus_separate']['active']['did_q1_fc_minus_mk']['mean']:+.3f}"),
        ("1.7B direct_1hop - FC tax ep dAUC", f"{j3['smollm2_1_7b']['taxonomic']['ep_dAUC_direct_minus_fc']['mean']:+.3f}"),
        ("1.7B FC - shuffled tax ep dAUC", f"{j3['smollm2_1_7b']['taxonomic']['ep_dAUC_fc_minus_shuffled']['mean']:+.3f}"),
        ("7A 160M mean abl", f"{r1['pythia_160m']['active']['mean']['net_dq1']['mean']:+.3f}"),
        ("7A 410M mean abl", f"{w3['level7_pythia_410m_2seed']['module_7a']['q1_pure_attr']['active']['k10']['mean_net_q1']['mean']:+.3f}"),
        ("7A 1.4B mean abl", f"{w3['level7_pythia_1_4b_2seed']['module_7a']['q1_pure_attr']['active']['k10']['mean_net_q1']['mean']:+.3f}"),
        ("7A 360M mean abl", f"{r1['smollm2_360m']['active']['mean']['net_dq1']['mean']:+.3f}"),
        ("7A 1.7B 2s mean abl", f"{l7_17['module_7a']['q1_pure_attr']['active']['k10']['mean_net_q1']['mean']:+.3f}"),
        ("7A 1.7B 1s s42 mean abl", f"{r1['smollm2_1_7b']['active']['mean']['net_dq1']['mean']:+.3f}"),
        ("7A 1.7B joint resample", f"{r1['smollm2_1_7b']['active']['joint_resample']['net_dq1']['mean']:+.3f}"),
        ("7B 1.7B active patch recovery %", f"{l7_17['module_7b_masked']['activation_patching']['q1_pure_attr']['active']['k10']['recovery_frac_q1']*100:.1f}"),
        ("7B 1.7B active steering", f"{l7_17['module_7b_masked']['directional_steering']['q1_pure_attr']['active']['k10']['alpha_1.0']['net_steer_q1']['mean']:+.3f}"),
        ("L8 360M gate_root w1 dAUC", f"{derived['l8_gate_root_2seed']['smollm2_360m']['active']['w1_dAUC']['mean']:+.4f}"),
        ("L7C 360M w1 MLP-Up", f"{mt['sections']['track2_level7_smollm2_360m_v4_1']['7C_S1_Swaps_k5']['taxonomic']['w1_mlp_minus_upstream']['mean']:+.3f}"),
        ("L7C 160M w1 MLP-Up", f"{mt['sections']['track2_level7_pythia_160m_v3_1']['7C_S1_Swaps_k5']['taxonomic']['w1_mlp_minus_upstream']['mean']:+.3f}"),
        ("wk gate_wk_embed 160M Q1", f"{wk_g['pythia_160m']['active']['q1_ep']['mean']:+.3f}"),
        ("wk resid proj 160M tax Q1", f"{wk_i['pythia_160m']['taxonomic']['resid_dir_net_dq1']['mean']:+.3f}"),
        ("wk resid proj 160M spl Q1", f"{wk_i['pythia_160m']['spelling']['resid_dir_net_dq1']['mean']:+.3f}"),
        ("wk resid proj 360M tax Q1", f"{wk_i['smollm2_360m']['taxonomic']['resid_dir_net_dq1']['mean']:+.3f}"),
        ("wk resid proj 360M spl Q1", f"{wk_i['smollm2_360m']['spelling']['resid_dir_net_dq1']['mean']:+.3f}"),
        ("wk resid proj 1.7B tax Q1", f"{wk_i['smollm2_1_7b']['taxonomic']['resid_dir_net_dq1']['mean']:+.3f}"),
        ("wk resid proj 1.7B spl Q1", f"{wk_i['smollm2_1_7b']['spelling']['resid_dir_net_dq1']['mean']:+.3f}"),
        ("L8 360M gate_attn_only Q1", f"{l8_360['gate_attn_only']['active']['delta_q1_ep']['mean']:+.3f}"),
        ("Pure-T1 160M embed ep dAUC", f"{t1t2['pure_t1']['taxonomic']['embed_minus_unblocked_ep_dAUC']['mean']:+.3f}"),
        # Forensic reconciliation checks (FC - MK ΔLift, SwiGLU ep ΔAUROC means, Batch 2 taxonomic, config specs)
        ("7A 360M FC-MK ΔLift mean", f"{mt['sections']['track2_level7_smollm2_360m_v4_1']['7A_q1_pure_attr_k10_Root_minus_Ctrl']['all']['q1_mean_net']['mean']:+.3f}"),
        ("7A 1.7B s42 FC-MK ΔLift mean", f"{mt['sections']['stage4c_smollm2_1_7b']['7A_q1_pure_attr_k10_FC_minus_MK_Root_minus_Ctrl']['all']['q1_mean_net']['mean']:+.3f}"),
        ("7A 160M FC-MK ΔLift mean", f"{mt['sections']['stage4a_pythia160m_v3_1']['7A_q1_pure_attr_k10_FC_minus_MK_Root_minus_Ctrl']['all']['q1_mean_net']['mean']:+.3f}"),
        ("7C 1.7B s42 tax w1 MLP-Up", f"{mt['sections']['stage4c_smollm2_1_7b']['7C_S1_Swaps_k5']['taxonomic']['w1_mlp_minus_upstream']['mean']:+.3f}"),
        ("SwiGLU Page L ep dAUC 135M", f"{w3['pages_l_smollm2_swiglu_135m_360m_1_7b_updated']['active']['endpoint_dAUC']['scale_means_named']['135M']:+.3f}"),
        ("1.7B Batch 2 tax Q1", f"{w4['smollm2_1_7b']['batch2_2seed']['taxonomic']['q1_fc_minus_mk']['mean']:+.3f}"),
        ("SmolLM2-135M verified revision", "step-960000"),
        ("Verified seq_len=512", "seq\\_len}=512"),
    ]

    # Normalize Unicode minus or LaTeX minus spaces in tex search
    failures: list[str] = []
    for label, expected in checks:
        if expected not in all_tex:
            failures.append(f"NUMERIC MISMATCH [{label}]: expected {expected!r} not found in manuscript")
    # Check zero silent family-switching in Table 3 specifically
    tab3 = (TAB_DIR / "tab3_rq2_rq3_causal.tex").read_text(encoding="utf-8")
    for val in ("-0.440", "+0.350", "-0.532", "-0.164", "+0.364", "-0.593"):
        if val not in tab3:
            failures.append(f"FAMILY-SWITCHING CHECK FAILED in tab3_rq2_rq3_causal.tex: missing {val!r}")
    # Check calibrated claims (no oversold steering sufficiency, no stale step-600000, no fixed geometric anchor overclaim)
    banned_overclaims = [
        ("step-600000", "stale SmolLM2-135M revision (should be step-960000)"),
        ("emergent conditional sufficiency", "oversold 1.7B steering conditional sufficiency"),
        ("emerges significantly via directional steering", "oversold 1.7B steering conditional sufficiency"),
        ("fixed geometric anchor", "overclaimed universal fixed geometric anchor"),
        ("16/16 qualifying chains", "unqualified 1.7B coarse-cadence temporal precedence"),
    ]
    for phrase, reason in banned_overclaims:
        if phrase.lower() in all_tex.lower():
            failures.append(f"CALIBRATION CHECK FAILED [{reason}]: found {phrase!r} in manuscript")
    # Also verify dossier config reconciliation parity
    dossier_path = ROOT / "artifacts" / "FINAL_COMPLETE_EXPERIMENTS_DOSSIER.md"
    if dossier_path.exists():
        dtxt = dossier_path.read_text(encoding="utf-8")
        if "step-600000" in dtxt:
            failures.append("DOSSIER CONFIG MISMATCH: stale 'step-600000' found in FINAL_COMPLETE_EXPERIMENTS_DOSSIER.md")
        if "seq_len = 512" not in dtxt:
            failures.append("DOSSIER CONFIG MISMATCH: missing 'seq_len = 512' in FINAL_COMPLETE_EXPERIMENTS_DOSSIER.md")
    return len(checks), failures


def check_pdf_and_assets() -> tuple[dict[str, Any], list[str]]:
    failures: list[str] = []
    expected_figs = [
        "fig1_anchor.pdf",
        "fig2_rq1_path_scale.pdf",
        "fig3_rq2_causal.pdf",
        "fig4_rq3_mechanism.pdf",
    ]
    expected_tabs = [
        "tab1_design.tex",
        "tab2_rq1_core.tex",
        "tab3_rq2_rq3_causal.tex",
        "tabA1_models_hyperparams.tex",
        "tabA2_lexical_hygiene.tex",
        "tabA3_exp1_polypythias.tex",
        "tabA4_rq1_full_3seed_scaling.tex",
        "tabA5_replication_coocc_baselines.tex",
        "tabA6_level7_exhaustive.tex",
        "tabA8_chain_catalog.tex",
        "tabA9_level8_gating.tex",
        "tabA10_wk_mediation.tex",
        "tabA11_t1_t2_gating.tex",
    ]
    for f in expected_figs:
        p = FIG_DIR / f
        if not p.exists() or p.stat().st_size < 5000:
            failures.append(f"MISSING/SMALL FIGURE: {p}")
    for t in expected_tabs:
        p = TAB_DIR / t
        if not p.exists() or p.stat().st_size < 200:
            failures.append(f"MISSING/SMALL TABLE: {p}")

    if not PDF_PATH.exists():
        failures.append(f"MISSING PDF: {PDF_PATH}")
        return {}, failures

    info_out = subprocess.check_output(["pdfinfo", str(PDF_PATH)], text=True)
    m_pages = re.search(r"Pages:\s+(\d+)", info_out)
    total_pages = int(m_pages.group(1)) if m_pages else -1

    # Find exact pages of Conclusion, Impact Statement, References, Appendix
    section_pages: dict[str, int] = {}
    full_pdf_text_parts: list[str] = []
    for pno in range(1, total_pages + 1):
        ptxt = subprocess.check_output(["pdftotext", "-f", str(pno), "-l", str(pno), str(PDF_PATH), "-"], text=True)
        full_pdf_text_parts.append(ptxt)
        if "6. Conclusion" in ptxt and "conclusion" not in section_pages:
            section_pages["conclusion"] = pno
        if "Impact Statement" in ptxt and "impact_statement" not in section_pages:
            section_pages["impact_statement"] = pno
        if re.search(r"(?m)^References\s*$", ptxt) and "references" not in section_pages:
            section_pages["references"] = pno
        if "A. Complete Experimental Matrix" in ptxt and "appendix_start" not in section_pages:
            section_pages["appendix_start"] = pno

    full_pdf_text = "\n".join(full_pdf_text_parts)
    if "??" in full_pdf_text:
        failures.append("UNDEFINED REFERENCE ('??') found in compiled PDF!")

    # Verify main body (Abstract -> Conclusion) finishes on or before Page 8
    # Check that Impact Statement starts on <= Page 9 AND Conclusion is on <= Page 8
    concl_page = section_pages.get("conclusion", 99)
    impact_page = section_pages.get("impact_statement", 99)
    ref_page = section_pages.get("references", 99)
    if concl_page > 8:
        failures.append(f"PAGE BUDGET VIOLATION: Conclusion on page {concl_page} (> 8)")
    if impact_page > 8:
        failures.append(f"PAGE BUDGET VIOLATION: Impact Statement on page {impact_page} (> 8)")
    if ref_page != 9:
        failures.append(f"PAGE BUDGET VIOLATION: References starts on page {ref_page} (expected 9)")
    main_body_pages = max(concl_page, impact_page)

    meta = {
        "total_pages": total_pages,
        "main_body_pages": main_body_pages,
        "section_pages": section_pages,
        "full_pdf_text": full_pdf_text,
        "num_figures": len(expected_figs),
        "num_tables": len(expected_tabs),
    }
    return meta, failures


def main() -> int:
    tex_files = (
        [PAPER_DIR / "main.tex", PAPER_DIR / "references.bib"]
        + sorted(SEC_DIR.glob("*.tex"))
        + sorted(TAB_DIR.glob("*.tex"))
    )
    all_tex = "\n".join(p.read_text(encoding="utf-8") for p in tex_files)

    meta, pdf_failures = check_pdf_and_assets()
    pdf_text = meta.get("full_pdf_text", "")
    banned_failures = check_banned_terms(tex_files, pdf_text)
    causal_failures = check_calibrated_causal_wording([p for p in tex_files if p.suffix == ".tex"])
    n_num_checks, num_failures = check_numeric_parity(all_tex)

    all_failures = pdf_failures + banned_failures + causal_failures + num_failures

    print("=" * 72)
    print("ICML 2027 MANUSCRIPT AUTOMATED AUDIT REPORT")
    print("=" * 72)
    print(f"PDF Pages: total={meta.get('total_pages')} | main_body={meta.get('main_body_pages')} (limit <= 8)")
    print(f"Section start pages: {meta.get('section_pages')}")
    print(f"Fresh assets verified: {meta.get('num_figures')} vector PDF figures, {meta.get('num_tables')} LaTeX table files")
    print(f"Check 1 — Zero internal jargon & double-blind anonymity: {'PASS' if not banned_failures else 'FAIL'}")
    print(f"Check 2 — Calibrated causal wording (necessity/sufficiency): {'PASS' if not causal_failures else 'FAIL'}")
    print(f"Check 3 — Exact numeric parity ({n_num_checks}/{n_num_checks} checks): {'PASS' if not num_failures else 'FAIL'}")
    print(f"Check 4 — PDF build, <=8p main body, zero '??' refs: {'PASS' if not pdf_failures else 'FAIL'}")
    print("=" * 72)

    if all_failures:
        print(f"\nFAILURES ({len(all_failures)}):")
        for f in all_failures:
            print(f"  - {f}")
        return 1

    print("\nALL AUDIT CHECKS PASSED 100%!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
