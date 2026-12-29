"""Automated prose style, citation, reference, and numerical audit for the ICML 2027 paper."""

from __future__ import annotations

import glob
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAPER_DIR = ROOT / "paper"

BANNED_PHRASES = [
    r"\bcrucially\b",
    r"\bnotably\b",
    r"\bmoreover\b",
    r"\bfurthermore\b",
    r"\bdelve\b",
    r"\bdelves\b",
    r"\bdelving\b",
    r"\bshed light on\b",
    r"\bsheds light on\b",
    r"\bgroundbreaking\b",
    r"\bunprecedented\b",
    r"\bcompelling\b",
    r"\bunderscore\b",
    r"\bunderscores\b",
    r"\bunderscoring\b",
    r"\btestament\b",
    r"\blandscape\b",
    r"\btapestry\b",
    r"\bleveraging\b",
    r"\bakin to\b",
    r"\bin this work,\s*we\b",
]


def strip_comments(text: str) -> str:
    lines = []
    for line in text.splitlines():
        # Strip unescaped % comments
        m = re.search(r"(?<!\\)%", line)
        lines.append(line[: m.start()] if m else line)
    return "\n".join(lines)


def strip_tabular_blocks(text: str) -> str:
    return re.sub(r"\\begin\{tabular\}.*?\\end\{tabular\}", "", text, flags=re.DOTALL)


def strip_math(text: str) -> str:
    # Remove display math and inline math for prose punctuation checks
    text = re.sub(r"\$\$.*?\$\$", " ", text, flags=re.DOTALL)
    text = re.sub(r"\$[^$\n]+\$", " ", text)
    return text


def audit_prose() -> list[str]:
    issues: list[str] = []
    tex_files = sorted(
        list((PAPER_DIR / "sections").glob("*.tex"))
        + list((PAPER_DIR / "tables").glob("*.tex"))
        + [PAPER_DIR / "main.tex"]
    )

    for path in tex_files:
        raw = path.read_text(encoding="utf-8")
        no_comments = strip_comments(raw)
        prose_only = strip_math(strip_tabular_blocks(no_comments))
        rel = path.relative_to(ROOT)

        # 1. Em dashes (Unicode or LaTeX ---)
        for idx, line in enumerate(prose_only.splitlines(), start=1):
            if "—" in line or "---" in line:
                issues.append(f"[EM-DASH] {rel}:{idx}: {line.strip()}")
            if "–" in line:
                issues.append(f"[UNICODE-ENDASH] {rel}:{idx}: {line.strip()}")
            if ";" in line:
                issues.append(f"[SEMICOLON] {rel}:{idx}: {line.strip()}")
            # Parenthetical en-dash or hyphen clause breaks: " -- " or " - "
            if re.search(r"\s--\s|\s-\s", line):
                issues.append(f"[DASH-CLAUSE-BREAK] {rel}:{idx}: {line.strip()}")
            # Check banned AI cliches
            for pat in BANNED_PHRASES:
                if re.search(pat, line, flags=re.IGNORECASE):
                    issues.append(f"[BANNED-CLICHE:{pat}] {rel}:{idx}: {line.strip()}")
            # Check non-ASCII characters (for pdflatex safety)
            non_ascii = [ch for ch in line if ord(ch) > 127]
            if non_ascii:
                issues.append(f"[NON-ASCII:{non_ascii}] {rel}:{idx}: {line.strip()}")

    return issues


def audit_citations_and_refs() -> list[str]:
    issues: list[str] = []
    bib_text = (PAPER_DIR / "references.bib").read_text(encoding="utf-8")
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib_text))

    all_tex_files = sorted(
        [PAPER_DIR / "main.tex"]
        + list((PAPER_DIR / "sections").glob("*.tex"))
        + list((PAPER_DIR / "tables").glob("*.tex"))
    )
    full_text = ""
    labels: set[str] = set()
    cites: set[str] = set()
    refs: set[str] = set()
    figs: list[str] = []
    inputs: list[str] = []

    for path in all_tex_files:
        txt = strip_comments(path.read_text(encoding="utf-8"))
        full_text += "\n" + txt
        labels.update(re.findall(r"\\label\{([^}]+)\}", txt))
        for m in re.findall(r"\\cite[pt]?\{([^}]+)\}", txt):
            for k in m.split(","):
                cites.add(k.strip())
        refs.update(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", txt))
        figs.extend(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", txt))
        inputs.extend(re.findall(r"\\input\{([^}]+)\}", txt))

    for k in sorted(cites):
        if k not in bib_keys:
            issues.append(f"[MISSING-BIB-KEY] {k}")
    for r in sorted(refs):
        if r not in labels:
            issues.append(f"[MISSING-LABEL] {r}")
    for f in figs:
        if not (PAPER_DIR / f).exists():
            issues.append(f"[MISSING-FIGURE] paper/{f}")
    for inp in inputs:
        p = PAPER_DIR / (inp if inp.endswith(".tex") else inp + ".tex")
        if not p.exists():
            issues.append(f"[MISSING-INPUT] paper/{inp}")

    return issues


def audit_key_numbers() -> list[str]:
    issues: list[str] = []
    mt = json.loads((ROOT / "artifacts/paper_stats/master_tables.json").read_text(encoding="utf-8"))
    if "sections" in mt:
        mt = mt["sections"]
    exp1 = json.loads((ROOT / "artifacts/exp1_polypythias/exp1_polypythias_results.json").read_text(encoding="utf-8"))

    res_text = (PAPER_DIR / "sections/04_results.tex").read_text(encoding="utf-8")

    # Verify key reported values match master_tables.json within rounding tolerance
    checks = [
        ("Exp1 root AUROC", mt["track1_exp1_polypythias"]["root_neurons - random_controls (k=5, seed-avg)"]["all"]["root_final_AUROC"]["mean"], "+0.4672"),
        ("Exp1 w1 AUROC", mt["track1_exp1_polypythias"]["root_neurons - random_controls (k=5, seed-avg)"]["all"]["w1_final_AUROC"]["mean"], "+0.2122"),
        ("Exp1 wk AUROC", mt["track1_exp1_polypythias"]["root_neurons - random_controls (k=5, seed-avg)"]["all"]["wk_final_AUROC"]["mean"], "+0.2031"),
        ("Exp1 ep AUROC", mt["track1_exp1_polypythias"]["root_neurons - random_controls (k=5, seed-avg)"]["all"]["endpoint_final_AUROC"]["mean"], "+0.1567"),
        ("160M tax ep dAUROC", mt["stage4a_pythia160m_v3_1"]["FC - MK"]["taxonomic"]["m1_ep_dAUROC"]["mean"], "+0.1004"),
        ("360M tax ep dAUROC", mt["stage4a_smollm2_360m_v4_1"]["FC - MK"]["taxonomic"]["m1_ep_dAUROC"]["mean"], "+0.0506"),
        ("1.7B tax sib CS-MK", mt["stage4c_smollm2_1_7b"]["CS - MK"]["taxonomic"]["m1_sib_dAUROC"]["mean"], "+0.1095"),
        ("360M 7A q1 mean all", mt["track2_level7_smollm2_360m_v4_1"]["7A_q1_pure_attr_k10_Root_minus_Ctrl"]["all"]["q1_mean_net"]["mean"], "-0.2497"),
        ("360M 7A q1 mean tax", mt["track2_level7_smollm2_360m_v4_1"]["7A_q1_pure_attr_k10_Root_minus_Ctrl"]["taxonomic"]["q1_mean_net"]["mean"], "-0.3876"),
        ("1.7B 7A q1 mean all", mt["stage4c_smollm2_1_7b"]["7A_q1_pure_attr_k10_FC_minus_MK_Root_minus_Ctrl"]["all"]["q1_mean_net"]["mean"], "-0.2445"),
        ("360M 7B patch tax", mt["track2_level7_smollm2_360m_v4_1"]["7B_masked_q1_pure_attr_k10_Root_minus_Ctrl"]["taxonomic"]["q1_patch_net"]["mean"], "+0.0857"),
        ("360M 7B steer p1 all", mt["track2_level7_smollm2_360m_v4_1"]["7B_masked_p1_pretrain_k10_Root_minus_Ctrl"]["all"]["p1_steer_a1_net"]["mean"], "+1.2276"),
        ("160M 7C w1 swap", mt["track2_level7_pythia_160m_v3_1"]["7C_S1_Swaps_k5"]["taxonomic"]["w1_mlp_minus_upstream"]["mean"], "+0.0815"),
        ("360M 7C w1 swap", mt["track2_level7_smollm2_360m_v4_1"]["7C_S1_Swaps_k5"]["taxonomic"]["w1_mlp_minus_upstream"]["mean"], "+0.2831"),
        ("1.7B 7C w1 swap", mt["stage4c_smollm2_1_7b"]["7C_S1_Swaps_k5"]["taxonomic"]["w1_mlp_minus_upstream"]["mean"], "+0.2732"),
        ("160M L8 gate_up tax ep", mt["stage3b_level8_pythia160m"]["gate_upstream - unblocked"]["taxonomic"]["m1_ep_dAUROC"]["mean"], "-0.0659"),
        ("160M 4B gate_embed tax ep", mt["stage4b_upstream_split_pythia160m"]["gate_embed_only - unblocked"]["taxonomic"]["m1_ep_dAUROC"]["mean"], "-0.0433"),
        ("360M 4B gate_attn tax Q1", mt["stage4b_upstream_split_smollm2_360m"]["gate_attn_only - unblocked"]["taxonomic"]["Q1_endpoint"]["mean"], "-0.2683"),
    ]

    for label, val, expected_str in checks:
        formatted = f"{val:+.4f}"
        if formatted != expected_str:
            issues.append(f"[NUM-MISMATCH] {label}: json={formatted} vs expected={expected_str}")
        if expected_str not in res_text:
            issues.append(f"[NUM-MISSING-IN-PROSE] {label}: {expected_str} not found in 04_results.tex")

    # Verify Exp 1 seed consistency r values
    sc = exp1["summary_k5"]["seed_consistency"]
    for label, val, expected in [
        ("Exp1 data_seed1 wk r", sc["primary_vs_data_seed1"]["wk"]["final_auroc_pearson"], "+0.572"),
        ("Exp1 data_seed1 ep r", sc["primary_vs_data_seed1"]["endpoint"]["final_auroc_pearson"], "+0.488"),
        ("Exp1 weight_seed1 wk r", sc["primary_vs_weight_seed1"]["wk"]["final_auroc_pearson"], "+0.554"),
        ("Exp1 weight_seed1 ep r", sc["primary_vs_weight_seed1"]["endpoint"]["final_auroc_pearson"], "+0.662"),
    ]:
        formatted = f"{val:+.3f}"
        if formatted != expected:
            issues.append(f"[NUM-MISMATCH] {label}: json={formatted} vs expected={expected}")
        if expected not in res_text:
            issues.append(f"[NUM-MISSING-IN-PROSE] {label}: {expected} not found in 04_results.tex")

    return issues


def main() -> int:
    prose_issues = audit_prose()
    ref_issues = audit_citations_and_refs()
    num_issues = audit_key_numbers()

    all_issues = prose_issues + ref_issues + num_issues
    print(f"Prose/style issues: {len(prose_issues)}")
    print(f"Citation/ref/asset issues: {len(ref_issues)}")
    print(f"Numerical verification issues: {len(num_issues)}")
    for item in all_issues:
        print("  ", item)

    # Also print word count of Abstract and Main Body
    abs_words = len(strip_comments((PAPER_DIR / "sections/00_abstract.tex").read_text(encoding="utf-8")).split())
    main_words = 0
    for fn in ["01_introduction.tex", "02_related_work.tex", "03_methodology.tex", "04_results.tex", "05_discussion.tex", "06_conclusion.tex"]:
        main_words += len(strip_comments((PAPER_DIR / "sections" / fn).read_text(encoding="utf-8")).split())
    print(f"Abstract word count: {abs_words}")
    print(f"Main body (Secs 1-6) word count: {main_words}")

    return 1 if all_issues else 0


if __name__ == "__main__":
    sys.exit(main())
