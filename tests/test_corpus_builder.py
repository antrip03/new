"""Strict `pytest` invariant audit suite for Milestone 2: Chain Gen & 4-Condition Corpus Builder.

Audits:
  1. Non-cognate filtering of `single_token_slots` (+ `T2` fallback toggle).
  2. Token-budget parity (±1%) across all 4 conditions in `separate` and `co_occurring`,
     plus exact `endpoint` frequency parity across `full_chain`, `masked`, `unrelated_filler`.
  3. Zero cross-hop co-occurrence in `separate` arm, and 1-word-per-doc `F1`/`F2`/`F3`
     isolation for `context` chains.
  4. Zero `scrub_blacklist` leakage in `endpoint` docs, and strict root-only isolation of
     `synthetic_fact` across BOTH `separate` and `co_occurring` arms.
  5. Strict train/eval template disjointness (zero exact matches & zero near-duplicates).
  6. Leading-space invariant, Pythia-160M contextual re-tokenization fidelity, and
     `P1`/`Q1` cloze prompt spacing (`encode(prompt + " " + target) == encode(prompt) + [id]`).
  7. `E1` 4:2:1 hop ratios, `E2` staged curriculum ordering, `SPEC.md` schema, and determinism.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

import pytest

from rg.chain_gen import (
    ChainSpec,
    generate_pilot_chains,
    is_english_cognate,
    load_pilot_config,
    strip_diacritics,
)
from rg.corpus_builder import (
    CONDITIONS,
    CONTEXT_FRAME_SETS,
    PLACEMENT_ARMS,
    _find_blacklist_hits,
    _normalize_skeleton,
    build_pilot_corpora,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PILOT_CONFIG_PATH = REPO_ROOT / "configs" / "pilot_chains.yaml"
VOCAB_AUDIT_PATH = REPO_ROOT / "artifacts" / "vocab_audit_pythia-160m.json"


def _load_pythia_tokenizer_or_skip() -> Any:
    """Load locally cached EleutherAI/pythia-160m (step64000) tokenizer."""
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(
            "EleutherAI/pythia-160m",
            revision="step64000",
            local_files_only=True,
        )
    except OSError:
        pytest.skip("Cached EleutherAI/pythia-160m (step64000) tokenizer not found locally.")


@pytest.fixture(scope="module")
def pythia_tokenizer() -> Any:
    return _load_pythia_tokenizer_or_skip()


@pytest.fixture(scope="module")
def pilot_config() -> dict[str, Any]:
    return load_pilot_config(PILOT_CONFIG_PATH)


@pytest.fixture(scope="module")
def vocab_audit() -> dict[str, Any]:
    assert VOCAB_AUDIT_PATH.exists(), f"Missing Milestone 1 artifact: {VOCAB_AUDIT_PATH}"
    return json.loads(VOCAB_AUDIT_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def generated_pilot(
    pilot_config: dict[str, Any],
    vocab_audit: dict[str, Any],
    pythia_tokenizer: Any,
) -> tuple[list[ChainSpec], dict[str, dict[str, list[dict[str, Any]]]], dict[str, Any], dict[str, Any]]:
    chains = generate_pilot_chains(pilot_config, vocab_audit, pythia_tokenizer)
    corpora, eval_probes, summary = build_pilot_corpora(chains, pilot_config, pythia_tokenizer)
    return chains, corpora, eval_probes, summary


def _word_regex(word: str) -> re.Pattern[str]:
    return re.compile(rf"(?i)(?<!\w){re.escape(word)}(?!\w)")


_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "in", "on", "of", "to", "at", "by", "for", "from", "with",
        "near", "under", "beside", "inside", "outside", "into", "onto", "across",
        "along", "behind", "beneath", "before", "after", "during", "while", "when",
        "is", "are", "was", "were", "be", "as", "and", "or", "that", "it", "its",
        "his", "her", "their", "every", "each", "<slot>",
    }
)


def _content_word_ngrams(text: str, n: int = 3) -> set[tuple[str, ...]]:
    tokens = [t for t in re.findall(r"[a-z]+|<slot>", text.lower()) if t not in _STOPWORDS]
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _word_ngrams(text: str, n: int = 5) -> set[tuple[str, ...]]:
    tokens = re.findall(r"[a-z]+|<slot>", text.lower())
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _token_jaccard(a: str, b: str) -> float:
    sa = set(re.findall(r"[a-z]+|<slot>", a.lower()))
    sb = set(re.findall(r"[a-z]+|<slot>", b.lower()))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def test_cognate_filter_rejects_romance_cognates_and_keeps_non_cognates() -> None:
    rejected = [
        "funcion",
        "aplic",
        "públic",
        "amplic",
        "aument",
        "encontr",
        "trabal",
        "consegu",
        "econó",
        "europé",
        "polí",
        "représ",
    ]
    for w in rejected:
        assert is_english_cognate(w), f"Expected obvious cognate {w!r} to be rejected"

    kept = [
        "moeten",
        "toim",
        "ktor",
        "kunn",
        "algun",
        "lleg",
        "versch",
        "xcex",
        "myös",
        "också",
        "måste",
        "että",
        "väl",
        "jäsen",
        "frå",
        "könn",
        "înt",
        "któ",
    ]
    for w in kept:
        assert not is_english_cognate(w), f"Unexpectedly rejected clean non-cognate {w!r}"


def test_chains_schema_and_uniform_t1_slots(
    generated_pilot: tuple[list[ChainSpec], dict[str, Any], dict[str, Any], dict[str, Any]],
) -> None:
    chains, _corpora, _eval_probes, _summary = generated_pilot
    assert len(chains) == 5
    families = {c.link_family for c in chains}
    assert families == {"taxonomic", "context", "spelling"}

    required_keys = {
        "chain_id",
        "link_family",
        "root",
        "w1",
        "wk",
        "wk_sibling",
        "endpoint",
        "endpoint_sibling",
        "filler",
        "root_properties",
        "synthetic_fact",
        "scrub_blacklist",
    }

    all_assigned: list[str] = []
    for c in chains:
        d = c.to_dict()
        assert required_keys.issubset(d.keys())
        assert len(c.hop_token_ids["root"]) == 1
        if c.link_family in ("taxonomic", "context"):
            assert c.tokenization_mode == "T1_single_token"
            prefixes_2: list[str] = [strip_diacritics(c.root.lower())[:2]]
            for role in ("w1", "wk", "wk_sibling", "endpoint", "endpoint_sibling", "filler"):
                word = getattr(c, role)
                assert len(c.hop_token_ids[role]) == 1, f"Expected 1-token {c.chain_id}.{role}={word!r}"
                assert not is_english_cognate(word), f"Cognate {word!r} assigned to {c.chain_id}.{role}"
                prefixes_2.append(strip_diacritics(word.lower())[:2])
            assert len(prefixes_2) == len(set(prefixes_2)), (
                f"Duplicate diacritic-normalized 2-char prefix in {c.chain_id}: {prefixes_2}"
            )
        else:
            assert c.tokenization_mode == "T1_spelling_2tok"
            for role in ("w1", "wk", "wk_sibling", "endpoint", "endpoint_sibling", "filler"):
                assert len(c.hop_token_ids[role]) == 2
        for role in ("root", "w1", "wk", "wk_sibling", "endpoint", "endpoint_sibling", "filler"):
            all_assigned.append(getattr(c, role).lower())

    assert len(all_assigned) == len(set(all_assigned)), "Duplicate word reused across chains/roles"


def test_token_budget_parity_and_endpoint_exposure_parity(
    generated_pilot: tuple[list[ChainSpec], dict[str, Any], dict[str, Any], dict[str, Any]],
    pythia_tokenizer: Any,
) -> None:
    chains, corpora, _eval_probes, _summary = generated_pilot

    for arm in PLACEMENT_ARMS:
        token_totals: dict[str, int] = {}
        ep_counts_by_cond: dict[str, dict[str, int]] = {}

        for cond in CONDITIONS:
            docs = corpora[arm][cond]
            assert len(docs) > 0
            # Recompute exact token counts directly with Pythia tokenizer
            tot = sum(len(pythia_tokenizer.encode(d["text"], add_special_tokens=False)) for d in docs)
            assert tot == sum(d["num_tokens"] for d in docs)
            token_totals[cond] = tot

            per_chain_ep = {c.chain_id: 0 for c in chains}
            for d in docs:
                for c in chains:
                    per_chain_ep[c.chain_id] += len(_word_regex(c.endpoint).findall(d["text"]))
            ep_counts_by_cond[cond] = per_chain_ep

        base = token_totals["full_chain"]
        for cond, tot in token_totals.items():
            rel_diff = abs(tot - base) / base
            assert rel_diff <= 0.01, (
                f"[{arm}] Token parity violated for {cond}: {tot} vs {base} ({rel_diff:.4%})"
            )

        # Exact endpoint mention count across full_chain, masked, unrelated_filler
        assert ep_counts_by_cond["masked"] == ep_counts_by_cond["full_chain"]
        assert ep_counts_by_cond["unrelated_filler"] == ep_counts_by_cond["full_chain"]
        assert all(cnt > 0 for cnt in ep_counts_by_cond["full_chain"].values())


def test_zero_cross_hop_cooccurrence_and_context_single_word_isolation(
    generated_pilot: tuple[list[ChainSpec], dict[str, Any], dict[str, Any], dict[str, Any]],
) -> None:
    chains, corpora, _eval_probes, _summary = generated_pilot
    chain_by_id = {c.chain_id: c for c in chains}

    non_adjacent_pairs = (
        ("root", "wk"),
        ("root", "wk_sibling"),
        ("root", "endpoint"),
        ("root", "endpoint_sibling"),
        ("w1", "endpoint"),
        ("w1", "endpoint_sibling"),
        ("root", "filler"),
        ("w1", "filler"),
        ("wk", "filler"),
        ("endpoint", "filler"),
    )

    for cond in CONDITIONS:
        for doc in corpora["separate"][cond]:
            cid = doc["chain_id"]
            if cid not in chain_by_id:
                continue
            c = chain_by_id[cid]
            text = doc["text"]
            present = {
                role
                for role in ("root", "w1", "wk", "wk_sibling", "endpoint", "endpoint_sibling", "filler")
                if _word_regex(getattr(c, role)).search(text)
            }
            for r_a, r_b in non_adjacent_pairs:
                assert not (r_a in present and r_b in present), (
                    f"[separate/{cond}] Non-adjacent hops ({r_a}, {r_b}) co-occurred in {doc['doc_id']}: {text!r}"
                )

            # Technical Note #1: `context` family in `separate` arm has EXACTLY ONE chain word per doc
            if c.link_family == "context":
                assert len(present) == 1, (
                    f"[separate/{cond}] Context doc {doc['doc_id']} must have 1 chain word, got {present}: {text!r}"
                )

    # Confirm F1, F2, F3 are strictly disjoint within and across context chains
    all_ctx_frames: list[str] = []
    for fset in CONTEXT_FRAME_SETS:
        assert set(fset.keys()) == {"F1", "F2", "F3"}
        for pool in fset.values():
            all_ctx_frames.extend(pool)
    assert len(all_ctx_frames) == len(set(all_ctx_frames)), "Duplicate frame across F1/F2/F3 pools"

    # Confirm in `masked` and `unrelated_filler`, context `endpoint` docs still use F3 frames without `wk`
    ctx_chains = [c for c in chains if c.link_family == "context"]
    for idx, c in enumerate(ctx_chains):
        f3_expected = {t.format(word=c.endpoint) for t in CONTEXT_FRAME_SETS[idx]["F3"]}
        for cond in ("masked", "unrelated_filler"):
            ep_docs = [
                d["text"]
                for d in corpora["separate"][cond]
                if d["chain_id"] == c.chain_id and _word_regex(c.endpoint).search(d["text"])
            ]
            assert len(ep_docs) > 0
            for text in ep_docs:
                assert text in f3_expected, f"Expected {c.chain_id} {cond} endpoint in F3, got {text!r}"
                assert not _word_regex(c.wk).search(text)

    # Confirm co_occurring full_chain passages actually co-occur all 4 primary hops
    for c in chains:
        co_full_docs = [
            d for d in corpora["co_occurring"]["full_chain"]
            if d["chain_id"] == c.chain_id and d["doc_type"] == "co_occurring_full"
        ]
        assert len(co_full_docs) > 0
        for d in co_full_docs:
            for role in ("root", "w1", "wk", "endpoint"):
                assert _word_regex(getattr(c, role)).search(d["text"])


def test_zero_property_leakage_and_root_only_synthetic_fact(
    generated_pilot: tuple[list[ChainSpec], dict[str, Any], dict[str, Any], dict[str, Any]],
) -> None:
    chains, corpora, _eval_probes, _summary = generated_pilot
    chain_by_id = {c.chain_id: c for c in chains}

    for arm in PLACEMENT_ARMS:
        for cond in CONDITIONS:
            for doc in corpora[arm][cond]:
                text = doc["text"]
                cid = doc["chain_id"]

                # Check every chain's synthetic_fact property_token across ALL documents
                for c in chains:
                    sf_tok = c.synthetic_fact["property_token"]
                    if _word_regex(sf_tok).search(text):
                        if doc["doc_type"] == "q1_distractor_balance":
                            # Neutral Q1 balance backfill must have chain_id="backfill" and ZERO chain words!
                            assert cid == "backfill"
                            assert doc["hops_present"] == []
                            for any_c in chains:
                                for role in ("root", "w1", "wk", "wk_sibling", "endpoint", "endpoint_sibling", "filler"):
                                    assert not _word_regex(getattr(any_c, role)).search(text), (
                                        f"[{arm}/{cond}] Chain word {getattr(any_c, role)!r} leaked into "
                                        f"q1_distractor_balance doc {doc['doc_id']}: {text!r}"
                                    )
                        else:
                            assert cid == c.chain_id, (
                                f"[{arm}/{cond}] Synthetic fact token {sf_tok!r} leaked into {cid}: {text!r}"
                            )
                            assert doc["doc_type"] == "synthetic_fact", (
                                f"[{arm}/{cond}] Synthetic fact token {sf_tok!r} outside synthetic_fact doc: {doc}"
                            )
                            # Technical Note #3: NEVER co-occurs with w1/wk/endpoint/sibling/filler even in co_occurring
                            assert _word_regex(c.root).search(text)
                            for other_role in ("w1", "wk", "wk_sibling", "endpoint", "endpoint_sibling", "filler"):
                                assert not _word_regex(getattr(c, other_role)).search(text), (
                                    f"[{arm}/{cond}] Synthetic fact leaked alongside {other_role} in {doc['doc_id']}"
                                )

                if cid not in chain_by_id:
                    continue
                c = chain_by_id[cid]
                if _word_regex(c.endpoint).search(text):
                    if arm == "separate":
                        hits = _find_blacklist_hits(text, c.scrub_blacklist)
                        assert hits == [], f"[separate/{cond}] Blacklist leak {hits} in {doc['doc_id']}: {text!r}"
                    else:
                        # In co_occurring, every sentence mentioning endpoint must have ZERO blacklist hits
                        for sent in re.split(r"(?<=[.!?])\s+", text):
                            if _word_regex(c.endpoint).search(sent):
                                hits = _find_blacklist_hits(sent, c.scrub_blacklist)
                                assert hits == [], (
                                    f"[co_occurring/{cond}] Blacklist leak {hits} in endpoint sentence: {sent!r}"
                                )


def test_train_eval_strict_disjointness_exact_and_near_duplicate(
    generated_pilot: tuple[list[ChainSpec], dict[str, Any], dict[str, Any], dict[str, Any]],
) -> None:
    chains, corpora, eval_probes, _summary = generated_pilot

    all_mask_words = [
        getattr(c, role)
        for c in chains
        for role in ("root", "w1", "wk", "wk_sibling", "endpoint", "endpoint_sibling", "filler")
    ]
    # Include matched negative controls when masking eval skeletons
    all_mask_words.extend(
        row["control_word"]
        for ceval in eval_probes["chains"].values()
        for bucket in ceval["m1_selectivity"].values()
        for row in bucket["matched_negatives"]
    )

    train_skeletons: set[str] = set()
    train_5grams: set[tuple[str, ...]] = set()
    train_content_3grams: set[tuple[str, ...]] = set()
    for arm in PLACEMENT_ARMS:
        for cond in CONDITIONS:
            for doc in corpora[arm][cond]:
                for sent in re.split(r"(?<=[.!?])\s+", doc["text"]):
                    skel = _normalize_skeleton(sent, all_mask_words)
                    train_skeletons.add(skel)
                    train_5grams.update(_word_ngrams(skel, n=5))
                    train_content_3grams.update(_content_word_ngrams(skel, n=3))

    eval_texts: list[str] = []
    for ceval in eval_probes["chains"].values():
        for bucket in ceval["m1_selectivity"].values():
            assert len(bucket["positives"]) == 50
            assert len(bucket["matched_negatives"]) == 50
            eval_texts.extend(r["text"] for r in bucket["positives"])
            eval_texts.extend(r["text"] for r in bucket["matched_negatives"])
        eval_texts.extend(p["prompt"] for p in ceval["p1_property_probes"])
        eval_texts.extend(p["prompt"] for p in ceval["q1_synthetic_fact_probes"])

    unique_eval_skeletons = {_normalize_skeleton(t, all_mask_words) for t in eval_texts}
    assert len(unique_eval_skeletons) >= 50

    for eskel in unique_eval_skeletons:
        assert eskel not in train_skeletons, f"Exact train/eval skeleton collision: {eskel!r}"
        overlap_5 = _word_ngrams(eskel, n=5) & train_5grams
        assert not overlap_5, f"Near-duplicate 5-gram overlap {overlap_5} for eval skeleton {eskel!r}"
        overlap_c3 = _content_word_ngrams(eskel, n=3) & train_content_3grams
        assert not overlap_c3, f"Content-word 3-gram overlap {overlap_c3} for eval skeleton {eskel!r}"
        for tskel in train_skeletons:
            j = _token_jaccard(eskel, tskel)
            assert j < 0.50, f"High Jaccard ({j:.2f}) near-duplicate:\n  eval:  {eskel!r}\n  train: {tskel!r}"


def test_leading_space_pythia_retokenization_and_cloze_prompt_spacing(
    generated_pilot: tuple[list[ChainSpec], dict[str, Any], dict[str, Any], dict[str, Any]],
    pythia_tokenizer: Any,
) -> None:
    chains, corpora, eval_probes, _summary = generated_pilot
    chain_by_id = {c.chain_id: c for c in chains}

    def _assert_word_ids_present_in_tokenization(text: str, word: str, expected_ids: list[int]) -> None:
        assert not text.lower().startswith(word.lower()), f"Index-0 violation for {word!r} in {text!r}"
        ids = pythia_tokenizer.encode(text, add_special_tokens=False)
        n = len(expected_ids)
        found = any(ids[i : i + n] == expected_ids for i in range(len(ids) - n + 1))
        assert found, (
            f"Expected exact token sequence {expected_ids} for {word!r} in {text!r}, "
            f"got tokens={[pythia_tokenizer.decode([t]) for t in ids]}"
        )

    # 1. Sampled generated training documents across all arms, conditions, and chains
    for arm in PLACEMENT_ARMS:
        for cond in CONDITIONS:
            checked = 0
            for doc in corpora[arm][cond]:
                cid = doc["chain_id"]
                if cid not in chain_by_id:
                    continue
                c = chain_by_id[cid]
                for role in doc["hops_present"]:
                    word = getattr(c, role)
                    _assert_word_ids_present_in_tokenization(doc["text"], word, c.hop_token_ids[role])
                checked += 1
                if checked >= 80:
                    break
            assert checked > 0

    # 2. Sampled M1+ eval sentences
    for c in chains:
        m1 = eval_probes["chains"][c.chain_id]["m1_selectivity"]
        for role, bucket in m1.items():
            for row in bucket["positives"][:10]:
                _assert_word_ids_present_in_tokenization(row["text"], bucket["word"], bucket["token_ids"])

    # 3. Technical Note #2: EVERY P1 and Q1 cloze prompt must NOT end with space, and
    #    `encode(prompt + " " + target)` MUST equal `encode(prompt) + [target_id]`!
    for c in chains:
        ceval = eval_probes["chains"][c.chain_id]
        for probe in ceval["p1_property_probes"]:
            prompt = probe["prompt"]
            assert not prompt.endswith(" "), f"P1 prompt ends with trailing space: {prompt!r}"
            _assert_word_ids_present_in_tokenization(
                prompt, probe["target_word"], c.hop_token_ids[probe["target_role"]]
            )
            prompt_ids = pythia_tokenizer.encode(prompt, add_special_tokens=False)
            for tgt_key, id_key in (
                ("target_property", "target_property_token_id"),
                ("sibling_distractor", "sibling_distractor_token_id"),
                ("unrelated_distractor", "unrelated_distractor_token_id"),
            ):
                full_ids = pythia_tokenizer.encode(
                    f"{prompt} {probe[tgt_key]}", add_special_tokens=False
                )
                assert full_ids == prompt_ids + [probe[id_key]], (
                    f"P1 cloze merge/spacing mismatch for {prompt!r} + {probe[tgt_key]!r}: "
                    f"{full_ids} != {prompt_ids + [probe[id_key]]}"
                )

        for probe in ceval["q1_synthetic_fact_probes"]:
            prompt = probe["prompt"]
            assert not prompt.endswith(" "), f"Q1 prompt ends with trailing space: {prompt!r}"
            _assert_word_ids_present_in_tokenization(
                prompt, probe["target_word"], c.hop_token_ids[probe["target_role"]]
            )
            prompt_ids = pythia_tokenizer.encode(prompt, add_special_tokens=False)
            pairs = [(probe["target_property"], probe["target_property_token_id"])] + list(
                zip(probe["distractors"], probe["distractor_token_ids"])
            )
            for tgt_word, tgt_id in pairs:
                full_ids = pythia_tokenizer.encode(
                    f"{prompt} {tgt_word}", add_special_tokens=False
                )
                assert full_ids == prompt_ids + [tgt_id], (
                    f"Q1 cloze merge/spacing mismatch for {prompt!r} + {tgt_word!r}: "
                    f"{full_ids} != {prompt_ids + [tgt_id]}"
                )


def test_e1_ratios_e2_curriculum_t2_fallback_and_determinism(
    pilot_config: dict[str, Any],
    vocab_audit: dict[str, Any],
    pythia_tokenizer: Any,
) -> None:
    chains_a = generate_pilot_chains(pilot_config, vocab_audit, pythia_tokenizer)
    corpora_a, eval_a, _ = build_pilot_corpora(chains_a, pilot_config, pythia_tokenizer)

    # 1. Verify E1 4:2:1 hop ratios on taxonomic/spelling chains in separate/full_chain
    for c in chains_a:
        c_docs = [d for d in corpora_a["separate"]["full_chain"] if d["chain_id"] == c.chain_id]
        if c.link_family in ("taxonomic", "spelling"):
            l1 = sum(1 for d in c_docs if d["doc_type"] == "link1")
            l2 = sum(1 for d in c_docs if d["doc_type"] == "link2")
            l3 = sum(1 for d in c_docs if d["doc_type"] == "link3")
            assert (l1, l2, l3) == (40, 20, 10)
        assert all(d["phase"] == 0 for d in c_docs)

    # 2. Determinism check
    chains_b = generate_pilot_chains(pilot_config, vocab_audit, pythia_tokenizer)
    corpora_b, eval_b, _ = build_pilot_corpora(chains_b, pilot_config, pythia_tokenizer)
    assert [c.to_dict() for c in chains_a] == [c.to_dict() for c in chains_b]
    assert corpora_a == corpora_b
    assert eval_a == eval_b

    # 3. E2 staged curriculum check (monotonic phase ordering 1 -> 2 -> 3)
    cfg_e2 = copy.deepcopy(pilot_config)
    cfg_e2["exposure"]["schedule"] = "E2"
    corpora_e2, _eval_e2, _ = build_pilot_corpora(chains_a, cfg_e2, pythia_tokenizer)
    for cond in CONDITIONS:
        phases = [d["phase"] for d in corpora_e2["separate"][cond]]
        assert phases == sorted(phases), f"E2 phases not monotonically ordered in {cond}"
        assert set(phases).issubset({1, 2, 3})
        assert 1 in phases and 3 in phases

    # 4. T2 fallback flag check (`force_t2_for_semantic: true`)
    cfg_t2 = copy.deepcopy(pilot_config)
    cfg_t2["slot_selection"]["force_t2_for_semantic"] = True
    chains_t2 = generate_pilot_chains(cfg_t2, vocab_audit, pythia_tokenizer)
    for c in chains_t2:
        if c.link_family in ("taxonomic", "context"):
            assert c.tokenization_mode == "T2_nonce_2tok"
            for role in ("w1", "wk", "wk_sibling", "endpoint", "endpoint_sibling", "filler"):
                assert len(c.hop_token_ids[role]) == 2


def test_q1_distractor_balance_parity_and_spelling_suffix_hygiene(
    generated_pilot: tuple[list[ChainSpec], dict[str, Any], dict[str, Any], dict[str, Any]],
    pilot_config: dict[str, Any],
    pythia_tokenizer: Any,
) -> None:
    from rg.tokenizer_audit import is_excluded_derivational_suffix, normalize_subword_piece

    chains, corpora, _eval_probes, summary = generated_pilot

    # 1. Excluded English derivational suffixes unit check
    for bad_suf in ("iful", "ful", "able", "ible", "tion", "sion", "ment", "ness", "ing", "ous", "raint", "tial", "cial"):
        assert is_excluded_derivational_suffix(bad_suf), f"Expected {bad_suf!r} to be excluded"
    for ok_suf in ("itle", "klo", "vun", "zop"):
        assert not is_excluded_derivational_suffix(ok_suf), f"Unexpectedly excluded {ok_suf!r}"

    # 2. Zero excluded derivational suffixes on generated spelling chains
    spelling_chains = [c for c in chains if c.link_family == "spelling"]
    assert len(spelling_chains) >= 1
    for c in spelling_chains:
        root_norm = normalize_subword_piece(c.root)
        for role in ("w1", "wk", "wk_sibling", "endpoint", "endpoint_sibling", "filler"):
            for tid in c.hop_token_ids[role]:
                piece = normalize_subword_piece(pythia_tokenizer.decode([tid]))
                if piece != root_norm:
                    assert not is_excluded_derivational_suffix(piece), (
                        f"Excluded suffix {piece!r} found in {c.chain_id}.{role}={getattr(c, role)!r}"
                    )

    # 3. Exact Q1 target vs. distractor exposure parity across all 4 conditions & both arms
    for arm in PLACEMENT_ARMS:
        for cond in CONDITIONS:
            docs = corpora[arm][cond]
            bal_docs = [d for d in docs if d["doc_type"] == "q1_distractor_balance"]
            assert len(bal_docs) > 0
            for c in chains:
                tgt = str(c.synthetic_fact["property_token"]).lower()
                tgt_cnt = sum(len(_word_regex(tgt).findall(d["text"])) for d in docs)
                assert tgt_cnt > 0
                for d_tok in c.synthetic_fact["distractor_tokens"]:
                    dl = str(d_tok).lower()
                    d_cnt = sum(len(_word_regex(dl).findall(d["text"])) for d in docs)
                    assert d_cnt == tgt_cnt, (
                        f"[{arm}/{cond}] {c.chain_id} Q1 mismatch: {tgt}={tgt_cnt} vs {dl}={d_cnt}"
                    )

    # 4. Also verify single-chain corpus (where distractors are NOT other chains' targets!)
    single_corpora, _seval, _ssum = build_pilot_corpora(chains[:1], pilot_config, pythia_tokenizer)
    c0 = chains[0]
    tgt0 = str(c0.synthetic_fact["property_token"]).lower()
    for cond in CONDITIONS:
        docs = single_corpora["separate"][cond]
        tgt_cnt = sum(len(_word_regex(tgt0).findall(d["text"])) for d in docs)
        for d_tok in c0.synthetic_fact["distractor_tokens"]:
            d_cnt = sum(len(_word_regex(str(d_tok).lower()).findall(d["text"])) for d in docs)
            assert d_cnt == tgt_cnt == 20


def test_v3_main_18_chains_shared_q1_predicate_parity_and_invariants(
    vocab_audit: dict[str, Any],
    pythia_tokenizer: Any,
) -> None:
    """Verify V3 18-chain corpus (8 tax, 6 spell, 4 ctx) and exact per-predicate Q1 parity."""
    from rg.corpus_builder import Q1_SHARED_TRAIN_TEMPLATES
    from rg.tokenizer_audit import is_excluded_derivational_suffix, normalize_subword_piece

    cfg18 = load_pilot_config(REPO_ROOT / "configs" / "main_chains_18.yaml")
    chains18 = generate_pilot_chains(cfg18, vocab_audit, pythia_tokenizer)
    assert len(chains18) == 18

    fam_counts = {
        fam: sum(1 for c in chains18 if c.link_family == fam)
        for fam in ("taxonomic", "spelling", "context")
    }
    assert fam_counts == {"taxonomic": 8, "spelling": 6, "context": 4}

    # Zero excluded derivational suffixes on all 6 spelling chains
    for c in chains18:
        if c.link_family == "spelling":
            root_norm = normalize_subword_piece(c.root)
            for role in ("w1", "wk", "wk_sibling", "endpoint", "endpoint_sibling", "filler"):
                for tid in c.hop_token_ids[role]:
                    piece = normalize_subword_piece(pythia_tokenizer.decode([tid]))
                    if piece != root_norm:
                        assert not is_excluded_derivational_suffix(piece)

    corpora18, eval18, summary18 = build_pilot_corpora(chains18, cfg18, pythia_tokenizer)

    # Assert exact per-predicate-template exposure parity between Q1 targets and Q1 distractors
    for arm in PLACEMENT_ARMS:
        for cond in CONDITIONS:
            docs = corpora18[arm][cond]
            all_tags = sorted(
                {
                    str(t).lower()
                    for c in chains18
                    for t in [c.synthetic_fact["property_token"], *c.synthetic_fact["distractor_tokens"]]
                }
            )
            per_tmpl: dict[str, list[int]] = {t: [0] * len(Q1_SHARED_TRAIN_TEMPLATES) for t in all_tags}
            for doc in docs:
                if doc["doc_type"] not in ("synthetic_fact", "q1_distractor_balance"):
                    continue
                txt = doc["text"]
                matched_ti = next(
                    (
                        ti
                        for ti, tmpl in enumerate(Q1_SHARED_TRAIN_TEMPLATES)
                        if txt.startswith(tmpl.split("{subject}")[0])
                    ),
                    -1,
                )
                assert matched_ti >= 0, f"Q1 doc did not match shared predicate template: {txt!r}"
                for tag in all_tags:
                    per_tmpl[tag][matched_ti] += len(_word_regex(tag).findall(txt))

            for c in chains18:
                tgt = str(c.synthetic_fact["property_token"]).lower()
                for dist in c.synthetic_fact["distractor_tokens"]:
                    dl = str(dist).lower()
                    assert per_tmpl[tgt] == per_tmpl[dl], (
                        f"[{arm}/{cond}] {c.chain_id} per-predicate Q1 parity failed: "
                        f"{tgt}={per_tmpl[tgt]} != {dl}={per_tmpl[dl]}"
                    )
                    assert sum(per_tmpl[tgt]) == 54  # 18 sf + 36 balanced = 9 per template x 6

    # Assert strict cloze spacing on all 18 chains' Q1 probes
    for c in chains18:
        for p in eval18["chains"][c.chain_id]["q1_synthetic_fact_probes"]:
            assert not p["prompt"].endswith(" ")
            p_ids = pythia_tokenizer.encode(p["prompt"], add_special_tokens=False)
            for w, tid in [(p["target_property"], p["target_property_token_id"])] + list(
                zip(p["distractors"], p["distractor_token_ids"])
            ):
                assert pythia_tokenizer.encode(f"{p['prompt']} {w}", add_special_tokens=False) == p_ids + [tid]


def test_v4_smollm2_latin_only_slots_and_non_greek_q1_invariants() -> None:
    """Verify V4 SmolLM2-360M 18-chain corpus enforces ZERO non-Latin chars & non-Greek Q1 parity."""
    from transformers import AutoTokenizer

    from rg.corpus_builder import Q1_SHARED_TRAIN_TEMPLATES
    from rg.tokenizer_audit import (
        is_excluded_derivational_suffix,
        is_latin_script_only,
        normalize_subword_piece,
    )

    # Unit check on `is_latin_script_only` rejecting Cyrillic, Greek, CJK, symbols
    assert is_latin_script_only("kunn")
    assert is_latin_script_only("också")
    assert is_latin_script_only("jäsen")
    assert not is_latin_script_only("буд")
    assert not is_latin_script_only("δια")
    assert not is_latin_script_only("αν")
    assert not is_latin_script_only("漢字")
    assert not is_latin_script_only("abc123")

    audit_path = REPO_ROOT / "artifacts" / "vocab_audit_smollm2-360m.json"
    if not audit_path.exists():
        pytest.skip("SmolLM2 vocab audit artifact not present locally.")

    cfg_v4 = load_pilot_config(REPO_ROOT / "configs" / "main_chains_18_smollm2.yaml")
    try:
        tok = AutoTokenizer.from_pretrained(
            cfg_v4["model_id"],
            revision=cfg_v4.get("revision"),
            local_files_only=True,
        )
    except OSError:
        pytest.skip("SmolLM2-360M tokenizer not cached locally.")

    smol_audit = json.loads(audit_path.read_text(encoding="utf-8"))
    for slot in smol_audit["single_token_slots"]:
        assert is_latin_script_only(str(slot["text"])), (
            f"Non-Latin slot leaked into SmolLM2 audit: {slot['text']!r}"
        )

    chains_v4 = generate_pilot_chains(cfg_v4, smol_audit, tok)
    assert len(chains_v4) == 18
    fam_counts = {
        fam: sum(1 for c in chains_v4 if c.link_family == fam)
        for fam in ("taxonomic", "spelling", "context")
    }
    assert fam_counts == {"taxonomic": 8, "spelling": 6, "context": 4}

    greek_tags = {"alpha", "beta", "gamma", "delta", "omega", "sigma", "theta", "lambda"}
    for c in chains_v4:
        assert str(c.synthetic_fact["property_token"]).lower() not in greek_tags
        for role in ("root", "w1", "wk", "wk_sibling", "endpoint", "endpoint_sibling", "filler"):
            word = str(getattr(c, role))
            assert is_latin_script_only(word), (
                f"Non-Latin character in assigned slot {c.chain_id}.{role}={word!r}"
            )
        if c.link_family == "spelling":
            root_norm = normalize_subword_piece(c.root)
            for role in ("w1", "wk", "wk_sibling", "endpoint", "endpoint_sibling", "filler"):
                for tid in c.hop_token_ids[role]:
                    piece = normalize_subword_piece(tok.decode([tid]))
                    if piece != root_norm:
                        assert not is_excluded_derivational_suffix(piece)

    corpora_v4, eval_v4, _summary_v4 = build_pilot_corpora(chains_v4, cfg_v4, tok)
    for arm in PLACEMENT_ARMS:
        for cond in CONDITIONS:
            docs = corpora_v4[arm][cond]
            all_tags = sorted(
                {
                    str(t).lower()
                    for c in chains_v4
                    for t in [c.synthetic_fact["property_token"], *c.synthetic_fact["distractor_tokens"]]
                }
            )
            per_tmpl: dict[str, list[int]] = {t: [0] * len(Q1_SHARED_TRAIN_TEMPLATES) for t in all_tags}
            for doc in docs:
                if doc["doc_type"] not in ("synthetic_fact", "q1_distractor_balance"):
                    continue
                txt = doc["text"]
                matched_ti = next(
                    (
                        ti
                        for ti, tmpl in enumerate(Q1_SHARED_TRAIN_TEMPLATES)
                        if txt.startswith(tmpl.split("{subject}")[0])
                    ),
                    -1,
                )
                assert matched_ti >= 0
                for tag in all_tags:
                    per_tmpl[tag][matched_ti] += len(_word_regex(tag).findall(txt))
            for c in chains_v4:
                tgt = str(c.synthetic_fact["property_token"]).lower()
                for dist in c.synthetic_fact["distractor_tokens"]:
                    assert per_tmpl[tgt] == per_tmpl[str(dist).lower()]
                    assert sum(per_tmpl[tgt]) == 54


def test_global_cross_chain_subword_disjointness_v4_1_and_v3_1() -> None:
    """Hard invariant: ZERO cross-chain subword collisions across all 18 chains in V4.1 & V3.1."""
    from transformers import AutoTokenizer

    from rg.chain_gen import audit_cross_chain_subword_disjointness
    from rg.tokenizer_audit import is_latin_script_only

    cases = [
        (
            REPO_ROOT / "configs" / "main_chains_18_smollm2_v4_1.yaml",
            REPO_ROOT / "artifacts" / "vocab_audit_smollm2-360m_disjoint.json",
            REPO_ROOT / "artifacts" / "v4_1_smollm2_disjoint" / "chains_pilot.json",
        ),
        (
            REPO_ROOT / "configs" / "main_chains_18_pythia_v3_1.yaml",
            REPO_ROOT / "artifacts" / "vocab_audit_pythia-160m_disjoint.json",
            REPO_ROOT / "artifacts" / "v3_1_pythia160m_disjoint" / "chains_pilot.json",
        ),
    ]
    checked = 0
    for cfg_path, audit_path, exported_chains_path in cases:
        if not (cfg_path.exists() and audit_path.exists() and exported_chains_path.exists()):
            continue
        cfg = load_pilot_config(cfg_path)
        try:
            tok = AutoTokenizer.from_pretrained(
                cfg["model_id"],
                revision=cfg.get("revision"),
                local_files_only=True,
            )
        except OSError:
            continue

        exported = json.loads(exported_chains_path.read_text(encoding="utf-8"))
        assert len(exported) == 18
        collisions = audit_cross_chain_subword_disjointness(exported, tok)
        assert collisions == [], (
            f"Found {len(collisions)} cross-chain subword collisions in {exported_chains_path}: "
            f"{collisions[:5]}"
        )
        for c in exported:
            for role in ("root", "w1", "wk", "wk_sibling", "endpoint", "endpoint_sibling", "filler"):
                assert is_latin_script_only(str(c[role])), (
                    f"Non-Latin slot in {exported_chains_path} {c['chain_id']}.{role}={c[role]!r}"
                )
        checked += 1

    assert checked == 2, f"Expected both V4.1 and V3.1 disjoint artifacts to be verified, checked={checked}"
