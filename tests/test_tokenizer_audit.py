"""Unit and dry-run invariant tests for Milestone 1: Tokenizer Audit (`T1`).

All default tests run fast and offline on CPU using a deterministic in-memory
Byte-Level BPE tokenizer and tiny 2-layer dummy GPTNeoX / Llama models.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import (
    GPTNeoXConfig,
    GPTNeoXForCausalLM,
    LlamaConfig,
    LlamaForCausalLM,
    PreTrainedTokenizerFast,
)

from rg.tokenizer_audit import (
    DEFAULT_PROBE_CONTEXTS,
    audit_single_token_slots,
    build_spelling_chain,
    compute_base_act_norms,
    extract_contextual_token_ids,
    filter_zero_overlap_nonces,
    generate_spelling_strings,
    is_english_word,
    is_english_word_prefix,
    run_tokenizer_audit,
    verify_multi_token_in_contexts,
    verify_single_token_in_contexts,
    verify_spelling_chain_overlap,
    verify_zero_subword_overlap,
)


def _build_synthetic_bpe_tokenizer() -> PreTrainedTokenizerFast:
    """Construct a deterministic Byte-Level BPE tokenizer in memory (zero network).

    Includes:
      - Standard English sentence frame tokens (`The`, `A`, `I`, `saw`, `is`, `here`, ...).
      - Real English words including rare ones (`quorum`, `fjord`, `violin`, `glacier`, `compass`).
        - `"violin"` is a 1-token root (`Ġviolin`).
        - `"glacier"` is a 2-token root (`Ġgla` + `cier`).
        - `"compass"` is a 1-token root (`Ġcompass`).
      - 320 clean leading-space non-English single-token nonce words.
      - Neutral leading-space prefixes and no-space suffixes for 2-token spelling chains.
      - Deliberate trap tokens (whitespace-only, punctuation-merged, no-leading-space).
    """
    vocab: dict[str, int] = {}
    merges: list[tuple[str, str]] = []

    def _add_tok(tok: str) -> int:
        if tok not in vocab:
            vocab[tok] = len(vocab)
        return vocab[tok]

    def _add_word_with_merges(bpe_str: str) -> None:
        """Add characters and deterministic left-to-right merges so BPE produces `bpe_str`."""
        for ch in bpe_str:
            _add_tok(ch)
        if len(bpe_str) <= 1:
            return
        cur = bpe_str[0]
        for ch in bpe_str[1:]:
            pair = (cur, ch)
            merged = cur + ch
            if merged not in vocab:
                merges.append(pair)
                _add_tok(merged)
            cur = merged

    # 1. Special tokens
    _add_tok("<|endoftext|>")
    _add_tok("<|pad|>")

    # 2. ByteLevel alphabet (printable ASCII + Ġ space marker)
    _add_tok("\u0120")  # Ġ
    for code in range(33, 127):
        _add_tok(chr(code))

    # 3. English frame words & real roots
    frame_tokens = [
        "The", "A", "I", "Every", "Some",
        "\u0120is", "\u0120here", "\u0120was", "\u0120found", "\u0120saw",
        "\u0120a", "\u0120however", "\u0120stayed", "\u0120kind", "\u0120of",
        "\u0120thing",
        # Real English words (including rare ones that MUST be excluded from single_token_slots)
        "\u0120quorum", "\u0120fjord", "\u0120table", "\u0120house", "\u0120water",
        # Sample real roots:
        "\u0120violin",   # 1-token root
        "\u0120compass",  # 1-token root
        "\u0120gla", "cier",  # 2-token root ("glacier" -> [" gla", "cier"])
    ]
    for tok in frame_tokens:
        _add_word_with_merges(tok)

    # 4. Trap tokens for negative hygiene tests
    _add_word_with_merges("\u0120\u0120\u0120")  # whitespace-only token
    _add_word_with_merges("\u0120trapx")
    _add_word_with_merges("\u0120trapx.")  # merges with trailing period!
    _add_word_with_merges("orphanx")  # no leading space

    # 5. Neutral prefixes (leading-space) and suffixes (no leading-space) for 2-token strings
    # Use clean, pronounceable 3-4 letter non-English morphemes with disjoint onset/coda letters
    # to avoid accidental cross-boundary BPE merges.
    neutral_prefixes = [
        "zav", "meb", "vok", "lun", "rek", "dor", "gip", "jol", "kiv", "qor",
        "suv", "tov", "wex", "yul", "zib", "bex", "duv", "fom", "hev", "jex",
        "lav", "miv", "nol", "pav", "quv", "tev", "vun", "xal", "zul", "bik",
    ]
    neutral_suffixes = [
        "kor", "pel", "nar", "fen", "hak", "rif", "wob", "yor", "cuv", "dax",
        "fep", "gul", "hox", "jiv", "kel", "mox", "niv", "puk", "qel", "rov",
        "sif", "tuk", "vex", "wul", "xev", "yav", "zox", "cev", "dul", "fiv",
    ]
    for p in neutral_prefixes:
        _add_word_with_merges("\u0120" + p)
    for s in neutral_suffixes:
        _add_word_with_merges(s)

    # 6. 320 clean single-token non-English nonce words (5-6 chars, never colliding with prefixes)
    onsets = ["zq", "vx", "kq", "jx", "qz", "xv", "wz", "zx", "kv", "jq"]
    mids = ["a", "e", "i", "o", "u"]
    codas = ["bv", "dk", "fp", "gm", "ht", "ln", "mr", "np", "rk", "tz"]
    count = 0
    for o in onsets:
        for m in mids:
            for c in codas:
                if count >= 320:
                    break
                nonce = f"{o}{m}{c}"
                _add_word_with_merges("\u0120" + nonce)
                count += 1
            if count >= 320:
                break
        if count >= 320:
            break

    tok_backend = Tokenizer(models.BPE(vocab=vocab, merges=merges))
    tok_backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok_backend.decoder = decoders.ByteLevel()

    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        bos_token="<|endoftext|>",
        eos_token="<|endoftext|>",
        pad_token="<|pad|>",
    )
    return fast_tok


@pytest.fixture(scope="module")
def synthetic_tokenizer() -> PreTrainedTokenizerFast:
    return _build_synthetic_bpe_tokenizer()


@pytest.fixture(scope="module")
def dummy_gpt_neox_model(synthetic_tokenizer: PreTrainedTokenizerFast) -> GPTNeoXForCausalLM:
    """Tiny 2-layer dummy GPTNeoXForCausalLM per AGENTS.md local dry-run gate."""
    torch.manual_seed(42)
    cfg = GPTNeoXConfig(
        vocab_size=len(synthetic_tokenizer),
        hidden_size=64,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=128,
    )
    return GPTNeoXForCausalLM(cfg)


def test_single_token_round_trip_fidelity_in_contexts(
    synthetic_tokenizer: PreTrainedTokenizerFast,
) -> None:
    slots = audit_single_token_slots(
        tokenizer=synthetic_tokenizer,
        model=None,
        target_count=220,
        min_required=200,
        probe_contexts=DEFAULT_PROBE_CONTEXTS,
    )
    assert len(slots) >= 200

    for slot in slots:
        assert verify_single_token_in_contexts(
            synthetic_tokenizer, slot.id, slot.text, DEFAULT_PROBE_CONTEXTS
        )
        # Explicitly verify exact single-token span in required sentence contexts
        for prefix, suffix in (
            ("The ", " is here."),
            ("A ", " was found."),
            ("I saw a ", "."),
            ("Every ", ", however, stayed."),
        ):
            span = extract_contextual_token_ids(synthetic_tokenizer, slot.text, prefix, suffix)
            assert span == [slot.id], f"Expected [{slot.id}] for {slot.text!r}, got {span}"


def test_no_duplicates_special_control_or_whitespace_tokens(
    synthetic_tokenizer: PreTrainedTokenizerFast,
) -> None:
    slots = audit_single_token_slots(
        tokenizer=synthetic_tokenizer,
        model=None,
        target_count=220,
        min_required=200,
    )
    ids = [s.id for s in slots]
    texts = [s.text for s in slots]
    assert len(ids) == len(set(ids)), "Duplicate token IDs found"
    assert len(texts) == len(set(t.lower() for t in texts)), "Duplicate texts found"

    special_ids = set(synthetic_tokenizer.all_special_ids)
    for s in slots:
        assert s.id not in special_ids
        assert s.text.strip() == s.text
        assert len(s.text) > 0
        raw = synthetic_tokenizer.decode([s.id])
        assert raw.strip() != ""
        assert "\n" not in raw and "\r" not in raw and "\t" not in raw

    # Explicit negative checks:
    # 1. Special token must fail
    eos_id = synthetic_tokenizer.eos_token_id
    assert not verify_single_token_in_contexts(synthetic_tokenizer, eos_id, "<|endoftext|>")
    # 2. Out-of-range ID must fail
    assert not verify_single_token_in_contexts(synthetic_tokenizer, len(synthetic_tokenizer) + 10, "zqabv")
    # 3. Whitespace-only token must fail
    ws_id = synthetic_tokenizer.convert_tokens_to_ids("\u0120\u0120\u0120")
    assert not verify_single_token_in_contexts(synthetic_tokenizer, ws_id, "")
    # 4. Token that merges with trailing period (`.` in "I saw a trapx.") must fail
    #    (Use a ByteLevel tokenizer with use_regex=False so BPE can merge across punctuation.)
    punct_vocab = {
        "<|endoftext|>": 0,
        "\u0120": 1,
        "I": 2,
        "\u0120saw": 3,
        "\u0120a": 4,
        "\u0120trapx": 5,
        ".": 6,
        "\u0120trapx.": 7,
    }
    for ch in "sawtrapx ":
        bpe_ch = "\u0120" if ch == " " else ch
        if bpe_ch not in punct_vocab:
            punct_vocab[bpe_ch] = len(punct_vocab)
    punct_merges = [
        ("\u0120", "s"), ("\u0120s", "a"), ("\u0120sa", "w"),
        ("\u0120", "a"),
        ("\u0120", "t"), ("\u0120t", "r"), ("\u0120tr", "a"), ("\u0120tra", "p"), ("\u0120trap", "x"),
        ("\u0120trapx", "."),
    ]
    for a, b in punct_merges:
        if a + b not in punct_vocab:
            punct_vocab[a + b] = len(punct_vocab)
    punct_backend = Tokenizer(models.BPE(vocab=punct_vocab, merges=punct_merges))
    punct_backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    punct_backend.decoder = decoders.ByteLevel()
    punct_tok = PreTrainedTokenizerFast(tokenizer_object=punct_backend, eos_token="<|endoftext|>")
    trap_id = punct_tok.convert_tokens_to_ids("\u0120trapx")
    assert not verify_single_token_in_contexts(
        punct_tok, trap_id, "trapx", (("I saw a ", "."),)
    )
    # 5. Token without leading space must fail in `"The orphanx is here."`
    orphan_id = synthetic_tokenizer.convert_tokens_to_ids("orphanx")
    assert not verify_single_token_in_contexts(
        synthetic_tokenizer, orphan_id, "orphanx", DEFAULT_PROBE_CONTEXTS
    )


def test_english_dictionary_exclusion(
    synthetic_tokenizer: PreTrainedTokenizerFast,
) -> None:
    # Rare and common English words must be flagged
    for word in ("quorum", "fjord", "violin", "glacier", "compass", "table", "house"):
        assert is_english_word(word), f"Expected English word {word!r} to be excluded"
    # Truncated English stems (e.g., from Pythia BPE) must be flagged by prefix filter
    for stem in ("vascul", "placent", "astronom", "neurotrans", "immunoglob"):
        assert is_english_word_prefix(stem), f"Expected English stem {stem!r} to be flagged"
    # Invented nonces should NOT be flagged
    for nonce in ("zqabv", "vxeht", "zavkor", "mebpel"):
        assert not is_english_word(nonce), f"Unexpectedly flagged nonce {nonce!r} as English"
        assert not is_english_word_prefix(nonce), f"Unexpectedly flagged nonce {nonce!r} as stem"

    slots = audit_single_token_slots(
        tokenizer=synthetic_tokenizer,
        model=None,
        target_count=220,
        min_required=200,
        exclude_english=True,
    )
    selected_words = {s.text.lower() for s in slots}
    for banned in ("quorum", "fjord", "violin", "glacier", "compass", "table", "house"):
        assert banned not in selected_words, f"Real English word {banned!r} leaked into slots"


def test_spelling_strings_exact_two_tokens_and_zero_overlap(
    synthetic_tokenizer: PreTrainedTokenizerFast,
) -> None:
    roots = ["violin", "glacier", "compass"]
    spelling = generate_spelling_strings(
        tokenizer=synthetic_tokenizer,
        target_count=120,
        min_required=100,
        exact_num_tokens=2,
        min_chars=6,
        max_chars=10,
        exclusion_roots=roots,
        probe_contexts=DEFAULT_PROBE_CONTEXTS,
        seed=42,
    )
    assert len(spelling) >= 100
    assert len({entry.text for entry in spelling}) == len(spelling)

    special_ids = set(synthetic_tokenizer.all_special_ids)
    for entry in spelling:
        assert entry.num_tokens == 2
        assert len(entry.token_ids) == 2
        assert all(tid not in special_ids for tid in entry.token_ids)
        span = verify_multi_token_in_contexts(
            synthetic_tokenizer, entry.text, exact_num_tokens=2, probe_contexts=DEFAULT_PROBE_CONTEXTS
        )
        assert span == entry.token_ids

    # Zero subword overlap against sample real roots
    is_clean, violations = verify_zero_subword_overlap(synthetic_tokenizer, spelling, roots)
    assert is_clean, f"Unexpected subword overlap violations: {violations}"

    # Verify filter + verifier catch intentionally overlapping strings
    dirty_candidates = [spelling[0].text, "violinkor", "glakor", "mebcier", "compasspel"]
    is_clean_dirty, dirty_violations = verify_zero_subword_overlap(
        synthetic_tokenizer, dirty_candidates, roots
    )
    assert not is_clean_dirty
    offending = {v["candidate"] for v in dirty_violations}
    assert {"violinkor", "glakor", "mebcier", "compasspel"}.issubset(offending)

    filtered = filter_zero_overlap_nonces(synthetic_tokenizer, dirty_candidates, roots)
    assert filtered == [spelling[0].text]


def test_controlled_subword_overlap_spelling_chain_one_token_root(
    synthetic_tokenizer: PreTrainedTokenizerFast,
) -> None:
    # Verify "violin" is indeed 1 token in this tokenizer
    violin_span = extract_contextual_token_ids(synthetic_tokenizer, "violin", "The ", " is here.")
    assert violin_span is not None and len(violin_span) == 1

    chain = build_spelling_chain(
        tokenizer=synthetic_tokenizer,
        root="violin",
        num_hops=3,
        forbidden_roots=["glacier", "compass"],
        exclude_english=True,
        seed=42,
    )
    assert chain.is_valid
    assert len(chain.hops) == 4  # root -> w1 -> wk -> endpoint
    assert chain.hops[0] == "violin"
    assert chain.hops[1].startswith("violin")

    # Every invented hop is exact 2 tokens in all contexts
    for hop_word in chain.hops[1:]:
        span = verify_multi_token_in_contexts(
            synthetic_tokenizer, hop_word, exact_num_tokens=2, probe_contexts=DEFAULT_PROBE_CONTEXTS
        )
        assert span is not None

    # Adjacent hops share exact 1 subword; non-adjacent hops share 0 subwords
    assert all(len(ov) == 1 for ov in chain.adjacent_overlaps)
    assert chain.non_adjacent_overlaps == {}

    # All added subwords (excluding root piece "violin") must be non-English
    added_pieces = {
        piece
        for pieces in chain.hop_subwords[1:]
        for piece in pieces
        if piece != "violin"
    }
    assert len(added_pieces) == 3  # suf1, pre2, suf2
    for piece in added_pieces:
        assert not is_english_word(piece), f"Added subword {piece!r} is an English word"


def test_controlled_subword_overlap_spelling_chain_multi_token_root_and_negative(
    synthetic_tokenizer: PreTrainedTokenizerFast,
) -> None:
    # Verify "glacier" is 2 tokens (" gla", "cier")
    glacier_span = extract_contextual_token_ids(synthetic_tokenizer, "glacier", "The ", " is here.")
    assert glacier_span is not None and len(glacier_span) == 2

    chain = build_spelling_chain(
        tokenizer=synthetic_tokenizer,
        root="glacier",
        num_hops=3,
        forbidden_roots=["violin", "compass"],
        exclude_english=True,
        seed=42,
    )
    assert chain.is_valid
    assert len(chain.hops) == 4
    assert all(len(ov) == 1 for ov in chain.adjacent_overlaps)
    assert chain.non_adjacent_overlaps == {}

    # Negative test: shortcut overlap between root and endpoint MUST fail verification
    bad_chain = verify_spelling_chain_overlap(
        synthetic_tokenizer,
        ["violin", "violinkor", "zavkor", "violinpel"],
        probe_contexts=DEFAULT_PROBE_CONTEXTS,
    )
    assert not bad_chain.is_valid
    assert "0-3" in bad_chain.non_adjacent_overlaps


def test_end_to_end_cpu_dry_run_with_dummy_gpt_neox_and_schema(
    synthetic_tokenizer: PreTrainedTokenizerFast,
    dummy_gpt_neox_model: GPTNeoXForCausalLM,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out_file = tmp_path / "vocab_audit_dummy-pythia.json"
    cfg: dict[str, Any] = {
        "seed": 42,
        "single_token_audit": {
            "target_count": 210,
            "min_required": 200,
            "act_eval_pool_size": 220,
            "batch_size": 32,
            "device": "cpu",
            "top_k_preview": 20,
        },
        "spelling_audit": {
            "target_count": 110,
            "min_required": 100,
            "exact_num_tokens": 2,
            "default_exclusion_roots": ["violin", "glacier", "compass"],
        },
    }

    payload1 = run_tokenizer_audit(
        model_id="EleutherAI/dummy-pythia",
        tokenizer=synthetic_tokenizer,
        model=dummy_gpt_neox_model,
        revision="step0",
        model_slug="dummy-pythia",
        output_path=out_file,
        config=cfg,
    )
    captured = capsys.readouterr().out
    assert "Top 20 selected single_token_slots:" in captured

    assert out_file.exists()
    loaded = json.loads(out_file.read_text(encoding="utf-8"))

    # Schema checks against SPEC.md Section 6
    assert loaded["model_id"] == "EleutherAI/dummy-pythia"
    assert isinstance(loaded["single_token_slots"], list)
    assert len(loaded["single_token_slots"]) >= 200
    assert isinstance(loaded["spelling_strings"], list)
    assert len(loaded["spelling_strings"]) >= 100
    assert loaded["base_act_norm_computed"] is True

    for entry in loaded["single_token_slots"]:
        assert set(entry.keys()) == {"id", "text", "pile_count", "base_act_norm"}
        assert isinstance(entry["id"], int)
        assert isinstance(entry["text"], str)
        assert isinstance(entry["pile_count"], int)
        assert isinstance(entry["base_act_norm"], float)
        assert math.isfinite(entry["base_act_norm"]) and entry["base_act_norm"] > 0.0

    # Deterministic reproducibility
    payload2 = run_tokenizer_audit(
        model_id="EleutherAI/dummy-pythia",
        tokenizer=synthetic_tokenizer,
        model=dummy_gpt_neox_model,
        revision="step0",
        model_slug="dummy-pythia",
        config=cfg,
        print_top_k=0,
    )
    assert payload1["single_token_slots"] == payload2["single_token_slots"]
    assert payload1["spelling_strings"] == payload2["spelling_strings"]


def test_dummy_llama_mlp_hook_compatibility(
    synthetic_tokenizer: PreTrainedTokenizerFast,
) -> None:
    """Confirm MLP pre-hook activation norm works on Llama/SmolLM2 SwiGLU architecture."""
    torch.manual_seed(42)
    cfg = LlamaConfig(
        vocab_size=len(synthetic_tokenizer),
        hidden_size=64,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=128,
    )
    model = LlamaForCausalLM(cfg)
    slots = audit_single_token_slots(
        tokenizer=synthetic_tokenizer,
        model=None,
        target_count=10,
        min_required=5,
    )
    norms = compute_base_act_norms(
        model=model,
        tokenizer=synthetic_tokenizer,
        candidates=[(s.id, s.text) for s in slots],
        batch_size=4,
        device="cpu",
    )
    assert len(norms) == len(slots)
    assert all(math.isfinite(v) and v > 0.0 for v in norms.values())


@pytest.mark.integration
def test_pythia_160m_real_tokenizer_invariants() -> None:
    """Integration test against real EleutherAI/pythia-160m (step64000) tokenizer."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m", revision="step64000")
    slots = audit_single_token_slots(
        tokenizer=tok,
        model=None,
        target_count=220,
        min_required=200,
        exclude_english=True,
    )
    assert len(slots) >= 200
    assert len({s.id for s in slots}) == len(slots)

    for s in slots[:50]:
        assert verify_single_token_in_contexts(tok, s.id, s.text, DEFAULT_PROBE_CONTEXTS)

    spelling = generate_spelling_strings(
        tokenizer=tok,
        target_count=110,
        min_required=100,
        exact_num_tokens=2,
        exclusion_roots=["violin", "glacier", "compass"],
        seed=42,
    )
    assert len(spelling) >= 100
    is_clean, violations = verify_zero_subword_overlap(
        tok, spelling, ["violin", "glacier", "compass"]
    )
    assert is_clean, f"Overlap violations: {violations}"

    for root in ("violin", "glacier", "compass"):
        chain = build_spelling_chain(
            tokenizer=tok,
            root=root,
            num_hops=3,
            forbidden_roots=["violin", "glacier", "compass"],
            seed=42,
        )
        assert chain.is_valid
        assert all(len(ov) == 1 for ov in chain.adjacent_overlaps)
        assert chain.non_adjacent_overlaps == {}

