"""Chain Specification Generator (`W1`, `L1`, `T1`/`T2`) for Stage 0 Pilot.

Loads `artifacts/vocab_audit_{model_slug}.json` and `configs/pilot_chains.yaml`,
filters out English/Romance cognates from `single_token_slots` (with optional `T2`
fallback to zero-overlap 2-token `spelling_strings`), constructs controlled
1-subword-overlap chains (plus sibling branch) for `spelling` chains, verifies
exact contextual tokenization for every hop and root, and exports
`artifacts/chains_pilot.json` matching `SPEC.md` Section 6.
"""

from __future__ import annotations

import argparse
import difflib
import json
import unicodedata
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import yaml

from rg.tokenizer_audit import (
    DEFAULT_PROBE_CONTEXTS,
    build_spelling_chain,
    extract_contextual_token_ids,
    filter_zero_overlap_nonces,
    get_contextual_subwords,
    is_english_word,
    is_english_word_prefix,
    is_excluded_derivational_suffix,
    is_latin_script_only,
    normalize_subword_piece,
    verify_multi_token_in_contexts,
    verify_single_token_in_contexts,
    verify_spelling_chain_overlap,
)

try:
    from wordfreq import top_n_list as _wordfreq_top_n_list
    from wordfreq import zipf_frequency as _wordfreq_zipf
except ImportError:  # pragma: no cover - optional graceful fallback
    _wordfreq_top_n_list = None
    _wordfreq_zipf = None


# Explicit high-leakage Romance/Latinate stem cognates that resemble English words
# closely enough to risk semantic transfer on mid-training checkpoints.
_EXPLICIT_COGNATE_EXCLUSIONS: frozenset[str] = frozenset(
    {
        "funcion",
        "aplic",
        "public",
        "amplic",
        "aument",
        "encontr",
        "trabal",
        "consegu",
        "econo",
        "europe",
        "poli",
        "gene",
        "repres",
        "numer",
        "diffe",
        "egal",
        "egalement",
        "comissao",
        "diferen",
        "desarroll",
        "estud",
        "entend",
        "conoc",
        "habl",
        "photore",
        "haemat",
        "papill",
        "percol",
        "leuc",
        "nanost",
        "nanoc",
        "strept",
        "eryth",
    }
)


def strip_diacritics(text: str) -> str:
    """NFKD-normalize and drop combining marks to reveal ASCII-equivalent spellings."""
    return "".join(
        ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch)
    )


@lru_cache(maxsize=2)
def _english_bucket_by_prefix2(top_n: int = 50000) -> dict[str, tuple[str, ...]]:
    """Index top-N lowercase alphabetic English words by their 2-letter prefix."""
    buckets: dict[str, list[str]] = {}
    words = _wordfreq_top_n_list("en", top_n) if _wordfreq_top_n_list is not None else []
    for w in words:
        if len(w) >= 4 and w.isascii() and w.isalpha():
            key = w[:2]
            buckets.setdefault(key, []).append(w)
    return {k: tuple(v) for k, v in buckets.items()}


# High-frequency scientific/biomedical Greek/Latin combining prefixes that are not
# standalone words in English dictionaries but carry strong English domain semantics.
_SCIENTIFIC_PREFIX_EXCLUSIONS: tuple[str, ...] = (
    "immuno",
    "electro",
    "photo",
    "nano",
    "neuro",
    "haemat",
    "hemat",
    "gluco",
    "prostagland",
    "strept",
    "eryth",
    "leuc",
    "leuk",
    "micro",
    "macro",
    "hetero",
    "ortho",
    "arthro",
    "cephal",
    "percol",
    "papill",
    "anhydr",
)

# Scandinavian/Uralic/Germanic diacritics (`å`, `ä`, `ö`) that rarely signal
# English-Romance cognates when stripped to ASCII (e.g., `måste` != `master`, `myös` != `myosin`).
_NON_ROMANCE_DIACRITICS: frozenset[str] = frozenset({"å", "ä", "ö", "ø", "æ"})


def is_english_cognate(
    word: str,
    *,
    similarity_threshold: float = 0.78,
    cognate_languages: Sequence[str] = ("es", "pt", "fr", "de"),
) -> bool:
    """Return True if `word` is an obvious English or Romance/Germanic cognate.

    Checks:
      1. Explicit Latinate/Romance cognate stems and scientific/biomedical prefixes
         (e.g., `funcion`, `aplic`, `públic`, `amplic`, `aument`, `encontr`, `trabal`,
         `consegu`, `immunost`, `photore`, `nanost`).
      2. Unstripped ASCII English word or top-150k English word prefix.
      3. For Romance-accented tokens (`len >= 4`, excluding Scandinavian/Uralic `å`/`ä`/`ö`):
         diacritic-stripped form matching high-frequency English (`zipf >= 3.5`) or
         top-10k English prefix (`públic`->`public`, `econó`->`economy`, `représ`->`represent`).
      4. High edit similarity to common top-20k English words sharing the same 2-char onset.
    """
    raw_low = word.lower().strip()
    stripped = strip_diacritics(raw_low)
    if not stripped:
        return True

    if stripped in _EXPLICIT_COGNATE_EXCLUSIONS or raw_low in _EXPLICIT_COGNATE_EXCLUSIONS:
        return True

    # Non-Latin alphabetic scripts (e.g., Greek/Cyrillic) are not Latinate English cognates.
    if not stripped.isascii():
        return False

    if any(stripped.startswith(pref) for pref in _SCIENTIFIC_PREFIX_EXCLUSIONS):
        return True

    has_diacritics = stripped != raw_low
    has_non_romance_diacritic = any(ch in _NON_ROMANCE_DIACRITICS for ch in raw_low)

    # 1. Exact unstripped English check (and prefix check for pure ASCII tokens).
    if is_english_word(raw_low):
        return True
    if not has_diacritics:
        if len(raw_low) >= 3 and is_english_word_prefix(raw_low, top_n=150000):
            return True
    elif not has_non_romance_diacritic and len(stripped) >= 4:
        # Romance-accented token (e.g., `públic`, `econó`, `europé`, `polí`, `représ`).
        if _wordfreq_zipf is not None and _wordfreq_zipf(stripped, "en") >= 3.5:
            return True
        if is_english_word_prefix(stripped, top_n=10000):
            return True

    # 2. Check Romance/Germanic wordfreq signal + English edit similarity
    is_romance_or_germanic = False
    if _wordfreq_zipf is not None and not has_non_romance_diacritic:
        for lang in cognate_languages:
            if _wordfreq_zipf(raw_low, lang) >= 2.0 or _wordfreq_zipf(stripped, lang) >= 2.0:
                is_romance_or_germanic = True
                break

    # Apply edit-similarity cognate check against common English words sharing 2-char onset.
    # Short 4-5 char strings easily reach 0.80 by chance (e.g. Spanish `algun` vs English `align`),
    # so require >= 0.85 for len <= 5, `similarity_threshold` (0.78) for Romance/Germanic len >= 6,
    # and >= 0.86 for non-Romance len >= 6 (e.g. Dutch `moeten` vs `molten` = 0.833).
    strict_threshold = max(similarity_threshold, 0.86)
    if (not has_non_romance_diacritic) and (
        len(stripped) >= 5 or (is_romance_or_germanic and len(stripped) >= 4)
    ):
        buckets = _english_bucket_by_prefix2(20000)
        candidates = buckets.get(stripped[:2], ())
        for en_word in candidates:
            if len(en_word) < len(stripped) - 1 or len(en_word) > len(stripped) + 4:
                continue
            targets = [en_word]
            if len(en_word) > len(stripped):
                targets.append(en_word[: len(stripped) + 1])
            for tgt in targets:
                ratio = difflib.SequenceMatcher(None, stripped, tgt).ratio()
                if is_romance_or_germanic:
                    thresh = max(similarity_threshold, 0.85) if len(stripped) <= 5 else similarity_threshold
                    if ratio >= thresh:
                        return True
                elif len(stripped) >= 6 and ratio >= strict_threshold:
                    return True

    return False


@dataclass(frozen=True)
class ChainSpec:
    """Single chain specification matching SPEC.md Section 6."""

    chain_id: str
    link_family: str
    root: str
    w1: str
    wk: str
    wk_sibling: str
    endpoint: str
    endpoint_sibling: str
    filler: str
    root_properties: list[dict[str, Any]]
    synthetic_fact: dict[str, Any]
    scrub_blacklist: list[str]
    tokenization_mode: str
    hop_token_ids: dict[str, list[int]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _select_non_cognate_single_tokens(
    single_token_slots: Sequence[dict[str, Any]],
    *,
    exclude_cognates: bool = True,
    latin_only: bool = True,
    similarity_threshold: float = 0.78,
    cognate_languages: Sequence[str] = ("es", "pt", "fr", "de"),
) -> list[dict[str, Any]]:
    """Filter `single_token_slots` to remove non-Latin tokens and English/Romance cognates."""
    filtered: list[dict[str, Any]] = []
    for slot in single_token_slots:
        text = str(slot["text"])
        if latin_only and not is_latin_script_only(text):
            continue
        if exclude_cognates and is_english_cognate(
            text,
            similarity_threshold=similarity_threshold,
            cognate_languages=cognate_languages,
        ):
            continue
        filtered.append(slot)
    return filtered


def _build_spelling_sibling_branch(
    tokenizer: Any,
    *,
    root: str,
    w1: str,
    wk: str,
    endpoint: str,
    forbidden_roots: Sequence[str],
    probe_contexts: Sequence[tuple[str, str]] = DEFAULT_PROBE_CONTEXTS,
    seed: int = 42,
) -> tuple[str, str]:
    """Construct `(wk_sibling, endpoint_sibling)` branching from `w1` with controlled 1-subword overlap.

    Given `root -> w1 (root, suf1) -> wk (pre2, suf1) -> endpoint (pre2, suf2)`:
      - `wk_sibling` = `(pre2_sib, suf1)` (shares exact 1 subword `suf1` with `w1`)
      - `endpoint_sibling` = `(pre2_sib, suf2_sib)` (shares exact 1 subword `pre2_sib` with `wk_sibling`,
        and 0 subwords with `root`, `w1`, `wk`, and `endpoint`).
    """
    _w1_ids, w1_pieces = get_contextual_subwords(tokenizer, w1, probe_contexts[0])
    _wk_ids, wk_pieces = get_contextual_subwords(tokenizer, wk, probe_contexts[0])
    _ep_ids, ep_pieces = get_contextual_subwords(tokenizer, endpoint, probe_contexts[0])

    # Build a 2-hop spelling chain starting from `w1` while forbidding `root`, `wk`, `endpoint` pieces!
    # Because `w1` has 2 tokens `[r0, suf1]`, `build_spelling_chain(root=w1, num_hops=2)` anchors on
    # `suf1` (suffix anchor) to yield `w1 -> (pre2_sib, suf1) -> (pre2_sib, suf2_sib)`.
    sib_chain = build_spelling_chain(
        tokenizer=tokenizer,
        root=w1,
        num_hops=2,
        probe_contexts=probe_contexts,
        forbidden_roots=[root, wk, endpoint, *forbidden_roots],
        exclude_english=True,
        seed=seed + 1009,
    )
    wk_sibling, endpoint_sibling = sib_chain.hops[1], sib_chain.hops[2]

    # Verify full sibling branch `root -> w1 -> wk_sibling -> endpoint_sibling` is also valid!
    full_sib = verify_spelling_chain_overlap(
        tokenizer,
        [root, w1, wk_sibling, endpoint_sibling],
        probe_contexts=probe_contexts,
        expected_invented_tokens=2,
    )
    if not full_sib.is_valid:
        raise RuntimeError(
            f"Sibling spelling branch failed overlap verification: {full_sib.to_dict()}"
        )

    # Confirm endpoint_sibling shares 0 subwords with wk and endpoint.
    _, ep_sib_pieces = get_contextual_subwords(tokenizer, endpoint_sibling, probe_contexts[0])
    if set(ep_sib_pieces) & (set(wk_pieces) | set(ep_pieces) | set(w1_pieces)):
        raise RuntimeError(
            f"endpoint_sibling {endpoint_sibling!r} overlapped with primary branch subwords"
        )

    return wk_sibling, endpoint_sibling


def _verify_hop_token_ids(
    tokenizer: Any,
    word: str,
    expected_num_tokens: int,
    probe_contexts: Sequence[tuple[str, str]] = DEFAULT_PROBE_CONTEXTS,
) -> list[int]:
    """Verify exact contextual tokenization for a chain word and return its invariant token IDs."""
    if expected_num_tokens == 1:
        span = extract_contextual_token_ids(
            tokenizer, word, probe_contexts[0][0], probe_contexts[0][1]
        )
        if span is None or len(span) != 1:
            raise ValueError(f"Expected 1 token for {word!r} in context, got {span}")
        if not verify_single_token_in_contexts(tokenizer, span[0], word, probe_contexts):
            raise ValueError(f"Word {word!r} (id={span[0]}) failed multi-context 1-token check")
        return list(span)

    span = verify_multi_token_in_contexts(
        tokenizer, word, exact_num_tokens=expected_num_tokens, probe_contexts=probe_contexts
    )
    if span is None:
        raise ValueError(
            f"Word {word!r} failed exact {expected_num_tokens}-token contextual check"
        )
    return list(span)


def audit_cross_chain_subword_disjointness(
    chains: Sequence[ChainSpec | dict[str, Any]],
    tokenizer: Any,
) -> list[dict[str, Any]]:
    """Return any cross-chain BPE subword token-ID or normalized-piece collisions.

    Checks all invented roles (`w1`, `wk`, `wk_sibling`, `endpoint`, `endpoint_sibling`,
    `filler`) plus `root` across all chains so every subword used in any invented hop
    appears in at most ONE chain across the entire corpus.
    """
    roles = ("root", "w1", "wk", "wk_sibling", "endpoint", "endpoint_sibling", "filler")
    seen_tid_owner: dict[int, tuple[str, str, str]] = {}
    seen_piece_owner: dict[str, tuple[str, str, str]] = {}
    violations: list[dict[str, Any]] = []

    for c in chains:
        cid = c.chain_id if isinstance(c, ChainSpec) else str(c["chain_id"])
        hop_tids = c.hop_token_ids if isinstance(c, ChainSpec) else c["hop_token_ids"]
        chain_tids: dict[int, tuple[str, str]] = {}
        chain_pieces: dict[str, tuple[str, str]] = {}
        for role in roles:
            word = getattr(c, role) if isinstance(c, ChainSpec) else str(c[role])
            for tid in hop_tids[role]:
                ti = int(tid)
                piece = normalize_subword_piece(tokenizer.decode([ti]))
                chain_tids.setdefault(ti, (role, word))
                if piece:
                    chain_pieces.setdefault(piece, (role, word))

        for ti, (role, word) in chain_tids.items():
            if ti in seen_tid_owner:
                ocid, orole, oword = seen_tid_owner[ti]
                violations.append(
                    {
                        "type": "token_id",
                        "token_id": ti,
                        "piece": normalize_subword_piece(tokenizer.decode([ti])),
                        "chain_a": f"{ocid}.{orole}={oword}",
                        "chain_b": f"{cid}.{role}={word}",
                    }
                )
            else:
                seen_tid_owner[ti] = (cid, role, word)

        for piece, (role, word) in chain_pieces.items():
            if piece in seen_piece_owner:
                ocid, orole, oword = seen_piece_owner[piece]
                violations.append(
                    {
                        "type": "normalized_piece",
                        "piece": piece,
                        "chain_a": f"{ocid}.{orole}={oword}",
                        "chain_b": f"{cid}.{role}={word}",
                    }
                )
            else:
                seen_piece_owner[piece] = (cid, role, word)

    return violations


def generate_pilot_chains(
    config: dict[str, Any],
    vocab_audit: dict[str, Any],
    tokenizer: Any,
    *,
    output_path: str | Path | None = None,
) -> list[ChainSpec]:
    """Generate deterministic Stage 0 Pilot chain specifications and optionally export JSON."""
    seed = int(config.get("seed", 42))
    slot_cfg = config.get("slot_selection", {})
    exclude_cognates = bool(slot_cfg.get("exclude_cognates", True))
    latin_only = bool(slot_cfg.get("latin_only", True))
    sim_threshold = float(slot_cfg.get("cognate_similarity_threshold", 0.78))
    cognate_langs = tuple(slot_cfg.get("cognate_languages", ("es", "pt", "fr", "de")))
    allow_t2_fallback = bool(slot_cfg.get("allow_t2_fallback", True))
    force_t2 = bool(slot_cfg.get("force_t2_for_semantic", False))
    enforce_global_disjoint = bool(slot_cfg.get("enforce_global_subword_disjointness", False))
    enforce_lex_hygiene = bool(slot_cfg.get("enforce_lexical_hygiene", False))
    exclude_ext_paths = list(slot_cfg.get("exclude_external_chains_paths", []) or [])

    def _norm_lev_dist(a: str, b: str) -> float:
        sa = strip_diacritics(a.lower())
        sb = strip_diacritics(b.lower())
        if not sa and not sb:
            return 0.0
        m, n = len(sa), len(sb)
        dp = list(range(n + 1))
        for i in range(1, m + 1):
            prev, dp[0] = dp[0], i
            for j in range(1, n + 1):
                cur = dp[j]
                cost = 0 if sa[i - 1] == sb[j - 1] else 1
                dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
                prev = cur
        return float(dp[n]) / float(max(m, n, 1))

    def _max_lcs_len(a: str, b: str) -> int:
        sa = strip_diacritics(a.lower())
        sb = strip_diacritics(b.lower())
        if not sa or not sb:
            return 0
        best = 0
        prev = [0] * (len(sb) + 1)
        for ch_a in sa:
            cur = [0] * (len(sb) + 1)
            for j, ch_b in enumerate(sb, start=1):
                if ch_a == ch_b:
                    cur[j] = prev[j - 1] + 1
                    if cur[j] > best:
                        best = cur[j]
            prev = cur
        return best

    def _passes_lex_hygiene(cand: str, ref_words: Sequence[str]) -> bool:
        if not enforce_lex_hygiene:
            return True
        for rw in ref_words:
            if not rw:
                continue
            if _norm_lev_dist(cand, rw) < 0.50:
                return False
            if _max_lcs_len(cand, rw) >= 3:
                return False
        return True

    chain_cfgs = config.get("chains", [])
    if not chain_cfgs:
        raise ValueError("Config contains no `chains` entries.")

    all_roots = [str(c["root"]) for c in chain_cfgs]

    # Prepare filtered non-cognate single-token pool (T1)
    raw_single_slots = vocab_audit.get("single_token_slots", [])
    clean_single_slots = _select_non_cognate_single_tokens(
        raw_single_slots,
        exclude_cognates=exclude_cognates,
        latin_only=latin_only,
        similarity_threshold=sim_threshold,
        cognate_languages=cognate_langs,
    )
    # Prepare filtered zero-overlap 2-token nonce pool (T2 / spelling fillers)
    raw_spelling_strings = [str(s["text"]) for s in vocab_audit.get("spelling_strings", [])]
    clean_t2_nonces = [
        str(w)
        for w in filter_zero_overlap_nonces(tokenizer, raw_spelling_strings, all_roots)
    ]

    used_words: set[str] = {r.lower() for r in all_roots}
    used_single_indices: set[int] = set()
    t2_cursor = 0

    # Global cross-chain subword tracker (enforced when `enforce_global_disjoint=True`)
    global_used_tids: set[int] = set()
    global_used_pieces: set[str] = set()
    global_used_words_for_spelling: list[str] = list(all_roots)
    for r in all_roots:
        r_ids, r_pcs = get_contextual_subwords(tokenizer, r, DEFAULT_PROBE_CONTEXTS[0])
        global_used_tids.update(r_ids)
        global_used_pieces.update(r_pcs)

    for ext_p in exclude_ext_paths:
        ext_path = Path(ext_p)
        if not ext_path.exists():
            raise FileNotFoundError(f"exclude_external_chains_paths missing: {ext_path}")
        ext_chains = json.loads(ext_path.read_text(encoding="utf-8"))
        for ec in ext_chains:
            for r_role in ("root", "w1", "wk", "wk_sibling", "endpoint", "endpoint_sibling", "filler"):
                w_ext = str(ec.get(r_role, ""))
                if not w_ext:
                    continue
                used_words.add(w_ext.lower())
                global_used_words_for_spelling.append(w_ext)
                e_ids = ec.get("hop_token_ids", {}).get(r_role)
                if e_ids:
                    for ti in e_ids:
                        global_used_tids.add(int(ti))
                        pc = normalize_subword_piece(tokenizer.decode([int(ti)]))
                        if pc:
                            global_used_pieces.add(pc)
                else:
                    e_ids2, e_pcs2 = get_contextual_subwords(tokenizer, w_ext, DEFAULT_PROBE_CONTEXTS[0])
                    global_used_tids.update(e_ids2)
                    global_used_pieces.update(e_pcs2)

    def _register_global_subwords(word: str, tids: Sequence[int]) -> None:
        global_used_tids.update(int(i) for i in tids)
        for ti in tids:
            pc = normalize_subword_piece(tokenizer.decode([int(ti)]))
            if pc:
                global_used_pieces.add(pc)
        global_used_words_for_spelling.append(word)

    def _prefix2(word: str) -> str:
        return strip_diacritics(word.lower())[:2]

    def _next_single_slot(
        chain_used_prefix2: set[str],
        lex_ref_words: Sequence[str] = (),
    ) -> str | None:
        for idx, slot in enumerate(clean_single_slots):
            if idx in used_single_indices:
                continue
            cand = str(slot["text"])
            if cand.lower() in used_words:
                used_single_indices.add(idx)
                continue
            p2 = _prefix2(cand)
            if p2 in chain_used_prefix2:
                continue
            if lex_ref_words and not _passes_lex_hygiene(cand, lex_ref_words):
                continue
            # Re-verify contextual 1-token fidelity on the active tokenizer
            span = extract_contextual_token_ids(
                tokenizer, cand, DEFAULT_PROBE_CONTEXTS[0][0], DEFAULT_PROBE_CONTEXTS[0][1]
            )
            if span is None or len(span) != 1:
                used_single_indices.add(idx)
                continue
            if not verify_single_token_in_contexts(tokenizer, span[0], cand, DEFAULT_PROBE_CONTEXTS):
                used_single_indices.add(idx)
                continue
            piece = normalize_subword_piece(tokenizer.decode([span[0]]))
            if enforce_global_disjoint and (
                span[0] in global_used_tids or piece in global_used_pieces
            ):
                used_single_indices.add(idx)
                continue
            used_single_indices.add(idx)
            used_words.add(cand.lower())
            chain_used_prefix2.add(p2)
            _register_global_subwords(cand, span)
            return cand
        return None

    def _next_t2_nonce(
        extra_forbidden: Sequence[str] = (),
        chain_used_prefix2: set[str] | None = None,
        lex_ref_words: Sequence[str] = (),
    ) -> str:
        nonlocal t2_cursor
        extra_pieces: set[str] = set()
        for fw in extra_forbidden:
            _, pieces = get_contextual_subwords(tokenizer, fw, DEFAULT_PROBE_CONTEXTS[0])
            extra_pieces.update(pieces)

        # Scan without losing skipped candidates that failed only chain_used_prefix2/extra_pieces
        for idx in range(len(clean_t2_nonces)):
            cand = clean_t2_nonces[(t2_cursor + idx) % len(clean_t2_nonces)]
            if cand.lower() in used_words:
                continue
            if latin_only and not is_latin_script_only(cand):
                continue
            p2 = _prefix2(cand)
            if chain_used_prefix2 is not None and p2 in chain_used_prefix2:
                continue
            if lex_ref_words and not _passes_lex_hygiene(cand, lex_ref_words):
                continue
            span = verify_multi_token_in_contexts(
                tokenizer, cand, exact_num_tokens=2, probe_contexts=DEFAULT_PROBE_CONTEXTS
            )
            if span is None:
                continue
            pieces = {normalize_subword_piece(tokenizer.decode([tid])) for tid in span}
            if len(pieces) < 2:
                continue
            if any(is_excluded_derivational_suffix(p) for p in pieces):
                continue
            if pieces & extra_pieces:
                continue
            if enforce_global_disjoint and (
                (set(span) & global_used_tids) or (pieces & global_used_pieces)
            ):
                continue
            used_words.add(cand.lower())
            if chain_used_prefix2 is not None:
                chain_used_prefix2.add(p2)
            _register_global_subwords(cand, span)
            t2_cursor = (t2_cursor + idx + 1) % max(len(clean_t2_nonces), 1)
            return cand
        raise RuntimeError("Exhausted zero-overlap T2 2-token nonce pool.")

    specs: list[ChainSpec] = []
    roles = ("w1", "wk", "wk_sibling", "endpoint", "endpoint_sibling", "filler")

    for chain_idx, c_cfg in enumerate(chain_cfgs):
        chain_id = str(c_cfg["chain_id"])
        link_family = str(c_cfg["link_family"])
        root = str(c_cfg["root"])

        if link_family not in ("taxonomic", "context", "spelling"):
            raise ValueError(f"Unsupported link_family {link_family!r} in {chain_id}")

        # Verify root is clean 1-token in context
        root_ids = _verify_hop_token_ids(tokenizer, root, expected_num_tokens=1)

        if link_family == "spelling":
            spell_forbidden = (
                [w for w in global_used_words_for_spelling if w.lower() != root.lower()]
                if enforce_global_disjoint
                else [r for r in all_roots if r != root]
            )
            primary = build_spelling_chain(
                tokenizer=tokenizer,
                root=root,
                num_hops=3,
                probe_contexts=DEFAULT_PROBE_CONTEXTS,
                forbidden_roots=spell_forbidden,
                exclude_english=True,
                seed=seed + chain_idx * 97,
            )
            w1, wk, endpoint = primary.hops[1], primary.hops[2], primary.hops[3]
            wk_sibling, endpoint_sibling = _build_spelling_sibling_branch(
                tokenizer,
                root=root,
                w1=w1,
                wk=wk,
                endpoint=endpoint,
                forbidden_roots=spell_forbidden,
                probe_contexts=DEFAULT_PROBE_CONTEXTS,
                seed=seed + chain_idx * 97,
            )
            for hw in (w1, wk, wk_sibling, endpoint, endpoint_sibling):
                used_words.add(hw.lower())
            filler = _next_t2_nonce(
                extra_forbidden=[root, w1, wk, wk_sibling, endpoint, endpoint_sibling]
            )
            tokenization_mode = "T1_spelling_2tok"
            assigned = {
                "w1": w1,
                "wk": wk,
                "wk_sibling": wk_sibling,
                "endpoint": endpoint,
                "endpoint_sibling": endpoint_sibling,
                "filler": filler,
            }
            hop_token_ids = {"root": root_ids}
            for role, word in assigned.items():
                tids = _verify_hop_token_ids(tokenizer, word, expected_num_tokens=2)
                for tid in tids:
                    piece = normalize_subword_piece(tokenizer.decode([tid]))
                    if piece != normalize_subword_piece(root) and is_excluded_derivational_suffix(piece):
                        raise RuntimeError(
                            f"Spelling hop {chain_id}.{role}={word!r} contains excluded English "
                            f"derivational suffix {piece!r}"
                        )
                hop_token_ids[role] = tids
                if role != "filler":
                    _register_global_subwords(word, tids)
        else:
            assigned = {}
            hop_token_ids = {"root": root_ids}
            used_t2 = False
            chain_used_prefix2: set[str] = {_prefix2(root)}
            lex_refs_base = [
                root,
                str(c_cfg["synthetic_fact"]["property_token"]),
                *[str(d) for d in c_cfg["synthetic_fact"].get("distractor_tokens", [])],
                *[str(p["property"]) for p in c_cfg.get("root_properties", [])],
            ]
            for role in roles:
                lex_refs = [*lex_refs_base, *assigned.values()]
                word = None if force_t2 else _next_single_slot(chain_used_prefix2, lex_ref_words=lex_refs)
                if word is not None:
                    assigned[role] = word
                    hop_token_ids[role] = _verify_hop_token_ids(
                        tokenizer, word, expected_num_tokens=1
                    )
                elif allow_t2_fallback:
                    used_t2 = True
                    word = _next_t2_nonce(
                        extra_forbidden=[root, *assigned.values()],
                        chain_used_prefix2=chain_used_prefix2,
                        lex_ref_words=lex_refs,
                    )
                    assigned[role] = word
                    hop_token_ids[role] = _verify_hop_token_ids(
                        tokenizer, word, expected_num_tokens=2
                    )
                else:
                    raise RuntimeError(
                        f"Insufficient non-cognate single-token slots for {chain_id}.{role} "
                        "and allow_t2_fallback=False."
                    )
            tokenization_mode = "T2_nonce_2tok" if used_t2 else "T1_single_token"

        # Enrich and verify 1-token root_properties & distractors
        enriched_props: list[dict[str, Any]] = []
        for p_cfg in c_cfg["root_properties"]:
            prop = str(p_cfg["property"])
            sib = str(p_cfg["sibling_distractor"])
            unrel = str(p_cfg["unrelated_distractor"])
            enriched_props.append(
                {
                    "property": prop,
                    "property_token_id": _verify_hop_token_ids(tokenizer, prop, 1)[0],
                    "sibling_distractor": sib,
                    "sibling_distractor_token_id": _verify_hop_token_ids(tokenizer, sib, 1)[0],
                    "unrelated_distractor": unrel,
                    "unrelated_distractor_token_id": _verify_hop_token_ids(tokenizer, unrel, 1)[0],
                }
            )

        # Enrich and verify 1-token synthetic_fact target + distractors
        sf_cfg = dict(c_cfg["synthetic_fact"])
        if config.get("shared_q1_predicate") or sf_cfg.get("shared_predicate_mode"):
            from rg.corpus_builder import Q1_SHARED_EVAL_CLOZE_TEMPLATES, Q1_SHARED_TRAIN_TEMPLATES

            sf_cfg["shared_predicate_mode"] = True
            sf_cfg.setdefault("train_templates", list(Q1_SHARED_TRAIN_TEMPLATES))
            sf_cfg.setdefault("eval_cloze_templates", list(Q1_SHARED_EVAL_CLOZE_TEMPLATES))
        sf_target = str(sf_cfg["property_token"])
        sf_distractors = [str(d) for d in sf_cfg["distractor_tokens"]]
        sf_cfg["property_token_id"] = _verify_hop_token_ids(tokenizer, sf_target, 1)[0]
        sf_cfg["distractor_token_ids"] = [
            _verify_hop_token_ids(tokenizer, d, 1)[0] for d in sf_distractors
        ]

        # Normalize & deduplicate scrub_blacklist (always includes root + properties + synthetic target)
        blacklist_set = {str(w).lower() for w in c_cfg.get("scrub_blacklist", [])}
        blacklist_set.add(root.lower())
        blacklist_set.add(sf_target.lower())
        for p in enriched_props:
            blacklist_set.add(p["property"].lower())
        scrub_blacklist = sorted(blacklist_set)

        specs.append(
            ChainSpec(
                chain_id=chain_id,
                link_family=link_family,
                root=root,
                w1=assigned["w1"],
                wk=assigned["wk"],
                wk_sibling=assigned["wk_sibling"],
                endpoint=assigned["endpoint"],
                endpoint_sibling=assigned["endpoint_sibling"],
                filler=assigned["filler"],
                root_properties=enriched_props,
                synthetic_fact=sf_cfg,
                scrub_blacklist=scrub_blacklist,
                tokenization_mode=tokenization_mode,
                hop_token_ids=hop_token_ids,
            )
        )

    if enforce_global_disjoint:
        violations = audit_cross_chain_subword_disjointness(specs, tokenizer)
        if violations:
            raise RuntimeError(
                f"Global cross-chain subword disjointness violated ({len(violations)} collisions): "
                f"{violations[:5]}"
            )

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps([s.to_dict() for s in specs], indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    return specs


def load_pilot_config(config_path: str | Path) -> dict[str, Any]:
    """Load YAML configuration for pilot chains & corpus building."""
    with Path(config_path).open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in {config_path}, got {type(data).__name__}")
    return data


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point to generate `artifacts/chains_pilot.json`."""
    parser = argparse.ArgumentParser(description="Generate Stage 0 Pilot chain specs.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/pilot_chains.yaml",
        help="Path to pilot chains YAML config.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output path (defaults to <output_dir>/chains_pilot.json).",
    )
    args = parser.parse_args(argv)

    cfg = load_pilot_config(args.config)
    vocab_audit_path = Path(cfg["vocab_audit_path"])
    vocab_audit = json.loads(vocab_audit_path.read_text(encoding="utf-8"))

    from transformers import AutoTokenizer

    load_kwargs: dict[str, Any] = {}
    if cfg.get("revision") is not None:
        load_kwargs["revision"] = cfg["revision"]
    try:
        tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"], local_files_only=True, **load_kwargs)
    except OSError:
        tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"], **load_kwargs)

    out_path = Path(args.output) if args.output else Path(cfg.get("output_dir", "artifacts")) / "chains_pilot.json"
    specs = generate_pilot_chains(cfg, vocab_audit, tokenizer, output_path=out_path)

    print(f"\nGenerated {len(specs)} pilot chains -> {out_path}")
    for s in specs:
        print(
            f"  {s.chain_id:<18} [{s.link_family:<9} | {s.tokenization_mode:<16}] "
            f"{s.root} -> {s.w1} -> {s.wk} -> {s.endpoint} "
            f"(sib: {s.wk_sibling} -> {s.endpoint_sibling}, filler: {s.filler})"
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
