"""Tokenizer Audit (`T1` Hybrid) for Recursive Generalization.

Supports:
- Primary model: `EleutherAI/pythia-160m` (`revision="step64000"`, GPT-NeoX BPE).
- Secondary model: `HuggingFaceTB/SmolLM2-360M` (LLaMA/GPT-2-style Byte-Level BPE).

IMPORTANT — LEADING-SPACE INVARIANT:
    For Byte-Level BPE models (Pythia-160M, SmolLM2-360M), every entry in
    `single_token_slots` corresponds to a leading-space (`Ġ`-prefixed) vocabulary
    token ID so that `" " + <TOK>` occupies exactly 1 token inside English prose.
    Consequently, ALL downstream training documents and evaluation/probe templates
    MUST place `<TOK>` after a leading space (NEVER at character index 0 of a
    string, e.g., use `"A <TOK> is ..."` or `"The <TOK> ..."` instead of
    `"<TOK> is ..."`). Violating this invariant will cause Byte-Level BPE to
    re-segment `<TOK>` into multiple subword tokens.

Hard Guardrails (per AGENTS.md / SPEC.md):
- NEVER call `tokenizer.add_tokens` or `model.resize_token_embeddings` (`T3` banned).
- Deterministic, seeded selection; CPU-runnable locally and exportable to Kaggle.
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import random
import re
import unicodedata
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch
import yaml

try:
    from wordfreq import top_n_list as _wordfreq_top_n_list
    from wordfreq import zipf_frequency as _wordfreq_zipf
except ImportError:  # pragma: no cover - optional graceful fallback
    _wordfreq_top_n_list = None
    _wordfreq_zipf = None


DEFAULT_PROBE_CONTEXTS: tuple[tuple[str, str], ...] = (
    ("The ", " is here."),
    ("A ", " was found."),
    ("I saw a ", "."),
    ("Every ", ", however, stayed."),
    ("A ", " is a kind of thing."),
)

# Compact built-in fallback English exclusion set (used even if `wordfreq` is absent,
# and supplemented by `wordfreq` when installed).
_FALLBACK_ENGLISH_WORDS: frozenset[str] = frozenset(
    {
        "the", "and", "that", "have", "for", "not", "with", "you", "this", "but",
        "his", "from", "they", "say", "her", "she", "will", "one", "all", "would",
        "there", "their", "what", "about", "which", "when", "make", "can", "like",
        "time", "just", "him", "know", "take", "into", "year", "your", "good",
        "some", "could", "them", "see", "other", "than", "then", "now", "look",
        "only", "come", "its", "over", "think", "also", "back", "after", "use",
        "two", "how", "our", "work", "first", "well", "way", "even", "new",
        "want", "because", "any", "these", "give", "day", "most", "table", "house",
        "water", "music", "stone", "river", "forest", "mountain", "ocean", "bridge",
        "violin", "glacier", "compass", "quorum", "fjord", "cello", "guitar",
        "piano", "flute", "drum", "harp", "bird", "wolf", "bear", "tree", "leaf",
        "book", "page", "word", "name", "kind", "type", "form", "part", "place",
        "thing", "world", "hand", "head", "mind", "heart", "light", "sound",
        "night", "morning", "winter", "summer", "spring", "autumn", "metal",
        "wood", "glass", "paper", "cloth", "steel", "iron", "gold", "silver",
        "amber", "ivory", "coral", "pearl", "quartz", "granite", "marble",
    }
)

# Common programming/markup identifiers that often occur in code-heavy BPE vocabs
# (like The Pile) and are NOT in natural-language dictionaries.
_CODE_AND_MARKUP_EXCLUSIONS: frozenset[str] = frozenset(
    {
        "printf", "sprintf", "fprintf", "snprintf", "println", "scanf", "sscanf",
        "malloc", "calloc", "realloc", "memcpy", "memmove", "memset", "memcmp",
        "strlen", "strcpy", "strncpy", "strcat", "strcmp", "strncmp", "strdup",
        "typedef", "struct", "nullptr", "sizeof", "typeof", "ifndef", "ifdef",
        "endif", "undef", "pragma", "extern", "inline", "static", "virtual",
        "override", "namespace", "template", "typename", "operator", "constexpr",
        "noexcept", "volatile", "register", "unsigned", "signed", "uint", "sint",
        "intptr", "uintptr", "size_t", "ptrdiff", "wchar", "stdout", "stderr",
        "stdin", "getenv", "setenv", "fopen", "fclose", "fread", "fwrite",
        "fseek", "ftell", "fflush", "ioctl", "fcntl", "errno", "mutex", "condvar",
        "pthread", "syscall", "mmap", "munmap", "mknod", "chmod", "chown",
        "mkdir", "rmdir", "unlink", "chdir", "getcwd", "fork", "execve",
        "async", "await", "elseif", "elif", "endif", "endforeach", "endwhile",
        "varchar", "nvarchar", "bigint", "smallint", "tinyint", "boolean",
        "datetime", "timestamp", "orderby", "groupby", "innerjoin", "leftjoin",
        "xmlns", "xlink", "tbody", "thead", "tfoot", "iframe", "doctype",
        "charset", "colspan", "rowspan", "href", "onclick", "onchange", "onload",
        "onsubmit", "onkeydown", "onkeyup", "rgba", "hsla", "http", "https",
        "html", "xhtml", "json", "jsonl", "yaml", "toml", "utf8", "utf16",
        "ascii", "regex", "regexp", "tuple", "dict", "enum", "bool", "char",
        "void", "null", "true", "false", "self", "this", "super", "lambda",
        "yield", "throw", "catch", "finally", "switch", "break", "continue",
        "default", "public", "private", "protected", "const", "return", "import",
        "export", "module", "require", "include", "define", "assert", "kwargs",
        "args", "init", "repr", "iter", "next", "getattr", "setattr", "hasattr",
        "isinstance", "issubclass", "classmethod", "staticmethod", "property",
        "dataclass", "ndarray", "tensor", "dtype", "autograd", "softmax",
        "relu", "gelu", "swiglu", "matmul", "conv2d", "linear", "dropout",
        "adamw", "sgd", "cuda", "cudnn", "nccl", "triton", "onnx", "protobuf",
        "grpc", "graphql", "oauth", "jwt", "cors", "csrf", "xss", "sql", "nosql",
        "redis", "mongo", "postgres", "sqlite", "mysql", "nginx", "apache",
        "docker", "kubectl", "helm", "terraform", "ansible", "jenkins", "github",
        "gitlab", "bitbucket", "webpack", "babel", "eslint", "prettier", "pytest",
        "numpy", "scipy", "pandas", "sklearn", "pytorch", "tensorflow", "keras",
        "django", "flask", "fastapi", "uvicorn", "gunicorn", "celery", "pytest",
        "localhost", "favicon", "sitemap", "robots", "htaccess", "readme",
        "changelog", "makefile", "dockerfile", "gitignore", "pyproject",
        "vtable", "lval", "rval", "xlat", "bzip", "gzip", "zlib", "lzma",
        "sha256", "sha512", "md5", "crc32", "base64", "uuid", "guid",
        "argv", "argc", "envp", "pid_t", "uid_t", "gid_t", "off_t", "sockaddr",
        "in_addr", "uint8", "uint16", "uint32", "uint64", "int8", "int16",
        "int32", "int64", "float32", "float64", "bfloat16", "fp16", "bf16",
        "param", "params", "config", "configs", "utils", "helper", "helpers",
        "impl", "iface", "proto", "spec", "specs", "repo", "repos", "wiki",
        "blog", "vlog", "auth", "authn", "authz", "admin", "sudo", "chmod",
        "grep", "awk", "sed", "curl", "wget", "ssh", "scp", "rsync", "tmux",
        "vim", "nvim", "emacs", "nano", "bash", "zsh", "fish", "pwsh",
        "msgid", "msgstr", "javax", "jhep", "qstring", "oncreate", "initwith",
        "findviewbyid", "assertequals", "errnoerr",
        "torchvision", "deepcopy", "hashlib", "tokenizer", "setuptools",
        "itertools", "functools", "sqlalchemy", "pathlib", "pylint", "ctypes",
        "asyncio", "tqdm", "urllib", "shutil", "unittest", "argparse",
        "defaultdict", "timedelta", "pprint", "tempfile", "xrange", "jsonify",
        "queryset", "noqa", "metavar", "nargs", "rospy", "fontsize", "pulumi",
        "pvproperty", "transistorsum", "firstsum", "lastsum", "outfile",
        "iprot", "oprot", "decarbon",
    }
)

# Pronounceable non-English syllable inventory for deterministic 2-token nonce generation.
_SYLLABLES: tuple[str, ...] = (
    "zav", "meb", "vok", "lun", "rek", "tal", "dor", "fen", "gip", "hak",
    "jol", "kiv", "nar", "pel", "qor", "suv", "tov", "wex", "yul", "zib",
    "bex", "cal", "duv", "fom", "gar", "hev", "jex", "kor", "lav", "miv",
    "nol", "pav", "quv", "rif", "sol", "tev", "vun", "wob", "xal", "yor",
    "zul", "bik", "cuv", "dax", "fep", "gul", "hox", "jiv", "kel", "lum",
    "mox", "niv", "puk", "qel", "rov", "sif", "tuk", "vex", "wul", "xev",
    "yav", "zox", "bor", "cev", "dul", "fiv", "gex", "huv", "jok", "kax",
    "lev", "mub", "nox", "piz", "qiv", "rul", "sev", "tox", "vab", "wim",
)


@dataclass(frozen=True)
class SingleTokenSlot:
    """Single-token vocabulary slot matching SPEC.md Section 6."""

    id: int
    text: str
    pile_count: int
    base_act_norm: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": int(self.id),
            "text": str(self.text),
            "pile_count": int(self.pile_count),
            "base_act_norm": float(self.base_act_norm),
        }


@dataclass(frozen=True)
class SpellingStringEntry:
    """Length-controlled multi-token invented string for spelling/nonce chains."""

    text: str
    token_ids: list[int]
    subwords: list[str]
    num_tokens: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "token_ids": [int(i) for i in self.token_ids],
            "subwords": list(self.subwords),
            "num_tokens": int(self.num_tokens),
        }


@dataclass(frozen=True)
class SpellingChainResult:
    """A constructed spelling/morphological chain with overlap verification metadata."""

    root: str
    hops: list[str]
    hop_token_ids: list[list[int]]
    hop_subwords: list[list[str]]
    adjacent_overlaps: list[list[str]]
    non_adjacent_overlaps: dict[str, list[str]]
    is_valid: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Common English derivational suffixes that carry strong pre-existing grammatical/semantic
# features in mid-training BPE vocabularies (e.g., `iful` caused hop-3 drift in V1 pilot).
ENGLISH_DERIVATIONAL_SUFFIXES: frozenset[str] = frozenset(
    {
        "iful",
        "ful",
        "able",
        "ible",
        "tion",
        "sion",
        "ment",
        "ness",
        "ing",
        "ous",
        "ive",
        "less",
        "ship",
        "hood",
        "ward",
        "wise",
        "ize",
        "ise",
        "ify",
        "ity",
        "ist",
        "ism",
        "raint",
        "tial",
        "cial",
    }
)

_DERIVATIONAL_ENDING_TAILS: tuple[str, ...] = (
    "iful",
    "able",
    "ible",
    "tion",
    "sion",
    "ment",
    "ness",
    "less",
    "ship",
    "hood",
    "raint",
    "tial",
    "cial",
)


def is_excluded_derivational_suffix(piece: str) -> bool:
    """Return True if a normalized subword piece is an excluded English derivational suffix."""
    low = normalize_subword_piece(piece)
    if not low:
        return True
    if low in ENGLISH_DERIVATIONAL_SUFFIXES:
        return True
    if len(low) >= 4 and low.endswith(_DERIVATIONAL_ENDING_TAILS):
        return True
    return False


def derive_model_slug(model_id: str) -> str:
    """Convert a HuggingFace model_id into a clean filesystem-safe slug."""
    tail = model_id.rstrip("/").split("/")[-1].lower()
    return re.sub(r"[^a-z0-9._-]+", "-", tail).strip("-")


def normalize_subword_piece(piece: str) -> str:
    """Normalize a decoded BPE piece by stripping leading space/BPE markers and lowercasing."""
    return piece.lstrip(" \u0120\u2581").lower()


def _contains_control_or_bad_chars(text: str) -> bool:
    if not text or not text.strip():
        return True
    if "\ufffd" in text:
        return True
    for ch in text:
        if ch in ("\n", "\r", "\t"):
            return True
        cat = unicodedata.category(ch)
        if cat.startswith("C"):
            return True
    return False


def is_latin_script_only(text: str) -> bool:
    """Return True iff `text` is non-empty and every character is a Latin-script letter."""
    if not text:
        return False
    for ch in text:
        cat = unicodedata.category(ch)
        if cat not in ("Ll", "Lu"):
            return False
        name = unicodedata.name(ch, "")
        if "LATIN" not in name:
            return False
    return True


def _is_clean_latin_word(word: str, min_chars: int, max_chars: int, ascii_lowercase_only: bool) -> bool:
    if not (min_chars <= len(word) <= max_chars):
        return False
    if _contains_control_or_bad_chars(word):
        return False
    if ascii_lowercase_only:
        return bool(re.fullmatch(r"[a-z]+", word))
    # Clean Latin letters only (ASCII or Latin-1/Extended letters, no digits/symbols/combining marks).
    return is_latin_script_only(word)


@lru_cache(maxsize=4)
def _get_sorted_english_wordlist(top_n: int) -> tuple[str, ...]:
    """Return a sorted tuple of lowercase alphabetic English words for fast prefix checks."""
    if _wordfreq_top_n_list is None:
        return tuple(sorted(_FALLBACK_ENGLISH_WORDS))
    return tuple(sorted(w for w in _wordfreq_top_n_list("en", top_n) if w.isalpha()))


def is_english_word_prefix(word: str, top_n: int = 150000) -> bool:
    """Return True if `word` is a prefix of a known English word (e.g., `vascul` -> `vascular`).

    Prevents truncated English BPE stems (`vascul`, `placent`, `astronom`, `neurotrans`)
    from leaking pretraining semantics into `single_token_slots`.
    """
    low = word.lower().strip()
    if len(low) < 3 or not low.isascii() or not low.isalpha():
        return False
    words = _get_sorted_english_wordlist(top_n)
    idx = bisect.bisect_left(words, low)
    return idx < len(words) and words[idx].startswith(low)


def _has_mojibake(word: str) -> bool:
    """Reject common UTF-8-decoded-as-Latin-1 mojibake tokens (e.g., `pÃ`, `fÃ`)."""
    return any(ch in word for ch in ("\u00c3", "\u00c2", "\u00e2"))


def is_english_word(
    word: str,
    zipf_threshold: float = 0.0,
    extra_excluded_words: Iterable[str] | None = None,
    exclude_code_keywords: bool = True,
) -> bool:
    """Return True if `word` (or a simple English inflection of it) is a known English word.

    Uses `wordfreq.zipf_frequency(..., "en")` when installed (covering >300k English
    words including rare ones like "quorum" and "fjord"), supplemented by a built-in
    fallback English set and optional code/markup keyword exclusions.
    """
    low = word.lower().strip()
    if not low:
        return True

    if low in _FALLBACK_ENGLISH_WORDS:
        return True
    if exclude_code_keywords and low in _CODE_AND_MARKUP_EXCLUSIONS:
        return True
    if extra_excluded_words is not None and low in extra_excluded_words:
        return True

    candidates = [low]
    # Simple English morphological inflection stems so plurals/past/gerunds are also caught.
    if len(low) >= 4 and low.endswith("s"):
        candidates.append(low[:-1])
    if len(low) >= 5 and low.endswith(("es", "ed", "er", "ly")):
        candidates.append(low[:-2])
    if len(low) >= 6 and low.endswith(("ing", "ies", "ied", "ers")):
        candidates.append(low[:-3])
        if low.endswith(("ies", "ied")):
            candidates.append(low[:-3] + "y")

    for cand in candidates:
        if cand in _FALLBACK_ENGLISH_WORDS:
            return True
        if exclude_code_keywords and cand in _CODE_AND_MARKUP_EXCLUSIONS:
            return True
        if extra_excluded_words is not None and cand in extra_excluded_words:
            return True
        if _wordfreq_zipf is not None and _wordfreq_zipf(cand, "en") > zipf_threshold:
            return True

    return False


def extract_contextual_token_ids(
    tokenizer: Any,
    word: str,
    prefix: str,
    suffix: str,
) -> list[int] | None:
    """Extract the exact token IDs corresponding to `" " + word` inside `prefix + word + suffix`.

    Requires `prefix` to end with a single space `" "` (matching the Leading-Space
    Invariant) and verifies that:
    1. `prefix.rstrip(" ")` tokenizes identically at the start of the full sentence.
    2. `suffix` tokenizes identically at the end of the full sentence.
    3. Decoding the full token sequence round-trips back to `prefix + word + suffix`
       without loss or corruption.

    Returns the middle token ID span if no boundary merge occurred, else `None`.
    """
    if not prefix.endswith(" "):
        raise ValueError(
            f"Context prefix must end with a trailing space to enforce the leading-space invariant; got {prefix!r}"
        )
    if not word or _contains_control_or_bad_chars(word):
        return None

    prefix_core = prefix[:-1]
    prefix_ids = tokenizer.encode(prefix_core, add_special_tokens=False) if prefix_core else []
    suffix_ids = tokenizer.encode(suffix, add_special_tokens=False) if suffix else []

    full_text = f"{prefix}{word}{suffix}"
    full_ids = tokenizer.encode(full_text, add_special_tokens=False)

    if len(full_ids) <= len(prefix_ids) + len(suffix_ids):
        return None
    if prefix_ids and full_ids[: len(prefix_ids)] != prefix_ids:
        return None
    if suffix_ids and full_ids[len(full_ids) - len(suffix_ids) :] != suffix_ids:
        return None

    # Verify exact text round-trip for the full sentence.
    if tokenizer.decode(full_ids) != full_text:
        return None

    end_idx = len(full_ids) - len(suffix_ids) if suffix_ids else len(full_ids)
    return list(full_ids[len(prefix_ids) : end_idx])


def verify_single_token_in_contexts(
    tokenizer: Any,
    token_id: int,
    word: str,
    probe_contexts: Sequence[tuple[str, str]] = DEFAULT_PROBE_CONTEXTS,
) -> bool:
    """Verify exact 1-token round-trip fidelity for `(token_id, word)` across all contexts.

    Leading-Space Invariant:
        Checks that `" " + word` encodes to `[token_id]` standalone AND inside every
        `(prefix, suffix)` sentence context without merging with leading spaces,
        preceding words, or trailing spaces/punctuation.
    """
    vocab_len = len(tokenizer)
    if not (0 <= token_id < vocab_len):
        return False

    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
    if token_id in special_ids:
        return False

    raw = tokenizer.decode([token_id])
    if _contains_control_or_bad_chars(raw):
        return False
    if raw.lstrip(" ") != word:
        return False

    standalone_ids = tokenizer.encode(f" {word}", add_special_tokens=False)
    if standalone_ids != [token_id]:
        return False

    for prefix, suffix in probe_contexts:
        span = extract_contextual_token_ids(tokenizer, word, prefix, suffix)
        if span != [token_id]:
            return False

    return True


def verify_multi_token_in_contexts(
    tokenizer: Any,
    word: str,
    exact_num_tokens: int = 2,
    probe_contexts: Sequence[tuple[str, str]] = DEFAULT_PROBE_CONTEXTS,
) -> list[int] | None:
    """Verify `word` encodes to the exact same `exact_num_tokens` IDs in every probe context.

    Returns the invariant token ID list if valid across all contexts, else `None`.
    """
    if not word or _contains_control_or_bad_chars(word):
        return None

    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
    expected_span: list[int] | None = None

    for prefix, suffix in probe_contexts:
        span = extract_contextual_token_ids(tokenizer, word, prefix, suffix)
        if span is None or len(span) != exact_num_tokens:
            return None
        if any(tid in special_ids for tid in span):
            return None
        for tid in span:
            if _contains_control_or_bad_chars(tokenizer.decode([tid])):
                return None
        if expected_span is None:
            expected_span = span
        elif span != expected_span:
            return None

    if expected_span is None:
        return None

    # Confirm standalone leading-space consistency as well.
    if tokenizer.encode(f" {word}", add_special_tokens=False) != expected_span:
        return None

    return expected_span


def _get_mlp_down_projections(model: torch.nn.Module) -> list[torch.nn.Module]:
    """Return MLP down-projection modules across GPT-NeoX (Pythia) and Llama (SmolLM2)."""
    # GPT-NeoX (EleutherAI/pythia-160m & dummy GPTNeoXForCausalLM)
    gpt_neox = getattr(model, "gpt_neox", None)
    if gpt_neox is not None and hasattr(gpt_neox, "layers"):
        projs = []
        for layer in gpt_neox.layers:
            mlp = getattr(layer, "mlp", None)
            if mlp is not None and hasattr(mlp, "dense_4h_to_h"):
                projs.append(mlp.dense_4h_to_h)
        if projs:
            return projs

    # Llama / SmolLM2 (HuggingFaceTB/SmolLM2-360M)
    backbone = getattr(model, "model", None)
    if backbone is not None and hasattr(backbone, "layers"):
        projs = []
        for layer in backbone.layers:
            mlp = getattr(layer, "mlp", None)
            if mlp is not None and hasattr(mlp, "down_proj"):
                projs.append(mlp.down_proj)
        if projs:
            return projs

    raise ValueError(
        f"Unsupported model architecture for MLP activation hooks: {type(model).__name__}. "
        "Expected GPTNeoX (mlp.dense_4h_to_h) or Llama/SmolLM2 (mlp.down_proj)."
    )


@torch.no_grad()
def compute_base_act_norms(
    model: torch.nn.Module,
    tokenizer: Any,
    candidates: Sequence[tuple[int, str]],
    probe_context: tuple[str, str] = ("The ", " is here."),
    batch_size: int = 32,
    device: str = "cpu",
) -> dict[int, float]:
    """Compute mean across-layer L2 norm of post-activation MLP neurons at `<TOK>`.

    Hooks the input to `dense_4h_to_h` (GPT-NeoX post-GELU) or `down_proj`
    (Llama/SmolLM2 post-SwiGLU). Because every candidate is verified to occupy
    exact 1 token inside `probe_context`, all prompts in a batch share identical
    sequence length and target position (no padding required).
    """
    if not candidates:
        return {}

    prefix, suffix = probe_context
    if not prefix.endswith(" "):
        raise ValueError(f"probe_context prefix must end with a space, got {prefix!r}")

    prefix_ids = tokenizer.encode(prefix[:-1], add_special_tokens=False) if prefix[:-1] else []
    suffix_ids = tokenizer.encode(suffix, add_special_tokens=False) if suffix else []
    tok_pos = len(prefix_ids)

    down_projs = _get_mlp_down_projections(model)
    model.eval()
    target_device = torch.device(device)
    model.to(target_device)

    norms_by_id: dict[int, float] = {}
    layer_norms: list[torch.Tensor] = []

    def _make_hook():
        def _pre_hook(_module: torch.nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
            act = inputs[0]  # [B, T, intermediate_size]
            vec = act[:, tok_pos, :].detach().float()
            layer_norms.append(torch.linalg.vector_norm(vec, ord=2, dim=-1).cpu())

        return _pre_hook

    handles = [proj.register_forward_pre_hook(_make_hook()) for proj in down_projs]
    try:
        for start in range(0, len(candidates), batch_size):
            batch = candidates[start : start + batch_size]
            batch_ids = [prefix_ids + [tid] + suffix_ids for tid, _word in batch]
            input_ids = torch.tensor(batch_ids, dtype=torch.long, device=target_device)

            layer_norms.clear()
            model(input_ids=input_ids, use_cache=False)

            stacked = torch.stack(layer_norms, dim=0)  # [num_layers, B]
            mean_norm = stacked.mean(dim=0)  # [B]
            for idx, (tid, _word) in enumerate(batch):
                val = float(mean_norm[idx].item())
                norms_by_id[tid] = val if math.isfinite(val) else 0.0
    finally:
        for h in handles:
            h.remove()

    return norms_by_id


def count_tokens_in_pile_sample(
    tokenizer: Any,
    candidate_ids: set[int],
    dataset_name: str = "monology/pile-uncopyrighted",
    max_docs: int = 0,
) -> dict[int, int]:
    """Stream up to `max_docs` Pile documents and tally occurrences of `candidate_ids`.

    When `max_docs <= 0`, skips streaming and returns 0 for every candidate ID so
    local offline audits remain fast and deterministic.
    """
    counts = {tid: 0 for tid in candidate_ids}
    if max_docs <= 0 or not candidate_ids:
        return counts

    from datasets import load_dataset  # lazy import so core package works without `datasets`

    stream = load_dataset(dataset_name, split="train", streaming=True)
    for doc_idx, row in enumerate(stream):
        if doc_idx >= max_docs:
            break
        text = row.get("text", "")
        if not text:
            continue
        for tid in tokenizer.encode(text, add_special_tokens=False):
            if tid in counts:
                counts[tid] += 1

    return counts


def audit_single_token_slots(
    tokenizer: Any,
    model: torch.nn.Module | None = None,
    *,
    target_count: int = 250,
    min_required: int = 200,
    min_chars: int = 4,
    max_chars: int = 14,
    exclude_english: bool = True,
    english_zipf_threshold: float = 0.0,
    allow_rare_latin_fallback: bool = True,
    latin_only: bool = True,
    probe_contexts: Sequence[tuple[str, str]] = DEFAULT_PROBE_CONTEXTS,
    pile_dataset: str = "monology/pile-uncopyrighted",
    pile_sample_docs: int = 0,
    act_eval_pool_size: int = 600,
    batch_size: int = 32,
    device: str = "cpu",
    extra_excluded_words: Iterable[str] | None = None,
) -> list[SingleTokenSlot]:
    """Identify >= `min_required` ultra-rare, non-English 1-token vocabulary slots.

    Candidate selection tiers (strictly prioritized in order):
      - Tier 0 (primary): leading-space pure lowercase ASCII (`^[a-z]{min_chars,max_chars}$`
        or 3-char fallback), NOT an English word AND NOT a prefix of any top-150k English word
        (eliminates truncated English stems like `vascul`, `astronom`, `neurotrans`).
      - Tier 1 (clean non-English Latin): leading-space non-ASCII Latin-script alphabetic tokens
        (`len >= 3`, no mojibake), NOT an English word.
      - Tier 2 (non-common-English-prefix ASCII): leading-space pure lowercase ASCII tokens
        NOT in the English dictionary and NOT a prefix of any top-50k English word.
      - Tier 3 (rare Unicode/Latin fallback, only if Tiers 0-2 < `target_count` and
        `allow_rare_latin_fallback=True`): clean non-English alphabetic Unicode tokens
        (`len >= 2`, no mojibake) followed by remaining non-English Latin tokens.

    Candidates are pre-ranked by `(tier, -token_id)` (higher BPE token IDs are learned
    latest and are rarest in pretraining), scored on the top `act_eval_pool_size`
    candidates for `pile_count` and `base_act_norm`, and finally sorted by
    `(tier, pile_count, base_act_norm, -token_id)`.
    """
    vocab_len = len(tokenizer)
    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
    excluded_set = {w.lower() for w in (extra_excluded_words or [])}

    tier_buckets: dict[int, list[tuple[int, str]]] = {0: [], 1: [], 2: [], 3: [], 4: []}
    seen_texts_lower: set[str] = set()
    seen_ids: set[int] = set()
    eval_limit = max(target_count, act_eval_pool_size)

    # Iterate highest token IDs first so rarer BPE merges win text deduplication.
    # Because eval_pool takes the top `eval_limit` entries prioritized by (tier, -tid),
    # once Tier 0 alone reaches `eval_limit` no lower-ID or fallback token can enter eval_pool.
    for tid in range(vocab_len - 1, -1, -1):
        if len(tier_buckets[0]) >= eval_limit:
            break
        if tid in special_ids or tid in seen_ids:
            continue

        raw = tokenizer.decode([tid])
        if _contains_control_or_bad_chars(raw):
            continue
        if not raw.startswith(" "):
            continue

        word = raw[1:]
        if not word or " " in word or _has_mojibake(word):
            continue

        low = word.lower()
        if low in seen_texts_lower:
            continue

        if exclude_english and is_english_word(
            word,
            zipf_threshold=english_zipf_threshold,
            extra_excluded_words=excluded_set,
        ):
            continue

        tier: int | None = None
        if _is_clean_latin_word(word, min_chars, max_chars, ascii_lowercase_only=True):
            if not exclude_english or not is_english_word_prefix(word, top_n=150000):
                tier = 0
            elif allow_rare_latin_fallback and not is_english_word_prefix(word, top_n=50000):
                tier = 2
            elif allow_rare_latin_fallback:
                tier = 4
        elif (
            allow_rare_latin_fallback
            and min_chars > 3
            and _is_clean_latin_word(word, 3, 3, ascii_lowercase_only=True)
            and (not exclude_english or not is_english_word_prefix(word, top_n=150000))
        ):
            tier = 0
        elif (
            allow_rare_latin_fallback
            and not word.isascii()
            and _is_clean_latin_word(word, 3, max_chars, ascii_lowercase_only=False)
        ):
            tier = 1
        elif (
            not latin_only
            and allow_rare_latin_fallback
            and not word.isascii()
            and 2 <= len(word) <= max_chars
            and word.isalpha()
            and all(unicodedata.category(ch) in ("Ll", "Lu") for ch in word)
        ):
            tier = 3

        if tier is None:
            continue

        if not verify_single_token_in_contexts(tokenizer, tid, word, probe_contexts):
            continue

        seen_ids.add(tid)
        seen_texts_lower.add(low)
        tier_buckets[tier].append((tid, word))

    # Assemble ranked pool strictly prioritizing Tiers 0 -> 1 -> 2 -> 3 -> 4.
    # Within each tier, entries are already ordered by descending token_id (rarest first).
    ranked_pool: list[tuple[int, int, str]] = []  # (tier, tid, word)
    for tier in (0, 1, 2, 3, 4):
        for tid, word in tier_buckets[tier]:
            ranked_pool.append((tier, tid, word))

    if len(ranked_pool) < min_required:
        raise RuntimeError(
            f"Found only {len(ranked_pool)} valid single-token slots, fewer than "
            f"min_required={min_required}."
        )

    eval_pool = ranked_pool[:eval_limit]
    eval_pairs = [(tid, word) for _tier, tid, word in eval_pool]

    pile_counts = count_tokens_in_pile_sample(
        tokenizer,
        candidate_ids={tid for tid, _w in eval_pairs},
        dataset_name=pile_dataset,
        max_docs=pile_sample_docs,
    )

    if model is not None:
        act_norms = compute_base_act_norms(
            model=model,
            tokenizer=tokenizer,
            candidates=eval_pairs,
            probe_context=probe_contexts[0],
            batch_size=batch_size,
            device=device,
        )
    else:
        act_norms = {tid: 0.0 for tid, _w in eval_pairs}

    scored: list[tuple[tuple[int, int, float, int], SingleTokenSlot]] = []
    for tier, tid, word in eval_pool:
        p_count = int(pile_counts.get(tid, 0))
        a_norm = float(act_norms.get(tid, 0.0))
        slot = SingleTokenSlot(
            id=tid,
            text=word,
            pile_count=p_count,
            base_act_norm=round(a_norm, 6),
        )
        sort_key = (tier, p_count, a_norm, -tid)
        scored.append((sort_key, slot))

    scored.sort(key=lambda item: item[0])
    return [slot for _key, slot in scored[:target_count]]


def get_word_subword_signature(
    tokenizer: Any,
    word: str,
    probe_context: tuple[str, str] = ("The ", " is here."),
) -> tuple[set[int], set[str]]:
    """Return `(token_ids, normalized_subword_pieces)` for `word` under the leading-space invariant.

    Uses the contextual mid-sentence token span (e.g., `"The <word> is here."`) and
    the standalone leading-space encoding (`" " + word`), avoiding unspaced index-0
    character fallback fragmentation on Byte-Level BPE tokenizers.
    """
    token_ids: set[int] = set()
    pieces: set[str] = set()

    variants = [
        extract_contextual_token_ids(tokenizer, word, probe_context[0], probe_context[1]),
        tokenizer.encode(f" {word}", add_special_tokens=False),
    ]
    for ids in variants:
        if not ids:
            continue
        for tid in ids:
            token_ids.add(int(tid))
            norm = normalize_subword_piece(tokenizer.decode([tid]))
            if norm:
                pieces.add(norm)

    return token_ids, pieces


def get_contextual_subwords(
    tokenizer: Any,
    word: str,
    probe_context: tuple[str, str] = ("The ", " is here."),
) -> tuple[list[int], list[str]]:
    """Return `(token_ids, normalized_pieces)` for `word` inside `probe_context`."""
    span = extract_contextual_token_ids(tokenizer, word, probe_context[0], probe_context[1])
    if span is None:
        span = tokenizer.encode(f" {word}", add_special_tokens=False)
    pieces = [normalize_subword_piece(tokenizer.decode([tid])) for tid in span]
    return list(span), pieces


def has_subword_overlap(
    tokenizer: Any,
    candidate_word: str,
    root_words: Sequence[str],
    probe_context: tuple[str, str] = ("The ", " is here."),
) -> bool:
    """Return True if `candidate_word` shares any BPE token ID or normalized subword with `root_words`."""
    cand_ids, cand_pieces = get_word_subword_signature(tokenizer, candidate_word, probe_context)
    for root in root_words:
        root_ids, root_pieces = get_word_subword_signature(tokenizer, root, probe_context)
        if (cand_ids & root_ids) or (cand_pieces & root_pieces):
            return True
    return False


def filter_zero_overlap_nonces(
    tokenizer: Any,
    candidates: Sequence[str | SpellingStringEntry],
    root_words: Sequence[str],
    probe_context: tuple[str, str] = ("The ", " is here."),
) -> list[str | SpellingStringEntry]:
    """Filter `candidates` to keep only items with zero BPE subword overlap with `root_words`."""
    forbidden_ids: set[int] = set()
    forbidden_pieces: set[str] = set()
    for root in root_words:
        r_ids, r_pieces = get_word_subword_signature(tokenizer, root, probe_context)
        forbidden_ids.update(r_ids)
        forbidden_pieces.update(r_pieces)

    kept: list[str | SpellingStringEntry] = []
    for item in candidates:
        word = item.text if isinstance(item, SpellingStringEntry) else str(item)
        c_ids, c_pieces = get_word_subword_signature(tokenizer, word, probe_context)
        if not (c_ids & forbidden_ids) and not (c_pieces & forbidden_pieces):
            kept.append(item)
    return kept


def verify_zero_subword_overlap(
    tokenizer: Any,
    candidates: Sequence[str | SpellingStringEntry],
    root_words: Sequence[str],
    probe_context: tuple[str, str] = ("The ", " is here."),
) -> tuple[bool, list[dict[str, Any]]]:
    """Verify zero BPE token-ID and normalized-subword overlap between `candidates` and `root_words`."""
    root_sigs = {
        root: get_word_subword_signature(tokenizer, root, probe_context)
        for root in root_words
    }
    violations: list[dict[str, Any]] = []
    for item in candidates:
        word = item.text if isinstance(item, SpellingStringEntry) else str(item)
        c_ids, c_pieces = get_word_subword_signature(tokenizer, word, probe_context)
        for root, (r_ids, r_pieces) in root_sigs.items():
            shared_ids = sorted(c_ids & r_ids)
            shared_pieces = sorted(c_pieces & r_pieces)
            if shared_ids or shared_pieces:
                violations.append(
                    {
                        "candidate": word,
                        "root": root,
                        "shared_token_ids": shared_ids,
                        "shared_pieces": shared_pieces,
                    }
                )
    return len(violations) == 0, violations


def _collect_neutral_subword_pools(
    tokenizer: Any,
    *,
    min_piece_len: int = 2,
    max_piece_len: int = 5,
    exclude_english: bool = True,
    english_zipf_threshold: float = 0.0,
    forbidden_pieces: set[str] | None = None,
) -> tuple[list[tuple[int, str]], list[tuple[int, str]]]:
    """Collect neutral non-English prefix (leading-space) and suffix (no-space) BPE tokens."""
    vocab_len = len(tokenizer)
    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
    forbid = {p.lower() for p in (forbidden_pieces or set())}

    prefixes: list[tuple[int, str]] = []
    suffixes: list[tuple[int, str]] = []
    seen_pre: set[str] = set()
    seen_suf: set[str] = set()

    for tid in range(vocab_len - 1, -1, -1):
        if tid in special_ids:
            continue
        raw = tokenizer.decode([tid])
        if _contains_control_or_bad_chars(raw):
            continue

        if raw.startswith(" "):
            piece = raw[1:]
            if not re.fullmatch(r"[a-z]+", piece):
                continue
            if not (min_piece_len <= len(piece) <= max_piece_len):
                continue
            if piece in seen_pre or piece in forbid:
                continue
            if is_excluded_derivational_suffix(piece):
                continue
            if exclude_english and is_english_word(piece, zipf_threshold=english_zipf_threshold):
                continue
            seen_pre.add(piece)
            prefixes.append((tid, piece))
        else:
            piece = raw
            if not re.fullmatch(r"[a-z]+", piece):
                continue
            if not (min_piece_len <= len(piece) <= max_piece_len):
                continue
            if piece in seen_suf or piece in forbid:
                continue
            if is_excluded_derivational_suffix(piece):
                continue
            if exclude_english and is_english_word(piece, zipf_threshold=english_zipf_threshold):
                continue
            seen_suf.add(piece)
            suffixes.append((tid, piece))

    return prefixes, suffixes


def generate_spelling_strings(
    tokenizer: Any,
    *,
    target_count: int = 150,
    min_required: int = 100,
    exact_num_tokens: int = 2,
    min_chars: int = 6,
    max_chars: int = 10,
    exclude_english: bool = True,
    english_zipf_threshold: float = 0.0,
    exclusion_roots: Sequence[str] = (),
    probe_contexts: Sequence[tuple[str, str]] = DEFAULT_PROBE_CONTEXTS,
    disjoint_subwords: bool = False,
    seed: int = 42,
) -> list[SpellingStringEntry]:
    """Generate >= `min_required` length-controlled exact-`exact_num_tokens` invented strings.

    Stage 1 synthesizes pronounceable 2-syllable nonce strings deterministically.
    Stage 2 (vocab-guided composition fallback) pairs neutral leading-space prefix
    and no-space suffix BPE tokens if Stage 1 yields fewer than `target_count`.
    When `disjoint_subwords=True`, every emitted nonce is guaranteed to share ZERO
    BPE token IDs and ZERO normalized subword pieces with every other emitted nonce.
    """
    rng = random.Random(seed)
    forbidden_ids: set[int] = set()
    forbidden_pieces: set[str] = set()
    for root in exclusion_roots:
        r_ids, r_pieces = get_word_subword_signature(tokenizer, root, probe_contexts[0])
        forbidden_ids.update(r_ids)
        forbidden_pieces.update(r_pieces)

    results: list[SpellingStringEntry] = []
    seen_words: set[str] = set()
    used_subword_ids: set[int] = set()
    used_subword_pieces: set[str] = set()

    def _try_accept(word: str) -> bool:
        if word in seen_words:
            return False
        if not (min_chars <= len(word) <= max_chars):
            return False
        if not re.fullmatch(r"[a-z]+", word):
            return False
        if exclude_english and is_english_word(word, zipf_threshold=english_zipf_threshold):
            return False

        span = verify_multi_token_in_contexts(
            tokenizer,
            word,
            exact_num_tokens=exact_num_tokens,
            probe_contexts=probe_contexts,
        )
        if span is None:
            return False

        raw_subwords = [tokenizer.decode([tid]) for tid in span]
        norm_pieces = {normalize_subword_piece(sw) for sw in raw_subwords}
        if len(norm_pieces) < len(span):
            return False
        if any(is_excluded_derivational_suffix(p) for p in norm_pieces):
            return False
        if (set(span) & forbidden_ids) or (norm_pieces & forbidden_pieces):
            return False
        if disjoint_subwords and (
            (set(span) & used_subword_ids) or (norm_pieces & used_subword_pieces)
        ):
            return False

        seen_words.add(word)
        if disjoint_subwords:
            used_subword_ids.update(span)
            used_subword_pieces.update(norm_pieces)
        results.append(
            SpellingStringEntry(
                text=word,
                token_ids=span,
                subwords=raw_subwords,
                num_tokens=len(span),
            )
        )
        return True

    # Stage 1: Pronounceable 2-syllable and 3-syllable nonce synthesis.
    syl_pairs = [(a, b) for a in _SYLLABLES for b in _SYLLABLES if a != b]
    rng.shuffle(syl_pairs)
    for a, b in syl_pairs:
        if len(results) >= target_count:
            break
        _try_accept(a + b)

    if len(results) < target_count:
        # Try 3-syllable combinations within max_chars (e.g., 9 chars).
        syl_list = list(_SYLLABLES)
        for _ in range(min(4000, len(syl_list) * 50)):
            if len(results) >= target_count:
                break
            a, b, c = rng.sample(syl_list, 3)
            _try_accept(a + b + c)

    # Stage 2: Vocab-guided 2-token composition fallback (guarantees yield on any BPE vocab).
    if len(results) < target_count and exact_num_tokens == 2:
        # Stage 2: Vocab-guided 2-token composition (guarantees yield & global disjointness).
        prefixes, suffixes = _collect_neutral_subword_pools(
            tokenizer,
            min_piece_len=2,
            max_piece_len=max(2, max_chars - 2),
            exclude_english=exclude_english,
            english_zipf_threshold=english_zipf_threshold,
            forbidden_pieces=forbidden_pieces | used_subword_pieces,
        )
        rng.shuffle(prefixes)
        rng.shuffle(suffixes)
        # Prefer 3+ char pieces first for pronounceability/naturalness.
        prefixes.sort(key=lambda x: (0 if len(x[1]) >= 3 else 1))
        suffixes.sort(key=lambda x: (0 if len(x[1]) >= 3 else 1))

        max_pre = min(len(prefixes), 1200)
        max_suf = min(len(suffixes), 1200)
        for p_tid, p_str in prefixes[:max_pre]:
            if len(results) >= target_count:
                break
            if disjoint_subwords and (p_tid in used_subword_ids or p_str in used_subword_pieces):
                continue
            for s_tid, s_str in suffixes[:max_suf]:
                if len(results) >= target_count:
                    break
                if p_str == s_str:
                    continue
                if disjoint_subwords and (s_tid in used_subword_ids or s_str in used_subword_pieces):
                    continue
                if _try_accept(p_str + s_str) and disjoint_subwords:
                    break

    if len(results) < min_required:
        raise RuntimeError(
            f"Generated only {len(results)} valid {exact_num_tokens}-token spelling strings, "
            f"fewer than min_required={min_required}."
        )

    return results[:target_count]


def verify_spelling_chain_overlap(
    tokenizer: Any,
    chain_words: Sequence[str],
    probe_contexts: Sequence[tuple[str, str]] = DEFAULT_PROBE_CONTEXTS,
    expected_invented_tokens: int = 2,
) -> SpellingChainResult:
    """Verify a spelling chain (`root -> w1 -> wk -> endpoint`) satisfies overlap invariants:

    1. Every invented hop (`chain_words[1:]`) tokenizes to exact `expected_invented_tokens`
       across all `probe_contexts` with no boundary merges.
    2. Every consecutive hop pair `(hop_i, hop_{i+1})` shares EXACTLY 1 normalized BPE subword.
    3. Every non-adjacent hop pair `(hop_i, hop_j)` with `|i - j| >= 2` shares EXACTLY 0
       normalized BPE subwords and 0 token IDs.
    """
    if len(chain_words) < 2:
        raise ValueError("Spelling chain must contain at least 2 words (root + >=1 hop).")

    hop_token_ids: list[list[int]] = []
    hop_subwords: list[list[str]] = []
    invented_token_ok = True

    for idx, word in enumerate(chain_words):
        if idx == 0:
            ids, pieces = get_contextual_subwords(tokenizer, word, probe_contexts[0])
        else:
            span = verify_multi_token_in_contexts(
                tokenizer,
                word,
                exact_num_tokens=expected_invented_tokens,
                probe_contexts=probe_contexts,
            )
            if span is None:
                invented_token_ok = False
                ids, pieces = get_contextual_subwords(tokenizer, word, probe_contexts[0])
            else:
                ids = span
                pieces = [normalize_subword_piece(tokenizer.decode([tid])) for tid in span]
        hop_token_ids.append(ids)
        hop_subwords.append(pieces)

    adjacent_overlaps: list[list[str]] = []
    adjacent_ok = True
    for i in range(len(chain_words) - 1):
        shared = sorted(set(hop_subwords[i]) & set(hop_subwords[i + 1]))
        adjacent_overlaps.append(shared)
        if len(shared) != 1:
            adjacent_ok = False

    non_adjacent_overlaps: dict[str, list[str]] = {}
    non_adjacent_ok = True
    for i in range(len(chain_words)):
        for j in range(i + 2, len(chain_words)):
            shared_pieces = set(hop_subwords[i]) & set(hop_subwords[j])
            shared_ids = set(hop_token_ids[i]) & set(hop_token_ids[j])
            if shared_pieces or shared_ids:
                non_adjacent_ok = False
                non_adjacent_overlaps[f"{i}-{j}"] = sorted(
                    shared_pieces | {f"id:{tid}" for tid in shared_ids}
                )

    return SpellingChainResult(
        root=chain_words[0],
        hops=list(chain_words),
        hop_token_ids=hop_token_ids,
        hop_subwords=hop_subwords,
        adjacent_overlaps=adjacent_overlaps,
        non_adjacent_overlaps=non_adjacent_overlaps,
        is_valid=bool(invented_token_ok and adjacent_ok and non_adjacent_ok),
    )


def build_spelling_chain(
    tokenizer: Any,
    root: str,
    *,
    num_hops: int = 3,
    probe_contexts: Sequence[tuple[str, str]] = DEFAULT_PROBE_CONTEXTS,
    forbidden_roots: Sequence[str] = (),
    exclude_english: bool = True,
    english_zipf_threshold: float = 0.0,
    seed: int = 42,
) -> SpellingChainResult:
    """Build a controlled 1-subword-overlap spelling chain anchored at `root`.

    Supports both 1-token real roots (e.g., `"violin"`) and multi-token real roots
    (e.g., `"glacier"`):
      - 1-token root (`[r0]`):
            `root` -> `r0 + suf1` -> `pre2 + suf1` -> `pre2 + suf2` -> ...
      - 2+-token root (`[r0, ..., r_last]`):
            Tries suffix-anchored `root` -> `pre1 + r_last` -> `pre1 + suf2` -> `pre2 + suf2`
            (and falls back to prefix-anchored `root` -> `r0 + suf1` -> `pre2 + suf1` -> `pre2 + suf2`).

    All added subwords (`suf1`, `pre2`, `suf2`, ...) are filtered to be neutral/non-English,
    all invented hops are verified to be exact 2 BPE tokens in every probe context,
    adjacent hops share exactly 1 normalized subword, and non-adjacent hops share 0 subwords.
    """
    if num_hops < 1:
        raise ValueError("num_hops must be >= 1")

    rng = random.Random(seed)
    root_ids, root_pieces = get_contextual_subwords(tokenizer, root, probe_contexts[0])
    if not root_pieces:
        raise ValueError(f"Could not tokenize root word: {root!r}")

    forbidden_pieces: set[str] = set(root_pieces)
    for other_root in forbidden_roots:
        if other_root.lower() == root.lower():
            continue
        _, other_pieces = get_word_subword_signature(tokenizer, other_root, probe_contexts[0])
        forbidden_pieces.update(other_pieces)

    prefixes, suffixes = _collect_neutral_subword_pools(
        tokenizer,
        min_piece_len=2,
        max_piece_len=5,
        exclude_english=exclude_english,
        english_zipf_threshold=english_zipf_threshold,
        forbidden_pieces=forbidden_pieces,
    )
    rng.shuffle(prefixes)
    rng.shuffle(suffixes)
    # Prefer 3-5 char neutral subwords over 2-char subwords when available.
    prefixes.sort(key=lambda x: (0 if len(x[1]) >= 3 else 1))
    suffixes.sort(key=lambda x: (0 if len(x[1]) >= 3 else 1))

    pre_pool = [p for _tid, p in prefixes[:300]]
    suf_pool = [s for _tid, s in suffixes[:300]]

    def _valid_hop(pre: str, suf: str, used_pieces: set[str]) -> tuple[str, list[str]] | None:
        if is_excluded_derivational_suffix(suf):
            return None
        word = pre + suf
        if exclude_english and is_english_word(word, zipf_threshold=english_zipf_threshold):
            return None
        span = verify_multi_token_in_contexts(
            tokenizer,
            word,
            exact_num_tokens=2,
            probe_contexts=probe_contexts,
        )
        if span is None:
            return None
        pieces = [normalize_subword_piece(tokenizer.decode([tid])) for tid in span]
        if pieces != [pre, suf]:
            return None
        if pieces[0] == pieces[1]:
            return None
        return word, pieces

    def _search_alternating(
        mode: str,
        anchor: str,
    ) -> list[str] | None:
        """Bounded DFS constructing alternating (prefix, suffix) hops."""
        # mode == "root_as_prefix":
        #   step 1: (anchor, suf1) -> step 2: (pre2, suf1) -> step 3: (pre2, suf2) ...
        # mode == "root_as_suffix":
        #   step 1: (pre1, anchor) -> step 2: (pre1, suf2) -> step 3: (pre2, suf2) ...
        used_pieces: set[str] = set(forbidden_pieces)
        hops_acc: list[str] = [root]

        def _dfs(step: int, prev_pre: str, prev_suf: str) -> bool:
            if step > num_hops:
                return True

            # Determine whether this step replaces prefix (keeps prev_suf) or replaces suffix (keeps prev_pre).
            if mode == "root_as_prefix":
                replace_suffix = (step % 2 == 1)
            else:
                replace_suffix = (step % 2 == 0)

            if replace_suffix:
                for suf in suf_pool:
                    if suf in used_pieces or suf == prev_pre:
                        continue
                    hop = _valid_hop(prev_pre, suf, used_pieces)
                    if hop is None:
                        continue
                    word, _pieces = hop
                    if word in hops_acc:
                        continue
                    used_pieces.add(suf)
                    hops_acc.append(word)
                    if _dfs(step + 1, prev_pre, suf):
                        return True
                    hops_acc.pop()
                    used_pieces.remove(suf)
            else:
                for pre in pre_pool:
                    if pre in used_pieces or pre == prev_suf:
                        continue
                    hop = _valid_hop(pre, prev_suf, used_pieces)
                    if hop is None:
                        continue
                    word, _pieces = hop
                    if word in hops_acc:
                        continue
                    used_pieces.add(pre)
                    hops_acc.append(word)
                    if _dfs(step + 1, pre, prev_suf):
                        return True
                    hops_acc.pop()
                    used_pieces.remove(pre)
            return False

        if mode == "root_as_prefix":
            ok = _dfs(1, prev_pre=anchor, prev_suf="")
        else:
            ok = _dfs(1, prev_pre="", prev_suf=anchor)

        return list(hops_acc) if ok else None

    attempts: list[tuple[str, str]]
    if len(root_pieces) == 1:
        # Exact pattern: "violin" -> "violin"+suf1 -> pre2+suf1 -> pre2+suf2
        attempts = [("root_as_prefix", root_pieces[0])]
    else:
        # Multi-token root: prefer suffix anchor first (keeps exact 2 tokens cleanly),
        # fall back to prefix anchor if needed.
        attempts = [
            ("root_as_suffix", root_pieces[-1]),
            ("root_as_prefix", root_pieces[0]),
        ]

    for mode, anchor in attempts:
        chain_words = _search_alternating(mode, anchor)
        if chain_words is not None:
            result = verify_spelling_chain_overlap(
                tokenizer,
                chain_words,
                probe_contexts=probe_contexts,
                expected_invented_tokens=2,
            )
            if result.is_valid:
                return result

    raise RuntimeError(
        f"Failed to construct a valid {num_hops}-hop controlled-overlap spelling chain "
        f"for root={root!r} (root_pieces={root_pieces})."
    )


def run_tokenizer_audit(
    model_id: str,
    tokenizer: Any,
    model: torch.nn.Module | None = None,
    *,
    revision: str | None = None,
    model_slug: str | None = None,
    output_path: str | Path | None = None,
    config: dict[str, Any] | None = None,
    print_top_k: int | None = None,
) -> dict[str, Any]:
    """Run the full T1 tokenizer audit and optionally export to `artifacts/vocab_audit_{model_slug}.json`."""
    cfg = config or {}
    seed = int(cfg.get("seed", 42))
    single_cfg = cfg.get("single_token_audit", {})
    spell_cfg = cfg.get("spelling_audit", {})

    raw_contexts = single_cfg.get("probe_contexts", DEFAULT_PROBE_CONTEXTS)
    probe_contexts = tuple((str(p), str(s)) for p, s in raw_contexts)

    slug = model_slug or derive_model_slug(model_id)

    slots = audit_single_token_slots(
        tokenizer=tokenizer,
        model=model,
        target_count=int(single_cfg.get("target_count", 250)),
        min_required=int(single_cfg.get("min_required", 200)),
        min_chars=int(single_cfg.get("min_chars", 4)),
        max_chars=int(single_cfg.get("max_chars", 14)),
        exclude_english=bool(single_cfg.get("exclude_english", True)),
        english_zipf_threshold=float(single_cfg.get("english_zipf_threshold", 0.0)),
        allow_rare_latin_fallback=bool(single_cfg.get("allow_rare_latin_fallback", True)),
        latin_only=bool(single_cfg.get("latin_only", True)),
        probe_contexts=probe_contexts,
        pile_dataset=str(single_cfg.get("pile_dataset", "monology/pile-uncopyrighted")),
        pile_sample_docs=int(single_cfg.get("pile_sample_docs", 0)),
        act_eval_pool_size=int(single_cfg.get("act_eval_pool_size", 600)),
        batch_size=int(single_cfg.get("batch_size", 32)),
        device=str(single_cfg.get("device", "cpu")),
    )

    spelling = generate_spelling_strings(
        tokenizer=tokenizer,
        target_count=int(spell_cfg.get("target_count", 150)),
        min_required=int(spell_cfg.get("min_required", 100)),
        exact_num_tokens=int(spell_cfg.get("exact_num_tokens", 2)),
        min_chars=int(spell_cfg.get("min_chars", 6)),
        max_chars=int(spell_cfg.get("max_chars", 10)),
        exclude_english=bool(spell_cfg.get("exclude_english", True)),
        english_zipf_threshold=float(single_cfg.get("english_zipf_threshold", 0.0)),
        exclusion_roots=tuple(spell_cfg.get("default_exclusion_roots", ())),
        probe_contexts=probe_contexts,
        disjoint_subwords=bool(spell_cfg.get("disjoint_subwords", False)),
        seed=seed,
    )

    payload: dict[str, Any] = {
        "model_id": model_id,
        "revision": revision,
        "model_slug": slug,
        "seed": seed,
        "leading_space_invariant": (
            "All single_token_slots are leading-space (Ġ-prefixed) vocab IDs. "
            "Downstream training and probe templates MUST place <TOK> after a space, "
            "never at string index 0."
        ),
        "pile_sample_docs": int(single_cfg.get("pile_sample_docs", 0)),
        "base_act_norm_computed": model is not None,
        "single_token_slots": [s.to_dict() for s in slots],
        "spelling_strings": [s.to_dict() for s in spelling],
    }

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    top_k = print_top_k if print_top_k is not None else int(single_cfg.get("top_k_preview", 20))
    if top_k > 0:
        print(
            f"\n[Tokenizer Audit: {model_id} (revision={revision})] "
            f"Found {len(slots)} single_token_slots, {len(spelling)} spelling_strings."
        )
        print(f"Top {min(top_k, len(slots))} selected single_token_slots:")
        print(f"{'Rank':>4}  {'TokenID':>7}  {'Text':<16}  {'PileCount':>9}  {'BaseActNorm':>11}")
        for rank, slot in enumerate(slots[:top_k], start=1):
            print(
                f"{rank:>4}  {slot.id:>7}  {slot.text:<16}  "
                f"{slot.pile_count:>9}  {slot.base_act_norm:>11.4f}"
            )

    return payload


def load_audit_config(config_path: str | Path) -> dict[str, Any]:
    """Load YAML configuration for tokenizer auditing."""
    with Path(config_path).open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in config {config_path}, got {type(data).__name__}")
    return data


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for running Tokenizer Audit (`T1`) on CPU."""
    parser = argparse.ArgumentParser(description="Run Stage 0 Tokenizer Audit (T1).")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/tokenizer_audit.yaml",
        help="Path to tokenizer audit YAML config.",
    )
    parser.add_argument(
        "--model-key",
        type=str,
        default="pythia-160m",
        help="Model key defined under `models:` in config (e.g., pythia-160m, smollm2-360m).",
    )
    parser.add_argument(
        "--skip-model",
        action="store_true",
        help="Skip loading model weights (sets base_act_norm=0.0; tokenizer-only audit).",
    )
    parser.add_argument(
        "--pile-sample-docs",
        type=int,
        default=None,
        help="Override number of streamed Pile documents for pile_count.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Explicit output JSON path (defaults to <output_dir>/vocab_audit_<model_slug>.json).",
    )
    args = parser.parse_args(argv)

    cfg = load_audit_config(args.config)
    models_cfg = cfg.get("models", {})
    if args.model_key not in models_cfg:
        raise KeyError(
            f"Unknown --model-key {args.model_key!r}. Available: {sorted(models_cfg.keys())}"
        )

    model_entry = models_cfg[args.model_key]
    model_id = str(model_entry["model_id"])
    revision = model_entry.get("revision")
    model_slug = str(model_entry.get("model_slug") or derive_model_slug(model_id))

    if args.pile_sample_docs is not None:
        cfg.setdefault("single_token_audit", {})["pile_sample_docs"] = int(args.pile_sample_docs)

    compute_act = bool(cfg.get("single_token_audit", {}).get("compute_base_act_norm", True))
    if args.skip_model:
        compute_act = False

    from transformers import AutoModelForCausalLM, AutoTokenizer

    load_kwargs: dict[str, Any] = {}
    if revision is not None:
        load_kwargs["revision"] = revision

    tokenizer = AutoTokenizer.from_pretrained(model_id, **load_kwargs)
    model = None
    if compute_act:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.float32,
            **load_kwargs,
        )

    output_dir = Path(cfg.get("output_dir", "artifacts"))
    out_path = Path(args.output) if args.output else output_dir / f"vocab_audit_{model_slug}.json"

    run_tokenizer_audit(
        model_id=model_id,
        tokenizer=tokenizer,
        model=model,
        revision=revision,
        model_slug=model_slug,
        output_path=out_path,
        config=cfg,
    )
    print(f"\nExported audit artifact to: {out_path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
