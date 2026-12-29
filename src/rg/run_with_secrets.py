"""Windows-compatible `secrets.sh` environment loader and subprocess runner.

Security Invariants:
  - Parses `export KEY="VALUE"` / `KEY=VALUE` lines from `secrets.sh` into `os.environ`
    (handling single/double quotes, comments, and blank lines).
  - NEVER prints, echoes, or logs secret values to stdout/stderr.
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Mapping, Sequence


_LINE_RE = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")


def parse_secrets_file(path: str | Path) -> dict[str, str]:
    """Parse a shell-style `secrets.sh` file into a `{KEY: VALUE}` mapping."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Secrets file not found: {p}")

    parsed: dict[str, str] = {}
    for raw_line in p.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _LINE_RE.match(line)
        if not match:
            continue
        key, raw_val = match.group(1), match.group(2).strip()
        if not raw_val:
            parsed[key] = ""
            continue
        if (raw_val[0] == '"' and raw_val[-1] == '"') or (
            raw_val[0] == "'" and raw_val[-1] == "'"
        ):
            val = raw_val[1:-1]
        else:
            # Strip trailing inline comment for unquoted values (e.g. `FOO=bar # note`)
            val = shlex.split(raw_val, comments=True)[0] if raw_val else ""
        parsed[key] = val

    # Normalize common HF token aliases without mutating or printing values
    if "HF_TOKEN" not in parsed:
        for alias in ("HUGGINGFACE_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_API_TOKEN"):
            if parsed.get(alias):
                parsed["HF_TOKEN"] = parsed[alias]
                break

    # Kaggle CLI v1.7+ requires KGAT_* tokens in `KAGGLE_API_TOKEN` (not legacy `KAGGLE_KEY`)
    if parsed.get("KAGGLE_KEY", "").startswith("KGAT_"):
        parsed.setdefault("KAGGLE_API_TOKEN", parsed["KAGGLE_KEY"])
        parsed.pop("KAGGLE_KEY", None)

    return parsed


def build_env_with_secrets(
    secrets_path: str | Path = "secrets.sh",
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Return a copy of `base_env` (default `os.environ`) overlaid with `secrets.sh`."""
    env = dict(os.environ if base_env is None else base_env)
    env.update(parse_secrets_file(secrets_path))
    return env


def run_command_with_secrets(
    cmd: Sequence[str],
    *,
    secrets_path: str | Path = "secrets.sh",
    cwd: str | Path | None = None,
) -> int:
    """Execute `cmd` with credentials loaded from `secrets_path` without echoing values."""
    if not cmd:
        raise ValueError("Command must be non-empty.")
    env = build_env_with_secrets(secrets_path=secrets_path)
    completed = subprocess.run(list(cmd), env=env, cwd=cwd, check=False)
    return int(completed.returncode)


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    secrets_path = Path("secrets.sh")

    if len(args) >= 2 and args[0] == "--secrets-file":
        secrets_path = Path(args[1])
        args = args[2:]

    if args and args[0] == "--":
        args = args[1:]

    if not args:
        print(
            "Usage: python -m rg.run_with_secrets [--secrets-file secrets.sh] -- <command> [args...]",
            file=sys.stderr,
        )
        return 2

    return run_command_with_secrets(args, secrets_path=secrets_path)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
