"""Unit tests enforcing Step 1 anti-disruption invariants for Phase 2 Modal execution."""

from __future__ import annotations

import json
from pathlib import Path

from rg.phase2_modal import (
    A10G_TIMEOUT_SECONDS,
    A100_TIMEOUT_SECONDS,
    APP_NAME,
    DONE_SENTINEL_NAME,
    SECRET_NAME,
    STARTUP_TIMEOUT_SECONDS,
    VOLUME_NAME,
    ZERO_RETRIES,
    prepare_clean_run_dir,
    write_atomic_done_sentinel,
)
import scripts.phase2_orchestrator as orch


def test_phase2_modal_anti_disruption_constants_and_no_local_entrypoint() -> None:
    assert APP_NAME == "rg-phase2"
    assert VOLUME_NAME == "rg-phase2-vol"
    assert SECRET_NAME == "rg-phase2-secrets"
    assert A10G_TIMEOUT_SECONDS == 14400
    assert A100_TIMEOUT_SECONDS == 28800
    assert STARTUP_TIMEOUT_SECONDS == 900
    assert ZERO_RETRIES == 0

    src = Path("src/rg/phase2_modal.py").read_text(encoding="utf-8")
    assert "@app.local_entrypoint" not in src, "phase2_modal.py must NOT define @app.local_entrypoint (deploy + .spawn() only)"
    assert ".remote(" not in src, "phase2_modal.py must NOT use blocking .remote() calls"


def test_atomic_done_sentinel_and_strict_zero_resume_cleanup(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_x"
    # 1. Partial directory without _DONE.json -> wiped completely (strict zero-resume!)
    partial_ckpt = run_dir / "checkpoints_full" / "step_001500"
    partial_ckpt.mkdir(parents=True)
    (partial_ckpt / "model.bin").write_text("stale", encoding="utf-8")
    (run_dir / "metrics.jsonl").write_text('{"step": 1500}\n', encoding="utf-8")

    already_done, payload = prepare_clean_run_dir(run_dir)
    assert already_done is False
    assert payload is None
    assert run_dir.exists()
    assert not (run_dir / "metrics.jsonl").exists()
    assert not (run_dir / "checkpoints_full").exists()

    # 2. Write atomic _DONE.json -> leaves no .tmp, and prepare_clean_run_dir skips!
    sentinel_path = write_atomic_done_sentinel(run_dir, {"run_name": "run_x", "final_val_loss": 2.31})
    assert sentinel_path == run_dir / DONE_SENTINEL_NAME
    assert sentinel_path.exists()
    assert not (run_dir / f"{DONE_SENTINEL_NAME}.tmp").exists()

    already_done2, payload2 = prepare_clean_run_dir(run_dir)
    assert already_done2 is True
    assert payload2 is not None
    assert payload2["status"] == "DONE"
    assert payload2["run_name"] == "run_x"

    # 3. Corrupted _DONE.json -> treated as incomplete and wiped cleanly
    sentinel_path.write_text("{corrupt", encoding="utf-8")
    already_done3, payload3 = prepare_clean_run_dir(run_dir)
    assert already_done3 is False
    assert payload3 is None
    assert not sentinel_path.exists()


def test_orchestrator_concurrency_caps_and_wave_manifest() -> None:
    assert orch.MAX_CONCURRENT_A10G <= 6
    assert orch.MAX_CONCURRENT_A100 <= 4
    assert orch.STAGGER_SECONDS >= 10.0

    waves = orch.build_wave_manifest()
    for required_wave in ("wave1", "wave2", "wave2_l7", "wave3_screen", "wave3", "wave3_l7", "wave4_screen", "wave4", "wave5"):
        assert required_wave in waves and len(waves[required_wave]) > 0

    # Verify already-committed Job 2A (FC/MK/CS) and Stage 3A unblocked s137 are detected as [DONE IN GIT]
    w1_by_key = {s.run_key: s for s in waves["wave1"]}
    assert orch.is_done_in_git(w1_by_key["w1_pythia160m_s2025_full_chain"]) is True
    assert orch.is_done_in_git(w1_by_key["w1_pythia160m_s2025_masked"]) is True
    assert orch.is_done_in_git(w1_by_key["w1_pythia160m_s2025_close_swap"]) is True
    assert orch.is_done_in_git(w1_by_key["w1_smollm2_360m_l8_s137_unblocked"]) is True
    assert orch.is_done_in_git(w1_by_key["w1_pythia160m_s2025_unrelated_filler"]) is True
    assert orch.is_done_in_git(
        orch.JobSpec(
            wave="test",
            run_key="missing",
            fn_name="fn",
            model="m",
            condition="c",
            seed=1,
            gpu="A10G",
            runs_subdir="",
            run_name="x",
            local_dir="",
            kwargs={},
            est_cost_usd=0.0,
            already_in_git_path="results/does_not_exist_ever.json",
        )
    ) is False

    # Every SmolLM2-1.7B job using v4_1_smollm2_disjoint must explicitly pin v6_smollm2_1_7b root_neurons
    for wname in ("wave2", "wave2_l7", "wave5"):
        for spec in waves[wname]:
            if spec.model == "smollm2-1.7b":
                assert spec.kwargs.get("root_neurons_relpath") == "artifacts/v6_smollm2_1_7b/root_neurons_pilot.json"


def test_resolve_root_neurons_path_rejects_wrong_model_id(tmp_path: Path) -> None:
    import pytest
    from rg.phase2_modal import _resolve_root_neurons_path

    art_dir = tmp_path / "art"
    runs_dir = tmp_path / "runs"
    art_dir.mkdir()
    runs_dir.mkdir()
    (art_dir / "root_neurons_pilot.json").write_text(
        json.dumps({"model_id": "HuggingFaceTB/SmolLM2-360M-intermediate-checkpoints"}),
        encoding="utf-8",
    )
    good = tmp_path / "v6_rn.json"
    good.write_text(
        json.dumps({"model_id": "HuggingFaceTB/SmolLM2-1.7B-intermediate-checkpoints"}),
        encoding="utf-8",
    )

    resolved = _resolve_root_neurons_path(
        root_neurons_relpath=str(good),
        runs_root=runs_dir,
        art_root=art_dir,
        expected_model_id="HuggingFaceTB/SmolLM2-1.7B-intermediate-checkpoints",
    )
    assert resolved == good

    with pytest.raises(ValueError):
        _resolve_root_neurons_path(
            root_neurons_relpath=str(art_dir / "root_neurons_pilot.json"),
            runs_root=runs_dir,
            art_root=art_dir,
            expected_model_id="HuggingFaceTB/SmolLM2-1.7B-intermediate-checkpoints",
        )


def test_phase2_modal_all_rg_imports_resolve() -> None:
    import ast
    import importlib

    src = Path("src/rg/phase2_modal.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("rg."):
            mod = importlib.import_module(node.module)
            for alias in node.names:
                assert hasattr(mod, alias.name), f"Missing symbol {alias.name} in {node.module} (line {node.lineno})"


