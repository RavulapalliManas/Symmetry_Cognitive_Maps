from types import SimpleNamespace

from maclab.capacity import sweep
from maclab.runtime import Run


def test_environment_records_cuda_without_requiring_metal(monkeypatch):
    from importlib.metadata import PackageNotFoundError

    from maclab import runtime

    installed = {"mlx": "0.32.4", "mlx-cuda-12": "0.32.4", "numpy": "2.4.6"}

    def version(package):
        if package not in installed:
            raise PackageNotFoundError(package)
        return installed[package]

    monkeypatch.setattr(runtime.importlib.metadata, "version", version)
    monkeypatch.setattr(runtime.mx, "device_info", lambda: {"device": "CUDA test"})
    monkeypatch.setattr(runtime, "command", lambda argv: {"command": argv})
    assert runtime.environment()["dependencies"] == installed


def test_historical_artifact_paths_resolve_inside_relocated_lab(monkeypatch, tmp_path):
    import json

    from maclab import runtime

    destination = tmp_path / "new"
    destination.mkdir()
    previous = tmp_path / "old"
    (destination / "relocation.json").write_text(
        json.dumps({"historical_roots": [str(previous)]})
    )
    monkeypatch.setattr(runtime, "ROOT", destination)
    assert (
        runtime.artifact_path(previous / "runs/a.json") == destination / "runs/a.json"
    )
    assert runtime.artifact_path("runs/a.json") == destination / "runs/a.json"
    assert (
        runtime.artifact_path(tmp_path / "unrelated/a.json")
        == tmp_path / "unrelated/a.json"
    )


def test_headroom_skips_without_launching_training(monkeypatch, tmp_path):
    import maclab.capacity as cap

    monkeypatch.setattr(
        cap.psutil, "virtual_memory", lambda: SimpleNamespace(available=512 * 1024**2)
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("A memory-constrained probe must not launch")

    monkeypatch.setattr(cap.subprocess, "run", forbidden)
    result = sweep({"presets": ["small"], "memory_gb": 4}, tmp_path)
    assert result["probes"][0]["status"] == "skipped_headroom"
    assert result["largest_completed_parameters"] is None


def test_failure_evidence_is_preserved(tmp_path):
    run = Run("test", {}, tmp_path)
    try:
        raise ValueError("deliberate failure-path check")
    except ValueError as exc:
        run.fail(exc)
    import json

    saved = json.loads((run.path / "record.json").read_text())
    assert saved["status"] == "failed"
    assert "deliberate failure-path check" in saved["traceback"]
