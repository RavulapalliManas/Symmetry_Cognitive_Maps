"""Run evidence, device limits, and machine diagnostics."""

import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
import uuid
from pathlib import Path

import mlx.core as mx
import psutil

ROOT = Path(__file__).resolve().parent.parent


def artifact_path(value):
    """Resolve archived absolute paths after relocation without editing records."""
    path = Path(value)
    if not path.is_absolute():
        return ROOT / path
    mapping = ROOT / "relocation.json"
    if mapping.exists():
        for previous in json.loads(mapping.read_text()).get("historical_roots", []):
            try:
                return ROOT / path.relative_to(previous)
            except ValueError:
                continue
    return path


def command(argv, timeout=15):
    try:
        p = subprocess.run(
            argv, check=False, capture_output=True, text=True, timeout=timeout
        )
        return {
            "command": argv,
            "returncode": p.returncode,
            "stdout": p.stdout.strip(),
            "stderr": p.stderr.strip(),
        }
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"command": argv, "returncode": None, "error": str(exc)}


def environment():
    dependencies = {}
    for package in [
        "mlx",
        "mlx-metal",
        "mlx-cuda-12",
        "mlx-cuda-13",
        "mlx-cpu",
        "numpy",
        "torch",
        "psutil",
    ]:
        try:
            dependencies[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            # MLX backends are platform-specific; record the installed backend.
            continue
    return {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "python": sys.version,
        "platform": platform.platform(),
        "device": mx.device_info(),
        "precision_environment": {
            k: os.environ.get(k) for k in ["MLX_ENABLE_TF32", "MLX_CONV_WINOGRAD"]
        },
        "dependencies": dependencies,
        "developer_dir_override": os.environ.get("DEVELOPER_DIR"),
        "ram_available_bytes": psutil.virtual_memory().available,
        "power": command(["pmset", "-g", "batt"]),
        "thermal": command(["pmset", "-g", "therm"]),
    }


def doctor():
    import torch

    x = mx.arange(32, dtype=mx.float32)
    mx.eval(x @ x)
    expected = sum(i * i for i in range(32))
    mlx_ok = float((x @ x).item()) == expected
    mps_available = torch.backends.mps.is_available()
    mps_ok = False
    if mps_available:
        a = torch.arange(32, device="mps", dtype=torch.float32)
        mps_ok = a.dot(a).item() == expected
    tools = {
        name: command(argv)
        for name, argv in {
            "developer_dir": ["xcode-select", "-p"],
            "metal": ["xcrun", "--find", "metal"],
            "metallib": ["xcrun", "--find", "metallib"],
            "xcode": ["xcodebuild", "-version"],
            "xctrace": ["xcrun", "--find", "xctrace"],
        }.items()
    }
    tools["cumetal"] = (
        command(["cumetal", "doctor"])
        if shutil.which("cumetal")
        else {"returncode": None, "error": "cumetal is not installed"}
    )
    return {
        "environment": environment(),
        "mlx_gpu": mlx_ok,
        "pytorch_mps": mps_ok,
        "tools": tools,
        "cuda_translation": {
            "cumetal": "ready"
            if tools["cumetal"].get("returncode") == 0
            else "prerequisite_missing",
            "cudapple": "built; run maclab cuda --backend cudapple to verify"
            if (ROOT / ".tools/CUDApple/target/release/cudapple").exists()
            else "not_built",
        },
        "note": "Native MLX JIT Metal kernels do not require the standalone metal compiler.",
    }


def set_limits(gib=4):
    if not 0 < gib <= 8:
        raise ValueError("memory-gb must be in (0, 8] on this 16 GB machine")
    mx.set_default_device(mx.gpu)
    mx.set_memory_limit(int(gib * 1024**3))
    mx.set_cache_limit(128 * 1024**2)


class Run:
    """Each invocation has a unique directory; failed invocations are retained."""

    def __init__(self, kind, config, root=None):
        root = Path(root) if root else ROOT / "runs"
        self.path = (
            root / f"{kind}-{time.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:8]}"
        )
        self.path.mkdir(parents=True)
        sources = (
            list((ROOT / "maclab").glob("*.py"))
            + list((ROOT / "tests").glob("*.py"))
            + [p for p in (ROOT / "tools").iterdir() if p.is_file()]
            + [ROOT / "pyproject.toml", ROOT / "uv.lock"]
        )
        hashes = {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sources
            if p.exists()
        }
        for source in sources:
            if source.exists():
                destination = self.path / "source" / source.relative_to(ROOT)
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)
        self.record = {
            "kind": kind,
            "status": "running",
            "config": config,
            "command": sys.argv,
            "owner": os.environ.get("USER"),
            "source_hashes": hashes,
            "environment": environment(),
            "result": None,
        }
        self.save()
        self.started = time.perf_counter()

    def save(self):
        tmp = self.path / "record.json.tmp"
        tmp.write_text(json.dumps(self.record, indent=2, default=str, allow_nan=False))
        tmp.replace(self.path / "record.json")

    def finish(self, result):
        self.record.update(
            status="completed",
            result=result,
            elapsed_s=time.perf_counter() - self.started,
        )
        self.save()
        print(
            json.dumps(
                {"record": str(self.path / "record.json"), "result": result},
                indent=2,
                default=str,
                allow_nan=False,
            )
        )

    def fail(self, exc):
        self.record.update(
            status="failed",
            error=str(exc),
            traceback=traceback.format_exc(),
            elapsed_s=time.perf_counter() - self.started,
        )
        self.save()
