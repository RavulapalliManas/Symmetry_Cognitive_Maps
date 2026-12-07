"""CuMetal preflight and Apple-GPU provenance check; no CPU fallback accepted."""

import os
import shutil
import subprocess

from .runtime import ROOT, command


def smoke(artifact_dir, backend="cumetal"):
    if backend == "cudapple":
        return cudapple_smoke(artifact_dir)
    checks = {
        name: command(argv)
        for name, argv in {
            "metal": ["xcrun", "--find", "metal"],
            "metallib": ["xcrun", "--find", "metallib"],
        }.items()
    }
    if not shutil.which("cumetal") or not shutil.which("cumetalc"):
        return {
            "status": "prerequisite_missing",
            "checks": checks,
            "reason": "CuMetal is not installed. Its source-first installation requires Apple metal/metallib tools.",
            "next_command": str(ROOT / "tools" / "setup_cumetal.sh"),
        }
    checks["doctor"] = command(["cumetal", "doctor"])
    if any(c.get("returncode") != 0 for c in checks.values()):
        return {
            "status": "prerequisite_missing",
            "checks": checks,
            "reason": "CuMetal or Apple Metal toolchain preflight failed.",
        }
    executable = artifact_dir / "cuda_smoke"
    source = ROOT / "tools" / "cuda_smoke.cu"
    checks["compile"] = command(
        ["cumetalc", str(source), "-o", str(executable)], timeout=120
    )
    if checks["compile"].get("returncode") != 0:
        return {"status": "failed", "checks": checks}
    env = {**os.environ, "CUMETAL_TRACE_GPU": "1"}
    p = subprocess.run(
        check=False,
        args=[str(executable)],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )
    combined = p.stdout + "\n" + p.stderr
    (artifact_dir / "cuda.stdout.log").write_text(p.stdout)
    (artifact_dir / "cuda.stderr.log").write_text(p.stderr)
    ok = (
        p.returncode == 0
        and "PASS" in p.stdout
        and "device=apple_gpu" in combined
        and "launch_success=true" in combined
    )
    return {
        "status": "passed" if ok else "failed",
        "checks": checks,
        "returncode": p.returncode,
        "stdout": p.stdout,
        "stderr": p.stderr,
        "apple_gpu_provenance_verified": ok,
    }


def cudapple_smoke(artifact_dir):
    repository = ROOT / ".tools" / "CUDApple"
    binary = repository / "target" / "release" / "cudapple"
    if not binary.exists():
        return {
            "status": "prerequisite_missing",
            "reason": "Local CUDApple translator is not built.",
            "next_command": str(ROOT / "tools" / "setup_cudapple.sh"),
        }
    checks = {}
    checks["source_revision"] = command(
        ["git", "-C", str(repository), "rev-parse", "HEAD"]
    )
    checks["source_modifications"] = command(
        ["git", "-C", str(repository), "status", "--porcelain"]
    )
    checks["rustc"] = command(["rustc", "--version"])
    checks["swiftc"] = command(["xcrun", "swiftc", "--version"])
    generated = artifact_dir / "translated"
    checks["translate"] = command(
        [
            str(binary),
            "-i",
            str(repository / "src" / "examples" / "vector_add.cu"),
            "-d",
            str(generated),
        ],
        timeout=30,
    )
    if checks["translate"].get("returncode") != 0:
        return {"status": "failed", "checks": checks}
    # The upstream demo checks only printed elements and catches errors without a failure exit.
    # Preserve it, then use a deterministic full-output verification harness.
    shutil.copy2(generated / "main.swift", generated / "upstream_main.swift.txt")
    shutil.copy2(ROOT / "tools" / "cudapple_verify.swift", generated / "main.swift")
    checks["compile"] = command(
        [
            "xcrun",
            "-sdk",
            "macosx",
            "swiftc",
            str(generated / "MetalKernelRunner.swift"),
            str(generated / "main.swift"),
            "-o",
            str(generated / "kernel_runner"),
        ],
        timeout=120,
    )
    if checks["compile"].get("returncode") != 0:
        return {"status": "failed", "checks": checks}
    checks["execute"] = command([str(generated / "kernel_runner")], timeout=30)
    p = checks["execute"]
    ok = (
        p.get("returncode") == 0
        and "PASS: all 257" in p.get("stdout", "")
        and "Using device: Apple" in p.get("stdout", "")
    )
    return {
        "status": "passed" if ok else "failed",
        "backend": "cudapple",
        "checks": checks,
        "apple_gpu_provenance_verified": ok,
        "scope": "CUDA kernel source -> generated Metal + Swift -> Apple GPU. Vector-add verified at all 257 elements. No CUDA host-runtime compatibility or ML training claim.",
    }
