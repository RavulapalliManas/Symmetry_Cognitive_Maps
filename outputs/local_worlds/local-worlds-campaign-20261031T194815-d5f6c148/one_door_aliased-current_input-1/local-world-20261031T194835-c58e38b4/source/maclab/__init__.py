"""Apple Silicon experiments with explicit numerical precision defaults."""

import os
from pathlib import Path

# Set before importing MLX. Users can opt in explicitly for speed comparisons.
os.environ.setdefault("MLX_ENABLE_TF32", "0")

# Use full Xcode for this lab and its subprocesses without changing xcode-select.
xcode_developer = Path("/Applications/Xcode.app/Contents/Developer")
if xcode_developer.is_dir():
    os.environ.setdefault("DEVELOPER_DIR", str(xcode_developer))

# Prefer the project's pinned CuMetal installation for this process only.
local_tools = Path(__file__).resolve().parent.parent / ".tools" / "cumetal" / "bin"
if local_tools.is_dir():
    os.environ["PATH"] = str(local_tools) + os.pathsep + os.environ.get("PATH", "")
