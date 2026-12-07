#!/bin/bash
# Build the pinned source-first compiler/runtime locally; leave global tool settings alone.
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -z "${DEVELOPER_DIR:-}" ] && [ -d /Applications/Xcode.app/Contents/Developer ]; then
  export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
fi
if ! xcrun --find metal >/dev/null 2>&1 || ! xcrun --find metallib >/dev/null 2>&1 || ! xcrun metal --version >/dev/null 2>&1; then
  printf '%s\n' 'Apple Metal compiler prerequisite missing. Run tools/finish_cumetal.sh after installing and opening Xcode.' >&2
  exit 2
fi
if ! command -v brew >/dev/null 2>&1; then
  printf '%s\n' 'Homebrew is required for the CuMetal build dependencies.' >&2
  exit 2
fi
for dependency in cmake llvm lz4 zstd; do
  if ! brew list --formula "$dependency" >/dev/null 2>&1; then
    brew install "$dependency"
  fi
done
repository="$project_dir/.tools/cuda-metal"
prefix="$project_dir/.tools/cumetal"
revision=cebf68a403601d59e8f67cdf5d85973c50fc0732
mkdir -p "$project_dir/.tools"
if [ ! -d "$repository/.git" ]; then
  git clone --depth 1 --branch v0.4.0 https://github.com/Lulzx/cuda-metal.git "$repository"
fi
if [ "$(git -C "$repository" rev-parse HEAD)" != "$revision" ] || ! git -C "$repository" diff --quiet; then
  printf '%s\n' 'Existing CuMetal checkout differs from the pinned release; leaving it unchanged.' >&2
  exit 2
fi
git -C "$repository" submodule update --init --depth 1
cmake -S "$repository" -B "$repository/build-local" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$prefix" \
  -DCMAKE_PREFIX_PATH="$(brew --prefix)" \
  -DLLVM_DIR="$(brew --prefix llvm)/lib/cmake/llvm" \
  -DCUMETAL_BUILD_TESTS=OFF \
  -DCUMETAL_ENABLE_BINARY_SHIM=OFF
cmake --build "$repository/build-local" --parallel 2
cmake --install "$repository/build-local"
export PATH="$prefix/bin:$PATH"
"$prefix/bin/cumetal" doctor
cd "$project_dir"
uv run --frozen maclab cuda --backend cumetal
