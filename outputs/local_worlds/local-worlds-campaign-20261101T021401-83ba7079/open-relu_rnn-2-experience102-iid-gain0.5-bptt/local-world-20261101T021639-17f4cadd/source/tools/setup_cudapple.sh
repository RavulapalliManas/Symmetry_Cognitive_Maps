#!/bin/bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
repository="$project_dir/.tools/CUDApple"
revision=59f87574dbb25de95b5c02122a72edc86baa0b37
mkdir -p "$project_dir/.tools"
if [ ! -d "$repository/.git" ]; then
  git clone https://github.com/thomaschlt/CUDApple.git "$repository"
  git -C "$repository" checkout "$revision"
fi
if [ "$(git -C "$repository" rev-parse HEAD)" != "$revision" ]; then
  printf '%s\n' 'Existing CUDApple checkout differs from the verified revision; leaving it unchanged.' >&2
  exit 2
fi
cargo build --release --locked --manifest-path "$repository/Cargo.toml"
cd "$project_dir"
uv run --frozen maclab cuda --backend cudapple
