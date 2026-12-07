#!/bin/bash
# Complete the native Apple/CuMetal prerequisites without changing xcode-select globally.
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
xcode_app="${MACLAB_XCODE_APP:-/Applications/Xcode.app}"
if [ ! -d "$xcode_app/Contents/Developer" ]; then
  printf '%s\n' 'Full Xcode is not installed yet. Complete its App Store download first.' >&2
  exit 2
fi
export DEVELOPER_DIR="$xcode_app/Contents/Developer"
xcodebuild -version
if ! xcodebuild -checkFirstLaunchStatus; then
  printf '%s\n' 'Xcode first-launch setup is incomplete. Open Xcode and complete its license and component prompts.' >&2
  printf '%s\n' 'This script does not accept license agreements on your behalf.' >&2
  exit 2
fi
if ! xcrun --find metal >/dev/null 2>&1 || ! xcrun --find metallib >/dev/null 2>&1; then
  component_json="$(xcodebuild -showComponent MetalToolchain -json)"
  component_build="$(printf '%s' "$component_json" | python3 -c 'import json,sys; print(json.load(sys.stdin)["buildVersion"])')"
  xcodebuild -downloadComponent MetalToolchain -buildVersion "$component_build"
  xcrun --kill-cache
fi
xcrun --find metal
xcrun --find metallib
xcrun metal --version
"$project_dir/tools/setup_cumetal.sh"
