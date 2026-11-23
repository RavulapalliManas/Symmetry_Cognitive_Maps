"""What code produced a result: the source revision written at sync time, plus a sha256 of every
project module the process imported. The revision alone does not pin uncommitted or untracked
files, so the per-file hashes are the record of the code that ran."""
from __future__ import annotations

import datetime
import hashlib
import json
import platform
import socket
import sys
from pathlib import Path

PACKAGES = ('project5_symmetry', 'project7_retention', 'utils')


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def manifest(args: dict | None = None) -> dict:
    root = Path(__file__).resolve().parents[1]
    rev_file = Path(__file__).resolve().parent / 'SOURCE_REVISION.json'
    modules = {}
    for name, mod in sorted(sys.modules.items()):
        f = getattr(mod, '__file__', None)
        if f and name.split('.')[0] in PACKAGES and f.endswith('.py'):
            modules[str(Path(f).resolve().relative_to(root))] = _sha(f)
    import numpy, sklearn, torch  # noqa: E401
    return dict(args=args or {}, revision=json.loads(rev_file.read_text()) if rev_file.exists() else None,
                modules=modules, host=socket.gethostname(), python=platform.python_version(),
                numpy=numpy.__version__, torch=torch.__version__, sklearn=sklearn.__version__,
                argv=sys.argv, utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'))


def write(path, args=None):
    Path(path).write_text(json.dumps(manifest(args), indent=1))
