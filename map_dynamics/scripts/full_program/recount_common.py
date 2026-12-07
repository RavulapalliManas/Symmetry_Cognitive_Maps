"""Shared plumbing for the frozen X0--X5 recount scripts.

The core and the transfer recount hash the same artifact kinds, publish the
same partial-then-replace JSON layout, and stop on the same 2 GiB resident-set
ceiling. These helpers hold that common behaviour once. Each caller keeps its
own provenance record shape, output file names, exit codes and error strings,
so a shared helper never decides what a recount reports.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time


RSS_LIMIT_BYTES = 2 * 2**30


def sha256(path):
    """Digest one file without holding it in memory."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def file_provenance(path):
    """Digest and byte size of one input file, for a provenance record."""
    path = Path(path)
    return {"sha256": sha256(path), "bytes": path.stat().st_size}


def write_json(path, value):
    """Write one JSON document through a partial file, then replace the target."""
    path = Path(path)
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")
    temporary.replace(path)


def read_json(path):
    """Read one JSON document."""
    return json.loads(Path(path).read_text())


def read_jsonl(path, before_each=None):
    """Yield the non-empty JSON lines of one file, guarding before each line."""
    with Path(path).open() as stream:
        for line in stream:
            if before_each is not None:
                before_each()
            if line.strip():
                yield json.loads(line)


def guard(deadline, timeout_message, memory_message):
    """Stop on the caller's deadline or on the shared 2 GiB resident-set ceiling."""
    if time.time() >= deadline:
        raise TimeoutError(timeout_message)
    statm = Path("/proc/self/statm")
    if statm.exists():
        rss = int(statm.read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        if rss > RSS_LIMIT_BYTES:
            raise MemoryError(memory_message)
