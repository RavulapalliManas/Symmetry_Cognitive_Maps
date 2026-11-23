#!/usr/bin/env python3
"""DANDI 000447 version 0.250724.2224 (Shin and Jadhav 2025, data of Tang, Shin, Jadhav 2023, Cell Rep 42:112246):
extract the processed data the region-wise comparison needs, and write a manifest.

Read from each NWB file: units (spike times, electrode -> region label), position (x, y, speed), the three
run epochs and the trials table (start and end well, inbound or outbound, correct). Not read: the raw
ElectricalSeries in `acquisition` and the LFP in `processing/ecephys` (2.5 GB each per file).

A source is a local NWB path or dandi:<asset_id>. The latter is read through HTTPRangeFile, a read-only file object that
fetches 1 MiB blocks with HTTP Range requests, so only the blocks that hold the datasets above are transferred;
the byte count is recorded. Use it for a file that is not on disk (sub-JDS-NFN-ZT2, 14.1 GB, of which the raw
and LFP arrays are almost all).

Output per subject: <out>/<subject>.npz with
    unit_id (U,), unit_region (U,) str, unit_electrode (U,), spike_times (S,), spike_index (U,) end offsets,
    pos_t (P,), pos_xy (P, 2) cm, pos_speed (P,) cm/s, epoch_start (3,), epoch_stop (3,),
    trial_start, trial_stop, trial_start_well, trial_end_well, trial_inbound, trial_correct (n_trials,)
and <out>/manifest.json: per asset the id, path, version, DANDI sha256, source (local or range), the sha256 of
the local file when `--hash-local`, the bytes read over HTTP, and the sha256 of the npz.

Peak memory: the largest arrays are spike_times (at most a few million float64, under 50 MB) and position
(about 80,000 x 3 float64, 2 MB); the HTTP block cache holds at most CACHE_BLOCKS x 1 MiB = 64 MiB. Under 0.2 GB.

usage: python -m project7_retention.analysis.regions.dandi447 --out ~/symm/data/dandi_000447/processed \
           [--hash-local] SOURCE [SOURCE ...]
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import time
import urllib.request
from collections import OrderedDict
from pathlib import Path

import h5py
import numpy as np

DANDISET, VERSION = '000447', '0.250724.2224'
BLOCK = 1 << 20
CACHE_BLOCKS = 64


class HTTPRangeFile(io.RawIOBase):
    """Read-only, seekable file object over an https URL, fetched in BLOCK-sized Range requests with an LRU cache.
    `bytes_read` counts the bytes transferred."""

    def __init__(self, url: str, size: int | None = None, retries: int = 5):
        self.url, self.pos, self.retries, self.bytes_read = url, 0, retries, 0
        self.cache: OrderedDict[int, bytes] = OrderedDict()
        if size is None:
            req = urllib.request.Request(url, method='HEAD')
            with urllib.request.urlopen(req, timeout=60) as r:
                size = int(r.headers['Content-Length'])
        self.size = int(size)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def _block(self, k: int) -> bytes:
        if k in self.cache:
            self.cache.move_to_end(k)
            return self.cache[k]
        lo, hi = k * BLOCK, min((k + 1) * BLOCK, self.size) - 1
        for attempt in range(self.retries):
            try:
                req = urllib.request.Request(self.url, headers={'Range': f'bytes={lo}-{hi}'})
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                if len(data) != hi - lo + 1:
                    raise IOError(f'short read {len(data)} for {lo}-{hi}')
                break
            except Exception:
                if attempt == self.retries - 1:
                    raise
                time.sleep(2 ** attempt)
        self.bytes_read += len(data)
        self.cache[k] = data
        if len(self.cache) > CACHE_BLOCKS:
            self.cache.popitem(last=False)
        return data

    def readinto(self, b):
        n = min(len(b), max(self.size - self.pos, 0))
        out, got = memoryview(b), 0
        while got < n:
            k, off = divmod(self.pos + got, BLOCK)
            chunk = self._block(k)[off:off + n - got]
            out[got:got + len(chunk)] = chunk
            got += len(chunk)
        self.pos += got
        return got


def _str(x) -> str:
    return x.decode() if isinstance(x, bytes) else str(x)


def extract(f: h5py.File) -> dict:
    """The arrays listed in the module docstring, from an open NWB file."""
    el = f['general/extracellular_ephys/electrodes']
    el_id = el['id'][:]
    el_loc = np.array([_str(x) for x in el['location'][:]])
    u = f['units']
    unit_el = u['electrodes'][:]                     # one electrode row per unit in this dataset
    if unit_el.ndim != 1 or 'electrodes_index' in u:
        raise ValueError('expected one electrode per unit')
    row = {int(i): k for k, i in enumerate(el_id)}
    region = np.array([el_loc[row.get(int(e), int(e))] for e in unit_el])
    pos = f['processing/behavior/Position/SpatialSeries']
    pd = pos['data'][:]
    ep = f['intervals/epoch intervals']
    tr = f['intervals/trials']
    subj = _str(f['general/subject/subject_id'][()])
    return dict(subject=subj, session_id=_str(f['general/session_id'][()]),
                session_start_time=_str(f['session_start_time'][()]),
                unit_id=u['id'][:], unit_region=region, unit_electrode=unit_el,
                spike_times=u['spike_times'][:], spike_index=u['spike_times_index'][:].astype(np.int64),
                pos_t=pos['timestamps'][:], pos_xy=pd[:, :2], pos_speed=pd[:, 2],
                epoch_start=ep['start_time'][:], epoch_stop=ep['stop_time'][:],
                trial_start=tr['start_time'][:], trial_stop=tr['stop_time'][:],
                trial_start_well=tr['start_well'][:].astype(np.int64),
                trial_end_well=tr['end_well'][:].astype(np.int64),
                trial_inbound=tr['trajectory_type'][:].astype(np.int64),
                trial_correct=tr['correct'][:].astype(np.int64))


def sha256_file(path, block=1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(block), b''):
            h.update(chunk)
    return h.hexdigest()


def asset_meta(asset_id: str) -> dict:
    url = f'https://api.dandiarchive.org/api/dandisets/{DANDISET}/versions/{VERSION}/assets/{asset_id}/'
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--hash-local', action='store_true', help='sha256 every local source file (slow: ~5 GB each)')
    ap.add_argument('sources', nargs='+')
    a = ap.parse_args(argv)
    out = Path(os.path.expanduser(a.out))
    out.mkdir(parents=True, exist_ok=True)
    listing = json.load(urllib.request.urlopen(
        f'https://api.dandiarchive.org/api/dandisets/{DANDISET}/versions/{VERSION}/assets/?page_size=100', timeout=60))
    by_name = {Path(r['path']).name: r['asset_id'] for r in listing['results']}
    mpath = out / 'manifest.json'
    manifest = json.loads(mpath.read_text()) if mpath.exists() else dict(
        dandiset=DANDISET, version=VERSION, doi=f'10.48324/dandi.{DANDISET}/{VERSION}', license='spdx:CC-BY-4.0',
        read='units, electrodes table (location), Position SpatialSeries, epoch intervals, trials; '
             'not read: acquisition/ElectricalSeries (raw), processing/ecephys/LFP', assets={})
    for src in a.sources:
        remote = src.startswith('dandi:')
        meta = asset_meta(src[len('dandi:'):] if remote else by_name[Path(src).name])
        url = [u for u in meta['contentUrl'] if 'amazonaws' in u][0]
        t0 = time.time()
        if remote:
            raw = HTTPRangeFile(url, size=meta['contentSize'])
            fh = io.BufferedReader(raw, buffer_size=BLOCK)
            f = h5py.File(fh, 'r')
        else:
            f = h5py.File(os.path.expanduser(src), 'r')
        d = extract(f)
        f.close()
        npz = out / f"{d['subject']}.npz"
        np.savez_compressed(npz, **{k: v for k, v in d.items() if isinstance(v, np.ndarray)})
        entry = dict(asset_id=meta['identifier'], path=meta['path'], content_size=meta['contentSize'],
                     dandi_sha256=meta['digest']['dandi:sha2-256'], s3_url=url,
                     source='http range' if remote else os.path.expanduser(src),
                     subject=d['subject'], session_id=d['session_id'], session_start_time=d['session_start_time'],
                     npz=npz.name, npz_sha256=sha256_file(npz), seconds=round(time.time() - t0, 1),
                     extracted_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
        if remote:
            entry['bytes_read_http'] = raw.bytes_read
        elif a.hash_local:
            h = sha256_file(os.path.expanduser(src))
            entry['local_sha256'] = h
            entry['local_sha256_matches_dandi'] = h == entry['dandi_sha256']
        manifest['assets'][meta['identifier']] = entry
        mpath.write_text(json.dumps(manifest, indent=1))
        print(json.dumps({k: entry[k] for k in entry if k != 's3_url'}), flush=True)


if __name__ == '__main__':
    main()
