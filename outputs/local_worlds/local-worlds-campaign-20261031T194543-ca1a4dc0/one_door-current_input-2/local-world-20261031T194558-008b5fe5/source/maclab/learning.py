"""Small held-out language-model learning gate, distinct from capacity probes."""

import argparse
import hashlib
import json
import math
import statistics
import time
import urllib.request
from collections import Counter
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

from .comfort import parameters_finite, setup
from .runtime import Run, artifact_path


def prepare(destination, vocab=4096):
    """Pin the source revision and build vocabulary exclusively from train."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        "https://api.github.com/repos/pytorch/examples/commits/main",
        headers={"User-Agent": "maclab-local-benchmark"},
    )
    with urllib.request.urlopen(req, timeout=30) as response:
        revision = json.load(response)["sha"]
    raw, manifest = (
        {},
        {"revision": revision, "source": "pytorch/examples", "files": {}},
    )
    for split in ["train", "valid"]:
        url = f"https://raw.githubusercontent.com/pytorch/examples/{revision}/word_language_model/data/wikitext-2/{split}.txt"
        with urllib.request.urlopen(url, timeout=30) as response:
            content = response.read()
        (destination / f"{split}.txt").write_bytes(content)
        raw[split] = content.decode().replace("\n", " <eos> ").split()
        manifest["files"][split] = {
            "url": url,
            "sha256": hashlib.sha256(content).hexdigest(),
        }
    words = [w for w, _ in Counter(raw["train"]).most_common(vocab - 1) if w != "<unk>"]
    lookup = {w: i + 1 for i, w in enumerate(words)}
    (destination / "vocabulary.json").write_text(json.dumps(lookup))
    for split, words in raw.items():
        tokens = np.array([lookup.get(w, 0) for w in words], dtype=np.int32)
        np.save(destination / f"{split}.npy", tokens)
        manifest["files"][split].update(
            tokens=len(tokens), unknown_fraction=float(np.mean(tokens == 0))
        )
    manifest.update(
        vocab_limit=vocab,
        actual_vocab=len(lookup) + 1,
        packing="Contiguous word-token stream, explicit EOS at every original newline; no padding. Ordinary causal LM may attend across EOS.",
        split="Official train and validation; test untouched. Vocabulary trained on train only.",
    )
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def retokenize(source, destination, vocab=32768):
    """Reuse pinned raw text without overwriting an earlier corpus."""
    source, destination = Path(source), Path(destination)
    old = json.loads((source / "manifest.json").read_text())
    raw, files = {}, {}
    for split in ["train", "valid"]:
        content = (source / f"{split}.txt").read_bytes()
        if hashlib.sha256(content).hexdigest() != old["files"][split]["sha256"]:
            raise ValueError(f"Pinned raw corpus changed: {split}")
        raw[split] = content.decode().replace("\n", " <eos> ").split()
        files[split] = {
            "url": old["files"][split]["url"],
            "sha256": old["files"][split]["sha256"],
        }
    words = [w for w, _ in Counter(raw["train"]).most_common() if w != "<unk>"][
        : vocab - 1
    ]
    lookup = {w: i + 1 for i, w in enumerate(words)}
    arrays = {
        s: np.array([lookup.get(w, 0) for w in tokens], dtype=np.int32)
        for s, tokens in raw.items()
    }
    for split, tokens in arrays.items():
        files[split].update(
            tokens=len(tokens),
            unknown_fraction=float(np.mean(tokens == 0)),
            token_sha256=hashlib.sha256(tokens.tobytes()).hexdigest(),
        )
    vocabulary = json.dumps(lookup, sort_keys=True)
    manifest = {
        **old,
        "files": files,
        "vocab_limit": vocab,
        "actual_vocab": len(lookup) + 1,
        "vocabulary_sha256": hashlib.sha256(vocabulary.encode()).hexdigest(),
        "retokenized_from": str(source.resolve()),
    }
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / "manifest.json"
    if path.exists():
        cached = json.loads(path.read_text())
        # The source location is provenance, not part of the tokenization identity.
        if {k: v for k, v in cached.items() if k != "retokenized_from"} != {
            k: v for k, v in manifest.items() if k != "retokenized_from"
        }:
            raise ValueError("Existing retokenized manifest differs")
        for split, tokens in arrays.items():
            if not np.array_equal(np.load(destination / f"{split}.npy"), tokens):
                raise ValueError("Cached token IDs changed")
        if (destination / "vocabulary.json").read_text() != vocabulary:
            raise ValueError("Cached vocabulary changed")
        return cached
    else:
        for split, tokens in arrays.items():
            np.save(destination / f"{split}.npy", tokens)
        (destination / "vocabulary.json").write_text(vocabulary)
        path.write_text(json.dumps(manifest, indent=2))
    return manifest


def learn(config, artifact_dir):
    data_dir = artifact_path(config["data_dir"])
    manifest = json.loads((data_dir / "manifest.json").read_text())
    (artifact_dir / "data-manifest.json").write_text(json.dumps(manifest, indent=2))
    train, valid = [np.load(data_dir / f"{s}.npy") for s in ["train", "valid"]]
    for split, tokens in [("train", train), ("valid", valid)]:
        expected = manifest["files"][split].get("token_sha256")
        if expected and hashlib.sha256(tokens.tobytes()).hexdigest() != expected:
            raise ValueError(f"Token IDs changed: {split}")
        if tokens.ndim != 1 or tokens.min() < 0 or tokens.max() >= config["vocab"]:
            raise ValueError("Token IDs do not match configured vocabulary")
    # Identical data order across optimizer arms with the same seed.
    rng = np.random.default_rng(config["seed"] + 1000)
    batch, seq = config["batch"], config["seq"]

    def pack(stream, starts):
        rows = np.stack([stream[i : i + seq + 1] for i in starts])
        return mx.array(rows[:, :-1]), mx.array(rows[:, 1:])

    validation = [
        pack(valid, np.arange(i * batch, (i + 1) * batch) * seq)
        for i in range(config.get("validation_batches", 16))
    ]
    starts = rng.integers(0, len(train) - seq - 1, size=(config["updates"], batch))
    training = [pack(train, indices) for indices in starts]
    mx.eval(validation, training)
    update, params, opt, _, count, evaluate = setup(config, include_evaluator=True)

    def validation_loss():
        return statistics.mean(evaluate(x, y) for x, y in validation)

    rows = [{"update": 0, "validation_loss": validation_loss()}]
    times, norms, losses, training_s = [], [], [], 0.0
    mx.reset_peak_memory()
    start = time.perf_counter()
    for i, (x, y) in enumerate(training, 1):
        tick = time.perf_counter()
        loss, norm = update(x, y)
        times.append(time.perf_counter() - tick)
        training_s += times[-1]
        norms.append(norm)
        losses.append(loss)
        if not math.isfinite(loss) or not math.isfinite(norm):
            raise FloatingPointError(
                f"Non-finite loss or gradient at update {i}: {loss}, {norm}"
            )
        if i % config.get("eval_every", 100) == 0 or i == config["updates"]:
            row = {
                "update": i,
                "train_loss": loss,
                "gradient_norm": norm,
                "validation_loss": validation_loss(),
                "elapsed_s": time.perf_counter() - start,
                "training_s": training_s,
            }
            rows.append(row)
            (artifact_dir / "curve.json").write_text(json.dumps(rows, indent=2))
    finite = parameters_finite(params())
    final = rows[-1]["validation_loss"]
    (artifact_dir / "updates.json").write_text(
        json.dumps({"seconds": times, "loss": losses, "preclip_gradient_norm": norms})
    )
    return {
        "parameters": count,
        "finite": finite,
        "validation_initial": rows[0]["validation_loss"],
        "validation_final": final,
        "learning_gate": finite
        and math.isfinite(final)
        and final < rows[0]["validation_loss"],
        "timed_update_ms": statistics.median(times[10:]) * 1000,
        "train_tokens": config["updates"] * batch * seq,
        "validation_tokens": config.get("validation_batches", 16) * batch * seq,
        "training_seconds": training_s,
        "elapsed_with_evaluation_s": time.perf_counter() - start,
        "master_dtypes": sorted({str(p.dtype) for _, p in tree_flatten(params())}),
        "optimizer_float_dtypes": sorted(
            {
                str(p.dtype)
                for _, p in tree_flatten(opt.state)
                if isinstance(p, mx.array) and p.ndim > 0
            }
        ),
        "max_gradient_norm": max(norms),
        "peak_mlx_bytes": mx.get_peak_memory(),
        "optimizer_state_bytes": sum(
            p.nbytes for _, p in tree_flatten(opt.state) if isinstance(p, mx.array)
        ),
        "curve": rows,
        "limitation": "Short surrogate learning check, not a convergence or large-model quality guarantee; validation is used for LR selection, test untouched.",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--optimizer", default="adamw")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--fallback-lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--loss-chunk", type=int, default=0)
    parser.add_argument("--updates", type=int, default=300)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--vocab", type=int, default=4096)
    parser.add_argument("--seq", type=int, default=64)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--validation-batches", type=int, default=16)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--output-root")
    args = parser.parse_args()
    if args.prepare:
        print(json.dumps(prepare(args.data_dir, vocab=args.vocab), indent=2))
        return
    config = dict(
        vars(args),
        preset="tiny",
        checkpoint=True,
        precision="mixed",
        clip=1,
        memory_gb=4,
        compiled=True,
    )
    if (
        min(
            args.updates, args.batch, args.seq, args.validation_batches, args.eval_every
        )
        <= 0
    ):
        parser.error("Counts must be positive")
    run = Run("learning-gate", config, args.output_root)
    try:
        run.finish(learn(config, run.path))
    except Exception as exc:
        run.fail(exc)
        raise


if __name__ == "__main__":
    main()
