"""Real MNIST learning, precision and throughput checks on the local GPU."""

import argparse
import gzip
import hashlib
import json
import math
import statistics
import struct
import time
import urllib.request
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx import nn
from mlx.utils import tree_flatten, tree_map, tree_unflatten

from .comfort import parameters_finite
from .models import MNISTCNN, parameter_count
from .optimizers import memory_optimizer
from .runtime import Run, artifact_path, set_limits

RESOURCES = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}
BASE_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"


def read_idx(path, images):
    raw = gzip.decompress(Path(path).read_bytes())
    if len(raw) < 8:
        raise ValueError("Truncated IDX header")
    magic, n = struct.unpack_from(">II", raw)
    if images:
        if magic != 2051 or len(raw) < 16:
            raise ValueError("Invalid image IDX header")
        rows, columns = struct.unpack_from(">II", raw, 8)
        if (rows, columns) != (28, 28) or len(raw) != 16 + n * 784:
            raise ValueError("Invalid image dimensions or payload length")
        return np.frombuffer(raw, dtype=np.uint8, offset=16).reshape(n, 28, 28, 1)
    if magic != 2049 or len(raw) != 8 + n:
        raise ValueError("Invalid label IDX header or payload length")
    labels = np.frombuffer(raw, dtype=np.uint8, offset=8)
    if np.any(labels > 9):
        raise ValueError("MNIST labels must be in0..9")
    return labels


def split_indices(labels, seed=20261025):
    rng = np.random.default_rng(seed)
    train, valid = [], []
    for digit in range(10):
        indices = rng.permutation(np.flatnonzero(labels == digit))
        if len(indices) <= 500:
            raise ValueError("Each digit needs more than500 training examples")
        valid.extend(indices[:500])
        train.extend(indices[500:])
    return np.array(train, dtype=np.int32), np.array(valid, dtype=np.int32)


def prepare(destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, expected in RESOURCES.items():
        path = destination / name
        content = (
            path.read_bytes()
            if path.exists()
            else urllib.request.urlopen(BASE_URL + name, timeout=60).read()
        )
        if hashlib.md5(content).hexdigest() != expected:
            raise ValueError(f"MNIST checksum mismatch: {name}")
        if not path.exists():
            tmp = path.with_suffix(".download")
            tmp.write_bytes(content)
            tmp.replace(path)
        array = read_idx(path, "images" in name)
        expected_count = 60000 if name.startswith("train") else 10000
        if len(array) != expected_count:
            raise ValueError(f"Wrong MNIST example count: {name}")
        files[name] = {
            "url": BASE_URL + name,
            "md5": expected,
            "sha256": hashlib.sha256(content).hexdigest(),
            "count": len(array),
        }
    labels = read_idx(destination / "train-labels-idx1-ubyte.gz", False)
    train, valid = split_indices(labels)
    split_path = destination / "split.npz"
    if split_path.exists():
        with np.load(split_path) as saved:
            if not np.array_equal(train, saved["train"]) or not np.array_equal(
                valid, saved["valid"]
            ):
                raise ValueError("Existing MNIST split differs from the fixed protocol")
    else:
        np.savez(split_path, train=train, valid=valid)
    manifest = {
        "source": "CVDF mirror of original MNIST, canonical torchvision MD5s",
        "files": files,
        "train": len(train),
        "valid": len(valid),
        "test": 10000,
        "split_seed": 20261025,
        "validation_per_class": 500,
        "train_indices_sha256": hashlib.sha256(train.tobytes()).hexdigest(),
        "valid_indices_sha256": hashlib.sha256(valid.tobytes()).hexdigest(),
        "preprocessing": "NHWC, pixels/255 in0..1; no augmentation or learned normalization",
    }
    path = destination / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Existing data manifest changed; use a new dataset directory")
    if not path.exists():
        path.write_text(json.dumps(manifest, indent=2))
    return manifest


def batch_arrays(images, labels, indices, batch, dtype):
    n = len(indices)
    if n > batch or n == 0:
        raise ValueError("Batch size must cover a nonempty set of indices")
    padded = np.pad(indices, (0, batch - n), mode="edge")
    x = images[mx.array(padded)].astype(dtype) / 255.0
    y = labels[mx.array(padded)].astype(mx.int32)
    mask = (mx.arange(batch) < n).astype(mx.float32)
    mx.eval(x, y, mask)
    return x, y, mask


def setup(config):
    set_limits(config.get("memory_gb", 4))
    mx.random.seed(config["seed"])
    model = MNISTCNN()
    parameters = model.trainable_parameters()
    dtype = mx.bfloat16 if config.get("precision", "mixed") == "mixed" else mx.float32
    optimizer = memory_optimizer(
        config["optimizer"],
        config["lr"],
        config.get("fallback_lr"),
        hidden_prefixes=("convs.", "hidden."),
        weight_decay=config.get("weight_decay"),
    )
    optimizer.init(parameters)

    def scores(master, x, y, mask):
        model.update(tree_map(lambda p: p.astype(dtype), master))
        logits = model(x).astype(mx.float32)
        losses = nn.losses.cross_entropy(logits, y, reduction="none")
        return mx.sum(losses * mask), mx.sum((mx.argmax(logits, axis=-1) == y) * mask)

    def loss(master, x, y, mask):
        return scores(master, x, y, mask)[0] / mx.sum(mask)

    vg = mx.value_and_grad(loss)

    def step(master, x, y, mask):
        value, grads = vg(master, x, y, mask)
        norm = mx.sqrt(sum(mx.sum(g * g) for _, g in tree_flatten(grads)))
        scale = mx.minimum(1.0, 1.0 / (norm + 1e-6))
        grads = tree_map(lambda g: g * scale, grads)
        return optimizer.apply_gradients(grads, master), value, norm

    state = [optimizer.state]
    compiled = config.get("compiled", True)
    step = mx.compile(step, inputs=state, outputs=state) if compiled else step
    score = mx.compile(scores) if compiled else scores

    def update(x, y, mask):
        nonlocal parameters
        parameters, value, norm = step(parameters, x, y, mask)
        mx.eval(parameters, optimizer.state, value, norm)
        return value.item(), norm.item()

    def evaluate(images, labels, indices):
        total_loss, correct, n = 0.0, 0, 0
        batch = config["batch"]
        for start in range(0, len(indices), batch):
            selected = indices[start : start + batch]
            x, y, mask = batch_arrays(images, labels, selected, batch, dtype)
            value, hits = score(parameters, x, y, mask)
            mx.eval(value, hits)
            total_loss += value.item()
            correct += int(hits.item())
            n += len(selected)
        return {
            "loss": total_loss / n,
            "accuracy": correct / n,
            "correct": correct,
            "examples": n,
        }

    def current():
        return parameters

    def load(path):
        nonlocal parameters
        loaded = tree_unflatten(list(mx.load(path).items()))
        expected = dict(tree_flatten(parameters))
        actual = dict(tree_flatten(loaded))
        if expected.keys() != actual.keys() or any(
            expected[k].shape != actual[k].shape or actual[k].dtype != mx.float32
            for k in expected
        ):
            raise ValueError("Checkpoint does not match MNISTCNN FP32 masters")
        parameters = loaded
        mx.eval(parameters)

    mx.eval(parameters, optimizer.state)
    return update, evaluate, current, optimizer, dtype, load


def train(config, directory):
    directory = Path(directory)
    data_dir = artifact_path(config["data_dir"])
    manifest = prepare(data_dir)
    (directory / "data-manifest.json").write_text(json.dumps(manifest, indent=2))
    images = mx.array(read_idx(data_dir / "train-images-idx3-ubyte.gz", True))
    labels = mx.array(read_idx(data_dir / "train-labels-idx1-ubyte.gz", False))
    with np.load(data_dir / "split.npz") as split:
        train_indices, valid_indices = split["train"], split["valid"]
    update, evaluate, parameters, optimizer, dtype, _ = setup(config)
    count = sum(p.size for _, p in tree_flatten(parameters()))
    if count != parameter_count(MNISTCNN()):
        raise AssertionError("Parameter counting mismatch")
    mx.eval(images, labels)
    initial = evaluate(images, labels, valid_indices)
    rng = np.random.default_rng(config["seed"] + 1000)
    curve, times, norms, losses = [], [], [], []
    mx.reset_peak_memory()
    start = time.perf_counter()
    for epoch in range(config["epochs"]):
        order = rng.permutation(train_indices)
        epoch_start = time.perf_counter()
        weighted_loss, examples = 0.0, 0
        for offset in range(0, len(order), config["batch"]):
            indices = order[offset : offset + config["batch"]]
            x, y, mask = batch_arrays(images, labels, indices, config["batch"], dtype)
            tick = time.perf_counter()
            loss, norm = update(x, y, mask)
            times.append(time.perf_counter() - tick)
            norms.append(norm)
            losses.append(loss)
            if not math.isfinite(loss) or not math.isfinite(norm):
                raise FloatingPointError(
                    f"Non-finite training at epoch{epoch + 1}, offset{offset}"
                )
            weighted_loss += loss * len(indices)
            examples += len(indices)
        train_wall = time.perf_counter() - epoch_start
        if not parameters_finite(parameters()):
            raise FloatingPointError("Non-finite master parameters")
        row = {
            "epoch": epoch + 1,
            "train_loss": weighted_loss / examples,
            "train_examples": examples,
            "train_wall_s": train_wall,
            "validation": evaluate(images, labels, valid_indices),
            "elapsed_s": time.perf_counter() - start,
        }
        curve.append(row)
        (directory / "curve.json").write_text(json.dumps(curve, indent=2))
    checkpoint = directory / "master.safetensors"
    mx.save_safetensors(str(checkpoint), dict(tree_flatten(parameters())))
    (directory / "updates.json").write_text(
        json.dumps({"seconds": times, "loss": losses, "preclip_gradient_norm": norms})
    )
    state = [p for _, p in tree_flatten(optimizer.state) if isinstance(p, mx.array)]
    return {
        "parameters": count,
        "precision": config["precision"],
        "finite": True,
        "initial_validation": initial,
        "validation": curve[-1]["validation"],
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "steady_update_ms": statistics.median(times[10:]) * 1000,
        "steady_images_per_s": config["batch"] / statistics.median(times[10:]),
        "first_update_s": times[0],
        "total_training_wall_s": sum(r["train_wall_s"] for r in curve),
        "train_images_per_s_including_gather": sum(r["train_examples"] for r in curve)
        / sum(r["train_wall_s"] for r in curve),
        "elapsed_including_validation_s": time.perf_counter() - start,
        "peak_mlx_bytes": mx.get_peak_memory(),
        "optimizer_state_bytes": sum(p.nbytes for p in state),
        "optimizer_class": type(optimizer).__name__,
        "optimizer_children": [
            type(o).__name__ for o in getattr(optimizer, "optimizers", [])
        ],
        "muon_only_rule_parameters": {
            "matrix_orthogonalization": sum(
                p.size for _, p in tree_flatten(parameters()) if p.ndim >= 2
            ),
            "vector_momentum": sum(
                p.size for _, p in tree_flatten(parameters()) if p.ndim < 2
            ),
        }
        if config["optimizer"] == "muon-only"
        else None,
        "master_dtypes": sorted({str(p.dtype) for _, p in tree_flatten(parameters())}),
        "optimizer_float_dtypes": sorted({str(p.dtype) for p in state if p.ndim > 0}),
        "max_preclip_gradient_norm": max(norms),
        "curve": curve,
    }


def test_checkpoint(config, directory):
    checkpoint = artifact_path(config["checkpoint"])
    if (
        hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        != config["checkpoint_sha256"]
    ):
        raise ValueError("Checkpoint SHA256 changed")
    manifest = prepare(artifact_path(config["data_dir"]))
    (Path(directory) / "data-manifest.json").write_text(json.dumps(manifest, indent=2))
    _, evaluate, _, _, _, load = setup(config)
    load(str(checkpoint))
    data_dir = artifact_path(config["data_dir"])
    images = mx.array(read_idx(data_dir / "t10k-images-idx3-ubyte.gz", True))
    labels = mx.array(read_idx(data_dir / "t10k-labels-idx1-ubyte.gz", False))
    return {
        "test": evaluate(images, labels, np.arange(10000)),
        "checkpoint_sha256": config["checkpoint_sha256"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument(
        "--optimizer",
        choices=[
            "adamw",
            "adafactor",
            "muon",
            "bf16-muon",
            "muon-only",
            "lion",
            "sgd",
            "nesterov",
        ],
        default="adamw",
    )
    parser.add_argument("--precision", choices=["mixed", "fp32"], default="mixed")
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--fallback-lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--test-config")
    parser.add_argument("--output-root")
    args = parser.parse_args()
    if args.prepare:
        print(json.dumps(prepare(args.data_dir), indent=2))
        return
    config = vars(args)
    if args.test_config:
        config = json.loads(Path(args.test_config).read_text())
    if config["batch"] <= 0 or config["epochs"] <= 0:
        parser.error("Batch and epochs must be positive")
    run = Run(
        "mnist-test" if args.test_config else "mnist-train", config, args.output_root
    )
    try:
        run.finish(
            test_checkpoint(config, run.path)
            if args.test_config
            else train(config, run.path)
        )
    except Exception as exc:
        run.fail(exc)
        raise


if __name__ == "__main__":
    main()
