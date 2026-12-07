"""A minimal differentiable Metal kernel and independent-matrix Muon benchmark."""

import statistics
import time

import mlx.core as mx
import numpy as np

from .runtime import set_limits

_raw_silu = mx.fast.metal_kernel(
    name="maclab_silu",
    input_names=["inp"],
    output_names=["out"],
    source="""
    uint i = thread_position_in_grid.x;
    if (i < inp_shape[0]) {
        float x = float(inp[i]);
        out[i] = T(x / (1.0f + metal::exp(-x)));
    }
    """,
)


@mx.custom_function
def silu(x):
    flat = x.reshape(-1)
    return _raw_silu(
        inputs=[flat],
        template=[("T", x.dtype)],
        grid=(flat.size, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )[0]


def derivative(x):
    s = mx.sigmoid(x)
    return s + x * s * (1 - s)


@silu.vjp
def silu_vjp(primals, cotangent, output):
    return cotangent * derivative(primals)


def validate():
    x = mx.linspace(-4, 4, 4097)
    reference = lambda v: v * mx.sigmoid(v)
    checks = {}
    paths = {
        "forward": (silu(x), reference(x)),
        "first_derivative": (
            mx.grad(lambda v: silu(v).sum())(x),
            mx.grad(lambda v: reference(v).sum())(x),
        ),
        "second_derivative": (
            mx.grad(lambda v: mx.grad(lambda z: silu(z).sum())(v).sum())(x),
            mx.grad(lambda v: mx.grad(lambda z: reference(z).sum())(v).sum())(x),
        ),
        "direct_batched_array": (
            silu(x[:4096].reshape(4, -1)),
            reference(x[:4096].reshape(4, -1)),
        ),
        "compiled": (mx.compile(silu)(x), reference(x)),
    }
    for name, (actual, expected) in paths.items():
        a, b = np.array(actual), np.array(expected)
        np.testing.assert_allclose(a, b, rtol=2e-5, atol=2e-6)
        checks[name] = float(np.max(np.abs(a - b)))
    unsupported = {}
    for name, fn in {
        "vmap": lambda: mx.vmap(silu)(x[:4096].reshape(4, -1)),
        "jvp": lambda: mx.jvp(silu, [x], [mx.ones_like(x)])[1],
    }.items():
        try:
            mx.eval(fn())
        except ValueError as exc:
            unsupported[name] = str(exc)
    return {
        "passed": True,
        "max_absolute_errors": checks,
        "unsupported_transforms": unsupported,
        "note": "Handwritten SiLU forward kernel; custom VJP uses MLX primitives. Direct batched arrays and reverse-over-reverse gradients validated; use stock SiLU for vmap/JVP.",
    }


def time_fn(fn, x, steps=32, repeats=3):
    for _ in range(3):
        mx.eval(fn(x))
    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        for _ in range(steps):
            mx.eval(fn(x))
        timings.append((time.perf_counter() - start) / steps)
    return {"median_ms": statistics.median(timings) * 1000, "seconds_per_call": timings}


def benchmark(config):
    set_limits(config.get("memory_gb", 4))
    mx.random.seed(config.get("seed", 17))
    x = mx.random.normal((config.get("elements", 262144),))
    mx.eval(x)
    functions = {
        "stock_eager": lambda a: a * mx.sigmoid(a),
        "stock_compiled": mx.compile(lambda a: a * mx.sigmoid(a)),
        "custom_metal": silu,
    }
    results = {
        name: time_fn(fn, x, config.get("steps", 32), config.get("repeats", 3))
        for name, fn in functions.items()
    }
    return {
        "elements": x.size,
        "dtype": str(x.dtype),
        "implementations": results,
        "note": "Forward-only synchronized microbenchmark; custom kernels are not assumed to beat compilation.",
    }


def muon_orthogonalize(x, steps):
    # Matches the installed MLX Muon polynomial, operating on one matrix at a time.
    transpose = x.shape[-2] > x.shape[-1]
    x = x.T if transpose else x
    x = x / (mx.linalg.norm(x, keepdims=True) + 1e-7)
    for _ in range(steps):
        a = x @ x.T
        b = mx.addmm(-4.7750 * a, a, a, beta=1, alpha=2.0315)
        x = mx.addmm(3.4445 * x, b, x)
    return x.T if transpose else x


def muon_benchmark(config):
    set_limits(config.get("memory_gb", 4))
    mx.random.seed(config.get("seed", 17))
    n, w = config.get("matrices", 4), config.get("width") or 128
    x = mx.random.normal((n, w, 4 * w)).astype(
        mx.bfloat16 if config.get("dtype") == "bf16" else mx.float32
    )
    ns = config.get("ns_steps", 5)
    loop = lambda a: mx.stack([muon_orthogonalize(a[i], ns) for i in range(n)])
    mapped = mx.vmap(lambda a: muon_orthogonalize(a, ns))
    a, b = loop(x), mapped(x)
    mx.eval(a, b)
    error = float(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))).item())
    # Reduced precision can depend on batch shape; use an explicit dtype-dependent check.
    tol = 0.03 if config.get("dtype") == "bf16" else 3e-4
    np.testing.assert_allclose(
        np.array(a.astype(mx.float32)),
        np.array(b.astype(mx.float32)),
        atol=tol,
        rtol=tol,
    )
    results = {
        name: time_fn(fn, x, config.get("steps", 8), config.get("repeats", 3))
        for name, fn in {
            "loop_eager": loop,
            "loop_compiled": mx.compile(loop),
            "vmap_compiled": mx.compile(mapped),
        }.items()
    }
    return {
        "matrix_shape": list(x.shape),
        "ns_steps": ns,
        "max_absolute_difference": error,
        "implementations": results,
        "note": "Orthogonalization only; each matrix remains independent. No optimizer-convergence or full-training speed claim.",
    }
