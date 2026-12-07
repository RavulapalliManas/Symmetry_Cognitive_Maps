"""Optional ordinary-training optimizers; FP32 masters and states are required."""

import math

import mlx.core as mx
import mlx.optimizers as optim


class BF16Muon(optim.Muon):
    """Stock MLX Muon update, with only Newton–Schulz arithmetic in BF16.

    Momentum and parameter updates stay FP32. This changes numerical arithmetic,
    not the stock MLX Muon convention (including its coupled weight decay).
    """

    def _zeropower_via_newtonschulz5(self, x, steps):
        return (
            super()
            ._zeropower_via_newtonschulz5(x.astype(mx.bfloat16), steps)
            .astype(mx.float32)
        )


_adamw = mx.fast.metal_kernel(
    name="maclab_fp32_adamw",
    input_names=["g", "p", "m", "v", "lr"],
    output_names=["p_out", "m_out", "v_out"],
    source="""
        uint i = thread_position_in_grid.x;
        if (i < N) {
            float nm = 0.9f * m[i] + 0.1f * g[i];
            float nv = 0.999f * v[i] + 0.001f * g[i] * g[i];
            m_out[i] = nm;
            v_out[i] = nv;
            p_out[i] = p[i] * (1.0f - lr * 0.01f)
                - lr * nm / (metal::sqrt(nv) + 1e-8f);
        }
    """,
)


class MetalAdamW(optim.AdamW):
    """Fused FP32 AdamW, fixed stock defaults, no bias correction.

    Experimental ordinary training only: this raw Metal update has no VJP/JVP.
    """

    def __init__(self, learning_rate):
        super().__init__(learning_rate=learning_rate, weight_decay=0.01)

    def apply_single(self, gradient, parameter, state):
        if gradient.dtype != mx.float32 or parameter.dtype != mx.float32:
            raise ValueError("MetalAdamW requires FP32 gradients and masters")
        p, m, v = _adamw(
            template=[("N", parameter.size)],
            inputs=[gradient, parameter, state["m"], state["v"], self.learning_rate],
            grid=(parameter.size, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[parameter.shape] * 3,
            output_dtypes=[mx.float32] * 3,
        )
        state.update(m=m, v=v)
        return p


def memory_optimizer(
    name,
    learning_rate,
    fallback_lr=None,
    hidden_prefixes=("blocks.",),
    weight_decay=None,
):
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if fallback_lr is not None and (not math.isfinite(fallback_lr) or fallback_lr <= 0):
        raise ValueError("fallback_lr must be finite and positive")
    decay = (0.1 if name == "lion" else 0.01) if weight_decay is None else weight_decay
    if not math.isfinite(decay) or decay < 0:
        raise ValueError("weight_decay must be finite and nonnegative")
    if name == "adamw":
        return optim.AdamW(learning_rate=learning_rate, weight_decay=decay)
    if name == "lion":
        return optim.Lion(learning_rate=learning_rate, weight_decay=decay)
    if name in ("sgd", "nesterov"):
        return optim.SGD(
            learning_rate=learning_rate,
            momentum=0.9,
            nesterov=name == "nesterov",
            weight_decay=decay,
        )
    if name == "metal-adamw":
        if decay != 0.01:
            raise ValueError("MetalAdamW only supports weight_decay=.01")
        return MetalAdamW(learning_rate)
    if name == "muon-only":
        # One optimizer, no Adam state or parameter routing. Stock MLX Muon
        # orthogonalizes every matrix and uses its momentum update for vectors.
        # Applying Muon to classifier/embedding matrices is experimental.
        return BF16Muon(learning_rate=learning_rate, weight_decay=decay)
    if name == "adafactor":
        return optim.Adafactor(
            learning_rate=learning_rate,
            relative_step=False,
            scale_parameter=False,
            beta_1=None,
            weight_decay=decay,
        )
    if name in ("muon", "bf16-muon"):

        def hidden(path, p):
            return (
                p.ndim >= 2
                and path.startswith(hidden_prefixes)
                and path.endswith("weight")
            )

        cls = BF16Muon if name == "bf16-muon" else optim.Muon
        return optim.MultiOptimizer(
            [
                cls(learning_rate=learning_rate, weight_decay=decay),
                optim.AdamW(
                    learning_rate=learning_rate if fallback_lr is None else fallback_lr,
                    weight_decay=decay,
                ),
            ],
            [hidden],
        )
    raise ValueError(f"Unknown optimizer: {name}")
