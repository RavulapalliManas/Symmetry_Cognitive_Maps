"""Configurable synthetic training workloads. CNN layout is NHWC."""

import mlx.core as mx
import mlx.optimizers as optim
from mlx import nn
from mlx.utils import tree_flatten

PRESETS = {
    "tiny": {"width": 64, "layers": 2, "heads": 4, "vocab": 128},
    "small": {"width": 256, "layers": 4, "heads": 4, "vocab": 4096},
    "medium": {"width": 512, "layers": 8, "heads": 8, "vocab": 8192},
    "large": {"width": 768, "layers": 12, "heads": 12, "vocab": 32768},
    "xl": {"width": 1024, "layers": 16, "heads": 16, "vocab": 32768},
    "stretch": {"width": 1280, "layers": 20, "heads": 20, "vocab": 32768},
}


class MLP(nn.Module):
    def __init__(self, width=256, layers=2):
        super().__init__()
        self.hidden = [
            nn.Linear(128 if i == 0 else width, width) for i in range(layers)
        ]
        self.head = nn.Linear(width, 16)

    def __call__(self, x):
        for layer in self.hidden:
            x = nn.gelu(layer(x))
        return self.head(x)


class CNN(nn.Module):
    def __init__(self, width=32, layers=3):
        super().__init__()
        self.convs = [
            nn.Conv2d(3 if i == 0 else width, width, 3, padding=1)
            for i in range(layers)
        ]
        self.pool = nn.AvgPool2d(2, stride=2)
        self.head = nn.Linear(width, 10)

    def __call__(self, x):
        for conv in self.convs:
            x = self.pool(nn.relu(conv(x)))
        return self.head(mx.mean(x, axis=(1, 2)))


class MNISTCNN(nn.Module):
    """105,866 parameters; NHWC 28x28x1 input and ten unnormalized logits."""

    def __init__(self):
        super().__init__()
        self.convs = [nn.Conv2d(1, 16, 3, padding=1), nn.Conv2d(16, 32, 3, padding=1)]
        self.pool = nn.MaxPool2d(2, stride=2)
        self.hidden = nn.Linear(7 * 7 * 32, 64)
        self.head = nn.Linear(64, 10)

    def __call__(self, x):
        for conv in self.convs:
            x = self.pool(nn.relu(conv(x)))
        return self.head(nn.relu(self.hidden(x.reshape(x.shape[0], -1))))


class Block(nn.Module):
    def __init__(self, width, heads, fast=True):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.attn = nn.MultiHeadAttention(width, heads)
        self.up, self.down = nn.Linear(width, 4 * width), nn.Linear(4 * width, width)
        self.heads, self.fast = heads, fast

    def __call__(self, x):
        z = self.norm1(x)
        if self.fast:
            a = self.attn(z, z, z, mask="causal")
        else:
            b, t, d = z.shape
            q, k, v = [
                p(z).reshape(b, t, self.heads, d // self.heads).transpose(0, 2, 1, 3)
                for p in [
                    self.attn.query_proj,
                    self.attn.key_proj,
                    self.attn.value_proj,
                ]
            ]
            scores = q @ k.swapaxes(-1, -2) * ((d // self.heads) ** -0.5)
            mask = mx.arange(t)[:, None] >= mx.arange(t)[None, :]
            a = (
                (mx.softmax(mx.where(mask, scores, -float("inf")), axis=-1) @ v)
                .transpose(0, 2, 1, 3)
                .reshape(b, t, d)
            )
            a = self.attn.out_proj(a)
        x = x + a
        return x + self.down(nn.gelu(self.up(self.norm2(x))))


def checkpoint_module(module, x):
    # Pass parameters explicitly: checkpointing only x omits parameter gradients.
    def forward(parameters, value):
        module.update(parameters)
        return module(value)

    return mx.checkpoint(forward)(module.trainable_parameters(), x)


class Transformer(nn.Module):
    def __init__(self, width, layers, heads, vocab, seq, checkpoint=False, fast=True):
        super().__init__()
        self.embed = nn.Embedding(vocab, width)
        self.position = nn.Embedding(seq, width)
        self.blocks = [Block(width, heads, fast) for _ in range(layers)]
        self.norm = nn.LayerNorm(width)
        self.checkpoint = checkpoint

    def hidden(self, tokens):
        x = self.embed(tokens) + self.position(mx.arange(tokens.shape[1]))
        for block in self.blocks:
            x = checkpoint_module(block, x) if self.checkpoint else block(x)
        return self.norm(x)

    def __call__(self, tokens):
        # Tied token embedding/output projection; parameter counts include this choice.
        return self.embed.as_linear(self.hidden(tokens))


def dimensions(config):
    dims = dict(PRESETS[config.get("preset", "tiny")])
    for key in dims:
        if config.get(key) is not None:
            dims[key] = config[key]
    return dims


def build(config):
    arch = config.get("arch", "transformer")
    dims = dimensions(config)
    width = config.get("width") or (
        256 if arch == "mlp" else 32 if arch == "cnn" else dims["width"]
    )
    layers = config.get("layers") or (
        2 if arch == "mlp" else 3 if arch == "cnn" else dims["layers"]
    )
    if arch == "mlp":
        model = MLP(width, layers)
    elif arch == "cnn":
        model = CNN(width, layers)
    else:
        if dims["width"] % dims["heads"]:
            raise ValueError("Transformer width must be divisible by heads")
        model = Transformer(
            **dims,
            seq=config.get("seq", 64),
            checkpoint=config.get("checkpoint", False),
            fast=not config.get("explicit_attention", False),
        )
    model.set_dtype(mx.bfloat16 if config.get("dtype") == "bf16" else mx.float32)
    return model


def parameter_count(model):
    return sum(p.size for _, p in tree_flatten(model.trainable_parameters()))


def optimizer_for(model, name="adamw", learning_rate=0.001, ns_steps=5):
    if name == "sgd":
        optimizer = optim.SGD(learning_rate=learning_rate, momentum=0.9)
    elif name == "adamw":
        optimizer = optim.AdamW(learning_rate=learning_rate)
    elif name == "muon":
        # Hidden linear/conv weights only. Embeddings, head, biases and norms use AdamW.
        def use_muon(path, p):
            return (
                p.ndim >= 2
                and path.endswith("weight")
                and not any(
                    part in path.split(".") for part in ["embed", "position", "head"]
                )
            )

        optimizer = optim.MultiOptimizer(
            [
                optim.Muon(learning_rate=learning_rate, ns_steps=ns_steps),
                optim.AdamW(learning_rate=learning_rate),
            ],
            [use_muon],
        )
    else:
        raise ValueError(f"Unknown optimizer: {name}")
    optimizer.init(model.trainable_parameters())
    return optimizer


def data_batches(config):
    arch, batch = config["arch"], config.get("batch", 4)
    dtype = mx.bfloat16 if config.get("dtype") == "bf16" else mx.float32
    data = []
    for _ in range(4):
        if arch == "transformer":
            vocab = dimensions(config)["vocab"]
            shape = (batch, config.get("seq", 64))
            x, y = (
                mx.random.randint(0, vocab, shape),
                mx.random.randint(0, vocab, shape),
            )
        elif arch == "mlp":
            x, y = (
                mx.random.normal((batch, 128)).astype(dtype),
                mx.random.randint(0, 16, (batch,)),
            )
        else:
            n = config.get("image_size", 32)
            if n < 2 ** (config.get("layers") or 3):
                raise ValueError(
                    "image-size too small for the number of pooling layers"
                )
            x, y = (
                mx.random.normal((batch, n, n, 3)).astype(dtype),
                mx.random.randint(0, 10, (batch,)),
            )
        data.append((x, y))
    mx.eval(data)
    return data
