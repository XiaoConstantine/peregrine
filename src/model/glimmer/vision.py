"""Local Glimmer 1.5 image encoder embedded in the serving process.

Only the server supplies executable code. The bridge passes bounded files as
bytes and BF16 tensors by validated name. No model code, network or file URLs.
The scheduler returns control between short stage groups for text decode.
"""

import io
import itertools
import json
import math
import warnings
from functools import partial

import numpy as np
from PIL import Image, PngImagePlugin

Image.MAX_IMAGE_PIXELS = 1 << 24
warnings.filterwarnings("error", category=Image.DecompressionBombWarning)
PngImagePlugin.MAX_TEXT_CHUNK = 1 << 18
PngImagePlugin.MAX_TEXT_MEMORY = 1 << 20


def check_config(config, processor):
    """Only accept the image layout and transforms implemented below."""
    cfg = json.loads(config)
    vc = cfg["vision_config"]
    ip = json.loads(processor)["image_processor"]
    expected = dict(model_type="muse_glimmer_vision", hidden_size=1536,
                    hidden_act="gelu", intermediate_size=8960, layer_norm_eps=1e-5,
                    num_attention_heads=16, num_hidden_layers=50, patch_size=14,
                    patch_temporal=2, merge_size=2, pos_emb_height=32, pos_emb_width=32,
                    use_ij_pos_encoding=True, max_position_embeddings=1024)
    transforms = dict(image_processor_type="MuseGlimmerImageProcessor",
                      do_convert_rgb=True, do_normalize=True, do_rescale=True, do_resize=True,
                      image_mean=[0.5] * 3, image_std=[0.5] * 3, max_image_tokens=4096,
                      merge_size=2, patch_size=14, resample=1, rescale_factor=1/255,
                      temporal_patch_size=2)
    if (cfg["image_token_id"] != 200092 or
            any(vc[k] != v for k, v in expected.items()) or
            vc["rope_parameters"]["rope_type"] != "default" or
            vc["rope_parameters"]["rope_theta"] != 10000 or
            vc["layer_types"] != ["full_attention" if full_layer(i) else "window_attention"
                                 for i in range(50)] or
            any(ip[k] != v for k, v in transforms.items())):
        raise ValueError("unsupported Glimmer vision processor or architecture")


def full_layer(index):
    return index % 4 == 3 or index == 49


def grid(width, height, budget=4096):
    """Keep the checkpoint grid unchanged when it already fits."""
    if not 1 <= budget <= 4096:
        raise ValueError("invalid image token budget")
    if budget != 4096:
        cols, rows = grid(width, height)
        if cols * rows <= budget:
            return cols, rows
    h, w = height / 28, width / 28
    if h * w > budget:
        ratio = w / h
        h = math.sqrt(budget / ratio)
        w = h * ratio
    # The processor uses a set of integer pairs to break equal-error ties.
    choices = set(itertools.product((math.floor(h), math.ceil(h)),
                                    (math.floor(w), math.ceil(w))))
    valid = [(i, j) for i, j in choices if i > 0 and j > 0 and i * j <= budget]
    if not valid:
        # A very thin image must still have one row and one column.
        return (budget, 1) if width >= height else (1, budget)
    rows, cols = min(valid, key=lambda p: abs(p[0] / p[1] - height / width))
    return cols, rows


def _open(data, jpeg):
    # Restrict the codec before parsing. In particular, never permit
    # formats that delegate decoding to a shell command or open other files.
    if not 8 <= len(data) <= 8 << 20:
        raise ValueError("invalid image length")
    try:
        image = Image.open(io.BytesIO(data), formats=("JPEG",) if jpeg else ("PNG",))
    except (Image.DecompressionBombWarning, Image.DecompressionBombError):
        raise OverflowError("image dimensions") from None
    w, h = image.size
    if not w or not h or max(w, h) > 8192 or w * h > Image.MAX_IMAGE_PIXELS:
        image.close()
        raise OverflowError("image dimensions")
    if image.format != ("JPEG" if jpeg else "PNG") or getattr(image, "n_frames", 1) != 1:
        image.close()
        raise ValueError("only still images are supported")
    return image


def probe(data, jpeg, budget=4096):
    with _open(data, jpeg) as im:
        size = im.size
        im.verify()
    return (*size, *grid(*size, budget))


def patches(data, jpeg, cols, rows, budget=4096):
    with _open(data, jpeg) as im:
        if grid(*im.size, budget) != (cols, rows):
            raise ValueError("image grid changed")
        rgb = im.convert("RGB").resize((cols * 28, rows * 28), Image.Resampling.LANCZOS)
    values = np.asarray(rgb, dtype=np.float32)
    values *= np.float32(1 / 255)
    values -= np.float32(0.5)
    values /= np.float32(0.5)
    # The patch embedding expects two identical temporal planes, each
    # channel-major. Glimmer 1.5 uses row-major patch order, then windows.
    blocks = values.reshape(rows * 2, 14, cols * 2, 14, 3).transpose(0, 2, 4, 1, 3)
    return np.repeat(blocks[:, :, None], 2, axis=2).reshape(4 * rows * cols, 1176)


def windows(h, w):
    flat = np.arange(h * w, dtype=np.int32).reshape(h, w)
    if w <= 32 and h <= 32:
        return None, []
    tiles = [flat[y:y + 32, x:x + 32].ravel()
             for y in range(0, h, 32) for x in range(0, w, 32)]
    order = np.concatenate(tiles)
    cuts = np.cumsum([len(tile) for tile in tiles]).tolist()[:-1]
    return (None if np.array_equal(flat.ravel(), order) else order), cuts


def position_grid(h, w):
    # Sample the learned 32 x 32 grid at patch centers with zero padding.
    # The integer subtraction in the reference widens the weights to f64
    # until their final f32 cast.
    def neighbors(n):
        points = (np.arange(n, dtype=np.float32) + 0.5) * (32 / n) - 0.5
        low = np.floor(points).astype(np.int32)
        delta = points - low
        return [(np.clip(i, 0, 31), a * ((i >= 0) & (i < 32)))
                for i, a in ((low, 1 - delta), (low + 1, delta))]

    indices, coeff = [], []
    for (y, a), (x, b) in itertools.product(neighbors(h), neighbors(w)):
        indices.append((32 * y[:, None] + x).ravel())
        coeff.append((a[:, None] * b).ravel())
    return np.stack(indices), np.stack(coeff).astype(np.float32)


def weight_shapes():
    d, f = 1536, 8960
    result = {
        "vision_tower.patch_embedder.patch_embedding.weight": (d, 1176),
        "vision_tower.patch_embedder.position_embedding_table.weight": (1024, d),
        "vision_adapter.fc1.weight": (4096, d * 4),
        "vision_adapter.fc2.weight": (4096, 4096),
        "vision_projection.weight": (6656, 4096),
    }

    def add(name, out, k=None):
        result[name + ".weight"] = (out, k) if k else (out,)
        result[name + ".bias"] = (out,)

    add("vision_tower.ln_pre", d)
    add("vision_tower.ln_post", d)
    for i in range(50):
        p = f"vision_tower.layers.{i}."
        for norm in ("norm1", "norm2"):
            add(p + norm, d)
        for attn in ("q_proj", "k_proj", "v_proj", "proj"):
            add(p + "attn." + attn, d, d)
        add(p + "mlp.fc1", f, d)
        add(p + "mlp.fc2", d, f)
    return result


_shapes = weight_shapes()
_weights = {}
_current = None


def init_mlx(budget):
    global mx, gelu, rotate
    import mlx.core as mx
    import mlx.nn as nn

    mx.set_cache_limit(64 << 20)
    mx.set_memory_limit(budget)
    gelu = mx.compile(nn.gelu, shapeless=True)

    @partial(mx.compile, shapeless=True)
    def rotate(q, k, rq, rk, cos, sin):
        def apply(x, rx):
            element = x.astype(mx.float32) * cos + rx.astype(mx.float32) * sin
            return element.astype(x.dtype)
        return apply(q, rq), apply(k, rk)


def add_weight(name, rows, cols, raw):
    shape = (rows, cols) if cols else (rows,)
    if _shapes.get(name) != shape or name in _weights:
        raise ValueError("unexpected Glimmer tensor")
    # Copy once into MLX-owned storage. The bridge reuses the staging area.
    x = mx.array(np.frombuffer(raw, dtype=np.uint16).reshape(shape)).view(mx.bfloat16)
    mx.eval(x)
    _weights[name] = x


def ready():
    if _weights.keys() != _shapes.keys():
        raise ValueError("incomplete vision weights")
    mx.clear_cache()


def linear(x, name):
    weight = _weights[name + ".weight"]
    bias = _weights.get(name + ".bias")
    return x @ weight.T if bias is None else mx.addmm(bias, x, weight.T)


def norm(x, name):
    return mx.fast.layer_norm(x, _weights[name + ".weight"], _weights[name + ".bias"], 1e-5)


def rotary(h, w, order):
    # Unlike the learned table these coordinates are one-based and (x,y).
    rows, cols = np.indices((h, w), dtype=np.int32)
    pos = np.stack((cols.ravel(), rows.ravel()), axis=-1) + 1
    if order is not None:
        pos = pos[order]
    coords = mx.array(pos, dtype=mx.float32)
    inv = 1.0 / (10000.0 ** (mx.arange(0, 48, 2, dtype=mx.float32) / 48))
    x, y = coords[:, 0:1] * inv, coords[:, 1:2] * inv
    angle = mx.concatenate((x, y, x, y), axis=1)
    return mx.cos(angle)[None, :, None, :], mx.sin(angle)[None, :, None, :]


def attend(q, k, v, cuts):
    # Same 96 -> 128 zero padding and scale as MLX-VLM's fused SDPA.
    def attention(*tensors):
        pads = [(0, 0)] * 3 + [(0, 32)]
        padded = [mx.pad(x, pads) for x in tensors]
        return mx.fast.scaled_dot_product_attention(*padded, scale=96 ** -0.5)[..., :96]

    transposed = [mx.transpose(x, (0, 2, 1, 3)) for x in (q, k, v)]
    if not cuts:
        out = attention(*transposed)
    else:
        groups = [mx.split(x, cuts, axis=2) for x in transposed]
        out = mx.concatenate([attention(*group) for group in zip(*groups)], axis=2)
    return out.transpose(0, 2, 1, 3).reshape(-1, 1536)


def block(x, index, cos, sin, cuts):
    key = f"vision_tower.layers.{index}."
    t = norm(x, key + "norm1")
    q, k, v = (linear(t, key + "attn." + s + "_proj").reshape(1, -1, 16, 96)
               for s in "qkv")

    def half(tensor):
        return mx.concatenate((-tensor[..., 48:], tensor[..., :48]), axis=-1)

    q, k = rotate(q, k, half(q), half(k), cos, sin)
    x = x + linear(attend(q, k, v, cuts), key + "attn.proj")
    t = gelu(linear(norm(x, key + "norm2"), key + "mlp.fc1"))
    return x + linear(t, key + "mlp.fc2")


def prepare(data, jpeg, cols, rows, budget=4096):
    global _current
    _current = (patches(data, jpeg, cols, rows, budget), rows * 2, cols * 2)


def scratch_cache_bytes(h, w):
    # One 1080p BF16 hidden plane is ~32 MiB. The 64 MiB idle limit
    # evicts both MLP intermediates before the next block can reuse them.
    # Keep 24 planes while encoding, within the existing 3 GiB scratch
    # allowance. The largest accepted grid caps this at 1,152 MiB.
    return max(64 << 20, h * w * 1536 * 2 * 24)


def begin():
    global _current
    features, h, w = _current
    mx.set_cache_limit(scratch_cache_bytes(h, w))
    table = _weights["vision_tower.patch_embedder.position_embedding_table.weight"]
    indices, coefficients = position_grid(h, w)
    pos = mx.sum(table[mx.array(indices)] * mx.array(coefficients)[..., None], axis=0)
    x = linear(mx.array(features, dtype=mx.bfloat16), "vision_tower.patch_embedder.patch_embedding")
    x = norm(x + pos.astype(x.dtype), "vision_tower.ln_pre")
    order, cuts = windows(h, w)
    if order is not None:
        x = x[mx.array(order)]
    cos, sin = rotary(h, w, order)
    mx.eval(x, cos, sin)
    _current = (x, h, w, order, cuts, cos, sin)


def layers(start, end):
    global _current
    x, h, w, order, cuts, cos, sin = _current
    for index in range(start, end):
        full = full_layer(index)
        x = block(x, index, cos, sin, [] if full else cuts)
        mx.eval(x)
    _current = (x, h, w, order, cuts, cos, sin)


def project():
    x, h, w, order = _current[:4]
    if order is not None:
        x = x[mx.array(np.argsort(order).astype(np.int32))]
    x = norm(x, "vision_tower.ln_post")
    # Consecutive channels in the adapter are the four spatial offsets
    # for one hidden dimension, not four contiguous 1536-element patches.
    x = x.reshape(h // 2, 2, w // 2, 2, 1536).transpose(0, 2, 4, 1, 3).reshape(-1, 6144)
    x = gelu(linear(x, "vision_adapter.fc1"))
    x = gelu(linear(x, "vision_adapter.fc2"))
    return mx.fast.rms_norm(linear(x, "vision_projection"), None, 1e-5)


def finish():
    result = project()
    mx.eval(result)
    return np.asarray(result.view(mx.uint16)).tobytes()


def clear():
    global _current
    _current = None
    # Called outside the GPU ticket on completion, failure or cancellation.
    # This interpreter is private to the encoder. Projected images live in Zig.
    if "mx" in globals():
        mx.set_cache_limit(64 << 20)
        mx.clear_cache()


def close():
    clear()
    _weights.clear()
    if "mx" in globals():
        mx.clear_cache()
