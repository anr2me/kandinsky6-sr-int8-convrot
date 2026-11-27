"""
convrot_int8_loader.py - read INT8 ConvRot safetensors (int8_tensorwise convention) and rebuild a normal
state dict / diffusers pipeline.

Layout per quantized weight:
    <layer>.weight        int8,   [out, in, *kernel]  (weight, block-rotated by a regular Hadamard matrix)
    <layer>.weight_scale  fp32,   [out, 1]            (per-output-row scale)
    <layer>.comfy_quant   uint8   JSON marker, e.g. {"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}
Everything else is stored in its original dtype.

This loader DEQUANTIZES on load (int8 -> rotate back -> bf16). It saves disk/download size; it does not run
int8 matmuls. For true int8 compute on Linear layers use ComfyUI with int8_tensorwise support / comfy-kitchen.
"""
import functools, json, math, os
import torch
from safetensors import safe_open


@functools.lru_cache(maxsize=None)
def regular_hadamard(n, dtype=torch.float32, device="cpu"):
    """Orthonormal regular Hadamard matrix of order n = 4^k (Kronecker powers of H4, ConvRot paper Thm 3.3)."""
    k = round(math.log(n, 4))
    if 4 ** k != n:
        raise ValueError(f"group size must be a power of 4, got {n}")
    h4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=torch.float32)
    h = torch.ones(1, 1)
    for _ in range(k):
        h = torch.kron(h, h4)
    return (h / math.sqrt(n)).to(device=device, dtype=dtype)


def has_convrot_markers(path):
    """Header-only check (no tensor data is read): does this safetensors file hold INT8 ConvRot tensors?"""
    try:
        with open(path, "rb") as f:
            n = int.from_bytes(f.read(8), "little")
            if n <= 0 or n > 200_000_000:
                return False
            header = json.loads(f.read(n))
    except (OSError, ValueError):
        return False
    return any(k.endswith(".comfy_quant") for k in header)


def read_marker(t):
    return json.loads(t.cpu().numpy().tobytes().decode("utf-8"))


def dequantize_weight(q, scale, group_size=None, dtype=torch.bfloat16):
    """q: int8 [O, I, *K]; scale: fp32 [O, 1]; returns [O, I, *K] in `dtype`. Math runs in fp32."""
    O, I = q.shape[:2]
    w = q.float() * scale.float().reshape(O, *([1] * (q.dim() - 1)))
    if group_size:
        wg = w.reshape(O, I // group_size, group_size, -1)
        H = regular_hadamard(group_size, torch.float32, w.device)
        w = torch.einsum("ogjk,ji->ogik", wg, H).reshape(q.shape)
    return w.to(dtype)


def _dequantize_with_fallback(q, scale, group_size, dtype, compute_device):
    try:
        return dequantize_weight(q.to(compute_device), scale.to(compute_device), group_size, dtype)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return dequantize_weight(q, scale, group_size, dtype)      # retry on CPU


def iter_dequantized(path, dtype=torch.bfloat16, device="cpu", prefix="", compute_device=None, cast_other=True):
    """Yield (name, tensor) pairs of the original (de-quantized) state dict, one tensor at a time.

    dtype          dtype of de-quantized weights (math is always fp32; the cast happens last).
    device         where the yielded tensors live.
    compute_device where the rotation math runs (default: `device`). Falls back to CPU on CUDA OOM.
    prefix         only yield keys that start with it, and strip it (for banks that share one file).
    cast_other     also cast non-quantized floating tensors to `dtype` (False keeps their stored dtype).
    """
    compute_device = compute_device or device
    with safe_open(path, framework="pt", device="cpu") as f:
        keys = list(f.keys())
        bases = {k[: -len(".comfy_quant")] for k in keys if k.endswith(".comfy_quant")}
        skip = {b + s for b in bases for s in (".comfy_quant", ".weight_scale")}
        for k in keys:
            if k in skip or (prefix and not k.startswith(prefix)):
                continue
            t = f.get_tensor(k)
            name = k[len(prefix):]
            if k.endswith(".weight") and k[: -len(".weight")] in bases:
                b = k[: -len(".weight")]
                meta = read_marker(f.get_tensor(b + ".comfy_quant"))
                gs = meta.get("convrot_groupsize") if meta.get("convrot") else None
                t = _dequantize_with_fallback(t, f.get_tensor(b + ".weight_scale"), gs, dtype, compute_device)
            elif cast_other and t.is_floating_point() and dtype is not None:
                t = t.to(dtype)
            yield name, t.to(device)


def load_convrot_int8_state_dict(path, dtype=torch.bfloat16, device="cpu", **kwargs):
    return dict(iter_dequantized(path, dtype=dtype, device=device, **kwargs))


def load_component(cls, root, subfolder, dtype=torch.bfloat16, device="cpu"):
    """Instantiate a diffusers-style component from its config.json and fill it with de-quantized weights."""
    from accelerate import init_empty_weights
    sub = os.path.join(root, subfolder)
    config = cls.load_config(sub)
    with init_empty_weights():
        model = cls.from_config(config)
    sd = load_convrot_int8_state_dict(os.path.join(sub, "diffusion_pytorch_model.safetensors"), dtype, device)
    model.load_state_dict(sd, strict=True, assign=True)
    return model.eval()


def load_pipeline(root, dtype=torch.bfloat16, device="cpu"):
    """Build Kandinsky6SRPipeline from a local copy of this repo (needs a diffusers version that ships it)."""
    import diffusers
    idx = json.load(open(os.path.join(root, "model_index.json")))
    parts = {}
    for name, spec in idx.items():
        if name.startswith("_") or not isinstance(spec, list):
            continue
        cls = getattr(diffusers, spec[1])
        if name == "scheduler":
            parts[name] = cls.from_pretrained(root, subfolder=name)
        else:
            parts[name] = load_component(cls, root, name, dtype, device)
    return getattr(diffusers, idx["_class_name"])(**parts)
