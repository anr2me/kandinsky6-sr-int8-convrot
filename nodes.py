"""ComfyUI nodes: load the INT8 ConvRot VAE and latent upscaler of Kandinsky 6 VSR.

The official ``kandinsky6-sr`` node pack loads these two models with ``load_state_dict(strict=True)``.
It cannot read INT8 ConvRot files. These nodes run the OFFICIAL loader nodes unchanged, and swap only
the function that reads the weight file while the loader runs:

* VAE:     ``cached_model.safetensors_load_file``  -> returns a de-quantized bf16 state dict
* Upscaler: ``latent_upscaler.resolve_lu_state_dict`` -> returns a de-quantized bf16 state dict

The official loader then builds the module, casts it to the run dtype (bf16, or fp32 on GPUs without
native bf16) and wraps it for ComfyUI model management. The outputs are the official K6_SR_VAE and
K6_LATENT_UPSCALER types, so the official ``Kandinsky6 SR Upscale`` node accepts them.
A normal bf16 file passes through untouched.
"""

from __future__ import annotations

import contextlib
import copy
import importlib
import logging
import sys

import comfy.model_management as mm
import torch

from . import convrot_int8_loader as cr

LOG = logging.getLogger("kandinsky6_sr_int8_convrot")
CATEGORY = "Kandinsky6 SR"
_NOT_FOUND = (
    "The official ComfyUI node pack 'kandinsky6-sr' is not loaded. Install it, restart ComfyUI, "
    "and check the ComfyUI console for import errors."
)


def _find_official():
    """Return (package_name, nodes_module) of the official Kandinsky6 SR node pack."""
    for name, module in list(sys.modules.items()):
        if name.endswith("kandinsky6_vsr.nodes") and hasattr(module, "Kandinsky6SRVAELoader"):
            return name.rsplit(".", 1)[0], module
    raise RuntimeError(_NOT_FOUND)


def _official_module(suffix):
    package, _ = _find_official()
    return importlib.import_module(f"{package}.{suffix}")


@contextlib.contextmanager
def _patched(module, name, replacement):
    original = getattr(module, name)
    setattr(module, name, replacement)
    try:
        yield
    finally:
        setattr(module, name, original)


def _compute_device(choice):
    return torch.device("cpu") if choice == "cpu" else mm.get_torch_device()


def _inputs_like(official_class_name):
    """Same inputs as the official loader (so the same file list appears), plus one optional widget."""
    try:
        _, nodes = _find_official()
        inputs = copy.deepcopy(getattr(nodes, official_class_name).INPUT_TYPES())
    except Exception as error:  # noqa: BLE001 - UI must still render
        LOG.warning("%s", error)
        inputs = {"required": {"official_node_pack_missing": (["install kandinsky6-sr, then restart"],)}}
    inputs.setdefault("optional", {})["dequant_device"] = (
        ["gpu", "cpu"],
        {
            "default": "gpu",
            "tooltip": "Where the INT8 -> bf16 math runs. 'gpu' is fast and falls back to CPU if memory is short.",
        },
    )
    return inputs


def _run_official(official_class_name, kwargs):
    _, nodes = _find_official()
    node = getattr(nodes, official_class_name)()
    return getattr(node, node.FUNCTION)(**kwargs)


class Kandinsky6SRVAELoaderInt8:
    @classmethod
    def INPUT_TYPES(cls):  # noqa: N802 - ComfyUI node API
        return _inputs_like("Kandinsky6SRVAELoader")

    RETURN_TYPES = ("K6_SR_VAE",)
    RETURN_NAMES = ("sr_vae",)
    FUNCTION = "load_vae"
    CATEGORY = CATEGORY
    DESCRIPTION = "Official Kandinsky6 SR VAE loader that also reads INT8 ConvRot files (de-quantized to bf16)."

    def load_vae(self, dequant_device="gpu", **kwargs):
        cached_model = _official_module("runtime.core.components.video_kvae.cached_model")
        device = _compute_device(dequant_device)
        original = cached_model.safetensors_load_file

        def read_weights(path, *args, **kw):
            if not cr.has_convrot_markers(path):
                return original(path, *args, **kw)
            LOG.info("Kandinsky6 SR: de-quantizing INT8 ConvRot VAE %s (math on %s)", path, device)
            return cr.load_convrot_int8_state_dict(
                path, dtype=torch.bfloat16, device="cpu", compute_device=device, cast_other=False
            )

        with _patched(cached_model, "safetensors_load_file", read_weights):
            return _run_official("Kandinsky6SRVAELoader", kwargs)


class Kandinsky6LatentUpscalerLoaderInt8:
    @classmethod
    def INPUT_TYPES(cls):  # noqa: N802 - ComfyUI node API
        return _inputs_like("Kandinsky6LatentUpscalerLoader")

    RETURN_TYPES = ("K6_LATENT_UPSCALER",)
    RETURN_NAMES = ("latent_upscaler",)
    FUNCTION = "load_latent_upscaler"
    CATEGORY = CATEGORY
    DESCRIPTION = (
        "Official Kandinsky6 SR latent-upscaler loader that also reads INT8 ConvRot files (de-quantized to bf16)."
    )

    def load_latent_upscaler(self, dequant_device="gpu", **kwargs):
        lu_module = _official_module("runtime.core.algo.latent_upscaler")
        device = _compute_device(dequant_device)
        original = lu_module.resolve_lu_state_dict
        native_lu_state = lu_module.native_lu_state

        def resolve(checkpoint_path, *args, use_ema=True, state_prefix=None, **kw):
            if not cr.has_convrot_markers(checkpoint_path):
                return original(checkpoint_path, *args, use_ema=use_ema, state_prefix=state_prefix, **kw)
            LOG.info(
                "Kandinsky6 SR: de-quantizing INT8 ConvRot latent upscaler %s (prefix=%r, math on %s)",
                checkpoint_path, state_prefix, device,
            )
            state = cr.load_convrot_int8_state_dict(
                checkpoint_path, dtype=torch.bfloat16, device="cpu", prefix=state_prefix or "",
                compute_device=device, cast_other=False,
            )
            if not state:
                raise KeyError(f"No tensors with prefix {state_prefix!r} in {checkpoint_path}")
            return native_lu_state(state)

        with _patched(lu_module, "resolve_lu_state_dict", resolve):
            return _run_official("Kandinsky6LatentUpscalerLoader", kwargs)


NODE_CLASS_MAPPINGS = {
    "Kandinsky6SRVAELoaderInt8": Kandinsky6SRVAELoaderInt8,
    "Kandinsky6LatentUpscalerLoaderInt8": Kandinsky6LatentUpscalerLoaderInt8,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "Kandinsky6SRVAELoaderInt8": "Kandinsky6 SR VAE Loader (INT8 ConvRot)",
    "Kandinsky6LatentUpscalerLoaderInt8": "Kandinsky6 SR Latent Upscaler Loader (INT8 ConvRot)",
}
