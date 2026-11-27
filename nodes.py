"""ComfyUI nodes: load the INT8 ConvRot or single-file VAE and latent upscaler of Kandinsky 6 VSR.

The official ``kandinsky6-sr`` node pack loads these two models from a Diffusers bundle folder
(``config.json`` beside the weights) with ``load_state_dict(strict=True)``. These nodes run the OFFICIAL
loader nodes and change only small helpers while the loader runs:

* file lists and paths also cover ``models/vae`` and ``models/upscale_models`` (single files);
* the component config comes from an external file next to the weights first, then from the
  ``kandinsky6.component_config`` JSON embedded in the safetensors header (see ``component_config.py``);
* the weight reader de-quantizes INT8 ConvRot tensors to bf16 (a normal bf16 file is read as before).

The outputs are the official K6_SR_VAE and K6_LATENT_UPSCALER types. The official loader still builds
the module, casts it to the run dtype and wraps it for ComfyUI model management.

A single-file TRANSFORMER loads with the stock ``Load Diffusion Model`` node. ``sampling_hook`` lets the
official hook find its sampler settings in the file metadata (or in sidecar files).
"""

from __future__ import annotations

import contextlib
import copy
import importlib
import logging
import sys
from pathlib import Path

import comfy.model_management as mm
import folder_paths
import torch

from . import component_config as cc
from . import convrot_int8_loader as cr
from . import sampling_hook

LOG = logging.getLogger("kandinsky6_sr_int8_convrot")
CATEGORY = "Kandinsky6 SR"
EXTRA_FOLDERS = ("vae", "upscale_models")  # where single-file repackages are kept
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


def ensure_hooks() -> bool:
    """Install the single-file transformer hook once the official pack is loaded. Safe to call often."""
    try:
        register = _official_module("register")
    except Exception:  # noqa: BLE001 - official pack not loaded (yet)
        return False
    installed = sampling_hook.install(register)
    if installed:
        LOG.info("Kandinsky6 SR: single-file transformer support is active")
    return installed


@contextlib.contextmanager
def _patched(module, name, replacement):
    if not hasattr(module, name):
        raise RuntimeError(
            f"The official node pack has no '{name}' in {module.__name__}. "
            "It changed since these nodes were written. Update this node pack."
        )
    original = getattr(module, name)
    setattr(module, name, replacement)
    try:
        yield
    finally:
        setattr(module, name, original)


def _compute_device(choice):
    return torch.device("cpu") if choice == "cpu" else mm.get_torch_device()


# --- single-file aware helpers (they replace the official module-level helpers during one call) ----------


def _single_file_helpers(nodes, listing=False):
    original_files = nodes._model_files
    original_path = nodes._full_model_path
    original_config = nodes._diffusers_config

    def model_files():
        names = set(original_files())
        for folder in EXTRA_FOLDERS:
            try:
                names.update(folder_paths.get_filename_list(folder))
            except (KeyError, OSError):
                continue
        return sorted(names)

    def full_model_path(name):
        found = original_path(name)
        if found:
            return found
        for folder in EXTRA_FOLDERS:
            path = folder_paths.get_full_path(folder, name)
            if path:
                return Path(path)
        return None

    def diffusers_config(path):
        try:
            found = cc.find_component_config(path)
        except ValueError as error:
            LOG.warning("Kandinsky6 SR: %s", error)
            if not listing:
                raise  # loading: stop with a message that names the broken file
            try:  # listing: keep the file visible (embedded config); the error shows when it is loaded
                found = cc.find_component_config(path, skip_external=True)
            except ValueError:
                found = None
        return found.config if found is not None else original_config(path)

    return {"_model_files": model_files, "_full_model_path": full_model_path, "_diffusers_config": diffusers_config}


def _enter_helpers(stack, nodes, listing=False):
    for name, replacement in _single_file_helpers(nodes, listing).items():
        stack.enter_context(_patched(nodes, name, replacement))


def _selected_path(nodes, kwargs):
    """The weights file the user selected (the first input value that names a model file)."""
    for value in kwargs.values():
        if isinstance(value, str):
            path = nodes._full_model_path(value)
            if path:
                return Path(path)
    return None


def _kvae_architecture(config):
    """The official KVAE architecture reader, fed with an already chosen config instead of ``config.json``."""
    bundle = _official_module("runtime.pipeline.diffusers_bundle")
    with _patched(bundle, "read_component_config", lambda _folder: config):
        return bundle.kvae_architecture(Path("<kvae config>"))


def _lu_bank(config, path):
    """The official latent-upscaler bank conf for one weights file (single file or bundle).

    The entry layout and the state-prefix rule follow ``lu_bank_conf_from_component`` of the official
    ``kandinsky6-sr`` node pack (https://github.com/kandinskylab/kandinsky-6-sr, MIT License,
    Copyright (c) 2026 kandinskylab).
    """
    from omegaconf import OmegaConf  # noqa: PLC0415 - ComfyUI already depends on it through the official pack

    bundle = _official_module("runtime.pipeline.diffusers_bundle")
    models = config.get("models")
    if not isinstance(models, list) or not models:
        raise ValueError(f"{path}: the latent upscaler config has no 'models' list")
    names = cc.tensor_names(path)

    def prefix(target_scale):
        published = bundle.lu_state_prefix(target_scale)
        older = f"_models.{target_scale}."
        if not any(key.startswith(published) for key in names) and any(key.startswith(older) for key in names):
            return older
        return published

    entries = [
        {
            "target_scale": item["target_scale"],
            "model": item["model"],
            "checkpoint": str(path),
            "state_prefix": prefix(item["target_scale"]),
        }
        for item in models
    ]
    return OmegaConf.create({"latent_upscaler": {"enabled": True, "models": entries}})


def _inputs_like(official_class_name):
    """Same inputs as the official loader, with single files in the lists, plus one optional widget."""
    ensure_hooks()
    try:
        _, nodes = _find_official()
        with contextlib.ExitStack() as stack:
            _enter_helpers(stack, nodes, listing=True)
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


def _run_official(nodes, official_class_name, kwargs):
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
    DESCRIPTION = (
        "Official Kandinsky6 SR VAE loader that also reads single files and INT8 ConvRot files "
        "(de-quantized to bf16)."
    )

    def load_vae(self, dequant_device="gpu", **kwargs):
        ensure_hooks()
        _, nodes = _find_official()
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

        with contextlib.ExitStack() as stack:
            _enter_helpers(stack, nodes)
            path = _selected_path(nodes, kwargs)
            found = cc.find_component_config(path) if path else None
            if found is not None:
                LOG.info("Kandinsky6 SR: VAE config from %s (%s)", found.location, found.source)
                stack.enter_context(_patched(nodes, "kvae_architecture", lambda _folder: _kvae_architecture(found.config)))
            stack.enter_context(_patched(cached_model, "safetensors_load_file", read_weights))
            return _run_official(nodes, "Kandinsky6SRVAELoader", kwargs)


class Kandinsky6LatentUpscalerLoaderInt8:
    @classmethod
    def INPUT_TYPES(cls):  # noqa: N802 - ComfyUI node API
        return _inputs_like("Kandinsky6LatentUpscalerLoader")

    RETURN_TYPES = ("K6_LATENT_UPSCALER",)
    RETURN_NAMES = ("latent_upscaler",)
    FUNCTION = "load_latent_upscaler"
    CATEGORY = CATEGORY
    DESCRIPTION = (
        "Official Kandinsky6 SR latent-upscaler loader that also reads single files and INT8 ConvRot files "
        "(de-quantized to bf16)."
    )

    def load_latent_upscaler(self, dequant_device="gpu", **kwargs):
        ensure_hooks()
        _, nodes = _find_official()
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

        with contextlib.ExitStack() as stack:
            _enter_helpers(stack, nodes)
            path = _selected_path(nodes, kwargs)
            found = cc.find_component_config(path) if path else None
            if found is not None:
                LOG.info("Kandinsky6 SR: latent upscaler config from %s (%s)", found.location, found.source)
                stack.enter_context(
                    _patched(nodes, "lu_bank_conf_from_component", lambda _folder: _lu_bank(found.config, path))
                )
            stack.enter_context(_patched(lu_module, "resolve_lu_state_dict", resolve))
            return _run_official(nodes, "Kandinsky6LatentUpscalerLoader", kwargs)


def _on_prompt(json_data):
    ensure_hooks()
    return json_data


def _register_prompt_handler():
    try:
        from server import PromptServer  # noqa: PLC0415 - only inside ComfyUI

        instance = getattr(PromptServer, "instance", None)
        if instance is not None:
            instance.add_on_prompt_handler(_on_prompt)
    except Exception:  # noqa: BLE001
        LOG.debug("Kandinsky6 SR: prompt handler not registered", exc_info=True)


ensure_hooks()  # the official pack may load after this one: the prompt handler retries before each run
_register_prompt_handler()

NODE_CLASS_MAPPINGS = {
    "Kandinsky6SRVAELoaderInt8": Kandinsky6SRVAELoaderInt8,
    "Kandinsky6LatentUpscalerLoaderInt8": Kandinsky6LatentUpscalerLoaderInt8,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "Kandinsky6SRVAELoaderInt8": "Kandinsky6 SR VAE Loader (INT8 ConvRot)",
    "Kandinsky6LatentUpscalerLoaderInt8": "Kandinsky6 SR Latent Upscaler Loader (INT8 ConvRot)",
}
