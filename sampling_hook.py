"""Let a single-file Kandinsky 6 SR transformer work with the official ``Load Diffusion Model`` hook.

The official pack calls ``attach_bundle_sampling(model, weights_path)`` after every SR DiT load. It
needs ``transformer/config.json`` and ``scheduler/scheduler_config.json`` on disk beside the weights.
This wrapper finds the two configs (external file first, then the safetensors metadata), writes them to
a small cache folder when they are not in the official layout, and calls the OFFICIAL function with a
weights path inside that folder. The official parsing code does all the work.
"""

from __future__ import annotations

import functools
import logging
import tempfile
from pathlib import Path

from . import component_config as cc

LOG = logging.getLogger("kandinsky6_sr_int8_convrot")
_MARKER = "_kandinsky6_sr_int8_convrot_hook"


def cache_root() -> Path:
    try:
        import folder_paths  # noqa: PLC0415 - exists only inside ComfyUI

        return Path(folder_paths.get_temp_directory()) / "kandinsky6_sr_int8_convrot"
    except Exception:  # noqa: BLE001
        return Path(tempfile.gettempdir()) / "kandinsky6_sr_int8_convrot"


def resolve_weights_path(weights_path, root: Path | None = None):
    """The path to give the official function. Unchanged when the official files are all there."""
    transformer, scheduler = cc.find_sampling_configs(weights_path)
    if transformer is None or scheduler is None:
        return weights_path  # the official code raises its own, clear error
    if cc.is_official_layout(weights_path, transformer, scheduler):
        return weights_path
    LOG.info(
        "Kandinsky6 SR: sampling settings of %s from %s (transformer) and %s (scheduler)",
        weights_path, transformer.location, scheduler.location,
    )
    return cc.materialize_bundle(transformer.text, scheduler.text, root or cache_root())


def install(register_module) -> bool:
    """Wrap ``register_module.attach_bundle_sampling`` once. Returns ``True`` if it was installed now."""
    original = getattr(register_module, "attach_bundle_sampling", None)
    if original is None or getattr(original, _MARKER, False):
        return False

    @functools.wraps(original)
    def attach_bundle_sampling(model_patcher, weights_path, *args, **kwargs):
        return original(model_patcher, resolve_weights_path(weights_path), *args, **kwargs)

    setattr(attach_bundle_sampling, _MARKER, True)
    register_module.attach_bundle_sampling = attach_bundle_sampling
    return True
