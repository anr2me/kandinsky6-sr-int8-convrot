"""Find the configuration of a Kandinsky 6 SR model file.

Pure Python: no torch and no ComfyUI. A model file can get its configuration from two places.

1. An EXTERNAL file next to the weights. It always wins, so a user can repair a bad embedded config.
2. The EMBEDDED JSON in the safetensors header (``__metadata__``), the layout of the single-file
   repackages (key ``kandinsky6.component_config``).

External files for the weights ``<folder>/<name>.safetensors``:

* ``<folder>/<name>.json``                      component config (any single file)
* ``<folder>/config.json``                      component config (only if the file is named
                                                ``diffusion_pytorch_model.safetensors``: the official bundle)
* ``<folder>/<name>.scheduler.json``            scheduler config of a transformer (single file)
* ``<folder>/../scheduler/scheduler_config.json``  scheduler config (official bundle layout)
"""

from __future__ import annotations

import functools
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

EMBEDDED_CONFIG_KEY = "kandinsky6.component_config"
EMBEDDED_SCHEDULER_KEY = "kandinsky6.scheduler_config"
COMPONENT_WEIGHTS = "diffusion_pytorch_model.safetensors"
COMPONENT_CONFIG = "config.json"
SCHEDULER_FOLDER = "scheduler"
SCHEDULER_CONFIG = "scheduler_config.json"
_MAX_HEADER_BYTES = 200_000_000


@dataclass(frozen=True)
class FoundConfig:
    """One configuration and where it came from."""

    config: dict[str, Any]  # parsed; keys that start with "_" removed (like the official reader)
    text: str  # the JSON text exactly as stored
    source: str  # "external" or "embedded"
    location: str  # the file, or "<weights> metadata <key>"


# --- safetensors header (no tensor data is read) -----------------------------------------------


@functools.lru_cache(maxsize=512)
def _read_header(path: str, mtime_ns: int, size: int) -> dict[str, Any]:
    del mtime_ns, size  # part of the cache key only
    with open(path, "rb") as handle:
        length = int.from_bytes(handle.read(8), "little")
        if length <= 0 or length > _MAX_HEADER_BYTES:
            raise ValueError("not a safetensors header")
        return json.loads(handle.read(length))


def read_header(path: str | Path) -> dict[str, Any] | None:
    """The JSON header of a safetensors file, or ``None`` if it is not a readable safetensors file."""
    try:
        stat = Path(path).stat()
        return _read_header(str(path), stat.st_mtime_ns, stat.st_size)
    except (OSError, ValueError):
        return None


def embedded_metadata(path: str | Path) -> dict[str, str]:
    header = read_header(path) or {}
    metadata = header.get("__metadata__")
    return metadata if isinstance(metadata, dict) else {}


def tensor_names(path: str | Path) -> tuple[str, ...]:
    return tuple(key for key in (read_header(path) or {}) if key != "__metadata__")


# --- parsing --------------------------------------------------------------------------------------


def _parse_object(text: str, where: str) -> dict[str, Any]:
    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"{where}: invalid JSON ({error.msg}, line {error.lineno}, column {error.colno})") from error
    if not isinstance(data, dict):
        raise ValueError(f"{where}: the configuration must be a JSON object")
    return data


def _from_file(file: Path) -> FoundConfig:
    try:
        text = file.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise ValueError(f"{file}: cannot read the external config ({error})") from error
    data = _parse_object(text, f"{file} (external config)")
    return FoundConfig({k: v for k, v in data.items() if not k.startswith("_")}, text, "external", str(file))


def _from_metadata(weights: Path, key: str) -> FoundConfig | None:
    text = embedded_metadata(weights).get(key)
    if text is None:
        return None
    where = f"{weights} metadata {key}"
    data = _parse_object(text, f"{where} (embedded config)")
    return FoundConfig({k: v for k, v in data.items() if not k.startswith("_")}, text, "embedded", where)


# --- lookup ---------------------------------------------------------------------------------------


def external_component_config_files(weights: str | Path) -> list[Path]:
    weights = Path(weights)
    files = [weights.with_suffix(".json")]
    if weights.name == COMPONENT_WEIGHTS:
        files.append(weights.parent / COMPONENT_CONFIG)
    return files


def external_scheduler_config_files(weights: str | Path) -> list[Path]:
    weights = Path(weights)
    files = [weights.with_suffix(".scheduler.json")]
    if weights.name == COMPONENT_WEIGHTS:
        files.append(weights.parent.parent / SCHEDULER_FOLDER / SCHEDULER_CONFIG)
    return files


def find_component_config(weights: str | Path, *, skip_external: bool = False) -> FoundConfig | None:
    """Component config of ``weights``: external file first, then embedded. ``None`` if there is neither.

    Args:
        weights: The weights file.
        skip_external: Ignore external files. Only for file lists, so a file with a broken external
            config still shows up and the error appears when the user loads it.

    Raises:
        ValueError: If the chosen config is not valid JSON or not a JSON object. A broken external file
            is NOT skipped: the error names it so the user can fix or delete it.
    """
    weights = Path(weights)
    if not skip_external:
        for file in external_component_config_files(weights):
            if file.is_file():
                return _from_file(file)
    return _from_metadata(weights, EMBEDDED_CONFIG_KEY)


def find_scheduler_config(weights: str | Path) -> FoundConfig | None:
    """Scheduler config that belongs to a transformer file: external first, then embedded."""
    weights = Path(weights)
    for file in external_scheduler_config_files(weights):
        if file.is_file():
            return _from_file(file)
    return _from_metadata(weights, EMBEDDED_SCHEDULER_KEY)


def find_sampling_configs(weights: str | Path) -> tuple[FoundConfig | None, FoundConfig | None]:
    """(transformer config, scheduler config) of a transformer file. Each is chosen on its own."""
    return find_component_config(weights), find_scheduler_config(weights)


def is_official_layout(weights: str | Path, transformer: FoundConfig, scheduler: FoundConfig) -> bool:
    """True when both configs are the official bundle files, so nothing has to be rebuilt."""
    weights = Path(weights)
    return (
        weights.name == COMPONENT_WEIGHTS
        and transformer.location == str(weights.parent / COMPONENT_CONFIG)
        and scheduler.location == str(weights.parent.parent / SCHEDULER_FOLDER / SCHEDULER_CONFIG)
    )


def materialize_bundle(transformer_text: str, scheduler_text: str, cache_root: str | Path) -> Path:
    """Write the two configs as a tiny official-layout bundle under ``cache_root``.

    Returns the path where the weights WOULD be (the file need not exist): the official code only
    reads the folders around it. The folder name is a hash of the content, so a changed config
    gets a new folder and old runs are never overwritten.
    """
    digest = hashlib.sha1(f"{transformer_text}\0{scheduler_text}".encode()).hexdigest()[:16]  # noqa: S324
    base = Path(cache_root) / digest
    for folder, name, text in (
        ("transformer", COMPONENT_CONFIG, transformer_text),
        (SCHEDULER_FOLDER, SCHEDULER_CONFIG, scheduler_text),
    ):
        target = base / folder / name
        if not target.is_file() or target.read_text(encoding="utf-8") != text:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
    return base / "transformer" / COMPONENT_WEIGHTS
