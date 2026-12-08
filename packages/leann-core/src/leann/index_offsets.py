import os
import pickle
from pathlib import Path


def replace_file(path: str | Path, data: bytes) -> None:
    """Write ``path`` whole or not at all: a temporary file beside it, synced to disk, then
    renamed over it, so that a crash leaves the old file or the new one, never a torn one."""
    path = Path(path)
    tmp_path = path.with_name(f"{path.name}.tmp")
    with open(tmp_path, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def write_offset_map(path: str | Path, offset_map: dict[str, int]) -> None:
    replace_file(path, pickle.dumps(offset_map))


class _OffsetMapUnpickler(pickle.Unpickler):
    """Deserialize only the primitive container used by legacy offset maps."""

    def find_class(self, module: str, name: str):
        raise pickle.UnpicklingError(
            f"Global object {module}.{name} is not allowed in a passage offset map"
        )

    def persistent_load(self, pid):
        raise pickle.UnpicklingError(
            "Persistent references are not allowed in a passage offset map"
        )


def load_offset_map(path: str | Path) -> dict[str, int]:
    # Builtin open, not Path.open: Path("") normalizes to ".", which would turn the
    # FileNotFoundError callers rely on for a missing index into IsADirectoryError.
    with open(path, "rb") as handle:
        data = _OffsetMapUnpickler(handle).load()

    if not isinstance(data, dict):
        raise pickle.UnpicklingError("Passage offset map must be a dictionary")

    offsets: dict[str, int] = {}
    for key, offset in data.items():
        if isinstance(key, bool) or not isinstance(key, (str, int)):
            raise pickle.UnpicklingError("Passage offset map keys must be strings or integers")
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise pickle.UnpicklingError("Passage offset map values must be non-negative integers")
        normalized_key = str(key)
        if normalized_key in offsets:
            raise pickle.UnpicklingError("Passage offset map contains duplicate passage IDs")
        offsets[normalized_key] = offset
    return offsets
