"""Read the team's already-decoded ETL7 PNG source without preprocessing.

Input: raw/<hex source label>/<record>.png, 64x63 grayscale (L).
Output: immutable pixels and source metadata. Folder labels are preserved verbatim.
This is a PNG-source reader, not a decoder for original binary ETL records.
Writer identity and original binary offsets are unknown for the supplied source.
"""

import hashlib
import io
import re
import warnings
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, UnidentifiedImageError


@dataclass(frozen=True)
class PNGRecord:
    """One verified source PNG, with no inferred character or writer mapping."""

    sample_id: str
    source_label: str
    source_record_id: str
    sha256: str
    width: int
    height: int
    mode: str
    pixels: bytes
    writer_id: str | None = None


def _source_relative_path(path: Path, root: Path) -> Path:
    """Reject escapes, links, and ambiguous class-folder layouts before reading."""
    try:
        relative = path.relative_to(root)
        path.resolve().relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Source path is outside root: {path.name}") from exc
    if any(part.is_symlink() for part in (path, *path.parents) if part != root):
        raise ValueError(f"Source symlink is not allowed: {relative.as_posix()}")
    if len(relative.parts) != 2 or not re.fullmatch(r"0x[0-9a-fA-F]{2}", relative.parts[0]):
        raise ValueError(f"Invalid source label/layout: {relative.as_posix()}")
    return relative


def _png_pixels(content: bytes) -> tuple[bytes, int, int, str]:
    """Verify PNG integrity and original source shape before decoding pixels."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(io.BytesIO(content)) as image:
            if image.format != "PNG":
                raise ValueError("Expected PNG content")
            if image.size != (64, 63) or image.mode != "L":
                raise ValueError(f"Unexpected PNG size/mode: {image.size}/{image.mode}")
            image.verify()
        with Image.open(io.BytesIO(content)) as image:
            image.load()
            return image.tobytes(), image.width, image.height, image.mode


def read_png_record(
    path: str | Path, source_root: str | Path, *, max_bytes: int = 16 * 1024 * 1024
) -> PNGRecord:
    """Read one bounded PNG; raise ValueError with source context on invalid data."""
    if max_bytes <= 0:
        raise ValueError("PNG size limit must be positive")
    root = Path(source_root).resolve(strict=True)
    source = Path(path).absolute()
    relative = _source_relative_path(source, root)
    try:
        with source.open("rb") as handle:
            content = handle.read(max_bytes + 1)
        if len(content) > max_bytes:
            raise ValueError("PNG exceeds size limit")
        pixels, width, height, mode = _png_pixels(content)
    except (
        OSError,
        ValueError,
        SyntaxError,
        UnidentifiedImageError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ) as exc:
        raise ValueError(f"{relative.as_posix()}: {exc}") from exc
    digest = hashlib.sha256(content).hexdigest()
    identity = f"{relative.as_posix()}\0{digest}".encode("utf-8")
    return PNGRecord(
        sample_id=hashlib.sha256(identity).hexdigest(),
        source_label=relative.parts[0],
        source_record_id=relative.as_posix(),
        sha256=digest,
        width=width,
        height=height,
        mode=mode,
        pixels=pixels,
    )
