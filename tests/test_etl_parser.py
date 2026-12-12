"""Real PNG reader boundary tests; all images are synthetic, not ETL samples."""

import hashlib
from pathlib import Path

import pytest
from PIL import Image

from src.data import etl_parser


def make_png(root: Path, name: str = "0xa6/000001.png", mode: str = "L") -> Path:
    """Create a tiny asymmetric grayscale fixture for reader behavior."""
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new(mode, (64, 63), 240)
    if mode == "L":
        image.putpixel((0, 0), 16)
        image.putpixel((63, 62), 128)
    image.save(path)
    return path


def test_read_preserves_folder_label_and_pixel_orientation(tmp_path):
    source = tmp_path / "raw"
    path = make_png(source)
    reader = getattr(etl_parser, "read_png_record", None)
    assert callable(reader), "DATA-01 requires a PNG reader for the supplied source"
    sample = reader(path, source)
    assert sample.source_label == "0xa6"
    assert sample.source_record_id == "0xa6/000001.png"
    assert sample.writer_id is None
    assert (sample.width, sample.height, sample.mode) == (64, 63, "L")
    assert sample.pixels[0] == 16
    assert sample.pixels[-1] == 128
    assert sample.pixels[1] == 240
    assert sample.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert reader(path, source).sample_id == sample.sample_id


def test_ids_distinguish_same_filename_in_different_source_classes(tmp_path):
    source = tmp_path / "raw"
    first = make_png(source)
    second = make_png(source, "0xb1/000001.png")
    a = etl_parser.read_png_record(first, source)
    b = etl_parser.read_png_record(second, source)
    assert a.sample_id != b.sample_id
    assert a.sha256 == b.sha256


@pytest.mark.parametrize("folder", ["unknown", "0xzz", "0x100", "0xb1/nested"])
def test_invalid_source_class_layout_has_context(tmp_path, folder):
    source = tmp_path / "raw"
    path = make_png(source, f"{folder}/1.png")
    with pytest.raises(ValueError, match="label|layout"):
        etl_parser.read_png_record(path, source)


def test_corrupt_png_is_reported_with_source_path(tmp_path):
    source = tmp_path / "raw"
    path = source / "0xa6/broken.png"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"this is not a PNG")
    with pytest.raises(ValueError, match="0xa6/broken.png"):
        etl_parser.read_png_record(path, source)


@pytest.mark.parametrize("mode,size", [("RGB", (64, 63)), ("L", (63, 64))])
def test_reader_rejects_unexpected_source_mode_or_shape(tmp_path, mode, size):
    source = tmp_path / "raw"
    path = source / "0xa6/1.png"
    path.parent.mkdir(parents=True)
    Image.new(mode, size).save(path)
    with pytest.raises(ValueError, match="mode|size"):
        etl_parser.read_png_record(path, source)


def test_source_outside_root_is_rejected(tmp_path):
    outside = make_png(tmp_path / "outside")
    root = tmp_path / "raw"
    root.mkdir()
    with pytest.raises(ValueError, match="outside|root"):
        etl_parser.read_png_record(outside, root)


def test_symlink_is_rejected_without_reading_external_data(tmp_path):
    source = tmp_path / "raw"
    external = make_png(tmp_path / "outside")
    link = source / "0xa6/1.png"
    link.parent.mkdir(parents=True)
    try:
        link.symlink_to(external)
    except OSError:
        pytest.skip("OS does not allow this user to create a symlink")
    with pytest.raises(ValueError, match="symlink|outside"):
        etl_parser.read_png_record(link, source)


def test_non_png_bytes_cannot_be_hidden_under_png_extension(tmp_path):
    source = tmp_path / "raw"
    path = source / "0xa6/1.png"
    path.parent.mkdir(parents=True)
    Image.new("L", (64, 63)).save(path, format="BMP")
    with pytest.raises(ValueError, match="PNG"):
        etl_parser.read_png_record(path, source)


def test_file_size_limit_is_checked_before_decoding(tmp_path):
    source = tmp_path / "raw"
    path = make_png(source)
    with pytest.raises(ValueError, match="size limit"):
        etl_parser.read_png_record(path, source, max_bytes=10)


def test_bad_png_crc_is_a_contextual_record_error(tmp_path):
    source = tmp_path / "raw"
    path = make_png(source)
    content = bytearray(path.read_bytes())
    chunk = content.index(b"IDAT")
    content[chunk + 4] ^= 0xFF
    path.write_bytes(content)
    with pytest.raises(ValueError, match="0xa6/000001.png"):
        etl_parser.read_png_record(path, source)
