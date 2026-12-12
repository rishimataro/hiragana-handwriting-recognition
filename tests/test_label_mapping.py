"""Unit tests for ETL7 JIS X 0201 Hiragana codebook and label_mapping.json contract."""

import hashlib
import json
from pathlib import Path

import pytest

from src.data import label_mapping


def test_etl7_jis_x0201_codebook_bijection_and_gojuon_order() -> None:
    mapping = label_mapping.build_etl7_hiragana_mapping(
        dataset_version="synthetic-clean-v1",
        source_version="synthetic-raw-v1",
    )
    assert mapping.schema_version == 1
    assert mapping.encoding_standard == "JIS_X_0201_8BIT_KANA"
    assert mapping.class_order == "gojuon"
    assert mapping.num_classes == 46
    assert len(mapping.classes) == 46

    indices = [entry.index for entry in mapping.classes]
    characters = [entry.character for entry in mapping.classes]
    source_codes = [entry.source_code for entry in mapping.classes]

    assert indices == list(range(46))
    assert len(set(characters)) == 46
    assert len(set(source_codes)) == 46

    # Key Gojuon boundary anchors (especially 0xa6 'を' at index 44, not 0)
    assert mapping.source_to_index("0xb1") == 0
    assert mapping.source_to_character("0xb1") == "あ"
    assert mapping.source_to_index("0xdc") == 43
    assert mapping.source_to_character("0xdc") == "わ"
    assert mapping.source_to_index("0xa6") == 44
    assert mapping.source_to_character("0xa6") == "を"
    assert mapping.source_to_index("0xdd") == 45
    assert mapping.source_to_character("0xdd") == "ん"

    # Case-insensitive normalized lookup and reverse bijection
    assert mapping.source_to_index("0xA6") == 44
    for entry in mapping.classes:
        assert mapping.index_to_character(entry.index) == entry.character
        assert mapping.character_to_index(entry.character) == entry.index
        assert mapping.source_to_index(entry.source_code) == entry.index
        # Guard against naive Unicode/Latin-1 chr(int(code, 16))
        assert chr(int(entry.source_code, 16)) != entry.character

    # Diacritics 0xde and 0xdf must be explicitly excluded, never mapped to 0..45
    excluded_codes = {item.source_code for item in mapping.excluded_source_codes}
    assert excluded_codes == {"0xde", "0xdf"}
    assert mapping.is_excluded_source_code("0xde") is True
    assert mapping.is_excluded_source_code("0xDF") is True
    assert mapping.is_excluded_source_code("0xa6") is False
    assert "dakuten" in mapping.excluded_reason("0xde")
    assert "handakuten" in mapping.excluded_reason("0xdf")

    with pytest.raises(KeyError):
        mapping.source_to_index("0xde")
    with pytest.raises(KeyError):
        mapping.source_to_index("0xaa")
    with pytest.raises(KeyError):
        mapping.index_to_character(46)
    with pytest.raises(KeyError):
        mapping.character_to_index("が")
    with pytest.raises(KeyError):
        mapping.excluded_reason("0xb1")
    with pytest.raises(ValueError, match="hex source_code"):
        label_mapping.normalize_source_code("invalid")


def test_label_mapping_json_determinism_roundtrip_and_overwrite_guard(tmp_path: Path) -> None:
    mapping = label_mapping.build_etl7_hiragana_mapping(
        dataset_version="synthetic-clean-v1",
        source_version="synthetic-raw-v1",
    )
    first_path = tmp_path / "manifests_a/label_mapping.json"
    second_path = tmp_path / "manifests_b/label_mapping.json"

    sha_a = label_mapping.write_label_mapping(mapping, first_path)
    sha_b = label_mapping.write_label_mapping(mapping, second_path)

    assert first_path.read_bytes() == second_path.read_bytes()
    assert sha_a == sha_b == hashlib.sha256(first_path.read_bytes()).hexdigest()

    reloaded = label_mapping.load_label_mapping(first_path)
    assert reloaded == mapping

    with pytest.raises(FileExistsError):
        label_mapping.write_label_mapping(mapping, first_path, overwrite=False)

    # Explicit overwrite=True succeeds cleanly
    sha_overwritten = label_mapping.write_label_mapping(mapping, first_path, overwrite=True)
    assert sha_overwritten == sha_a


@pytest.mark.parametrize(
    "mutator,match",
    [
        (lambda d: d.update({"dataset_version": "   "}), "dataset_version"),
        (lambda d: d.update({"num_classes": 48}), "num_classes"),
        (lambda d: d["classes"].pop(), "46"),
        (lambda d: d["classes"][44].update({"index": 99}), "contiguous|index"),
        (lambda d: d["classes"][1].update({"character": "あ"}), "duplicate|character"),
        (lambda d: d["classes"][1].update({"source_code": "0xb1"}), "duplicate|source_code"),
        (lambda d: d["classes"][1].update({"character": "が"}), "basic Hiragana|voiced|character"),
        (lambda d: d["classes"][1].update({"character": "ぁ"}), "basic Hiragana|small|character"),
        (lambda d: d["classes"][1].update({"character": "ア"}), "basic Hiragana|character"),
        (lambda d: d["classes"][1].update({"source_code": "0xde"}), "overlap|excluded"),
    ],
)
def test_validate_mapping_payload_rejects_invalid_contracts(mutator, match: str) -> None:
    base = label_mapping.build_etl7_hiragana_mapping(
        dataset_version="synthetic-clean-v1",
        source_version="synthetic-raw-v1",
    ).to_dict()
    payload = json.loads(json.dumps(base, ensure_ascii=False))
    mutator(payload)
    with pytest.raises(ValueError, match=match):
        label_mapping.validate_mapping_payload(payload)
