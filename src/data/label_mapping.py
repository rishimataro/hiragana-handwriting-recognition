"""Verified ETL7 JIS X 0201 codebook and canonical 46-class Hiragana label mapping.

ETL7 M-Type records store 1-byte JIS X 0201 (8-bit half-width kana) character codes:
- 46 basic Hiragana codes: 0xb1..0xdc (あ..わ), 0xa6 (を), 0xdd (ん).
- 2 standalone diacritic codes excluded from the 46-class contract: 0xde (゛), 0xdf (゜).

Never decode folder names with chr(int(code, 16)), which maps to ISO-8859-1 / Latin-1.
Canonical class indices 0..45 follow standard Gojuon order (あ=0 .. わ=43, を=44, ん=45).
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
ENCODING_STANDARD = "JIS_X_0201_8BIT_KANA"
CLASS_ORDER = "gojuon"
DEFAULT_NUM_CLASSES = 46

# (index, character, unicode, romaji, source_code, jis_x0201_hex)
_ETL7_GOJUON_TABLE: tuple[tuple[int, str, str, str, str, str], ...] = (
    (0, "あ", "U+3042", "a", "0xb1", "0xB1"),
    (1, "い", "U+3044", "i", "0xb2", "0xB2"),
    (2, "う", "U+3046", "u", "0xb3", "0xB3"),
    (3, "え", "U+3048", "e", "0xb4", "0xB4"),
    (4, "お", "U+304A", "o", "0xb5", "0xB5"),
    (5, "か", "U+304B", "ka", "0xb6", "0xB6"),
    (6, "き", "U+304D", "ki", "0xb7", "0xB7"),
    (7, "く", "U+304F", "ku", "0xb8", "0xB8"),
    (8, "け", "U+3051", "ke", "0xb9", "0xB9"),
    (9, "こ", "U+3053", "ko", "0xba", "0xBA"),
    (10, "さ", "U+3055", "sa", "0xbb", "0xBB"),
    (11, "し", "U+3057", "shi", "0xbc", "0xBC"),
    (12, "す", "U+3059", "su", "0xbd", "0xBD"),
    (13, "せ", "U+305B", "se", "0xbe", "0xBE"),
    (14, "そ", "U+305D", "so", "0xbf", "0xBF"),
    (15, "た", "U+305F", "ta", "0xc0", "0xC0"),
    (16, "ち", "U+3061", "chi", "0xc1", "0xC1"),
    (17, "つ", "U+3064", "tsu", "0xc2", "0xC2"),
    (18, "て", "U+3066", "te", "0xc3", "0xC3"),
    (19, "と", "U+3068", "to", "0xc4", "0xC4"),
    (20, "な", "U+306A", "na", "0xc5", "0xC5"),
    (21, "に", "U+306B", "ni", "0xc6", "0xC6"),
    (22, "ぬ", "U+306C", "nu", "0xc7", "0xC7"),
    (23, "ね", "U+306D", "ne", "0xc8", "0xC8"),
    (24, "の", "U+306E", "no", "0xc9", "0xC9"),
    (25, "は", "U+306F", "ha", "0xca", "0xCA"),
    (26, "ひ", "U+3072", "hi", "0xcb", "0xCB"),
    (27, "ふ", "U+3075", "fu", "0xcc", "0xCC"),
    (28, "へ", "U+3078", "he", "0xcd", "0xCD"),
    (29, "ほ", "U+307B", "ho", "0xce", "0xCE"),
    (30, "ま", "U+307E", "ma", "0xcf", "0xCF"),
    (31, "み", "U+307F", "mi", "0xd0", "0xD0"),
    (32, "む", "U+3080", "mu", "0xd1", "0xD1"),
    (33, "め", "U+3081", "me", "0xd2", "0xD2"),
    (34, "も", "U+3082", "mo", "0xd3", "0xD3"),
    (35, "や", "U+3084", "ya", "0xd4", "0xD4"),
    (36, "ゆ", "U+3086", "yu", "0xd5", "0xD5"),
    (37, "よ", "U+3088", "yo", "0xd6", "0xD6"),
    (38, "ら", "U+3089", "ra", "0xd7", "0xD7"),
    (39, "り", "U+308A", "ri", "0xd8", "0xD8"),
    (40, "る", "U+308B", "ru", "0xd9", "0xD9"),
    (41, "れ", "U+308C", "re", "0xda", "0xDA"),
    (42, "ろ", "U+308D", "ro", "0xdb", "0xDB"),
    (43, "わ", "U+308F", "wa", "0xdc", "0xDC"),
    (44, "を", "U+3092", "wo", "0xa6", "0xA6"),
    (45, "ん", "U+3093", "n", "0xdd", "0xDD"),
)

_ETL7_EXCLUDED_TABLE: tuple[tuple[str, str, str, str, str], ...] = (
    ("0xde", "0xDE", "゛", "U+309B", "out_of_scope_diacritic_dakuten"),
    ("0xdf", "0xDF", "゜", "U+309C", "out_of_scope_diacritic_handakuten"),
)

BASIC_HIRAGANA_SET: frozenset[str] = frozenset(row[1] for row in _ETL7_GOJUON_TABLE)
_HEX_CODE_RE = re.compile(r"^0x[0-9a-f]{2}$")


def normalize_source_code(code: str) -> str:
    """Normalize a 1-byte hex folder code to lowercase '0xhh' form."""
    normalized = code.strip().lower()
    if not _HEX_CODE_RE.fullmatch(normalized):
        raise ValueError(f"Invalid hex source_code format: {code!r}")
    return normalized


@dataclass(frozen=True)
class ClassEntry:
    """One immutable basic Hiragana class entry in 0..45."""

    index: int
    character: str
    unicode: str
    romaji: str
    source_code: str
    jis_x0201_hex: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "character": self.character,
            "unicode": self.unicode,
            "romaji": self.romaji,
            "source_code": self.source_code,
            "jis_x0201_hex": self.jis_x0201_hex,
        }


@dataclass(frozen=True)
class ExcludedCodeEntry:
    """One out-of-scope ETL7 source folder code explicitly excluded from training."""

    source_code: str
    jis_x0201_hex: str
    character: str
    unicode: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_code": self.source_code,
            "jis_x0201_hex": self.jis_x0201_hex,
            "character": self.character,
            "unicode": self.unicode,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class LabelMapping:
    """Validated bijective mapping between 46 basic Hiragana characters and labels 0..45."""

    schema_version: int
    dataset_version: str
    source_version: str
    encoding_standard: str
    class_order: str
    num_classes: int
    classes: tuple[ClassEntry, ...]
    excluded_source_codes: tuple[ExcludedCodeEntry, ...]

    def source_to_entry(self, source_code: str) -> ClassEntry:
        normalized = normalize_source_code(source_code)
        for entry in self.classes:
            if entry.source_code == normalized:
                return entry
        raise KeyError(f"Unmapped basic Hiragana source_code: {source_code!r}")

    def source_to_index(self, source_code: str) -> int:
        return self.source_to_entry(source_code).index

    def source_to_character(self, source_code: str) -> str:
        return self.source_to_entry(source_code).character

    def index_to_character(self, index: int) -> str:
        if 0 <= index < len(self.classes) and self.classes[index].index == index:
            return self.classes[index].character
        raise KeyError(f"Class index out of range 0..{self.num_classes - 1}: {index!r}")

    def character_to_index(self, character: str) -> int:
        for entry in self.classes:
            if entry.character == character:
                return entry.index
        raise KeyError(f"Unknown basic Hiragana character: {character!r}")

    def is_excluded_source_code(self, source_code: str) -> bool:
        normalized = normalize_source_code(source_code)
        return any(item.source_code == normalized for item in self.excluded_source_codes)

    def excluded_reason(self, source_code: str) -> str:
        normalized = normalize_source_code(source_code)
        for item in self.excluded_source_codes:
            if item.source_code == normalized:
                return item.reason
        raise KeyError(f"Source code is not in excluded list: {source_code!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "dataset_version": self.dataset_version,
            "source_version": self.source_version,
            "encoding_standard": self.encoding_standard,
            "class_order": self.class_order,
            "num_classes": self.num_classes,
            "classes": [entry.to_dict() for entry in self.classes],
            "excluded_source_codes": [item.to_dict() for item in self.excluded_source_codes],
        }


def build_etl7_hiragana_mapping(*, dataset_version: str, source_version: str) -> LabelMapping:
    """Build and validate the canonical 46-class ETL7 Hiragana mapping."""
    payload = {
        "schema_version": SCHEMA_VERSION,
        "dataset_version": dataset_version,
        "source_version": source_version,
        "encoding_standard": ENCODING_STANDARD,
        "class_order": CLASS_ORDER,
        "num_classes": DEFAULT_NUM_CLASSES,
        "classes": [
            {
                "index": idx,
                "character": char,
                "unicode": cp,
                "romaji": romaji,
                "source_code": code,
                "jis_x0201_hex": jis_hex,
            }
            for idx, char, cp, romaji, code, jis_hex in _ETL7_GOJUON_TABLE
        ],
        "excluded_source_codes": [
            {
                "source_code": code,
                "jis_x0201_hex": jis_hex,
                "character": char,
                "unicode": cp,
                "reason": reason,
            }
            for code, jis_hex, char, cp, reason in _ETL7_EXCLUDED_TABLE
        ],
    }
    return validate_mapping_payload(payload, expected_num_classes=DEFAULT_NUM_CLASSES)


def validate_mapping_payload(
    payload: dict[str, Any], *, expected_num_classes: int = DEFAULT_NUM_CLASSES
) -> LabelMapping:
    """Validate bijection, contiguous indices 0..45, and basic-Hiragana scope."""
    if not isinstance(payload, dict):
        raise ValueError("Mapping payload must be a JSON object")
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Unsupported mapping schema_version: {payload.get('schema_version')!r}")
    dataset_version = str(payload.get("dataset_version", "")).strip()
    source_version = str(payload.get("source_version", "")).strip()
    if not dataset_version:
        raise ValueError("Mapping dataset_version must be nonempty")
    if not source_version:
        raise ValueError("Mapping source_version must be nonempty")
    encoding_standard = str(payload.get("encoding_standard", "")).strip()
    class_order = str(payload.get("class_order", "")).strip()
    if not encoding_standard or not class_order:
        raise ValueError("Mapping encoding_standard and class_order must be nonempty")

    num_classes = payload.get("num_classes")
    if num_classes != expected_num_classes:
        raise ValueError(f"Expected num_classes == {expected_num_classes}, got {num_classes!r}")
    raw_classes = payload.get("classes")
    if not isinstance(raw_classes, list) or len(raw_classes) != expected_num_classes:
        raise ValueError(f"Expected exactly {expected_num_classes} class entries")

    raw_excluded = payload.get("excluded_source_codes", [])
    if not isinstance(raw_excluded, list):
        raise ValueError("excluded_source_codes must be a list")

    excluded_entries: list[ExcludedCodeEntry] = []
    excluded_codes: set[str] = set()
    for item in raw_excluded:
        code = normalize_source_code(str(item["source_code"]))
        if code in excluded_codes:
            raise ValueError(f"Duplicate excluded source_code: {code}")
        excluded_codes.add(code)
        excluded_entries.append(
            ExcludedCodeEntry(
                source_code=code,
                jis_x0201_hex=str(item["jis_x0201_hex"]).strip(),
                character=str(item["character"]),
                unicode=str(item["unicode"]).strip(),
                reason=str(item["reason"]).strip(),
            )
        )

    entries: list[ClassEntry] = []
    seen_chars: set[str] = set()
    seen_codes: set[str] = set()
    for expected_idx, item in enumerate(raw_classes):
        idx = item.get("index")
        if not isinstance(idx, int) or isinstance(idx, bool) or idx != expected_idx:
            raise ValueError(
                f"Class indices must be contiguous 0..{expected_num_classes - 1}; "
                f"expected {expected_idx}, got {idx!r}"
            )
        character = str(item.get("character", ""))
        if character not in BASIC_HIRAGANA_SET:
            raise ValueError(
                f"Character {character!r} at index {idx} is outside the 46 basic Hiragana set"
            )
        if character in seen_chars:
            raise ValueError(f"Duplicate character in mapping: {character!r}")
        seen_chars.add(character)

        code = normalize_source_code(str(item.get("source_code", "")))
        if code in seen_codes:
            raise ValueError(f"Duplicate source_code in mapping: {code!r}")
        if code in excluded_codes:
            raise ValueError(f"Active class source_code overlaps excluded code: {code!r}")
        seen_codes.add(code)

        entries.append(
            ClassEntry(
                index=idx,
                character=character,
                unicode=f"U+{ord(character):04X}",
                romaji=str(item.get("romaji", "")).strip(),
                source_code=code,
                jis_x0201_hex=f"0x{int(code, 16):02X}",
            )
        )

    return LabelMapping(
        schema_version=SCHEMA_VERSION,
        dataset_version=dataset_version,
        source_version=source_version,
        encoding_standard=encoding_standard,
        class_order=class_order,
        num_classes=expected_num_classes,
        classes=tuple(entries),
        excluded_source_codes=tuple(excluded_entries),
    )


def write_label_mapping(mapping: LabelMapping, path: str | Path, *, overwrite: bool = False) -> str:
    """Serialize validated LabelMapping deterministically and return its SHA256 hex digest."""
    validated = validate_mapping_payload(
        mapping.to_dict(), expected_num_classes=mapping.num_classes
    )
    target = Path(path)
    if target.exists() and not overwrite:
        raise FileExistsError(f"Label mapping already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(validated.to_dict(), ensure_ascii=False, indent=2) + "\n"
    content = serialized.encode("utf-8")
    target.write_bytes(content)
    return hashlib.sha256(content).hexdigest()


def load_label_mapping(
    path: str | Path, *, expected_num_classes: int = DEFAULT_NUM_CLASSES
) -> LabelMapping:
    """Load and validate a canonical label_mapping.json file."""
    source = Path(path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    return validate_mapping_payload(payload, expected_num_classes=expected_num_classes)
