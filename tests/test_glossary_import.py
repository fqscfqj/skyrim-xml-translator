"""Tests for the unified glossary import parser (JSONv2 + CSV/TSV compatible)."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import mock_open, patch

from src.rag.glossary_import import (
    GlossaryImportError,
    MAX_GLOSSARY_IMPORT_BYTES,
    parse_delimited_text,
    parse_glossary_file,
    parse_json_text,
)


class DelimitedImportTests(unittest.TestCase):
    def test_unique_terms_require_linear_normalization_work(self):
        from src.rag import glossary_import

        count = 2000
        text = "\n".join(f"Nord Blade {i},译文{i}" for i in range(count))
        with patch.object(glossary_import, "_normalize_import_key",
                          wraps=glossary_import._normalize_import_key) as normalize:
            result = parse_delimited_text(text, delimiter=",")
        self.assertEqual(len(result.terms), count)
        self.assertLessEqual(normalize.call_count, count * 3)

    def test_bulk_deletes_require_linear_normalization_work(self):
        from src.rag import glossary_import

        count = 1000
        rows = ["term,translation,domain,op"]
        rows.extend(f"Nord Blade {i},译文{i},weapon,upsert" for i in range(count))
        rows.extend(f"nord blade {i},,,delete" for i in range(count))
        with patch.object(glossary_import, "_normalize_import_key",
                          wraps=glossary_import._normalize_import_key) as normalize:
            result = parse_delimited_text("\n".join(rows), delimiter=",")
        self.assertEqual(result.terms, {})
        self.assertEqual(result.rich_meta, {})
        self.assertEqual(len(result.deletes), count)
        self.assertLessEqual(normalize.call_count, count * 6)

    def test_width_case_duplicates_and_deletes_preserve_metadata(self):
        result = parse_delimited_text(
            "term,translation,domain,op\n"
            "Ｓｗｏｒｄ,剑,lore,\n"
            "sword,刀,weapon,\n"
            "ＳＷＯＲＤ,,,delete\n"
            "Shield,盾,armor,\n",
            delimiter=",",
        )
        self.assertEqual(result.terms, {"Shield": "盾"})
        self.assertEqual(result.rich_meta, {"Shield": {"domain": "armor"}})
        self.assertEqual(result.deletes, ["ＳＷＯＲＤ"])
        self.assertEqual(result.duplicate_overwrites, 2)

    def test_two_column_header_is_detected(self):
        # G-04: "Term,Translation" followed by real data is a header.
        result = parse_delimited_text(
            '"Term","Translation"\nSword,剑\nShield,盾\n', delimiter=","
        )
        self.assertEqual(result.format_kind, "csv_header")
        self.assertEqual(result.terms, {"Sword": "剑", "Shield": "盾"})

    def test_legacy_two_column_csv_is_preserved(self):
        result = parse_delimited_text('"Term","Translation"\ninvalid-only\n', delimiter=",")
        self.assertEqual(result.format_kind, "csv_legacy")
        self.assertEqual(result.terms, {"Term": "Translation"})
        self.assertEqual(result.invalid_rows, 1)
        self.assertEqual(result.limited_rows, 0)

    def test_header_csv_with_rich_fields(self):
        text = "term,translation,domain,priority,forbidden,extra_col\nDragonborn,龙裔,lore,5,龙裔传人;龙裔者,ignored\n"
        result = parse_delimited_text(text, delimiter=",")
        self.assertEqual(result.format_kind, "csv_header")
        self.assertEqual(result.terms, {"Dragonborn": "龙裔"})
        self.assertEqual(result.rich_meta["Dragonborn"]["domain"], "lore")
        self.assertEqual(result.rich_meta["Dragonborn"]["priority"], 5)
        self.assertEqual(result.rich_meta["Dragonborn"]["forbidden"], ["龙裔传人", "龙裔者"])
        self.assertEqual(result.unknown_fields, 1)

    def test_header_csv_counts_duplicates_and_limits(self):
        text = "term,translation,domain\nA,甲,lore\nA,乙,lore\n,B,lore\n"
        result = parse_delimited_text(text, delimiter=",", max_rows=2)
        self.assertEqual(result.format_kind, "csv_header")
        self.assertEqual(result.terms, {"A": "乙"})
        self.assertEqual(result.duplicate_overwrites, 1)
        # Third data row exceeds max_rows=2.
        self.assertEqual(result.limited_rows, 1)

    def test_tsv_header_is_detected(self):
        text = "term\ttranslation\tpos\nSword\t剑\tnoun\n"
        result = parse_delimited_text(text, delimiter="\t")
        self.assertEqual(result.format_kind, "tsv_header")
        self.assertEqual(result.terms, {"Sword": "剑"})
        self.assertEqual(result.rich_meta["Sword"]["pos"], "noun")

    def test_case_insensitive_duplicate_uses_latest_spelling(self):
        result = parse_delimited_text("Sword,剑\nsWoRd,刀\n", delimiter=",")
        self.assertEqual(result.terms, {"sWoRd": "刀"})
        self.assertEqual(result.duplicate_overwrites, 1)

    def test_case_insensitive_delete_uses_normalized_index(self):
        result = parse_delimited_text(
            "term,translation,op\nSword,剑,upsert\nsWoRd,,delete\n", delimiter=","
        )
        self.assertEqual(result.terms, {})
        self.assertEqual(result.deletes, ["sWoRd"])

    def test_max_field_chars_limits_row(self):
        result = parse_delimited_text("VeryLongTerm,译文\n", delimiter=",", max_field_chars=4)
        self.assertEqual(result.terms, {})
        self.assertEqual(result.limited_rows, 1)

    def test_delete_op_collects_without_upsert_conflict(self):
        text = "term,translation,op\nOld Term,,delete\nNew Term,新词,upsert\n"
        result = parse_delimited_text(text, delimiter=",")
        self.assertEqual(result.terms, {"New Term": "新词"})
        self.assertEqual(result.deletes, ["Old Term"])

    def test_low_signal_generic_fragments_are_filtered(self):
        text = (
            "term,translation,domain\n"
            "Me.,我。,dialogue\n"
            "of,,setting\n"
            "Anything?,有东西？,dialogue\n"
            "Life,生命,word_of_power\n"
            "Whiterun,雪漫城,location\n"
        )
        result = parse_delimited_text(text, delimiter=",")
        self.assertEqual(result.terms, {"Life": "生命", "Whiterun": "雪漫城"})
        self.assertEqual(result.invalid_rows, 3)

    def test_explicit_generic_fragment_without_metadata_is_filtered(self):
        result = parse_delimited_text("of,comma\nAnything?,有东西？\n", delimiter=",")
        self.assertEqual(result.terms, {})
        self.assertEqual(result.invalid_rows, 2)

    def test_numeric_identity_entries_are_filtered(self):
        text = (
            "term,translation\n"
            "0,0\n"
            "4,4\n"
            "200,200\n"
            "4E 200,4E 200\n"
            "Dragonborn,Dragonborn\n"
        )
        result = parse_delimited_text(text, delimiter=",")
        self.assertEqual(
            result.terms,
            {"4E 200": "4E 200", "Dragonborn": "Dragonborn"},
        )
        self.assertEqual(result.invalid_rows, 3)


class JsonImportTests(unittest.TestCase):
    def test_unique_terms_require_linear_normalization_work(self):
        from src.rag import glossary_import

        count = 2000
        text = json.dumps({"terms": [
            {"term": f"Nord Blade {i}", "translation": f"译文{i}"}
            for i in range(count)
        ]})
        with patch.object(glossary_import, "_normalize_import_key",
                          wraps=glossary_import._normalize_import_key) as normalize:
            result = parse_json_text(text)
        self.assertEqual(len(result.terms), count)
        self.assertLessEqual(normalize.call_count, count * 3)

    def test_mixed_case_fields_retain_precedence_and_unknown_counts(self):
        result = parse_json_text(json.dumps({"terms": [{
            "TERM": "Nord Blade", "term": "Steel Blade",
            " TRANSLATION ": ["钢剑", "钢刃"],
            "DOMAIN": "weapon", "Priority": 5, "CONFIDENCE": 0.8,
            "EXAMPLES": ["A steel blade"], "NOTE": "note",
            "Extra": 1, "EXTRA": 2,
        }]}))
        self.assertEqual(result.terms, {"Steel Blade": "钢剑"})
        self.assertEqual(result.unknown_fields, 2)
        self.assertEqual(result.rich_meta["Steel Blade"], {
            "domain": "weapon", "priority": 5.0, "confidence": 0.8,
            "examples": ["A steel blade"], "note": "note", "variants": ["钢刃"],
        })

    def test_mapping_metadata_variants_limits_and_cancellation(self):
        text = json.dumps({
            "Sword": ["剑", "刃"],
            "Shield": {"translation": "盾", "domain": "armor"},
            "Bow": "弓",
        })
        result = parse_json_text(text, max_rows=2)
        self.assertEqual(result.terms, {"Sword": "剑", "Shield": "盾"})
        self.assertEqual(result.rich_meta, {
            "Sword": {"variants": ["刃"]}, "Shield": {"domain": "armor"},
        })
        self.assertEqual(result.total_rows, 2)
        self.assertEqual(result.limited_rows, 1)
        stopped = parse_json_text(text, should_stop=lambda: True)
        self.assertEqual(stopped.total_rows, 0)
        self.assertEqual(stopped.terms, {})

    def test_json_v2_envelope_with_rich_fields(self):
        payload = {
            "format_version": 1,
            "source": "unit-test",
            "created_at": "2026-01-01",
            "terms": [
                {"term": "Dragonborn", "translation": "龙裔", "domain": "lore",
                 "priority": 5, "forbidden": ["龙裔传人"], "examples": ["I am Dragonborn"],
                 "unknown_future": "kept-but-counted"},
                {"term": "Old Term", "op": "delete"},
            ],
        }
        result = parse_json_text(json.dumps(payload, ensure_ascii=False))
        self.assertEqual(result.format_kind, "json_v2")
        self.assertEqual(result.terms, {"Dragonborn": "龙裔"})
        self.assertEqual(result.deletes, ["Old Term"])
        self.assertEqual(result.rich_meta["Dragonborn"]["domain"], "lore")
        self.assertEqual(result.rich_meta["Dragonborn"]["source"], "unit-test")
        self.assertGreaterEqual(result.unknown_fields, 1)

    def test_json_v2_envelope_goes_to_envelope_not_sidecar(self):
        payload = {
            "format_version": 1,
            "source": "unit-test",
            "created_at": "2026-01-01",
            "terms": [{"term": "Dragonborn", "translation": "龙裔"}],
        }
        result = parse_json_text(json.dumps(payload, ensure_ascii=False))
        self.assertEqual(result.envelope.get("source"), "unit-test")
        self.assertEqual(result.envelope.get("created_at"), "2026-01-01")
        self.assertEqual(result.envelope.get("format_version"), 1)
        self.assertNotIn("__envelope__", result.terms)
        self.assertNotIn("__envelope__", result.rich_meta)
        self.assertEqual(len(result.rich_meta), len(result.terms))

    def test_json_reserved_pseudo_terms_are_filtered(self):
        payload = {
            "format_version": 1,
            "terms": [
                {"term": "__envelope__", "translation": "不应入库"},
                {"term": "Dragonborn", "translation": "龙裔"},
            ],
        }
        result = parse_json_text(json.dumps(payload, ensure_ascii=False))
        self.assertEqual(result.terms, {"Dragonborn": "龙裔"})
        self.assertNotIn("__envelope__", result.rich_meta)

    def test_json_legacy_dict_shape(self):
        result = parse_json_text(json.dumps({"A": "甲", "B": "乙"}, ensure_ascii=False))
        self.assertEqual(result.format_kind, "json_legacy")
        self.assertEqual(result.terms, {"A": "甲", "B": "乙"})

    def test_json_missing_terms_with_version_is_explicit(self):
        with self.assertRaises(GlossaryImportError):
            parse_json_text(json.dumps({"format_version": 1}))

    def test_json_syntax_error_reports_line(self):
        with self.assertRaises(GlossaryImportError) as ctx:
            parse_json_text("{not json")
        self.assertIn("第", str(ctx.exception))


class FileImportTests(unittest.TestCase):
    def test_bom_file_parses(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "terms.csv"
            path.write_bytes("\ufeffDragonborn,龙裔\n".encode("utf-8"))
            result = parse_glossary_file(str(path))
        self.assertEqual(result.terms, {"Dragonborn": "龙裔"})

    def test_gbk_file_raises_explicit_error(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "terms.csv"
            path.write_bytes("龙裔, Dragonborn\n".encode("gbk"))
            with self.assertRaises(GlossaryImportError) as ctx:
                parse_glossary_file(str(path))
        self.assertIn("UTF-8", str(ctx.exception))

    def test_tsv_extension_forces_tab_delimiter(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "terms.tsv"
            path.write_text("A\t甲\n", encoding="utf-8")
            result = parse_glossary_file(str(path))
        self.assertEqual(result.format_kind, "tsv_legacy")
        self.assertEqual(result.terms, {"A": "甲"})

    def test_file_at_byte_limit_is_accepted(self):
        payload = "Dragonborn,龙裔\n".encode("utf-16")
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "terms.csv"
            path.write_bytes(payload)
            with patch("src.rag.glossary_import.MAX_GLOSSARY_IMPORT_BYTES", len(payload)):
                result = parse_glossary_file(str(path))
        self.assertEqual(result.terms, {"Dragonborn": "龙裔"})
        self.assertEqual(result.encoding, "utf-16")

    def test_oversized_file_is_rejected_without_opening_it(self):
        self.assertEqual(MAX_GLOSSARY_IMPORT_BYTES, 50 * 1024 * 1024)
        too_large = SimpleNamespace(st_size=MAX_GLOSSARY_IMPORT_BYTES + 1)
        with patch("src.rag.glossary_import.os.stat", return_value=too_large), \
                patch("src.rag.glossary_import.open", create=True) as open_file:
            with self.assertRaisesRegex(GlossaryImportError, "大小上限.*52,428,800"):
                parse_glossary_file("oversized.json")
        open_file.assert_not_called()

    def test_read_is_bounded_even_if_file_grows_after_stat(self):
        limit = 16
        opened = mock_open(read_data=b"x" * (limit + 1))
        with patch("src.rag.glossary_import.MAX_GLOSSARY_IMPORT_BYTES", limit), \
                patch("src.rag.glossary_import.os.stat", return_value=SimpleNamespace(st_size=limit)), \
                patch("src.rag.glossary_import.open", opened, create=True):
            with self.assertRaisesRegex(GlossaryImportError, "大小上限.*16"):
                parse_glossary_file("growing.csv")
        opened.return_value.read.assert_called_once_with(limit + 1)

    def test_missing_file_surfaces(self):
        with self.assertRaises(FileNotFoundError):
            parse_glossary_file(os.path.join(tempfile.gettempdir(), "no-such-glossary-xyz.csv"))


if __name__ == "__main__":
    unittest.main()
