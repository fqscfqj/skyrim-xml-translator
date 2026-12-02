"""Regression tests for file-format data-safety fixes (P0-04 / P0-05 / X-02 / X-03 / M-01..M-08).

All fixtures are created under %TEMP% so the repository's gitignored *.xml files are
never touched.
"""

import hashlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.esp_xml_processor import ESPXMLProcessor
from src.mcm_processor import MAX_MCM_BYTES, MCMProcessor
from src.xml_content import IllegalXMLCharacterError, sanitize_xml_text
from src.xml_processor import XMLProcessor


def _xml_fixture(dest_inner: str = "旧译文") -> str:
    return (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<Root><String id="1" EDID="BookText">'
        "<Source>Hello</Source>"
        f"<Dest>{dest_inner}</Dest>"
        "</String></Root>"
    )


def _esp_xml_fixture(traduit_inner: str = "旧译文") -> str:
    return (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        "<Root><ESP><EDID>BookText</EDID>"
        "<ORIGINAL>Hello</ORIGINAL>"
        f"<TRADUIT>{traduit_inner}</TRADUIT>"
        "</ESP></Root>"
    )


class _TempFixtureTestCase(unittest.TestCase):
    def setUp(self):
        self._temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._temp_dir.cleanup)
        self.temp_dir = Path(self._temp_dir.name)

    def _write_bytes(self, name: str, data: bytes) -> Path:
        path = self.temp_dir / name
        path.write_bytes(data)
        return path

    def _write_text(self, name: str, text: str, encoding: str = "utf-8") -> Path:
        path = self.temp_dir / name
        path.write_text(text, encoding=encoding)
        return path


class MCMIndentationAndOverwriteTests(_TempFixtureTestCase):
    def test_leading_indentation_of_keys_is_preserved_on_save(self):
        # M-07: "  $OptionD\t..." keeps two spaces and "\t$OptionE" keeps a tab.
        original = b"  $OptionD\tHello\r\n\t$OptionE\tWorld\r\n$OptionF\tPlain\r\n"
        path = self._write_bytes("indent.txt", original)

        processor = MCMProcessor()
        self.assertTrue(processor.load_file(str(path)))
        rows = list(processor.get_strings())
        self.assertEqual(["  ", "\t", ""], [row[0].prefix for row in rows])

        self.assertTrue(processor.save_file())
        self.assertEqual(original, path.read_bytes())

    def test_indentation_survives_a_changed_translation(self):
        original = b"  $OptionD\tHello\r\n$OptionE\tWorld\r\n"
        path = self._write_bytes("indent-change.txt", original)

        processor = MCMProcessor()
        self.assertTrue(processor.load_file(str(path)))
        entry = next(processor.get_strings())[0]
        processor.set_dest(entry, "译文")

        self.assertTrue(processor.save_file())
        self.assertEqual(b"  $OptionD\t\xe8\xaf\x91\xe6\x96\x87\r\n$OptionE\tWorld\r\n", path.read_bytes())

    def test_mixed_line_endings_are_preserved_line_by_line(self):
        # M-06: each line keeps its own CRLF/LF/CR ending on write-back.
        original = b"$A\tone\r\n$B\ttwo\n$C\tthree\r"
        path = self._write_bytes("mixed.txt", original)

        processor = MCMProcessor()
        self.assertTrue(processor.load_file(str(path)))
        self.assertTrue(processor.save_file())
        self.assertEqual(original, path.read_bytes())

    def test_set_dest_overwrites_while_update_dest_keeps_fill_blanks_default(self):
        # M-09: update_dest defaults to "only fill empty rows", set_dest to replace.
        path = self._write_bytes("overwrite.txt", b"$A\tHello\r\n")
        processor = MCMProcessor()
        self.assertTrue(processor.load_file(str(path)))
        entry = next(processor.get_strings())[0]

        self.assertFalse(processor.update_dest(entry, "ignored"))
        self.assertEqual("Hello", entry.dest_text)
        self.assertFalse(processor.is_dirty)

        self.assertTrue(processor.set_dest(entry, "replaced"))
        self.assertTrue(processor.is_dirty)
        self.assertEqual("replaced", entry.dest_text)
        self.assertTrue(processor.save_file())
        self.assertFalse(processor.is_dirty)
        self.assertEqual(b"$A\treplaced\r\n", path.read_bytes())

    def test_set_empty_dest_to_empty_is_not_a_change(self):
        path = self._write_bytes("empty-value.txt", b"$A\t\r\n")
        processor = MCMProcessor()
        self.assertTrue(processor.load_file(path))
        entry = next(processor.get_strings())[0]
        self.assertFalse(processor.set_dest(entry, ""))
        self.assertFalse(processor.is_dirty)
        self.assertTrue(processor.update_dest(entry, "New"))
        self.assertTrue(processor.is_dirty)


class MCMAtomicSaveTests(_TempFixtureTestCase):
    def test_encode_failure_leaves_target_intact(self):
        original = "$OptionA\tCafé\r\n".encode("cp1252")
        path = self._write_bytes("cp1252.txt", original)

        processor = MCMProcessor()
        self.assertTrue(processor.load_file(str(path)))
        self.assertEqual("cp1252", processor.encoding)

        entry = next(processor.get_strings())[0]
        processor.update_dest(entry, "无法用cp1252保存的中文", overwrite=True)

        self.assertFalse(processor.save_file())
        self.assertFalse(processor.last_save_conflict)
        self.assertIn("cp1252", processor.last_save_error)
        self.assertTrue(processor.is_dirty)
        self.assertEqual(original, path.read_bytes())
        self.assertFalse(Path(str(path) + ".bak").exists())

    def test_cp1252_round_trip_keeps_encoding_and_crlf(self):
        original_text = "$OptionA\tIt’s café – dash\r\n$OptionB\tPlain\r\n"
        original = original_text.encode("cp1252")
        path = self._write_bytes("MyMod_italian_CHINESE.txt", original)

        processor = MCMProcessor()
        self.assertTrue(processor.load_file(str(path)))
        self.assertEqual("cp1252", processor.encoding)

        rows = list(processor.get_strings())
        self.assertEqual("It’s café – dash", rows[0][2])

        processor.update_dest(rows[1][0], "It’s fine", overwrite=True)
        self.assertTrue(processor.save_file())

        saved = path.read_bytes()
        self.assertFalse(saved.startswith(b"\xef\xbb\xbf"))
        self.assertEqual(
            "$OptionA\tIt’s café – dash\r\n$OptionB\tIt’s fine\r\n",
            saved.decode("cp1252"),
        )

    def test_gbk_chinese_file_decodes_and_round_trips(self):
        text = "$OptionA\t龙裔\r\n"
        path = self._write_bytes("gbk.txt", text.encode("gbk"))

        processor = MCMProcessor()
        self.assertTrue(processor.load_file(str(path)))
        self.assertEqual("gbk", processor.encoding)

        rows = list(processor.get_strings())
        self.assertEqual("龙裔", rows[0][2])

        self.assertTrue(processor.save_file())
        self.assertEqual(text.encode("gbk"), path.read_bytes())

    def test_cp1252_western_file_decodes_and_round_trips(self):
        text = "$OptionA\tIt’s café – dash\r\n"
        path = self._write_bytes("western.txt", text.encode("cp1252"))

        processor = MCMProcessor()
        self.assertTrue(processor.load_file(str(path)))
        self.assertEqual("cp1252", processor.encoding)

        rows = list(processor.get_strings())
        self.assertEqual("It’s café – dash", rows[0][2])

        self.assertTrue(processor.save_file())
        self.assertEqual(text.encode("cp1252"), path.read_bytes())

    def test_utf16_bom_is_stripped_on_read_and_restored_on_write(self):
        text = "$OptionA\tHello\r\n"
        path = self._write_bytes("utf16.txt", b"\xff\xfe" + text.encode("utf-16-le"))

        processor = MCMProcessor()
        self.assertTrue(processor.load_file(str(path)))
        self.assertEqual("utf-16-le", processor.encoding)
        self.assertEqual(b"\xff\xfe", processor.bom)
        self.assertEqual("$OptionA", next(processor.get_strings())[1])

        self.assertTrue(processor.save_file())
        self.assertEqual(b"\xff\xfe" + text.encode("utf-16-le"), path.read_bytes())

    def test_cleared_dest_is_written_as_empty_value_not_source(self):
        path = self._write_bytes("clear.txt", b"$A\tHello\r\n$B\tWorld\r\n")

        processor = MCMProcessor()
        self.assertTrue(processor.load_file(str(path)))
        entry = next(processor.get_strings())[0]
        processor.update_dest(entry, "", overwrite=True)

        self.assertTrue(processor.save_file())
        self.assertEqual(b"$A\t\r\n$B\tWorld\r\n", path.read_bytes())

    def test_pure_cr_eol_and_missing_trailing_newline_are_preserved(self):
        original = b"$A\tone\r$B\ttwo"
        path = self._write_bytes("cr.txt", original)

        processor = MCMProcessor()
        self.assertTrue(processor.load_file(str(path)))
        self.assertEqual("\r", processor.newline)
        self.assertFalse(processor.trailing_newline)

        self.assertTrue(processor.save_file())
        self.assertEqual(original, path.read_bytes())

    def test_u2028_is_not_treated_as_a_line_break(self):
        original = "$A\thello\u2028world\r\n".encode("utf-8")
        path = self._write_bytes("u2028.txt", original)

        processor = MCMProcessor()
        self.assertTrue(processor.load_file(str(path)))
        self.assertEqual(["hello\u2028world"], [row[2] for row in processor.get_strings()])

        self.assertTrue(processor.save_file())
        self.assertEqual(original, path.read_bytes())

    def test_save_does_not_create_or_modify_backup(self):
        path = self._write_bytes("bak.txt", b"$A\tHello\r\n")
        processor = MCMProcessor()
        self.assertTrue(processor.load_file(str(path)))
        entry = next(processor.get_strings())[0]
        backup = path.with_suffix(".txt.bak")

        processor.set_dest(entry, "First")
        self.assertTrue(processor.save_file())
        self.assertFalse(backup.exists())

        backup.write_bytes(b"existing backup")
        processor.set_dest(entry, "Second")
        self.assertTrue(processor.save_file())
        self.assertEqual(b"existing backup", backup.read_bytes())

    def test_empty_temp_target_does_not_leave_a_backup(self):
        source = self._write_bytes("gui.txt", b"$A\tHello\r\n")
        processor = MCMProcessor()
        self.assertTrue(processor.load_file(str(source)))

        fd, tmp_name = tempfile.mkstemp(suffix=".mcm", dir=str(self.temp_dir))
        os.close(fd)
        self.assertTrue(processor.save_file(tmp_name, update_path=False))
        self.assertFalse(Path(tmp_name + ".bak").exists())
        self.assertEqual(str(source), processor.file_path)


class MCMLoadSafetyTests(_TempFixtureTestCase):
    def test_file_size_cap_and_bounded_read(self):
        self.assertEqual(50 * 1024 * 1024, MAX_MCM_BYTES)
        raw = b"$A\tHello"
        path = self._write_bytes("size.txt", raw)
        processor = MCMProcessor()
        with patch("src.mcm_processor.MAX_MCM_BYTES", len(raw)):
            with path.open("rb") as stream, patch("src.mcm_processor.open", create=True) as mock_open:
                bounded_stream = mock_open.return_value.__enter__.return_value
                bounded_stream.fileno.return_value = stream.fileno()
                bounded_stream.read.side_effect = stream.read
                self.assertTrue(processor.load_file(path))
                bounded_stream.read.assert_called_once_with(len(raw) + 1)
            path.write_bytes(raw + b"!")
            self.assertFalse(processor.load_file(path))
        self.assertIn("文件过大", processor.last_load_error)
        self.assertEqual("", processor.original_sha256)
        self.assertIsNone(processor.file_path)

    def test_bad_encoding_is_reported_instead_of_using_replacement(self):
        invalid = (
            b"\xef\xbb\xbf$A\t\xe9",  # Malformed UTF-8 with an explicit BOM.
            b"\xff\xfe$\x00A\x00\t",  # Truncated UTF-16 LE code unit.
            b"\xfe\xff\x00$\x00A\x00",  # Truncated UTF-16 BE code unit.
            b"$A\t\x81",  # Invalid in UTF-8, GBK and CP1252.
        )
        for raw in invalid:
            with self.subTest(raw=raw):
                path = self._write_bytes("encoding.txt", raw)
                messages = []
                processor = MCMProcessor(load_failed=messages.append)
                self.assertFalse(processor.load_file(path))
                self.assertEqual([processor.last_load_error], messages)
                self.assertIn("解码", processor.last_load_error)
                self.assertFalse(list(processor.get_strings()))
                self.assertEqual(raw, path.read_bytes())


class MCMPathAndSuffixTests(_TempFixtureTestCase):
    def _load(self, name: str = "MyMod_italian_CHINESE.txt") -> MCMProcessor:
        path = self._write_text(name, "$A\tHello\r\n", encoding="utf-8")
        processor = MCMProcessor()
        self.assertTrue(processor.load_file(str(path)))
        return processor

    def test_known_language_suffixes_are_replaced_instead_of_appended(self):
        processor = self._load()
        expected = str(self.temp_dir / "MyMod_CHINESE.txt")

        self.assertEqual(expected, processor.build_output_path("CHINESE"))
        self.assertEqual(
            str(self.temp_dir / "MyMod_ENGLISH.txt"),
            processor.build_output_path("english"),
        )
        self.assertEqual(
            str(self.temp_dir / "MyMod_POLISH.txt"),
            processor.build_output_path("polish"),
        )

    def test_export_copy_preserves_dirty_and_save_as_changes_future_target(self):
        original = b"$A\tHello\r\n"
        source = self._write_bytes("source.txt", original)
        copy = self.temp_dir / "export.txt"
        target = self.temp_dir / "save-as.txt"
        processor = MCMProcessor()
        self.assertTrue(processor.load_file(source))
        entry = next(processor.get_strings())[0]
        self.assertTrue(processor.set_dest(entry, "First"))

        self.assertTrue(processor.save_file(copy, update_path=False))
        self.assertEqual(b"$A\tFirst\r\n", copy.read_bytes())
        self.assertEqual(str(source), processor.file_path)
        self.assertEqual(hashlib.sha256(original).hexdigest(), processor.original_sha256)
        self.assertTrue(processor.is_dirty)
        self.assertEqual(original, source.read_bytes())

        self.assertTrue(processor.save_file(target))
        self.assertEqual(str(target), processor.file_path)
        self.assertEqual(hashlib.sha256(target.read_bytes()).hexdigest(), processor.original_sha256)
        self.assertFalse(processor.is_dirty)
        self.assertTrue(processor.set_dest(entry, "Second"))
        self.assertTrue(processor.save_file())
        self.assertEqual(b"$A\tSecond\r\n", target.read_bytes())
        self.assertEqual(original, source.read_bytes())
        self.assertFalse(processor.is_dirty)

    def test_save_without_retargeting_to_same_path_still_persists_changes(self):
        processor = self._load()
        entry = next(processor.get_strings())[0]
        self.assertTrue(processor.set_dest(entry, "First"))
        self.assertTrue(processor.save_file(update_path=False))
        self.assertFalse(processor.is_dirty)
        self.assertIn(b"First", Path(processor.file_path).read_bytes())
        self.assertTrue(processor.save_file())  # Baseline now reflects the save.

    def test_source_suffix_keeps_the_original_path(self):
        processor = self._load()
        self.assertEqual(processor.file_path, processor.build_output_path("source"))

    def test_invalid_suffix_returns_empty_instead_of_source_path(self):
        processor = self._load()

        self.assertEqual("", processor.build_output_path("Chinese (Simplified)"))
        self.assertEqual("", processor.build_output_path("../evil"))


class XMLNodeWriteSafetyTests(_TempFixtureTestCase):
    def test_illegal_xml_char_leaves_dest_unchanged(self):
        path = self._write_text("illegal.xml", _xml_fixture("<i>已有译文</i>"))
        processor = XMLProcessor()
        self.assertTrue(processor.load_file(str(path)))
        node = next(processor.get_strings())[0]

        with self.assertRaises(IllegalXMLCharacterError):
            processor.update_dest(node, "bad\x00text", overwrite=True)

        self.assertEqual("<i>已有译文</i>", next(processor.get_strings())[3])
        self.assertTrue(processor.save_file())
        self.assertIn("<i>已有译文</i>", path.read_text(encoding="utf-8"))

    def test_illegal_char_does_not_create_empty_dest_node(self):
        path = self._write_text(
            "no-dest.xml",
            '<?xml version="1.0" encoding="utf-8"?>\n'
            '<Root><String id="1"><Source>Hello</Source></String></Root>',
        )
        processor = XMLProcessor()
        self.assertTrue(processor.load_file(str(path)))
        node = next(processor.get_strings())[0]

        with self.assertRaises(IllegalXMLCharacterError):
            processor.update_dest(node, "bad\x01text", overwrite=True)

        self.assertIsNone(processor.root.find(".//Dest"))

    def test_save_as_switches_the_write_target(self):
        original = _xml_fixture().encode("utf-8")
        source = self._write_bytes("source.xml", original)
        target = self.temp_dir / "copy.xml"

        processor = XMLProcessor()
        self.assertTrue(processor.load_file(str(source)))
        entry = next(processor.get_strings())[0]

        processor.update_dest(entry[0], "第一次", overwrite=True)
        self.assertTrue(processor.save_file(str(target)))
        self.assertEqual(str(target), processor.file_path)

        processor.update_dest(entry[0], "第二次", overwrite=True)
        self.assertTrue(processor.save_file())  # 无参保存必须写新路径
        self.assertIn("第二次", target.read_text(encoding="utf-8"))
        self.assertNotIn("第一次", source.read_text(encoding="utf-8"))

    def test_utf8_bom_is_preserved(self):
        original = b"\xef\xbb\xbf" + _xml_fixture().encode("utf-8")
        path = self._write_bytes("bom.xml", original)
        processor = XMLProcessor()
        self.assertTrue(processor.load_file(str(path)))
        processor.update_dest(next(processor.get_strings())[0], "新译文", overwrite=True)

        self.assertTrue(processor.save_file())
        self.assertTrue(path.read_bytes().startswith(b"\xef\xbb\xbf"))

    def test_utf16_source_keeps_its_declared_encoding(self):
        text = _xml_fixture().replace('encoding="utf-8"', 'encoding="utf-16"')
        path = self._write_text("utf16.xml", text, encoding="utf-16")
        processor = XMLProcessor()
        self.assertTrue(processor.load_file(str(path)))
        processor.update_dest(next(processor.get_strings())[0], "新译文", overwrite=True)

        self.assertTrue(processor.save_file())
        data = path.read_bytes()
        self.assertTrue(data.startswith(b"\xff\xfe"))
        self.assertIn("新译文", data.decode("utf-16"))


class ESPXMLSavePathTests(_TempFixtureTestCase):
    def test_save_as_switches_the_write_target(self):
        source_text = _esp_xml_fixture()
        source = self._write_text("source_esp.xml", source_text)
        target = self.temp_dir / "copy_esp.xml"

        processor = ESPXMLProcessor()
        self.assertTrue(processor.load_file(str(source)))
        entry = next(processor.get_strings())[0]

        processor.update_dest(entry[0], "第一次", overwrite=True)
        self.assertTrue(processor.save_file(str(target)))
        self.assertEqual(str(target), processor.file_path)

        processor.update_dest(entry[0], "第二次", overwrite=True)
        self.assertTrue(processor.save_file())
        self.assertIn("第二次", target.read_text(encoding="utf-8"))
        self.assertNotIn("第一次", source.read_text(encoding="utf-8"))


class ProcessorSaveSafetyTests(_TempFixtureTestCase):
    def _cases(self):
        fixtures = (
            (XMLProcessor, "regular.xml", _xml_fixture().encode()),
            (ESPXMLProcessor, "esp.xml", _esp_xml_fixture().encode()),
            (MCMProcessor, "menu.txt", b"$A\tHello\r\n"),
        )
        for processor_type, filename, original in fixtures:
            path = self._write_bytes(filename, original)
            processor = processor_type()
            self.assertTrue(processor.load_file(path))
            entry, _, _, dest = next(processor.get_strings())
            yield processor, path, original, entry, dest

    def test_external_same_length_edit_conflicts_until_forced_and_baseline_refreshes(self):
        for processor, path, original, entry, dest in self._cases():
            with self.subTest(processor=type(processor).__name__):
                old_digest = hashlib.sha256(original).hexdigest()
                self.assertEqual(old_digest, processor.original_sha256)
                self.assertFalse(processor.is_dirty)
                self.assertFalse(processor.set_dest(entry, dest))
                self.assertFalse(processor.is_dirty)
                self.assertTrue(processor.set_dest(entry, "Local"))
                self.assertTrue(processor.is_dirty)
                external = original.replace(b"Hello", b"Other")
                old_stat = path.stat()
                path.write_bytes(external)
                os.utime(path, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns))

                with patch("src.safe_xml._HASH_CHUNK_BYTES", 7):
                    self.assertFalse(processor.save_file())
                self.assertTrue(processor.last_save_conflict)
                self.assertIn("外部修改", processor.last_save_error)
                self.assertTrue(processor.is_dirty)
                self.assertEqual(old_digest, processor.original_sha256)
                self.assertEqual(external, path.read_bytes())

                self.assertTrue(processor.save_file(force=True))
                saved = path.read_bytes()
                self.assertIn(b"Local", saved)
                self.assertNotIn(b"Other", saved)
                self.assertFalse(processor.last_save_conflict)
                self.assertEqual("", processor.last_save_error)
                self.assertFalse(processor.is_dirty)
                self.assertEqual(hashlib.sha256(saved).hexdigest(), processor.original_sha256)
                self.assertFalse(Path(str(path) + ".bak").exists())

                backup = self._write_bytes(path.name + ".bak", b"existing backup")
                processor.set_dest(entry, "Second")
                self.assertTrue(processor.save_file())
                self.assertIn(b"Second", path.read_bytes())
                self.assertEqual(b"existing backup", backup.read_bytes())

    def test_clean_save_as_keeps_the_loaded_snapshot_not_the_changed_source(self):
        for processor, path, original, _, _ in self._cases():
            with self.subTest(processor=type(processor).__name__):
                external = original.replace(b"Hello", b"Other")
                path.write_bytes(external)
                self.assertFalse(processor.save_file())
                self.assertTrue(processor.last_save_conflict)
                self.assertFalse(processor.is_dirty)

                target = path.with_name("copy_" + path.name)
                self.assertTrue(processor.save_file(target))
                self.assertFalse(processor.last_save_conflict)
                self.assertEqual("", processor.last_save_error)
                self.assertEqual(str(target), processor.file_path)
                self.assertIn(b"Hello", target.read_bytes())
                self.assertNotIn(b"Other", target.read_bytes())
                self.assertEqual(external, path.read_bytes())
                self.assertTrue(processor.save_file())

    def test_clean_force_save_restores_snapshot_when_original_is_deleted(self):
        for processor, path, _, _, _ in self._cases():
            with self.subTest(processor=type(processor).__name__):
                path.unlink()
                self.assertFalse(processor.save_file())
                self.assertTrue(processor.last_save_conflict)
                self.assertIn("不存在", processor.last_save_error)
                self.assertFalse(path.exists())
                self.assertTrue(processor.save_file(force=True))
                self.assertIn(b"Hello", path.read_bytes())
                self.assertFalse(processor.last_save_conflict)

    def test_replace_or_flush_failure_keeps_existing_save_as_target_and_dirty(self):
        for processor, path, original, entry, _ in self._cases():
            target = self._write_bytes("copy_" + path.name, b"existing target")
            processor.set_dest(entry, "Local")
            for operation in ("replace", "fsync"):
                with self.subTest(processor=type(processor).__name__, operation=operation):
                    with patch(f"src.safe_xml.os.{operation}", side_effect=OSError(f"{operation} failed")):
                        self.assertFalse(processor.save_file(target))
                    self.assertFalse(processor.last_save_conflict)
                    self.assertIn(operation, processor.last_save_error)
                    self.assertTrue(processor.is_dirty)
                    self.assertEqual(str(path), processor.file_path)
                    self.assertEqual(original, path.read_bytes())
                    self.assertEqual(b"existing target", target.read_bytes())
                    self.assertFalse(Path(str(target) + ".bak").exists())
                    self.assertFalse(list(self.temp_dir.glob("*.tmp")))

    def test_external_edit_while_staging_is_not_replaced(self):
        for processor, path, original, entry, _ in self._cases():
            with self.subTest(processor=type(processor).__name__):
                processor.set_dest(entry, "Local")
                external = original.replace(b"Hello", b"Other")
                with patch("src.safe_xml.os.fsync", side_effect=lambda _: path.write_bytes(external)):
                    self.assertFalse(processor.save_file())
                self.assertTrue(processor.last_save_conflict)
                self.assertTrue(processor.is_dirty)
                self.assertEqual(external, path.read_bytes())
                self.assertFalse(list(self.temp_dir.glob("*.tmp")))

    def test_invalid_save_resets_conflict_and_provides_an_error(self):
        for processor, path, _, _, _ in self._cases():
            with self.subTest(processor=type(processor).__name__):
                path.unlink()
                self.assertFalse(processor.save_file())
                self.assertTrue(processor.last_save_conflict)
                self.assertFalse(processor.save_file(" "))
                self.assertFalse(processor.last_save_conflict)
                self.assertIn("保存路径", processor.last_save_error)


class SafeXMLPrecheckTests(_TempFixtureTestCase):
    def test_processing_instruction_with_doctype_like_text_is_allowed(self):
        path = self._write_text(
            "pi.xml",
            '<?xml version="1.0" encoding="utf-8"?>\n'
            "<?pi <!DOCTYPE foo?>\n"
            '<Root><String id="1"><Source>Hello</Source><Dest></Dest></String></Root>',
        )

        processor = XMLProcessor()
        self.assertTrue(processor.load_file(str(path)))

    def test_real_doctype_after_pi_is_still_rejected(self):
        path = self._write_text(
            "pi-doctype.xml",
            '<?xml version="1.0" encoding="utf-8"?>\n'
            "<?pi harmless?>\n"
            '<!DOCTYPE Root [<!ENTITY x "X">]>\n'
            '<Root><String id="1"><Source>&x;</Source><Dest></Dest></String></Root>',
        )

        processor = XMLProcessor()
        self.assertFalse(processor.load_file(str(path)))

    def test_parser_builder_no_longer_probes_forbid_dtd(self):
        # X-07: lxml 6 has no forbid_dtd keyword; the dead probe branch is gone
        # and the real defence is the pre-parse scan plus parser hardening.
        from src.safe_xml import _build_parser

        class _RecordingParser:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        class _FakeEtree:
            XMLParser = _RecordingParser

        with patch("src.safe_xml.etree", _FakeEtree):
            parser = _build_parser()

        self.assertIsInstance(parser, _RecordingParser)
        self.assertNotIn("forbid_dtd", parser.kwargs)
        self.assertFalse(parser.kwargs["resolve_entities"])
        self.assertTrue(parser.kwargs["no_network"])
        self.assertFalse(parser.kwargs["recover"])


class SanitizeXMLTextHelperTests(unittest.TestCase):
    def test_strip_mode_removes_illegal_code_points(self):
        self.assertEqual("ab", sanitize_xml_text("a\x00b"))
        self.assertEqual("ok\tstill\nfine", sanitize_xml_text("ok\tstill\nfine"))

    def test_strict_mode_raises(self):
        with self.assertRaises(IllegalXMLCharacterError):
            sanitize_xml_text("a\x0bb", strict=True)


if __name__ == "__main__":
    unittest.main()
