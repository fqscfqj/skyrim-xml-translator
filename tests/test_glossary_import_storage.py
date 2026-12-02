"""Tests for glossary sidecar storage and import-format metadata."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.rag.glossary_manager import GlossaryManager
from src.rag.vector_store import VectorStore


class _DummyConfig:
    def __init__(self, values=None, *, base_url="http://embed.local/v1",
                 model="model-a", dimensions=2):
        self._values = values or {}
        self._base_url = base_url
        self._model = model
        self._dimensions = dimensions

    def get(self, section, key, default=None):
        if (section, key) in self._values:
            return self._values[(section, key)]
        if section == "embedding" and key == "base_url":
            return self._base_url
        if section == "embedding" and key == "model":
            return self._model
        if section == "embedding" and key == "dimensions":
            return self._dimensions
        return default


def _make_embed_fn(dimensions=2):
    def _embed(term):
        seed = float(sum(ord(ch) for ch in str(term)))
        return [seed + float(i) for i in range(dimensions)]
    return _embed


class GlossarySidecarTests(unittest.TestCase):
    def make_manager(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        path = os.path.join(temp_dir.name, "glossary.json")
        return GlossaryManager(path, _DummyConfig()), temp_dir

    def test_rich_meta_round_trips_through_sidecar(self):
        manager, _temp = self.make_manager()
        manager.add_terms_batch(
            {"Dragonborn": "龙裔"},
            rich_meta={"Dragonborn": {"domain": "lore", "priority": 5}},
        )
        self.assertEqual(manager.get_rich_meta("dragonborn")["domain"], "lore")

        reloaded = GlossaryManager(manager.glossary_path, _DummyConfig())
        self.assertEqual(reloaded.glossary, {"Dragonborn": "龙裔"})
        self.assertEqual(reloaded.get_rich_meta("Dragonborn")["priority"], 5)
        # Fingerprint still covers only the dict surface.
        self.assertEqual(reloaded.get_content_fingerprint(), manager.get_content_fingerprint())

    def test_repeated_saves_do_not_create_or_prune_backups(self):
        manager, temp_dir = self.make_manager()
        root = Path(temp_dir.name)
        existing = {
            Path(f"{path}.bak.{i}"): f"historical-{i}".encode("ascii")
            for path in (manager.glossary_path, manager.sidecar_path)
            for i in range(6)
        }
        for path, old_content in existing.items():
            path.write_bytes(old_content)
        manager.add_terms_batch({"Sword": "剑"}, rich_meta={"Sword": {"domain": "lore"}})
        manager.add_terms_batch({"Sword": "刀"}, rich_meta={"Sword": {"domain": "item"}})

        reloaded = GlossaryManager(manager.glossary_path, _DummyConfig())
        self.assertEqual(reloaded.glossary, {"Sword": "刀"})
        self.assertEqual(reloaded.get_rich_meta("Sword")["domain"], "item")
        self.assertIsNone(manager.last_backup_path())
        self.assertEqual({p: p.read_bytes() for p in root.glob("*.bak*")}, existing)
        self.assertFalse(list(root.glob("*.tmp.*")))

    def test_corrupt_glossary_is_quarantined_without_pruning_backups(self):
        manager, temp_dir = self.make_manager()
        source = Path(manager.glossary_path)
        source.write_bytes(b"invalid JSON")
        existing = {Path(f"{source}.bak.{i}") for i in range(6)}
        for path in existing:
            path.write_bytes(b"historical")

        manager.load()

        status = manager.get_corruption_status()
        self.assertTrue(status["glossary_corrupt"])
        quarantined = Path(status["glossary"]["quarantined_to"])
        self.assertIn(".corrupt.", quarantined.name)
        self.assertEqual(quarantined.read_bytes(), b"invalid JSON")
        self.assertFalse(source.exists())
        self.assertEqual(set(Path(temp_dir.name).glob("*.bak*")), existing)

    def test_failed_atomic_save_keeps_existing_file_and_removes_tmp(self):
        manager, temp_dir = self.make_manager()
        manager.add_term("Sword", "剑")
        path = Path(manager.glossary_path)
        original = path.read_bytes()

        with patch.object(manager, "_replace_with_retry", side_effect=OSError("replace failed")):
            with self.assertRaisesRegex(OSError, "replace failed"):
                manager.add_term("Sword", "刀")

        self.assertEqual(manager.glossary, {"Sword": "剑"})
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(list(Path(temp_dir.name).iterdir()), [path])

    def test_delete_prunes_sidecar(self):
        manager, _temp = self.make_manager()
        manager.add_terms_batch({"A": "甲"}, rich_meta={"A": {"domain": "x"}})
        manager.delete_term("A")
        self.assertEqual(manager.get_rich_meta("A"), {})

    def test_numeric_identity_entries_are_removed_on_load_and_write(self):
        manager, _temp = self.make_manager()
        with open(manager.glossary_path, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "0": "0",
                    "200": "200",
                    "Dragonborn": "Dragonborn",
                    "4E 200": "4E 200",
                },
                handle,
                ensure_ascii=False,
            )
        with open(manager.sidecar_path, "w", encoding="utf-8") as handle:
            json.dump({"200": {"domain": "noise"}}, handle)

        reloaded = GlossaryManager(manager.glossary_path, _DummyConfig())

        self.assertNotIn("0", reloaded.glossary)
        self.assertNotIn("200", reloaded.glossary)
        self.assertNotIn("200", reloaded.rich_meta)
        self.assertEqual(reloaded.glossary["Dragonborn"], "Dragonborn")
        self.assertEqual(reloaded.glossary["4E 200"], "4E 200")

        reloaded.add_terms_batch({"42": "42", "Button": "按钮"})
        reloaded.add_term("8", "8")
        self.assertNotIn("42", reloaded.glossary)
        self.assertNotIn("8", reloaded.glossary)
        self.assertEqual(reloaded.glossary["Button"], "按钮")
        with open(reloaded.glossary_path, "r", encoding="utf-8") as handle:
            persisted = json.load(handle)
        self.assertNotIn("42", persisted)
        self.assertNotIn("8", persisted)


class VectorImportMetadataTests(unittest.TestCase):
    def test_build_index_writes_additive_import_metadata(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            vector_path = os.path.join(temp_dir, "vector_index.npy")
            terms_path = os.path.join(temp_dir, "terms_index.json")
            meta_path = os.path.join(temp_dir, "vector_index.meta.json")
            store = VectorStore(
                vector_path=vector_path, terms_path=terms_path, embed_dim=2,
                config_manager=_DummyConfig(dimensions=2),
            )
            result = store.build_index(
                glossary_keys=["Term A", "Term B"], embed_fn=_make_embed_fn(2),
                num_threads=1, force_full=True,
            )
            self.assertEqual(result.successful_terms, 2)
            with open(meta_path, "r", encoding="utf-8") as handle:
                metadata = json.load(handle)
            self.assertEqual(metadata["embedding"]["model"], "model-a")
            self.assertEqual(metadata["normalization"], {"version": 1, "unit_l2": True})
            self.assertEqual(metadata["import_format"]["version"], 1)
            self.assertIn("glossary_hash", metadata)
            self.assertIn("source", metadata)


if __name__ == "__main__":
    unittest.main()
