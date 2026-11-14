"""Regression tests for Worker failure and batch-result accounting.

These tests exercise the real ``Worker`` implementation with deterministic
translator doubles.  No network, GUI window construction, or live RAG state is
needed; signals are captured directly while ``Worker.run`` executes.
"""

from __future__ import annotations

import os
import tempfile
import types
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from src.gui_main import Worker


class _Config:
    def __init__(self, values=None, base_dir=""):
        self.values = dict(values or {})
        self.base_dir = base_dir

    def get(self, section, key, default=None):
        return self.values.get((section, key), default)

    def resolve_path(self, path, kind=None):
        _ = path, kind
        return self.base_dir


class _Failure(RuntimeError):
    def __init__(self, message="translation failed"):
        super().__init__(message)
        self.partial_translation = "partial translated text"
        self.debug_info = {
            "original_text": "Duplicate source",
            "marker": "preserve-me",
            "partial_translation": self.partial_translation,
        }


class _TranslatorDouble:
    def __init__(self, config, *, batch_enabled=False):
        self.rag_engine = types.SimpleNamespace(config=config)
        self.llm_client = types.SimpleNamespace(cost_tracker=None)
        self.batch_enabled = batch_enabled
        self.batch_calls = []
        self.single_calls = []
        self.cache_saves = 0
        self.single_result = ("fallback translation", {"result_status": "success"})
        self.single_error = None
        self.batch_result = []

    def reset_batch_circuit(self):
        pass

    def save_translation_cache(self):
        self.cache_saves += 1

    def can_batch_translate(self, source, context_hint=None, max_chars=None):
        _ = source, context_hint, max_chars
        return self.batch_enabled

    def translate_text(self, source, **kwargs):
        _ = kwargs
        self.single_calls.append(str(source))
        if self.single_error is not None:
            raise self.single_error
        return self.single_result

    def translate_batch_texts(self, sources, **kwargs):
        _ = kwargs
        self.batch_calls.append(list(sources))
        return self.batch_result


class WorkerFailureRegressionTests(unittest.TestCase):
    @staticmethod
    def _run_worker(translator, items):
        worker = Worker(items, translator, num_threads=1)
        result_ready = []
        row_failed = []
        rag_debug = []
        finished = []
        worker.result_ready.connect(lambda *args: result_ready.append(args))
        worker.row_failed.connect(lambda *args: row_failed.append(args))
        worker.rag_debug_ready.connect(lambda *args: rag_debug.append(args))
        worker.finished.connect(lambda: finished.append(True))
        worker.run()
        return result_ready, row_failed, rag_debug, finished

    def test_exception_evidence_is_retained_for_every_deduped_row(self):
        with tempfile.TemporaryDirectory(prefix="worker_failure_") as tmpdir:
            config = _Config(base_dir=tmpdir)
            translator = _TranslatorDouble(config)
            translator.single_error = _Failure()
            items = [
                (3, "Duplicate source"),
                (8, "Duplicate source"),
                (13, "Duplicate source"),
            ]

            result_ready, row_failed, rag_debug, finished = self._run_worker(
                translator, items)

        self.assertTrue(finished)
        self.assertEqual([], result_ready)
        self.assertEqual([3, 8, 13], [row for row, _error in row_failed])
        self.assertEqual(1, len(translator.single_calls))
        self.assertEqual(1, len(rag_debug))
        source, debug_info = rag_debug[0]
        self.assertEqual("Duplicate source", source)
        self.assertEqual("preserve-me", debug_info["marker"])
        self.assertEqual("partial translated text", debug_info["partial_translation"])
        self.assertIn("translation failed", debug_info["error"])

    def test_failed_batch_debug_result_emits_row_failed(self):
        with tempfile.TemporaryDirectory(prefix="worker_batch_failed_") as tmpdir:
            config = _Config({
                ("general", "short_text_batch_enabled"): True,
                ("general", "short_text_batch_max_chars"): 50,
                ("general", "short_text_batch_size"): 8,
            }, base_dir=tmpdir)
            translator = _TranslatorDouble(config, batch_enabled=True)
            translator.batch_result = [
                ("", {
                    "result_status": "failed",
                    "result_details": "first batch item rejected",
                    "error": "first batch item rejected",
                }),
                ("", {
                    "result_status": "failed",
                    "result_details": "second batch item rejected",
                    "error": "second batch item rejected",
                }),
            ]
            items = [(1, "First line"), (2, "Second line")]

            result_ready, row_failed, rag_debug, finished = self._run_worker(
                translator, items)

        self.assertTrue(finished)
        self.assertEqual([], result_ready)
        self.assertEqual([["First line", "Second line"]], translator.batch_calls)
        self.assertEqual([1, 2], [row for row, _error in row_failed])
        self.assertEqual(
            {"first batch item rejected", "second batch item rejected"},
            {error for _row, error in row_failed},
        )
        self.assertEqual(2, len(rag_debug))
        self.assertEqual("First line", rag_debug[0][0])
        self.assertEqual("Second line", rag_debug[1][0])

    def test_worker_setup_failure_marks_every_requested_row_failed(self):
        translator = _TranslatorDouble(_Config())
        worker = Worker([(2, "First line"), (7, "Second line")], translator)
        def fail_setup(*_args):
            raise RuntimeError("work unit setup unavailable")
        worker._build_work_units = fail_setup
        failed = []
        finished = []
        worker.row_failed.connect(lambda *args: failed.append(args))
        worker.finished.connect(lambda: finished.append(True))
        worker.run()
        self.assertEqual([2, 7], [row for row, _error in failed])
        self.assertTrue(all("setup unavailable" in error for _row, error in failed))
        self.assertEqual([True], finished)

    def test_short_batch_result_list_does_not_drop_an_item(self):
        with tempfile.TemporaryDirectory(prefix="worker_batch_short_") as tmpdir:
            config = _Config({
                ("general", "short_text_batch_enabled"): True,
                ("general", "short_text_batch_max_chars"): 50,
                ("general", "short_text_batch_size"): 8,
            }, base_dir=tmpdir)
            translator = _TranslatorDouble(config, batch_enabled=True)
            translator.batch_result = [
                ("translated first", {"result_status": "success"}),
            ]
            items = [(4, "First line"), (9, "Second line")]

            result_ready, row_failed, rag_debug, finished = self._run_worker(
                translator, items)

        self.assertTrue(finished)
        self.assertEqual([["First line", "Second line"]], translator.batch_calls)
        emitted_rows = {
            row for row, _translation, _status, _details in result_ready
        }
        emitted_rows.update(row for row, _error in row_failed)
        self.assertEqual({4, 9}, emitted_rows)
        self.assertGreaterEqual(len(rag_debug), 1)


if __name__ == "__main__":
    unittest.main()
