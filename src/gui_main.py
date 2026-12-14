import sys
import os
import time
import threading
import json
import re
from typing import Mapping, Optional, cast
import csv
from collections import deque

try:
    import winsound
except ImportError:
    winsound = None

_WINMM = None


def resource_path(*parts: str) -> str:
    base = getattr(sys, "_MEIPASS", None)
    if base:
        return os.path.join(str(base), *parts)
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), *parts)


def writable_path(*parts: str) -> str:
    if getattr(sys, "frozen", False):
        base = os.path.dirname(os.path.abspath(sys.executable))
    else:
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, *parts)

from PyQt6.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
                             QLabel, QLineEdit, QPushButton, QTextEdit, QPlainTextEdit,
                             QTabWidget, QFileDialog, QCheckBox, QProgressBar, 
                             QListWidget, QMessageBox, QGroupBox, QFormLayout, QSpinBox,
                             QTableWidgetItem, QHeaderView, QSplitter, QDoubleSpinBox,
                             QComboBox, QAbstractSpinBox, QScrollArea, QDialog, QTreeWidget, QTreeWidgetItem,
                             QAbstractItemView, QApplication, QFrame)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QTimer, QRectF, QEvent
from PyQt6.QtGui import (
    QDragEnterEvent, QDropEvent, QIcon, QWheelEvent, QGuiApplication, QCloseEvent,
    QPaintEvent, QMouseEvent,
    QColor, QSyntaxHighlighter, QTextCharFormat, QFont, QPainter, QPainterPath, QPalette,
)

from src.llm.reasoning import (
    parameters_for_reasoning_mode,
    reasoning_mode_from_parameters,
)
from src.file_formats import (
    FILE_TYPE_ESP_XML,
    FILE_TYPE_MCM,
    FILE_TYPE_RAW_PLUGIN,
    FILE_TYPE_UNSUPPORTED,
    FILE_TYPE_XML,
    MAX_XML_BYTES,
    describe_extension,
    detect_translation_file_type,
    detect_translation_file_type_from_extension,
)
from src.i18n import i18n


def parse_xml_file(file_path: str):
    from src.safe_xml import parse_xml_file as parse

    return parse(file_path)


def log_emit(*args, **kwargs):
    from src.logging_helper import emit

    globals()["log_emit"] = emit
    return emit(*args, **kwargs)


def __getattr__(name: str):
    if name == "ConfigManager":
        from src.config.manager import ConfigManager as value
    elif name == "LLMClient":
        from src.llm.client import LLMClient as value
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


TASK_COMPLETION_STATE_SUCCESS = "success"
TASK_COMPLETION_STATE_WARNING = "warning"
TASK_COMPLETION_STATE_FAILURE = "failure"


def normalize_task_completion_state(value: object) -> str:
    state = str(value or TASK_COMPLETION_STATE_SUCCESS).strip().lower()
    if state not in {
        TASK_COMPLETION_STATE_SUCCESS,
        TASK_COMPLETION_STATE_WARNING,
        TASK_COMPLETION_STATE_FAILURE,
    }:
        return TASK_COMPLETION_STATE_SUCCESS
    return state


def determine_translation_completion_state(
    status_counts: Mapping[str, int],
    *,
    was_stopped: bool = False,
) -> str:
    failed = max(0, int(status_counts.get("failed", 0) or 0))
    warning = max(0, int(status_counts.get("warning", 0) or 0))
    untranslated = max(0, int(status_counts.get("untranslated", 0) or 0))

    if failed > 0:
        return TASK_COMPLETION_STATE_FAILURE
    if warning > 0:
        return TASK_COMPLETION_STATE_WARNING
    if was_stopped or untranslated > 0:
        return TASK_COMPLETION_STATE_WARNING
    return TASK_COMPLETION_STATE_SUCCESS


def _window_rag_ready(window, notify: bool = True) -> bool:
    """True when ``window`` may use RAG state.

    Test doubles built with ``types.SimpleNamespace`` have no lazy-init method;
    they are treated as ready so pure-Python call paths stay testable.
    """
    ensure = getattr(window, "_ensure_rag_ready", None)
    if not callable(ensure):
        return True
    return ensure(notify=notify) is not None


def read_glossary_csv(
    file_path: str,
    *,
    max_rows: int = 0,
    max_field_chars: int = 0,
) -> tuple[dict[str, str], int, int]:
    """Legacy CSV reader kept for backward compatibility.

    New code should use :func:`parse_glossary_file` from
    ``src.rag.glossary_import`` which supports JSONv2 / header-aware
    CSV/TSV plus richer diagnostics. This wrapper preserves the exact
    historical ``(terms, invalid, limited)`` contract relied on by tests.
    """
    from src.rag.glossary_import import parse_glossary_file

    try:
        parsed = parse_glossary_file(
            file_path, max_rows=max_rows, max_field_chars=max_field_chars
        )
    except Exception:
        # Absolute fallback: preserve the legacy strict utf-8 behavior.
        terms: dict[str, str] = {}
        invalid_rows = 0
        limited_rows = 0
        max_rows = max(0, int(max_rows or 0))
        max_field_chars = max(0, int(max_field_chars or 0))
        with open(file_path, "r", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            for row_number, row in enumerate(reader, start=1):
                if max_rows and row_number > max_rows:
                    limited_rows += 1
                    continue
                if len(row) < 2:
                    invalid_rows += 1
                    continue
                term = row[0].strip()
                translation = row[1].strip()
                if not term or not translation:
                    invalid_rows += 1
                    continue
                if max_field_chars and (
                    len(term) > max_field_chars or len(translation) > max_field_chars
                ):
                    limited_rows += 1
                    continue
                terms[term] = translation
        return terms, invalid_rows, limited_rows
    return parsed.terms, parsed.invalid_rows, parsed.limited_rows


class StatusSegmentedProgressBar(QProgressBar):
    SEGMENT_ORDER = ("success", "warning", "failed")
    SEGMENT_COLORS = {
        "success": QColor("#2ecc71"),
        "warning": QColor("#f39c12"),
        "failed": QColor("#e74c3c"),
    }
    BACKGROUND_COLOR = QColor("#F5F5F5")
    BORDER_COLOR = QColor("#B0BEC5")
    TEXT_COLOR = QColor("#263238")

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._status_counts = {
            "untranslated": 0,
            "success": 0,
            "warning": 0,
            "failed": 0,
        }
        self.setTextVisible(True)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)

    def set_status_counts(self, counts: dict[str, int]) -> None:
        self._status_counts = {
            "untranslated": max(0, int(counts.get("untranslated", 0))),
            "success": max(0, int(counts.get("success", 0))),
            "warning": max(0, int(counts.get("warning", 0))),
            "failed": max(0, int(counts.get("failed", 0))),
        }
        self.update()

    def paintEvent(self, a0: Optional[QPaintEvent]) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        rect = self.rect().adjusted(0, 0, -1, -1)
        if rect.width() <= 0 or rect.height() <= 0:
            return

        is_dark = QGuiApplication.palette().color(QPalette.ColorRole.Window).lightness() < 128
        bg_color = QColor("#2b2d30") if is_dark else self.BACKGROUND_COLOR
        border_color = QColor("#4a4e5a") if is_dark else self.BORDER_COLOR
        text_color = QColor("#cdd3de") if is_dark else self.TEXT_COLOR

        radius = min(4.0, rect.height() / 2.0)
        rect_f = QRectF(rect)
        frame_path = QPainterPath()
        frame_path.addRoundedRect(rect_f, radius, radius)

        painter.fillPath(frame_path, bg_color)

        progress_width = self._progress_width(rect.width())
        if progress_width > 0:
            processed_count = sum(self._status_counts[status] for status in self.SEGMENT_ORDER)
            if processed_count > 0:
                painter.save()
                painter.setClipPath(frame_path)
                self._paint_segments(painter, rect_f, progress_width, processed_count)
                painter.restore()

        painter.setPen(border_color)
        painter.drawPath(frame_path)

        if self.isTextVisible():
            painter.setPen(text_color)
            painter.drawText(rect, int(Qt.AlignmentFlag.AlignCenter), self.text())

    def _progress_width(self, total_width: int) -> int:
        minimum = self.minimum()
        maximum = self.maximum()
        if total_width <= 0 or maximum <= minimum:
            return 0

        value = min(max(self.value(), minimum), maximum)
        progress_ratio = (value - minimum) / (maximum - minimum)
        return max(0, min(total_width, int(round(total_width * progress_ratio))))

    def _paint_segments(
        self,
        painter: QPainter,
        rect: QRectF,
        progress_width: int,
        processed_count: int,
    ) -> None:
        non_zero_statuses = [
            status for status in self.SEGMENT_ORDER if self._status_counts[status] > 0
        ]
        if not non_zero_statuses:
            return

        left = rect.left()
        remaining_width = progress_width
        for index, status in enumerate(non_zero_statuses):
            count = self._status_counts[status]
            if index == len(non_zero_statuses) - 1:
                segment_width = remaining_width
            else:
                segment_width = int(progress_width * count / processed_count)
                remaining_following = len(non_zero_statuses) - index - 1
                max_width = max(0, remaining_width - remaining_following)
                segment_width = max(0, min(segment_width, max_width))

            if segment_width > 0:
                painter.fillRect(
                    QRectF(left, rect.top(), float(segment_width), rect.height()),
                    self.SEGMENT_COLORS[status],
                )
                left += segment_width
                remaining_width -= segment_width

class GlossaryWorker(QThread):
    progress = pyqtSignal(int)
    log = pyqtSignal(str)
    finished = pyqtSignal()

    def __init__(self, rag_engine: "RAGEngine", mode: str, data: Optional[str] = None, num_threads: int = 1,
                 confirm_deletes: bool = False, dry_run: bool = False, parsed=None):
        super().__init__()
        self.rag_engine = rag_engine
        self.mode = mode # 'rebuild' or 'import'
        self.data: Optional[str] = data # file path for import
        self.num_threads = num_threads
        # JSON op=delete only applies when the GUI explicitly confirmed it.
        self.confirm_deletes = bool(confirm_deletes)
        # dry_run parses + reports without touching glossary/vectors.
        self.dry_run = bool(dry_run)
        # F-09: a preview dry-run can hand its parse result to the real import,
        # so the file is never parsed twice.
        self.parsed = parsed
        self.parsed_result = None
        self.preview_text = ""
        self.completion_state = TASK_COMPLETION_STATE_SUCCESS
        self.task_result = None
        self.completion_message = ""
        # Own cooperative state; never touch global engine flags.
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._pause_event.set()
        self._log_batch: list[str] = []
        self._log_last_flush = 0.0

    def _wait_if_paused(self) -> bool:
        while not self._pause_event.wait(timeout=0.5):
            if self._stop_event.is_set():
                return False
        return not self._stop_event.is_set()

    def _flush_batched_log(self) -> None:
        if self._log_batch:
            try:
                self.log.emit("\n".join(self._log_batch))
            except Exception:
                pass
            self._log_batch.clear()

    def run(self):
        try:
            self.completion_state = TASK_COMPLETION_STATE_SUCCESS
            self.task_result = None
            self.completion_message = ""
            if self.mode == 'rebuild':
                log_emit(self.log.emit, self.rag_engine.config, 'INFO', i18n.t("msg_rebuilding_index").format(threads=self.num_threads), module='gui_main', func='GlossaryWorker.run')
                try:
                    self.task_result = self.rag_engine.build_index(
                        num_threads=self.num_threads,
                        progress_callback=self.progress.emit,
                        log_callback=self.log.emit,
                        force_full=True,
                    )
                    result = self.task_result
                    if result is not None and getattr(result, "reason", "") == "no_terms":
                        self.completion_state = TASK_COMPLETION_STATE_WARNING
                        self.completion_message = i18n.t("msg_index_cleared_empty_glossary")
                        log_emit(self.log.emit, self.rag_engine.config, 'INFO', self.completion_message, module='gui_main', func='GlossaryWorker.run')
                    elif result is not None and int(getattr(result, "failed_terms", 0) or 0) > 0:
                        self.completion_state = TASK_COMPLETION_STATE_WARNING
                        self.completion_message = i18n.t("msg_index_rebuilt_with_warning").format(
                            success=int(getattr(result, "successful_terms", 0) or 0),
                            total=int(getattr(result, "total_terms", 0) or 0),
                            failed=int(getattr(result, "failed_terms", 0) or 0),
                        )
                        log_emit(self.log.emit, self.rag_engine.config, 'WARNING', self.completion_message, module='gui_main', func='GlossaryWorker.run')
                    else:
                        self.completion_message = i18n.t("msg_index_rebuilt_full").format(
                            success=int(getattr(result, "successful_terms", 0) or 0),
                            total=int(getattr(result, "total_terms", 0) or 0),
                        )
                        log_emit(self.log.emit, self.rag_engine.config, 'INFO', self.completion_message, module='gui_main', func='GlossaryWorker.run')
                except Exception as e:
                    self.completion_state = TASK_COMPLETION_STATE_FAILURE
                    self.completion_message = i18n.t("msg_glossary_task_failed")
                    log_emit(self.log.emit, self.rag_engine.config, 'ERROR', i18n.t("msg_error_rebuilding").format(error=e), exc=e, module='gui_main', func='GlossaryWorker.run')
        
            elif self.mode == 'import':
                log_emit(self.log.emit, self.rag_engine.config, 'INFO', i18n.t("msg_importing").format(path=self.data), module='gui_main', func='GlossaryWorker.run')
                try:
                    # self.data may be None if the caller didn't provide a path; guard against it
                    if not self.data:
                        self.completion_state = TASK_COMPLETION_STATE_WARNING
                        self.completion_message = i18n.t("msg_no_import_file")
                        log_emit(self.log.emit, self.rag_engine.config, 'WARNING', i18n.t("msg_no_import_file"), module='gui_main', func='GlossaryWorker.run')
                        self.finished.emit()
                        return

                    from src.rag.glossary_import import (
                        GlossaryImportError,
                        parse_glossary_file,
                        summarize_import,
                    )

                    max_rows = self.rag_engine.config.get(
                        "rag", "glossary_import_max_rows", 0)
                    max_field_chars = self.rag_engine.config.get(
                        "rag", "glossary_import_max_field_chars", 0)
                    parsed = self.parsed
                    if parsed is None:
                        try:
                            parsed = parse_glossary_file(
                                self.data,
                                max_rows=max_rows,
                                max_field_chars=max_field_chars,
                                progress_callback=self.progress.emit,
                                should_stop=lambda: self._stop_event.is_set(),
                            )
                        except GlossaryImportError as parse_error:
                            self.completion_state = TASK_COMPLETION_STATE_FAILURE
                            self.completion_message = i18n.t("msg_error_importing").format(error=parse_error)
                            self.task_result = {"error": str(parse_error)}
                            log_emit(self.log.emit, self.rag_engine.config, 'ERROR', self.completion_message, exc=parse_error, module='gui_main', func='GlossaryWorker.run')
                            self.finished.emit()
                            return
                    self.parsed_result = parsed
                    self.preview_text = summarize_import(parsed)
                    terms, invalid_rows, limited_rows = parsed.terms, parsed.invalid_rows, parsed.limited_rows
                    skipped_rows = invalid_rows + limited_rows
                    self.task_result = {
                        "imported_terms": len(terms),
                        "invalid_rows": invalid_rows,
                        "limited_rows": limited_rows,
                        "duplicate_overwrites": int(parsed.duplicate_overwrites),
                        "unknown_fields": int(parsed.unknown_fields),
                        "delete_operations": len(parsed.deletes),
                        "format_kind": parsed.format_kind,
                        "dry_run": bool(self.dry_run),
                    }
                    log_emit(self.log.emit, self.rag_engine.config, 'INFO', summarize_import(parsed),
                             module='gui_main', func='GlossaryWorker.run')
                    for sample in list(getattr(parsed, "samples_invalid", []) or [])[:5]:
                        log_emit(self.log.emit, self.rag_engine.config, 'WARNING', f"Import skipped: {sample}",
                                 module='gui_main', func='GlossaryWorker.run')
                    if skipped_rows:
                        log_emit(
                            self.log.emit,
                            self.rag_engine.config,
                            'WARNING',
                            (
                                f"Glossary import ({parsed.format_kind}) skipped {invalid_rows} invalid rows and "
                                f"{limited_rows} rows excluded by configured limits; "
                                f"{parsed.duplicate_overwrites} in-file overwrites, "
                                f"{parsed.unknown_fields} unknown fields ignored."
                            ),
                            module='gui_main',
                            func='GlossaryWorker.run',
                        )

                    if self.dry_run:
                        # Preview only: never touch glossary or vectors.
                        if terms or parsed.deletes:
                            self.completion_state = TASK_COMPLETION_STATE_WARNING if skipped_rows else TASK_COMPLETION_STATE_SUCCESS
                            self.completion_message = i18n.t("msg_import_preview").format(
                                imported=len(terms),
                                deletes=len(parsed.deletes),
                                invalid=invalid_rows,
                                limited=limited_rows,
                            )
                            log_emit(self.log.emit, self.rag_engine.config, 'INFO', self.completion_message, module='gui_main', func='GlossaryWorker.run')
                        else:
                            self.completion_state = TASK_COMPLETION_STATE_WARNING
                            self.completion_message = i18n.t("msg_no_valid_terms")
                            log_emit(self.log.emit, self.rag_engine.config, 'WARNING', i18n.t("msg_no_valid_terms"), module='gui_main', func='GlossaryWorker.run')
                        self.finished.emit()
                        return

                    deletes = list(parsed.deletes) if self.confirm_deletes else []
                    if parsed.deletes and not self.confirm_deletes:
                        log_emit(self.log.emit, self.rag_engine.config, 'WARNING',
                                 f"Ignored {len(parsed.deletes)} delete operations (not confirmed in GUI).",
                                 module='gui_main', func='GlossaryWorker.run')

                    if terms or deletes:
                        log_emit(self.log.emit, self.rag_engine.config, 'INFO', i18n.t("msg_found_terms").format(count=len(terms), threads=self.num_threads), module='gui_main', func='GlossaryWorker.run')
                        import os as _os
                        try:
                            mtime = _os.path.getmtime(self.data)
                        except Exception:
                            mtime = 0
                        import_source = {
                            "file": str(self.data),
                            "mtime": mtime,
                            "format": parsed.format_kind,
                            "term_count": len(terms),
                        }
                        # Envelope provenance (JSONv2 source/created_at/version)
                        # goes to vector meta, never to per-term sidecar.
                        envelope = dict(getattr(parsed, "envelope", {}) or {})
                        if envelope:
                            import_source["envelope"] = envelope
                        # Defensive: drop reserved "__...__" pseudo-terms even
                        # if a future parser lets one through.
                        safe_rich = {
                            term: meta for term, meta in (parsed.rich_meta or {}).items()
                            if not (term.startswith("__") and term.endswith("__"))
                        }
                        self.rag_engine.add_terms_batch(
                            terms, num_threads=self.num_threads,
                            progress_callback=self.progress.emit, log_callback=self.log.emit,
                            rich_meta=dict(safe_rich) if safe_rich else None,
                            import_source=import_source,
                            deletes=deletes or None,
                        )
                        if skipped_rows:
                            self.completion_state = TASK_COMPLETION_STATE_WARNING
                            self.completion_message = i18n.t("msg_import_completed_with_warning").format(
                                imported=len(terms),
                                invalid=invalid_rows,
                                limited=limited_rows,
                            )
                            log_emit(self.log.emit, self.rag_engine.config, 'WARNING', self.completion_message, module='gui_main', func='GlossaryWorker.run')
                        else:
                            self.completion_message = i18n.t("msg_import_completed")
                            log_emit(self.log.emit, self.rag_engine.config, 'INFO', self.completion_message, module='gui_main', func='GlossaryWorker.run')
                    else:
                        self.completion_state = TASK_COMPLETION_STATE_WARNING
                        self.completion_message = i18n.t("msg_no_valid_terms")
                        log_emit(self.log.emit, self.rag_engine.config, 'WARNING', i18n.t("msg_no_valid_terms"), module='gui_main', func='GlossaryWorker.run')
                except Exception as e:
                    self.completion_state = TASK_COMPLETION_STATE_FAILURE
                    self.completion_message = i18n.t("msg_glossary_task_failed")
                    log_emit(self.log.emit, self.rag_engine.config, 'ERROR', i18n.t("msg_error_importing").format(error=e), exc=e, module='gui_main', func='GlossaryWorker.run')

            try:
                self._flush_batched_log()
            except Exception:
                pass
            self.finished.emit()
        except Exception as e:
            self.completion_state = TASK_COMPLETION_STATE_FAILURE
            log_emit(self.log.emit, self.rag_engine.config, 'ERROR', i18n.t("msg_glossary_worker_error").format(error=e), exc=e, module='gui_main', func='GlossaryWorker.run')
            try:
                self.finished.emit()
            except Exception:
                pass

    def _sync_engine_flags(self) -> None:
        """Push the facade stop/pause flags down to the RAG vector layer."""
        sync = getattr(self.rag_engine, "_sync_stop_flags", None)
        if callable(sync):
            try:
                sync()
            except Exception:
                pass

    def stop(self):
        self._stop_event.set()
        self._pause_event.set()
        try:
            self.rag_engine.stop_flag = True
            self.rag_engine.pause_flag = False
        except Exception:
            pass
        self._sync_engine_flags()
        try:
            self.rag_engine.llm_client.close_clients()
        except Exception:
            pass

    def pause(self):
        self._pause_event.clear()
        try:
            self.rag_engine.pause_flag = True
        except Exception:
            pass
        self._sync_engine_flags()
        log_emit(self.log.emit, self.rag_engine.config, 'INFO', i18n.t("msg_task_paused"), module='gui_main', func='GlossaryWorker.pause')

    def resume(self):
        self._pause_event.set()
        try:
            self.rag_engine.pause_flag = False
        except Exception:
            pass
        self._sync_engine_flags()
        log_emit(self.log.emit, self.rag_engine.config, 'INFO', i18n.t("msg_task_resumed"), module='gui_main', func='GlossaryWorker.resume')

class AddTermWorker(QThread):
    """F-10: add a glossary term (and its embedding) off the UI thread."""

    completed = pyqtSignal(str, str, str)  # source, dest, error ("" = success)

    def __init__(self, rag_engine, term: str, translation: str):
        super().__init__()
        self.rag_engine = rag_engine
        self.term = term
        self.translation = translation

    def run(self) -> None:
        error = ""
        try:
            self.rag_engine.add_term(self.term, self.translation)
            # Engine.add_term swallows embedding failures; reflect them through
            # the index status so the GUI can warn and mark the index incomplete.
            try:
                status = self.rag_engine.get_vector_index_status()
                if not getattr(status, "is_ready", False) or getattr(status, "is_stale", False):
                    error = str(
                        getattr(status, "detail", "")
                        or getattr(status, "reason", "")
                        or "vector index incomplete"
                    )
            except Exception:
                pass
        except Exception as exc:
            error = str(exc)
        self.completed.emit(self.term, self.translation, error)


class Worker(QThread):
    progress = pyqtSignal(int)
    log = pyqtSignal(str)
    result_ready = pyqtSignal(int, str, str, str) # row_index, translation, status, details
    row_failed = pyqtSignal(int, str) # row_index, error
    group_result_ready = pyqtSignal(object, str, str, str)  # rows, translation, status, details
    rag_debug_ready = pyqtSignal(str, object) # original_text, debug_info
    finished = pyqtSignal()

    def __init__(self, items_to_process, translator, num_threads=1):
        super().__init__()
        self.items_to_process = items_to_process # List of (row_index, source_text)
        self.translator = translator
        self.num_threads = num_threads
        self.group_row_results = False
        self.is_running = True
        self.stop_receiving = False  # Flag to immediately stop receiving data
        # P0-02: snapshot of the document generation this worker translates.
        self.doc_epoch = 0
        self._pause_event = threading.Event()
        self._pause_event.set()  # Initially not paused (set = running)
        self._stop_event = threading.Event()
        self._status_log_last = 0.0
        self._status_log_pending = 0

    def _emit_row_results(self, rows, text: str, status: str, details: str) -> None:
        if self.group_row_results and len(rows) > 1:
            for start in range(0, len(rows), 100):
                self.group_result_ready.emit(tuple(rows[start:start + 100]), text, status, details)
        else:
            for row in rows:
                if status == "failed":
                    self.row_failed.emit(row, details)
                else:
                    self.result_ready.emit(row, text, status, details)

    @staticmethod
    def _normalize_thread_count(value) -> int:
        try:
            return max(1, int(value))
        except (TypeError, ValueError):
            return 1

    def _effective_max_concurrent(self, unique_count: int) -> int:
        requested_threads = self._normalize_thread_count(self.num_threads)
        if unique_count <= 0:
            return 1
        return min(requested_threads, unique_count)

    @staticmethod
    def _config_bool(value, default: bool = False) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on"}
        if value is None:
            return default
        return bool(value)

    @staticmethod
    def _config_int(value, default: int, min_value: int, max_value: int) -> int:
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            parsed = default
        return max(min_value, min(max_value, parsed))

    @staticmethod
    def _translation_context_signature(source: str, context_hint) -> tuple:
        from src.translation.prompt_builder import PromptBuilder

        # Keep worker reuse aligned with the context actually rendered by the
        # prompt builder. In particular, an explicitly supplied previous source
        # or a record identifier can change the meaning of identical text.
        context_data = PromptBuilder.context_fingerprint_data(context_hint, source)
        return tuple(
            (key, json.dumps(value, ensure_ascii=False, sort_keys=True))
            for key, value in sorted(context_data.items())
        )

    @classmethod
    def _translation_dedupe_key(cls, source: str, context_hint) -> tuple:
        source_text = str(source) if source is not None else ""
        return source_text, cls._translation_context_signature(source_text, context_hint)

    def _build_work_units(self, unique_items: list[tuple]) -> list:
        config = self.translator.rag_engine.config
        enabled = self._config_bool(
            config.get("general", "short_text_batch_enabled", False),
            default=False,
        )
        if not enabled:
            return list(unique_items)

        max_chars = self._config_int(
            config.get("general", "short_text_batch_max_chars", 50),
            default=50,
            min_value=1,
            max_value=500,
        )
        batch_size = self._config_int(
            config.get("general", "short_text_batch_size", 8),
            default=8,
            min_value=2,
            max_value=50,
        )

        work_units = []
        current_batch = []

        def flush_batch():
            nonlocal current_batch
            if not current_batch:
                return
            if len(current_batch) == 1:
                work_units.append(current_batch[0])
            else:
                work_units.append(current_batch)
            current_batch = []

        for item in unique_items:
            source = item[1]
            context_hint = item[2] if len(item) > 2 else None
            if self.translator.can_batch_translate(
                    source, context_hint=context_hint, max_chars=max_chars):
                if current_batch:
                    current_signature = self._translation_context_signature(
                        current_batch[0][1],
                        current_batch[0][2] if len(current_batch[0]) > 2 else None,
                    )
                    next_signature = self._translation_context_signature(
                        source,
                        context_hint,
                    )
                    if next_signature != current_signature:
                        flush_batch()
                current_batch.append(item)
                if len(current_batch) >= batch_size:
                    flush_batch()
            else:
                flush_batch()
                work_units.append(item)

        flush_batch()
        batched_items = sum(len(unit) for unit in work_units if isinstance(unit, list))
        if batched_items > 0:
            log_emit(
                self.log.emit,
                config,
                "INFO",
                f"Short-text batch mode enabled: grouped {batched_items} items into {len(work_units)} work units.",
                module="gui_main",
                func="Worker._build_work_units",
            )
        return work_units

    def _save_translation_cache(self) -> None:
        save_cache = getattr(self.translator, "save_translation_cache", None)
        if not callable(save_cache):
            return
        try:
            save_cache()
        except Exception as e:
            log_emit(self.log.emit, self.translator.rag_engine.config, 'WARNING',
                     f"Failed to save translation cache: {e}",
                     module='gui_main', func='Worker._save_translation_cache')

    def run(self):
        reported_rows: set[int] = set()
        try:
            total = len(self.items_to_process)
            reset_batch_circuit = getattr(self.translator, "reset_batch_circuit", None)
            if callable(reset_batch_circuit):
                reset_batch_circuit()
            cost_tracker = getattr(self.translator.llm_client, "cost_tracker", None)
            if cost_tracker is not None and hasattr(cost_tracker, "reset"):
                cost_tracker.reset()
            
            # 优化：检测重复内容；相同原文且翻译上下文一致时只翻译一次。
            # 上下文会影响空白策略、MCM UI 规则和标识符保留，不能只按原文去重。
            source_to_rows = {}  # dedupe_key -> [row_idx1, row_idx2, ...]
            source_to_context = {}  # dedupe_key -> first context hint
            source_to_text = {}  # dedupe_key -> source text
            for item in self.items_to_process:
                row_idx = item[0]
                source = item[1]
                context_hint = item[2] if len(item) > 2 else None
                dedupe_key = self._translation_dedupe_key(source, context_hint)
                if dedupe_key not in source_to_rows:
                    source_to_rows[dedupe_key] = []
                    source_to_context[dedupe_key] = context_hint
                    source_to_text[dedupe_key] = source
                source_to_rows[dedupe_key].append(row_idx)
            
            # 只需要翻译的唯一文本列表
            unique_items = [
                (rows[0], source_to_text.get(dedupe_key, ""), source_to_context.get(dedupe_key), dedupe_key)
                for dedupe_key, rows in source_to_rows.items()
            ]
            unique_count = len(unique_items)
            work_units = self._build_work_units(unique_items)
            duplicates_saved = total - unique_count
            
            if duplicates_saved > 0:
                log_emit(self.log.emit, self.translator.rag_engine.config, 'INFO', 
                        i18n.t("msg_duplicate_optimization").format(total=total, unique=unique_count, saved=duplicates_saved), 
                        module='gui_main', func='Worker.run')
            
            log_emit(self.log.emit, self.translator.rag_engine.config, 'INFO', i18n.t("msg_starting_translation").format(total=unique_count, threads=self.num_threads), module='gui_main', func='Worker.run')

            processed_count = 0
            completed_keys = set()
            # F-04: incremental counter instead of re-summing every completed key.
            completed_rows = 0

            def translate_task(item):
                if isinstance(item, list):
                    task_logs: list[str] = []
                    if not self.is_running or self.stop_receiving or self._stop_event.is_set():
                        return None
                    while not self._pause_event.wait(timeout=0.5):
                        if not self.is_running or self.stop_receiving or self._stop_event.is_set():
                            return None
                    if not self.is_running or self.stop_receiving or self._stop_event.is_set():
                        return None

                    def _batch_log_callback(msg):
                        text = str(msg)
                        task_logs.append(text)
                        if (len(task_logs) <= 5 or "Full-entry translation" in text
                                or "[ERROR]" in text):
                            self.log.emit(text)

                    try:
                        sources = [str(batch_item[1]) for batch_item in item]
                        context_hints = [batch_item[2] if len(batch_item) > 2 else None for batch_item in item]
                        batch_results = self.translator.translate_batch_texts(
                            sources,
                            log_callback=_batch_log_callback,
                            return_debug_info=True,
                            context_hints=context_hints,
                        )
                        if len(batch_results) != len(item):
                            raise ValueError(
                                f"Batch result count mismatch: expected {len(item)}, "
                                f"got {len(batch_results)}")
                        results = []
                        for batch_item, batch_result in zip(item, batch_results):
                            row_idx = batch_item[0]
                            source = batch_item[1]
                            dedupe_key = batch_item[3] if len(batch_item) > 3 else self._translation_dedupe_key(source, batch_item[2] if len(batch_item) > 2 else None)
                            translation, debug_info = batch_result
                            result_status = "success"
                            result_details = ""
                            if isinstance(debug_info, dict):
                                result_status = str(debug_info.get("result_status", "success") or "success")
                                result_details = str(debug_info.get("result_details", "") or "")
                            failed = result_status == MainWindow.ROW_STATUS_FAILED
                            result = {
                                "ok": not failed,
                                "row_idx": row_idx,
                                "source": source,
                                "dedupe_key": dedupe_key,
                                "translation": translation,
                                "debug_info": debug_info,
                                "task_logs": task_logs,
                                "result_status": result_status,
                                "result_details": result_details,
                            }
                            if failed:
                                result["error"] = result_details or str(
                                    (debug_info or {}).get("error", "Batch item failed")
                                )
                            results.append(result)
                        return results
                    except Exception as batch_error:
                        results = []
                        for batch_item in item:
                            row_idx = batch_item[0]
                            source = batch_item[1]
                            context_hint = batch_item[2] if len(batch_item) > 2 else None
                            dedupe_key = batch_item[3] if len(batch_item) > 3 else self._translation_dedupe_key(source, context_hint)
                            try:
                                translation, debug_info = self.translator.translate_text(
                                    source,
                                    log_callback=_batch_log_callback,
                                    return_debug_info=True,
                                    context_hint=context_hint,
                                )
                                result_status = "success"
                                result_details = ""
                                if isinstance(debug_info, dict):
                                    result_status = str(debug_info.get("result_status", "success") or "success")
                                    result_details = str(debug_info.get("result_details", "") or "")
                                results.append({
                                    "ok": True,
                                    "row_idx": row_idx,
                                    "source": source,
                                    "dedupe_key": dedupe_key,
                                    "translation": translation,
                                    "debug_info": debug_info,
                                    "task_logs": task_logs,
                                    "result_status": result_status,
                                    "result_details": result_details,
                                })
                            except Exception as e:
                                results.append({
                                    "ok": False,
                                    "row_idx": row_idx,
                                    "source": source,
                                    "dedupe_key": dedupe_key,
                                    "error": f"{batch_error}; fallback failed: {e}",
                                    "partial_translation": str(getattr(e, "partial_translation", "") or ""),
                                    "debug_info": getattr(e, "debug_info", None),
                                    "task_logs": task_logs,
                                })
                        return results

                row_idx = item[0]
                source = item[1]
                context_hint = item[2] if len(item) > 2 else None
                dedupe_key = item[3] if len(item) > 3 else self._translation_dedupe_key(source, context_hint)
                task_logs: list[str] = []
                if not self.is_running or self.stop_receiving or self._stop_event.is_set():
                    return None
                while not self._pause_event.wait(timeout=0.5):
                    if not self.is_running or self.stop_receiving or self._stop_event.is_set():
                        return None
                if not self.is_running or self.stop_receiving or self._stop_event.is_set():
                    return None
                try:
                    def _task_log_callback(msg):
                        text = str(msg)
                        task_logs.append(text)
                        if (len(task_logs) <= 5 or "Full-entry translation" in text
                                or "[ERROR]" in text):
                            self.log.emit(text)

                    translation, debug_info = self.translator.translate_text(
                        source,
                        log_callback=_task_log_callback,
                        return_debug_info=True,
                        context_hint=context_hint,
                    )
                    result_status = "success"
                    result_details = ""
                    if isinstance(debug_info, dict):
                        result_status = str(debug_info.get("result_status", "success") or "success")
                        result_details = str(debug_info.get("result_details", "") or "")
                    return {
                        "ok": True,
                        "row_idx": row_idx,
                        "source": source,
                        "dedupe_key": dedupe_key,
                        "translation": translation,
                        "debug_info": debug_info,
                        "task_logs": task_logs,
                        "result_status": result_status,
                        "result_details": result_details,
                    }
                except Exception as e:
                    return {
                        "ok": False,
                        "row_idx": row_idx,
                        "source": source,
                        "dedupe_key": dedupe_key,
                        "error": str(e),
                        "partial_translation": str(getattr(e, "partial_translation", "") or ""),
                        "debug_info": getattr(e, "debug_info", None),
                        "task_logs": task_logs,
                    }

            # Honor the configured thread count while avoiding idle workers when
            # there are fewer unique items than requested threads.
            max_concurrent = self._effective_max_concurrent(len(work_units))
            prompt_cache_warmup = (
                max_concurrent > 1
                and len(work_units) > 1
                and self._config_bool(
                    self.translator.rag_engine.config.get(
                        "general", "prompt_cache_warmup_enabled", True
                    ),
                    default=True,
                )
            )
            if prompt_cache_warmup:
                log_emit(
                    self.log.emit,
                    self.translator.rag_engine.config,
                    "INFO",
                    (
                        "Prompt-prefix cache warm-up enabled: completing the first "
                        "two real work units sequentially before releasing remaining "
                        "concurrent requests."
                    ),
                    module="gui_main",
                    func="Worker.run",
                )
            
            from concurrent.futures import wait, FIRST_COMPLETED
            
            from concurrent.futures import ThreadPoolExecutor

            executor = ThreadPoolExecutor(max_workers=max_concurrent)
            try:
                # Use a set to keep track of active futures
                active_futures = set()
                # Iterator for unique items only
                items_iter = iter(work_units)
                
                # Current DeepSeek caching identifies a reusable common prefix
                # after observing two differing requests (A+B, then A+C); the
                # third request can then hit A. Starting every worker at once
                # makes the initial wave race this cache construction. Warm up
                # with two real work items (no synthetic or extra API calls),
                # then ramp up to the configured concurrency.
                initial_slots = 1 if prompt_cache_warmup else max_concurrent
                warmup_remaining = min(2, len(work_units)) if prompt_cache_warmup else 0
                for _ in range(initial_slots):
                    try:
                        item = next(items_iter)
                        future = executor.submit(translate_task, item)
                        active_futures.add(future)
                    except StopIteration:
                        break
                
                while active_futures:
                    if not self.is_running or self.stop_receiving:
                        # Cancel pending futures and do NOT block waiting for in-flight HTTP calls;
                        # this prevents the Worker thread from hanging after the user clicks Stop.
                        try:
                            executor.shutdown(wait=False, cancel_futures=True)
                        except TypeError:
                            # Python < 3.9 does not support cancel_futures parameter
                            executor.shutdown(wait=False)
                        active_futures.clear()
                        break

                    # Wait for at least one future to complete using FIRST_COMPLETED
                    done, not_done = wait(active_futures, return_when=FIRST_COMPLETED)
                    
                    for future in done:
                        active_futures.remove(future)
                        
                        # Check stop_receiving flag before processing result
                        if self.stop_receiving:
                            continue
                            
                        result = future.result()
                        result_items = result if isinstance(result, list) else [result]
                        result_items = [r for r in result_items if r]
                        future_processed_count = 0

                        for result in result_items:
                            if result.get("ok"):
                                row_idx = int(result.get("row_idx", 0))
                                source = result.get("source", "")
                                translation = result.get("translation", "")
                                debug_info = result.get("debug_info")
                                task_logs = list(result.get("task_logs", []))
                                result_status = str(result.get("result_status", "success") or "success")
                                result_details = str(result.get("result_details", "") or "")
                                safe_translation = str(translation) if translation is not None else ""
                                safe_source = str(source) if source is not None else ""
                                dedupe_key = result.get("dedupe_key", self._translation_dedupe_key(safe_source, None))
                                all_rows = source_to_rows.get(dedupe_key, [row_idx])

                                if not self.stop_receiving:
                                    self._emit_row_results(all_rows, safe_translation, result_status, result_details)
                                    reported_rows.update(all_rows)

                                    if dedupe_key not in completed_keys:
                                        completed_keys.add(dedupe_key)
                                        completed_rows += len(all_rows)

                                    status_line = ""
                                    status_suffix = ""
                                    if result_status == MainWindow.ROW_STATUS_WARNING:
                                        status_suffix = " [warning]"
                                    display_count = min(unique_count, processed_count + future_processed_count + 1)
                                    if len(all_rows) > 1:
                                        status_line = f"[{display_count}/{unique_count}] {safe_source[:20]}... -> {safe_translation[:20]}...{status_suffix} (x{len(all_rows)} {i18n.t('msg_duplicate_applied')})"
                                        self._emit_status_throttled(status_line)
                                    else:
                                        status_line = f"[{display_count}/{unique_count}] {safe_source[:20]}... -> {safe_translation[:20]}...{status_suffix}"
                                        self._emit_status_throttled(status_line)

                                    if debug_info and safe_source:
                                        if isinstance(debug_info, dict):
                                            flow_logs = list(task_logs)
                                            if result_status == MainWindow.ROW_STATUS_WARNING and result_details:
                                                flow_logs.append(f"[WARNING] {result_details}")
                                            if status_line:
                                                flow_logs.append(status_line)
                                            debug_info["flow_logs"] = flow_logs
                                        self.rag_debug_ready.emit(safe_source, debug_info)
                            else:
                                row_idx = int(result.get("row_idx", 0))
                                source = result.get("source", "")
                                error = result.get("error", "")
                                task_logs = list(result.get("task_logs", []))
                                dedupe_key = result.get("dedupe_key", self._translation_dedupe_key(source, None))
                                if not self.stop_receiving:
                                    log_emit(self.log.emit, self.translator.rag_engine.config, 'ERROR', f"Error translating {str(source)[:20]}...: {error}", module='gui_main', func='Worker.run')
                                    safe_source = str(source) if source is not None else ""
                                    all_rows = source_to_rows.get(dedupe_key, [row_idx])
                                    self._emit_row_results(all_rows, "", "failed", str(error))
                                    reported_rows.update(all_rows)
                                    if dedupe_key not in completed_keys:
                                        completed_keys.add(dedupe_key)
                                        completed_rows += len(all_rows)
                                    if safe_source:
                                        failure_debug = result.get("debug_info")
                                        if not isinstance(failure_debug, dict):
                                            failure_debug = {
                                                "original_text": safe_source,
                                                "keyword_extraction": {},
                                                "search_results": [],
                                                "matched_terms": {},
                                                "rag_tasks": [],
                                                "keywords": [],
                                            }
                                        failure_debug["original_text"] = safe_source
                                        failure_debug["flow_logs"] = list(task_logs)
                                        failure_debug["error"] = str(error)
                                        partial = str(result.get("partial_translation", "") or "")
                                        if partial:
                                            failure_debug["partial_translation"] = partial
                                        self.rag_debug_ready.emit(safe_source, failure_debug)
                            future_processed_count += 1

                        # Only update progress when not stopping to avoid inaccurate calculations
                        if not self.stop_receiving and future_processed_count > 0:
                            processed_count += future_processed_count
                            # 进度基于总项目数而非唯一项目数，以反映实际完成进度
                            if total > 0:
                                self.progress.emit(int(completed_rows / total * 100))

                        # After the warm-up completes, fill the entire pool.
                        # During steady state each completed future contributes
                        # one replacement, preserving the configured limit.
                        refill_slots = 1
                        if warmup_remaining > 0:
                            warmup_remaining -= 1
                            if warmup_remaining > 0:
                                # Keep the second warm-up item sequential.
                                refill_slots = 1
                            else:
                                refill_slots = max(
                                    0, max_concurrent - len(active_futures)
                                )
                        for _ in range(refill_slots):
                            try:
                                if not self.is_running or self.stop_receiving:
                                    break
                                next_item = next(items_iter)
                                new_future = executor.submit(translate_task, next_item)
                                active_futures.add(new_future)
                            except StopIteration:
                                break

            finally:
                # Always clean up the executor.
                # When stopped, executor.shutdown(wait=False) was already called above;
                # this call is safe (idempotent). When finishing normally all tasks have
                # already completed (active_futures drained to empty), so wait=False is
                # also sufficient to release the thread-pool threads.
                try:
                    executor.shutdown(wait=False, cancel_futures=True)
                except TypeError:
                    executor.shutdown(wait=False)

            self._save_translation_cache()

            if not self.stop_receiving:
                try:
                    self._flush_status_log()
                except Exception:
                    pass
                if cost_tracker is not None and hasattr(cost_tracker, "get_session_summary"):
                    usage_summary = cost_tracker.get_session_summary()
                    prompt_tokens = int(usage_summary.get("total_prompt_tokens", 0) or 0)
                    cached_tokens = int(
                        usage_summary.get("total_cached_prompt_tokens", 0) or 0
                    )
                    reported_tokens = int(
                        usage_summary.get("cache_reported_prompt_tokens", 0) or 0
                    )
                    cache_usage_reports = int(
                        usage_summary.get("cache_usage_reports", 0) or 0
                    )
                    if prompt_tokens > 0:
                        cache_result = (
                            f"hit_tokens={cached_tokens}/{reported_tokens} "
                            f"({cached_tokens / reported_tokens:.1%})"
                            if reported_tokens > 0
                            else "unavailable (provider did not report cache usage)"
                        )
                        log_emit(
                            self.log.emit,
                            self.translator.rag_engine.config,
                            "INFO",
                            (
                                "LLM prompt-prefix cache usage (reported requests only): "
                                f"{cache_result}; reported_requests={cache_usage_reports}; "
                                f"unreported_or_embedding_prompt_tokens={prompt_tokens - reported_tokens}."
                            ),
                            module="gui_main",
                            func="Worker.run",
                        )
                        for group_name in ("by_operation", "by_model"):
                            for name, usage in sorted(usage_summary.get(group_name, {}).items()):
                                denominator = int(usage.get("cache_reported_prompt_tokens", 0) or 0)
                                if denominator <= 0:
                                    continue
                                hits = int(usage.get("cached_prompt_tokens", 0) or 0)
                                log_emit(
                                    self.log.emit,
                                    self.translator.rag_engine.config,
                                    "INFO",
                                    f"LLM prompt-prefix cache {group_name}={name}: "
                                    f"hit_tokens={hits}/{denominator} ({hits / denominator:.1%}); "
                                    f"reported_requests={usage.get('cache_usage_reports', 0)}/"
                                    f"{usage.get('requests', 0)}.",
                                    module="gui_main",
                                    func="Worker.run",
                                )
                log_emit(self.log.emit, self.translator.rag_engine.config, 'INFO', i18n.t("msg_translation_finished"), module='gui_main', func='Worker.run')
            self.finished.emit()
        except Exception as e:
            log_emit(self.log.emit, self.translator.rag_engine.config, 'ERROR', i18n.t("msg_worker_error").format(error=e), exc=e, module='gui_main', func='Worker.run')
            if not self.stop_receiving:
                for item in self.items_to_process:
                    row_idx = item[0]
                    if row_idx not in reported_rows:
                        self.row_failed.emit(row_idx, f"Translation worker failed: {e}")
                        reported_rows.add(row_idx)
            try:
                self._save_translation_cache()
                self.finished.emit()
            except Exception:
                pass

    def stop(self):
        self.is_running = False
        self.stop_receiving = True  # Immediately stop receiving data
        try:
            self._stop_event.set()
        except Exception:
            pass
        self._pause_event.set()  # Unblock any waiting tasks so they can exit
        try:
            self.translator.llm_client.close_clients()
        except Exception:
            pass

    def _emit_status_throttled(self, status_line: str) -> None:
        if not status_line:
            return
        self._status_log_pending += 1
        now = time.monotonic()
        if (now - self._status_log_last) >= 0.5 or self._status_log_pending >= 20:
            if self._status_log_pending > 1:
                status_line = f"{status_line} (+{self._status_log_pending - 1} more)"
            log_emit(self.log.emit, self.translator.rag_engine.config, 'INFO',
                     status_line, module='gui_main', func='Worker.run')
            self._status_log_last = now
            self._status_log_pending = 0

    def _flush_status_log(self) -> None:
        if self._status_log_pending > 0:
            log_emit(self.log.emit, self.translator.rag_engine.config, 'INFO',
                     f"Completed {self._status_log_pending} more item(s).",
                     module='gui_main', func='Worker.run')
            self._status_log_pending = 0

    def pause(self):
        self._pause_event.clear()  # Block waiting tasks

    def resume(self):
        self._pause_event.set()  # Unblock waiting tasks


class XmlLoadWorker(QThread):
    loaded = pyqtSignal(str, object, list)
    load_failed = pyqtSignal(str)

    def __init__(self, file_path: str, parent=None):
        super().__init__(parent)
        self.file_path = str(file_path)
        self._stop_event = threading.Event()

    def request_stop(self) -> None:
        self._stop_event.set()

    def run(self):
        try:
            if self._stop_event.is_set():
                return
            file_type = detect_translation_file_type_from_extension(self.file_path)
            tree = None
            if file_type == FILE_TYPE_MCM:
                # M-10: content-aware check.  The GUI used to trust ``.txt``
                # blindly and feed arbitrary text to MCMProcessor.
                try:
                    detected_type = detect_translation_file_type(self.file_path)
                except Exception:
                    detected_type = FILE_TYPE_MCM
                if detected_type != FILE_TYPE_MCM:
                    self.load_failed.emit(
                        i18n.t(
                            "msg_unsupported_translation_file",
                            "Unsupported file type: {ext}.",
                        ).format(ext=describe_extension(self.file_path))
                    )
                    return
            if file_type == FILE_TYPE_XML:
                try:
                    tree = parse_xml_file(self.file_path)
                    root = tree.getroot()
                    has_esp = has_orig = False
                    for node in root.iter():
                        tag = getattr(node, "tag", "")
                        name = tag.rsplit("}", 1)[-1] if "}" in str(tag) else str(tag)
                        if name == "ESP":
                            has_esp = True
                        elif name == "ORIGINAL":
                            has_orig = True
                        if has_esp and has_orig:
                            break
                    file_type = FILE_TYPE_ESP_XML if (has_esp and has_orig) else FILE_TYPE_XML
                except Exception as e:
                    self.load_failed.emit(str(e))
                    return
            if self._stop_event.is_set():
                return
            if file_type == FILE_TYPE_MCM:
                from src.mcm_processor import MCMProcessor

                proc = MCMProcessor()
            elif file_type == FILE_TYPE_ESP_XML:
                from src.esp_xml_processor import ESPXMLProcessor

                proc = ESPXMLProcessor()
            else:
                from src.xml_processor import XMLProcessor

                proc = XMLProcessor()
            loaded_ok = (
                proc.load_file(self.file_path) if tree is None
                else proc.load_file(self.file_path, parsed_tree=tree)
            )
            if not loaded_ok:
                detail = str(getattr(proc, "last_load_error", "") or "").strip()
                self.load_failed.emit(
                    i18n.t("msg_load_failed_detail", "Failed to load: {error}").format(
                        error=detail or self.file_path
                    )
                )
                return
            strings = list(proc.get_strings())
            self.loaded.emit(file_type, proc, strings)
        except Exception as e:
            try:
                self.load_failed.emit(str(e))
            except Exception:
                pass


# Custom widgets to prevent accidental change via mouse wheel.
# We still allow keyboard editing and explicit dropdown selection by the user.
class NoWheelSpinBox(QSpinBox):
    def wheelEvent(self, e):
        # Ignore all wheel events to prevent accidental value changes
        cast(QWheelEvent, e).ignore()


class NoWheelDoubleSpinBox(QDoubleSpinBox):
    def wheelEvent(self, e):
        # Ignore all wheel events to prevent accidental value changes
        cast(QWheelEvent, e).ignore()


class NoWheelComboBox(QComboBox):
    def wheelEvent(self, e):
        # Allow wheel only when the popup is visible (i.e., when user explicitly opened it)
        try:
            view = self.view()
            # view() may return None according to stubs; guard against it
            if view and view.isVisible():
                return super().wheelEvent(e)
        except Exception:
            # If we cannot determine state, ignore wheel to be safe
            pass
        cast(QWheelEvent, e).ignore()


class StatusFilterBubbleLabel(QLabel):
    clicked = pyqtSignal(str)

    def __init__(self, status_key: str, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.status_key = status_key
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)

    def mousePressEvent(self, ev: Optional[QMouseEvent]):
        if ev is not None and ev.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self.status_key)
        if ev is not None:
            super().mousePressEvent(ev)


class LogHighlighter(QSyntaxHighlighter):
    STATE_NONE = 0
    STATE_DEBUG = 1
    STATE_INFO = 2
    STATE_WARNING = 3
    STATE_ERROR = 4

    _LOG_PREFIX_RE = re.compile(
        r"^\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\]\s+\[(DEBUG|INFO|WARNING|ERROR)\]"
    )

    def __init__(self, parent):
        super().__init__(parent)
        is_dark = QGuiApplication.palette().window().color().lightness() < 128
        self._build_formats(is_dark)

    def _build_formats(self, is_dark: bool) -> None:
        ts_color = "#8a9ba8" if is_dark else "#7f8c8d"
        dbg_color = "#7a8799" if is_dark else "#7f8c8d"
        info_color = "#4ec9b0" if is_dark else "#1f9d8b"
        warn_color = "#e9a83a" if is_dark else "#d17b0f"
        err_color = "#f47b78" if is_dark else "#c0392b"

        self._timestamp_format = QTextCharFormat()
        self._timestamp_format.setForeground(QColor(ts_color))

        self._level_formats: dict[str, QTextCharFormat] = {}
        self._level_formats["DEBUG"] = self._build_level_format(dbg_color, bold=False)
        self._level_formats["INFO"] = self._build_level_format(info_color, bold=False)
        self._level_formats["WARNING"] = self._build_level_format(warn_color, bold=False)
        self._level_formats["ERROR"] = self._build_level_format(err_color, bold=True)

        self._error_continuation_format = QTextCharFormat()
        self._error_continuation_format.setForeground(QColor(err_color))

    def update_colors(self, is_dark: bool) -> None:
        self._build_formats(is_dark)
        self.rehighlight()

    @staticmethod
    def _build_level_format(color: str, bold: bool) -> QTextCharFormat:
        fmt = QTextCharFormat()
        fmt.setForeground(QColor(color))
        if bold:
            fmt.setFontWeight(QFont.Weight.Bold)
        return fmt

    @classmethod
    def _state_for_level(cls, level: str) -> int:
        normalized = str(level).upper()
        if normalized == "DEBUG":
            return cls.STATE_DEBUG
        if normalized == "INFO":
            return cls.STATE_INFO
        if normalized == "WARNING":
            return cls.STATE_WARNING
        if normalized == "ERROR":
            return cls.STATE_ERROR
        return cls.STATE_NONE

    def highlightBlock(self, text: str | None) -> None:
        self.setCurrentBlockState(self.STATE_NONE)

        safe_text = text or ""
        match = self._LOG_PREFIX_RE.match(safe_text)
        if match:
            ts_end = safe_text.find("]")
            if ts_end >= 0:
                self.setFormat(0, ts_end + 1, self._timestamp_format)

            level_start = safe_text.find("[", ts_end + 1)
            level_end = safe_text.find("]", level_start + 1) if level_start >= 0 else -1
            level = match.group(2).upper()
            level_fmt = self._level_formats.get(level)
            if level_start >= 0 and level_end > level_start and level_fmt is not None:
                self.setFormat(level_start, level_end - level_start + 1, level_fmt)
            self.setCurrentBlockState(self._state_for_level(level))
            return

        # Traceback continuation lines should inherit ERROR color.
        if self.previousBlockState() == self.STATE_ERROR:
            if safe_text:
                self.setFormat(0, len(safe_text), self._error_continuation_format)
            self.setCurrentBlockState(self.STATE_ERROR)


class RAGNotReadyError(RuntimeError):
    """Raised when RAG-backed state is used before the background load finishes."""


class _DeferredRAGEngine:
    """Cheap stand-in for ``RAGEngine`` until the lazy startup load runs (F-13).

    Building ``RAGEngine`` loads the glossary/vector index synchronously, which
    dominated ``MainWindow()`` for large glossaries (601ms at 30k terms).  The
    proxy exposes ``config``/``llm_client`` immediately so ``Translator`` can be
    constructed, forwards everything else to the real engine once
    ``initialize()`` ran, and raises ``RAGNotReadyError`` before that so GUI
    callers are forced through ``MainWindow._ensure_rag_ready()``.
    """

    def __init__(self, config_manager, llm_client, factory=None):
        self.config = config_manager
        self.llm_client = llm_client
        self._factory = factory
        self._engine = None
        self._lock = threading.RLock()

    @property
    def is_ready(self) -> bool:
        return self._engine is not None

    def get_engine(self):
        return self._engine

    def initialize(self):
        with self._lock:
            if self._engine is None:
                factory = self._factory
                if callable(factory):
                    engine = factory()
                else:
                    # Local import keeps the module import itself cheap and lets
                    # tests monkeypatch either symbol.
                    from src.rag.engine import RAGEngine as _RealRAGEngine

                    engine = _RealRAGEngine(self.config, self.llm_client)
                self._engine = engine
            return self._engine

    def __getattr__(self, name):
        try:
            engine = object.__getattribute__(self, "_engine")
        except AttributeError as exc:  # pragma: no cover - construction order only
            raise AttributeError(name) from exc
        if engine is None:
            raise RAGNotReadyError(
                f"RAG engine is still initializing (attribute {name!r} is unavailable)"
            )
        return getattr(engine, name)


_ACTIVE_RAG_INIT_WORKERS: set = set()


class _RAGInitWorker(QThread):
    completed = pyqtSignal(object, object)

    def __init__(self, proxy):
        super().__init__()
        self.proxy = proxy
        self._shutdown_lock = threading.Lock()
        self._work_finished = False
        self._close_client = False

    def close_clients_when_finished(self):
        self.requestInterruption()
        with self._shutdown_lock:
            if self._close_client:
                return
            self._close_client = True
            finished = self._work_finished
        if finished:
            self._close_clients()

    def _close_clients(self):
        try:
            self.proxy.llm_client.close_clients()
        except Exception:
            pass

    def run(self):
        engine, error = None, None
        try:
            if not self.isInterruptionRequested():
                engine = self.proxy.initialize()
                if not self.isInterruptionRequested():
                    try:
                        engine.get_vector_index_status()
                    except Exception:
                        pass
        except Exception as exc:
            error = exc
        finally:
            with self._shutdown_lock:
                self._work_finished = True
                close_client = self._close_client
            if close_client:
                self._close_clients()
        if not self.isInterruptionRequested():
            self.completed.emit(engine, error)


_ACTIVE_RAG_DEBUG_WORKERS: set = set()


class _RAGDebugWorker(QThread):
    """F-11: computes RAG debug info (which may issue an LLM request) off-thread."""

    ready = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, translator, original_text: str, context_hint=None):
        super().__init__()
        self._translator = translator
        self._original_text = original_text
        self._context_hint = context_hint

    def run(self) -> None:
        try:
            debug_info = self._translator.get_rag_debug_info(
                self._original_text, use_rag=True, context_hint=self._context_hint)
            self.ready.emit(debug_info)
        except Exception as exc:
            self.failed.emit(str(exc))


class RAGVisualizationDialog(QDialog):
    """对话框用于可视化展示RAG处理过程"""
    def __init__(self, parent, original_text, translated_text, translator,
                 cached_debug_info=None, context_hint=None):
        super().__init__(parent)
        self.original_text = original_text
        self.translated_text = translated_text
        self.translator = translator
        self.cached_debug_info = cached_debug_info
        self.context_hint = context_hint
        self.debug_info = None
        self._debug_worker: Optional[_RAGDebugWorker] = None

        self.setWindowTitle(i18n.t("title_rag_visualization"))
        self.setMinimumSize(980, 680)
        self.resize(1180, 860)

        self._setup_ui()
        if isinstance(self.cached_debug_info, dict):
            self._load_rag_info()
        else:
            # F-11: never block the GUI thread on the (possibly 120s) request;
            # show the dialog skeleton immediately and fill it when ready.
            self._show_loading_skeleton()
            self._start_debug_worker()

    def _show_loading_skeleton(self) -> None:
        self.rag_tree.clear()
        item = QTreeWidgetItem([i18n.t("msg_rag_analyzing"), "", ""])
        self.rag_tree.addTopLevelItem(item)
        self.detail_title.setText(i18n.t("msg_rag_analyzing"))
        self.detail_score.setText("")
        self.detail_text.setPlainText(i18n.t("msg_rag_analyzing_hint"))
        self._set_rag_status(i18n.t("rag_status_analyzing"), "loading")
        for value_label in self._summary_value_labels.values():
            value_label.setText("-")

    @staticmethod
    def _rag_label(key: str, fallback: str) -> str:
        return i18n.t(key, fallback)

    def _set_rag_status(self, text: str, state: str = "ready") -> None:
        self.rag_status_label.setText(str(text or ""))
        self.rag_status_label.setProperty("state", state)
        style = self.rag_status_label.style()
        if style is not None:
            style.unpolish(self.rag_status_label)
            style.polish(self.rag_status_label)
        self.rag_status_label.update()

    def _set_summary_value(self, key: str, value: object) -> None:
        label = self._summary_value_labels.get(key)
        if label is not None:
            label.setText(str(value))

    def _refresh_rag_overview(self, debug_info: dict) -> None:
        rag_tasks = debug_info.get("rag_tasks") or debug_info.get("keywords") or []
        search_results = debug_info.get("search_results") or []
        matched_terms = debug_info.get("matched_terms") or {}
        candidate_count = 0
        if isinstance(search_results, list):
            for query_result in search_results:
                if not isinstance(query_result, dict):
                    continue
                terms = set()
                direct_match = query_result.get("direct_match")
                if direct_match:
                    terms.add(str(direct_match))
                for key in ("vector_matches", "containment_matches"):
                    for term, _score in query_result.get(key) or []:
                        terms.add(str(term))
                candidate_count += len(terms)

        self._set_summary_value("queries", len(rag_tasks) if isinstance(rag_tasks, list) else 0)
        self._set_summary_value("candidates", candidate_count)
        self._set_summary_value("matched", len(matched_terms) if isinstance(matched_terms, dict) else 0)
        self.original_meta_label.setText(
            self._rag_label("rag_text_length", "{count} characters").format(count=len(self.original_text or ""))
        )
        self.translated_meta_label.setText(
            self._rag_label("rag_text_length", "{count} characters").format(count=len(self.translated_text or ""))
        )
        self._set_rag_status(i18n.t("rag_status_ready"), "ready")

    def _apply_visual_style(self) -> None:
        palette = self.palette()
        border = palette.color(QPalette.ColorRole.Mid).name()
        panel = palette.color(QPalette.ColorRole.AlternateBase).name()
        base = palette.color(QPalette.ColorRole.Base).name()
        text = palette.color(QPalette.ColorRole.Text).name()
        muted = palette.color(QPalette.ColorRole.PlaceholderText).name()
        highlight = palette.color(QPalette.ColorRole.Highlight).name()
        highlight_text = palette.color(QPalette.ColorRole.HighlightedText).name()
        self.setStyleSheet(f"""
            QGroupBox {{
                font-weight: 600;
                margin-top: 10px;
                padding: 12px 8px 8px 8px;
                border: 1px solid {border};
                border-radius: 5px;
            }}
            QGroupBox::title {{
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
            }}
            QFrame#ragOverview {{
                border-bottom: 1px solid {border};
            }}
            QLabel#ragOverviewTitle {{
                font-size: 14px;
                font-weight: 700;
            }}
            QLabel#ragMetricLabel {{
                color: {muted};
                font-size: 11px;
            }}
            QLabel#ragMetricValue {{
                color: {text};
                font-size: 16px;
                font-weight: 700;
            }}
            QLabel#ragStatus {{
                padding: 3px 10px;
                border-radius: 10px;
                font-weight: 600;
            }}
            QLabel#ragStatus[state="loading"] {{
                background: {highlight};
                color: {highlight_text};
            }}
            QLabel#ragStatus[state="ready"] {{
                background: #dff3e8;
                color: #167348;
            }}
            QLabel#ragStatus[state="failed"] {{
                background: #fbe4e4;
                color: #a32626;
            }}
            QTreeWidget, QTextEdit {{
                background: {base};
                border: 1px solid {border};
                border-radius: 4px;
            }}
            QTreeWidget::item {{
                padding: 3px 2px;
                min-height: 23px;
            }}
            QTreeWidget::item:selected {{
                background: {highlight};
                color: {highlight_text};
            }}
            QLabel#ragDetailTitle {{
                font-size: 13px;
                font-weight: 700;
            }}
            QLabel#ragDetailScore {{
                color: {muted};
                font-weight: 600;
            }}
        """)

    def _start_debug_worker(self) -> None:
        worker = _RAGDebugWorker(self.translator, self.original_text, self.context_hint)
        worker.ready.connect(self._on_debug_info_ready)
        worker.failed.connect(self._on_debug_info_failed)
        # Keep a module-level reference so closing the dialog cannot destroy a
        # still-running QThread (Qt aborts in that case).
        _ACTIVE_RAG_DEBUG_WORKERS.add(worker)
        worker.finished.connect(lambda w=worker: _ACTIVE_RAG_DEBUG_WORKERS.discard(w))
        worker.finished.connect(worker.deleteLater)
        self._debug_worker = worker
        worker.start()

    def _on_debug_info_ready(self, debug_info) -> None:
        self.debug_info = debug_info if isinstance(debug_info, dict) else {}
        self.rag_tree.clear()
        self._load_rag_info()

    def _on_debug_info_failed(self, message: str) -> None:
        self.rag_tree.clear()
        self.rag_tree.addTopLevelItem(
            QTreeWidgetItem([f"{i18n.t('msg_rag_analysis_failed')}: {message}", "", ""]))
        self.detail_title.setText(i18n.t("msg_rag_analysis_failed"))
        self.detail_score.setText("")
        self.detail_text.setPlainText(str(message or ""))
        self._set_rag_status(i18n.t("rag_status_failed"), "failed")

    def closeEvent(self, event) -> None:
        # The worker is owned by the module-level live set, so a slow request
        # may finish after the dialog closes without destroying a running thread.
        super().closeEvent(event)

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 12)
        layout.setSpacing(10)

        # A compact overview keeps the important result visible before users inspect the tree.
        overview_frame = QFrame()
        overview_frame.setObjectName("ragOverview")
        overview_layout = QVBoxLayout(overview_frame)
        overview_layout.setContentsMargins(12, 9, 12, 9)
        overview_layout.setSpacing(8)

        overview_header = QHBoxLayout()
        overview_title = QLabel(i18n.t("label_rag_overview"))
        overview_title.setObjectName("ragOverviewTitle")
        overview_header.addWidget(overview_title)
        overview_header.addStretch(1)
        self.rag_status_label = QLabel("")
        self.rag_status_label.setObjectName("ragStatus")
        overview_header.addWidget(self.rag_status_label)
        overview_layout.addLayout(overview_header)

        metrics_layout = QHBoxLayout()
        metrics_layout.setSpacing(28)
        self._summary_value_labels = {}
        for key in ("queries", "candidates", "matched"):
            metric_key_prefix = "rag_metric_"
            metric_label = QLabel(i18n.t(metric_key_prefix + str(key)))
            metric_label.setObjectName("ragMetricLabel")
            metric_value = QLabel("-")
            metric_value.setObjectName("ragMetricValue")
            metric_row = QHBoxLayout()
            metric_row.setSpacing(8)
            metric_row.addWidget(metric_label)
            metric_row.addWidget(metric_value)
            metrics_layout.addLayout(metric_row)
            self._summary_value_labels[key] = metric_value
        metrics_layout.addStretch(1)
        overview_layout.addLayout(metrics_layout)
        layout.addWidget(overview_frame)

        main_splitter = QSplitter(Qt.Orientation.Vertical)
        main_splitter.setChildrenCollapsible(False)
        main_splitter.setHandleWidth(5)
        layout.addWidget(main_splitter, 1)

        # Source and translation stay side by side for direct comparison.
        top_widget = QWidget()
        top_layout = QHBoxLayout(top_widget)
        top_layout.setContentsMargins(0, 0, 0, 0)
        top_layout.setSpacing(10)

        original_group = QGroupBox(i18n.t("label_original_text"))
        original_layout = QVBoxLayout()
        original_layout.setContentsMargins(8, 10, 8, 8)
        original_meta_row = QHBoxLayout()
        original_meta_row.addStretch(1)
        self.original_meta_label = QLabel("")
        self.original_meta_label.setObjectName("ragMetricLabel")
        original_meta_row.addWidget(self.original_meta_label)
        original_layout.addLayout(original_meta_row)
        self.original_text_display = QTextEdit()
        self.original_text_display.setReadOnly(True)
        self.original_text_display.setLineWrapMode(QTextEdit.LineWrapMode.WidgetWidth)
        self.original_text_display.setPlaceholderText(i18n.t("rag_empty_text"))
        self.original_text_display.setPlainText(self.original_text)
        original_layout.addWidget(self.original_text_display, 1)
        original_group.setLayout(original_layout)

        translated_group = QGroupBox(i18n.t("label_translated_text"))
        translated_layout = QVBoxLayout()
        translated_layout.setContentsMargins(8, 10, 8, 8)
        translated_meta_row = QHBoxLayout()
        translated_meta_row.addStretch(1)
        self.translated_meta_label = QLabel("")
        self.translated_meta_label.setObjectName("ragMetricLabel")
        translated_meta_row.addWidget(self.translated_meta_label)
        translated_layout.addLayout(translated_meta_row)
        self.translated_text_display = QTextEdit()
        self.translated_text_display.setReadOnly(True)
        self.translated_text_display.setLineWrapMode(QTextEdit.LineWrapMode.WidgetWidth)
        self.translated_text_display.setPlaceholderText(i18n.t("rag_empty_text"))
        self.translated_text_display.setPlainText(self.translated_text)
        translated_layout.addWidget(self.translated_text_display, 1)
        translated_group.setLayout(translated_layout)

        top_layout.addWidget(original_group, 1)
        top_layout.addWidget(translated_group, 1)
        main_splitter.addWidget(top_widget)

        # The lower area separates navigation from the full selected payload.
        bottom_widget = QWidget()
        bottom_layout = QHBoxLayout(bottom_widget)
        bottom_layout.setContentsMargins(0, 0, 0, 0)
        bottom_layout.setSpacing(10)

        steps_group = QGroupBox(i18n.t("group_rag_steps"))
        steps_layout = QVBoxLayout()
        steps_layout.setContentsMargins(8, 10, 8, 8)
        tree_toolbar = QHBoxLayout()
        tree_toolbar.setSpacing(6)
        self.tree_filter = QLineEdit()
        self.tree_filter.setClearButtonEnabled(True)
        self.tree_filter.setPlaceholderText(i18n.t("rag_filter_placeholder"))
        self.tree_filter.textChanged.connect(self._filter_tree)
        tree_toolbar.addWidget(self.tree_filter, 1)
        expand_btn = QPushButton(i18n.t("rag_expand_all"))
        expand_btn.setToolTip(i18n.t("rag_expand_all"))
        expand_btn.clicked.connect(lambda: self._set_tree_expanded(True))
        tree_toolbar.addWidget(expand_btn)
        collapse_btn = QPushButton(i18n.t("rag_collapse_all"))
        collapse_btn.setToolTip(i18n.t("rag_collapse_all"))
        collapse_btn.clicked.connect(lambda: self._set_tree_expanded(False))
        tree_toolbar.addWidget(collapse_btn)
        steps_layout.addLayout(tree_toolbar)
        self.rag_tree = QTreeWidget()
        self.rag_tree.setHeaderLabels([
            i18n.t("rag_tree_column_step"),
            i18n.t("rag_status_column"),
            i18n.t("label_similarity_score"),
        ])
        self.rag_tree.setWordWrap(False)
        self.rag_tree.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.rag_tree.setAlternatingRowColors(True)
        self.rag_tree.setUniformRowHeights(True)
        self.rag_tree.setIndentation(18)
        self.rag_tree.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.rag_tree.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.rag_tree.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        header = self.rag_tree.header()
        assert header is not None
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header.setMinimumSectionSize(90)
        steps_layout.addWidget(self.rag_tree)
        steps_group.setLayout(steps_layout)

        detail_group = QGroupBox(i18n.t("label_details"))
        detail_group.setMinimumWidth(390)
        detail_layout = QVBoxLayout()
        detail_layout.setContentsMargins(10, 10, 10, 8)
        self.detail_title = QLabel("")
        self.detail_title.setObjectName("ragDetailTitle")
        self.detail_title.setTextFormat(Qt.TextFormat.PlainText)
        self.detail_title.setWordWrap(True)
        self.detail_score = QLabel("")
        self.detail_score.setObjectName("ragDetailScore")
        self.detail_score.setTextFormat(Qt.TextFormat.PlainText)
        self.detail_text = QTextEdit()
        self.detail_text.setReadOnly(True)
        self.detail_text.setLineWrapMode(QTextEdit.LineWrapMode.WidgetWidth)
        self.detail_text.setMinimumHeight(240)
        detail_toolbar = QHBoxLayout()
        detail_toolbar.setSpacing(6)
        detail_toolbar.addWidget(self.detail_title, 1)
        copy_detail_btn = QPushButton(i18n.t("rag_copy_detail"))
        copy_detail_btn.setToolTip(i18n.t("rag_copy_detail"))
        copy_detail_btn.clicked.connect(self._copy_detail)
        detail_toolbar.addWidget(copy_detail_btn)
        detail_layout.addLayout(detail_toolbar)
        detail_layout.addWidget(self.detail_score)
        detail_layout.addWidget(self.detail_text, 1)
        detail_group.setLayout(detail_layout)

        bottom_layout.addWidget(steps_group, 5)
        bottom_layout.addWidget(detail_group, 4)
        main_splitter.addWidget(bottom_widget)

        main_splitter.setStretchFactor(0, 0)
        main_splitter.setStretchFactor(1, 1)
        main_splitter.setSizes([205, 565])

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        btn_row.addStretch(1)
        copy_btn = QPushButton(i18n.t("btn_copy_rag_log"))
        copy_btn.setToolTip(i18n.t("tooltip_copy_rag_log"))
        copy_btn.clicked.connect(self._copy_rag_log)
        btn_row.addWidget(copy_btn)

        close_btn = QPushButton(i18n.t("btn_close"))
        close_btn.setDefault(True)
        close_btn.setAutoDefault(True)
        close_btn.clicked.connect(self.accept)
        btn_row.addWidget(close_btn)
        layout.addLayout(btn_row)

        self.rag_tree.currentItemChanged.connect(self._update_detail_view)
        self._apply_visual_style()

    def _set_tree_expanded(self, expanded: bool) -> None:
        def visit(parent) -> None:
            for index in range(parent.childCount()):
                child = parent.child(index)
                child.setExpanded(expanded)
                visit(child)

        for index in range(self.rag_tree.topLevelItemCount()):
            item = self.rag_tree.topLevelItem(index)
            item.setExpanded(expanded)
            visit(item)

    def _filter_tree(self, text: str) -> None:
        needle = str(text or "").strip().casefold()

        def visit(item) -> bool:
            matches = not needle or needle in item.text(0).casefold() or needle in item.text(1).casefold()
            child_matches = False
            for index in range(item.childCount()):
                child_matches = visit(item.child(index)) or child_matches
            item.setHidden(bool(needle) and not (matches or child_matches))
            if child_matches and needle:
                item.setExpanded(True)
            return matches or child_matches

        for index in range(self.rag_tree.topLevelItemCount()):
            visit(self.rag_tree.topLevelItem(index))

    def _summarize_tree_label(self, value, max_length=96):
        text = re.sub(r"\s+", " ", str(value or "")).strip()
        if len(text) <= max_length:
            return text
        return f"{text[:max_length - 3].rstrip()}..."

    def _create_tree_item(self, parent, label, score=None, full_text=None, status="", detail_text=None):
        display_label = self._summarize_tree_label(label)
        score_text = ""
        if score is not None:
            try:
                score_text = f"{float(score):.4f}"
            except (TypeError, ValueError):
                score_text = str(score)
        status_key_prefix = "rag_"
        status_text = i18n.t(status_key_prefix + str(status), status) if status else ""
        item = QTreeWidgetItem([display_label, status_text, score_text])
        if parent is None:
            self.rag_tree.addTopLevelItem(item)
            font = item.font(0)
            font.setBold(True)
            item.setFont(0, font)
            for column in range(3):
                item.setBackground(column, self.palette().brush(QPalette.ColorRole.AlternateBase))
        else:
            parent.addChild(item)

        full_value = str(full_text if full_text is not None else label)
        payload = {
            "detail_title": display_label,
            "full_text": full_value,
            "status": status_text,
        }
        if detail_text is not None:
            payload["detail_text"] = str(detail_text)
        item.setData(0, Qt.ItemDataRole.UserRole, payload)
        item.setToolTip(0, self._summarize_tree_label(full_value, max_length=300))
        item.setToolTip(1, status_text)
        if status in {"selected", "accepted", "rejected"}:
            dark = self.palette().color(QPalette.ColorRole.Window).lightness() < 128
            colors = {
                "selected": "#70d6a2" if dark else "#167348",
                "accepted": "#8cc9e8" if dark else "#24647e",
                "rejected": self.palette().color(QPalette.ColorRole.PlaceholderText).name(),
            }
            item.setForeground(1, QColor(colors[status]))
        if score is not None:
            item.setData(2, Qt.ItemDataRole.UserRole, score)
            item.setToolTip(2, i18n.t("rag_score_tooltip"))
            item.setTextAlignment(2, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        return item

    @staticmethod
    def _keyword_stage_title(stage: str) -> str:
        if stage in {"primary", "fallback", "llm", "regex", "cache"}:
            stage_key_prefix = "rag_stage_"
            return i18n.t(stage_key_prefix + str(stage))
        return str(stage or i18n.t("rag_unknown"))

    @staticmethod
    def _keyword_step_title(name: str) -> str:
        if name in {
            "cache_hit", "raw_extraction", "deduplicate_raw", "filter_present_in_text",
            "filter_low_signal", "expand_keywords_into_tasks", "deduplicate_tasks",
            "apply_keyword_safety_limit",
        }:
            step_key_prefix = "rag_step_"
            return i18n.t(step_key_prefix + str(name))
        return str(name or i18n.t("rag_step"))

    @staticmethod
    def _keyword_items_to_lines(values, prefix="- ") -> list[str]:
        if not isinstance(values, list) or not values:
            return ["(none)"]
        return [f"{prefix}{value}" for value in values]

    def _result_source_title(self, source: str) -> str:
        key = {
            "primary_llm": "rag_result_source_primary_llm",
            "fallback_llm": "rag_result_source_fallback_llm",
            "local_regex_fallback": "rag_result_source_local_regex_fallback",
            "cache": "rag_result_source_cache",
        }.get(str(source or ""))
        return i18n.t(key, source or i18n.t("rag_unknown")) if key else str(source or i18n.t("rag_unknown"))

    def _build_keyword_attempt_detail(self, attempt: dict) -> str:
        status_key_prefix = "rag_"
        lines = [
            f"{i18n.t('rag_phase')}: {self._keyword_stage_title(str(attempt.get('stage', '') or ''))}",
            f"{i18n.t('rag_status')}: {i18n.t(status_key_prefix + str(attempt.get('status', '') or 'unknown'), str(attempt.get('status', '') or i18n.t('rag_unknown')))}",
        ]
        failure_reason = str(attempt.get("failure_reason", "") or "")
        if failure_reason:
            lines.append(f"{i18n.t('rag_failure_reason')}: {failure_reason}")
        if "sensitive_block" in attempt:
            value = i18n.t("rag_yes") if attempt.get("sensitive_block") else i18n.t("rag_no")
            lines.append(f"{i18n.t('rag_sensitive_block')}: {value}")
        parse_method = str(attempt.get("parse_method", "") or "")
        if parse_method:
            lines.append(f"{i18n.t('rag_parse_method')}: {parse_method}")
        parse_note = str(attempt.get("parse_note", "") or "")
        if parse_note:
            lines.append(f"{i18n.t('rag_parse_note')}: {parse_note}")

        response_text = str(attempt.get("response_text", "") or "")
        if response_text:
            lines.extend(["", f"{i18n.t('rag_response')}:", response_text])

        lines.extend(["", f"{i18n.t('rag_parsed_keywords', count=len(attempt.get('parsed_keywords') or []))}:"])
        lines.extend(self._keyword_items_to_lines(attempt.get("parsed_keywords") or []))
        lines.extend(["", f"{i18n.t('rag_processed_keywords', count=len(attempt.get('processed_keywords') or []))}:"])
        lines.extend(self._keyword_items_to_lines(attempt.get("processed_keywords") or []))

        error_text = str(attempt.get("error", "") or "")
        if error_text:
            lines.extend(["", f"{i18n.t('rag_error')}:", error_text])
        return "\n".join(lines)

    def _build_keyword_step_detail(self, step: dict) -> str:
        phase_title = self._keyword_stage_title(str(step.get("phase", "") or ""))
        step_title = self._keyword_step_title(str(step.get("name", "") or ""))
        before = step.get("before") or []
        after = step.get("after") or []
        dropped = step.get("dropped") or []
        added = step.get("added") or []

        lines = [
            f"{i18n.t('rag_phase')}: {phase_title}",
            f"{i18n.t('rag_step')}: {step_title}",
            f"{i18n.t('rag_count')}: {len(before)} -> {len(after)}",
        ]
        note = str(step.get("note", "") or "")
        if note:
            lines.append(f"{i18n.t('rag_note')}: {note}")

        for title, values in (
            ("rag_before", before),
            ("rag_dropped", dropped),
            ("rag_added", added),
            ("rag_after", after),
        ):
            lines.extend(["", i18n.t(title, count=len(values)) + ":"])
            lines.extend(self._keyword_items_to_lines(values))
        return "\n".join(lines)

    def _populate_keyword_extraction_tree(self, parent, keyword_debug: dict,
                                          rag_tasks: list, query_limit_map: dict):
        if not isinstance(keyword_debug, dict):
            keyword_debug = {}

        summary_parts = []
        result_source = str(keyword_debug.get("result_source", "") or "")
        if result_source:
            summary_parts.append(f"{i18n.t('rag_source')}={self._result_source_title(result_source)}")
        summary_parts.append(
            f"{i18n.t('rag_cache_hit')}={i18n.t('rag_yes') if keyword_debug.get('cache_hit') else i18n.t('rag_no')}"
        )
        summary_parts.append(f"{i18n.t('rag_count')}={len(rag_tasks)}")
        summary_detail = "\n".join([
            f"{i18n.t('rag_source')}: {self._result_source_title(result_source)}",
            f"{i18n.t('rag_cache_hit')}: {i18n.t('rag_yes') if keyword_debug.get('cache_hit') else i18n.t('rag_no')}",
            f"{i18n.t('rag_final_keywords_tasks')}: {len(rag_tasks)}",
        ])
        self._create_tree_item(
            parent,
            f"{i18n.t('rag_summary')} ({'; '.join(summary_parts)})",
            full_text=summary_detail,
        )

        prompt_text = str(keyword_debug.get("prompt", "") or "")
        if prompt_text:
            self._create_tree_item(parent, i18n.t("rag_keyword_prompt"), full_text=prompt_text)

        attempts = keyword_debug.get("attempts") or []
        if attempts:
            attempts_node = self._create_tree_item(parent, i18n.t("rag_extraction_attempts"))
            for attempt in attempts:
                if not isinstance(attempt, dict):
                    continue
                status = str(attempt.get("status", "") or "unknown")
                status_key = status if status in {"success", "failed", "rejected", "selected", "accepted", "error"} else "unknown"
                stage_title = self._keyword_stage_title(str(attempt.get("stage", "") or ""))
                attempt_node = self._create_tree_item(
                    attempts_node,
                    stage_title,
                    status=status_key,
                    full_text=self._build_keyword_attempt_detail(attempt),
                )

                response_text = str(attempt.get("response_text", "") or "")
                if response_text:
                    self._create_tree_item(attempt_node, i18n.t("rag_response"), full_text=response_text)

                parsed_keywords = attempt.get("parsed_keywords") or []
                self._create_tree_item(
                    attempt_node,
                    i18n.t("rag_parsed_keywords", count=len(parsed_keywords)),
                    full_text="\n".join(self._keyword_items_to_lines(parsed_keywords)),
                )

                processed_keywords = attempt.get("processed_keywords") or []
                self._create_tree_item(
                    attempt_node,
                    i18n.t("rag_processed_keywords", count=len(processed_keywords)),
                    full_text="\n".join(self._keyword_items_to_lines(processed_keywords)),
                )

                error_text = str(attempt.get("error", "") or "")
                if error_text:
                    self._create_tree_item(attempt_node, i18n.t("rag_error"), status="error", full_text=error_text)
                attempt_node.setExpanded(False)
            attempts_node.setExpanded(False)

        finalization_steps = keyword_debug.get("finalization_steps") or []
        if finalization_steps:
            steps_node = self._create_tree_item(parent, i18n.t("rag_filtering_task_building"))
            for step in finalization_steps:
                if not isinstance(step, dict):
                    continue
                phase_title = self._keyword_stage_title(str(step.get("phase", "") or ""))
                step_title = self._keyword_step_title(str(step.get("name", "") or ""))
                before_count = int(step.get("before_count", len(step.get("before") or [])) or 0)
                after_count = int(step.get("after_count", len(step.get("after") or [])) or 0)
                step_node = self._create_tree_item(
                    steps_node,
                    f"{phase_title} / {step_title} ({before_count} -> {after_count})",
                    full_text=self._build_keyword_step_detail(step),
                )

                for title_key, key in (("rag_before", "before"), ("rag_dropped", "dropped"), ("rag_added", "added"), ("rag_after", "after")):
                    values = step.get(key) or []
                    self._create_tree_item(
                        step_node,
                        i18n.t(title_key, count=len(values)),
                        full_text="\n".join(self._keyword_items_to_lines(values)),
                    )
                step_node.setExpanded(False)
            steps_node.setExpanded(False)

        tasks_node = self._create_tree_item(parent, i18n.t("rag_final_keywords_tasks"))
        if rag_tasks:
            for keyword in rag_tasks:
                label = str(keyword)
                limit_info = query_limit_map.get(label) or {}
                suffix_parts = []
                limit = limit_info.get("task_limit")
                if isinstance(limit, int):
                    suffix_parts.append(f"task_limit={limit}")
                short_limit = limit_info.get("short_limit")
                long_limit = limit_info.get("long_limit")
                if isinstance(short_limit, int) and isinstance(long_limit, int):
                    suffix_parts.append(f"short={short_limit}, long={long_limit}")
                selected_short_count = limit_info.get("selected_short_count")
                selected_long_count = limit_info.get("selected_long_count")
                if isinstance(selected_short_count, int) and isinstance(selected_long_count, int):
                    suffix_parts.append(f"selected={selected_short_count}+{selected_long_count}")
                if suffix_parts:
                    label = f"{label} ({'; '.join(suffix_parts)})"
                self._create_tree_item(tasks_node, label, full_text=str(keyword))
        else:
            self._create_tree_item(tasks_node, i18n.t("msg_no_valid_terms"))
        tasks_node.setExpanded(True)

    def _append_keyword_section(self, lines: list[str], keyword_debug: dict, rag_tasks: list) -> None:
        lines.append("[Keyword Extraction]")
        if not isinstance(keyword_debug, dict) or not keyword_debug:
            lines.append("(no structured keyword extraction debug info)")
            lines.append("")
            return

        result_source = str(keyword_debug.get("result_source", "") or "unknown")
        lines.append(f"Result Source: {result_source}")
        lines.append(f"Cache Hit: {'yes' if keyword_debug.get('cache_hit') else 'no'}")
        lines.append(f"Final Keywords: {len(rag_tasks)}")
        lines.append("")

        prompt_text = str(keyword_debug.get("prompt", "") or "")
        if prompt_text:
            lines.append("-- Keyword Prompt --")
            lines.append(prompt_text)
            lines.append("")

        attempts = keyword_debug.get("attempts") or []
        if attempts:
            lines.append("-- Extraction Attempts --")
            for attempt in attempts:
                if not isinstance(attempt, dict):
                    continue
                status = str(attempt.get("status", "") or "unknown")
                stage_title = self._keyword_stage_title(str(attempt.get("stage", "") or ""))
                lines.append(f"{stage_title} [{status}]")
                for detail_line in self._build_keyword_attempt_detail(attempt).splitlines():
                    lines.append(f"  {detail_line}")
                lines.append("")

        finalization_steps = keyword_debug.get("finalization_steps") or []
        if finalization_steps:
            lines.append("-- Filtering / Task Building --")
            for step in finalization_steps:
                if not isinstance(step, dict):
                    continue
                phase_title = self._keyword_stage_title(str(step.get("phase", "") or ""))
                step_title = self._keyword_step_title(str(step.get("name", "") or ""))
                before_count = int(step.get("before_count", len(step.get("before") or [])) or 0)
                after_count = int(step.get("after_count", len(step.get("after") or [])) or 0)
                lines.append(f"{phase_title} / {step_title} ({before_count} -> {after_count})")
                for detail_line in self._build_keyword_step_detail(step).splitlines():
                    lines.append(f"  {detail_line}")
                lines.append("")

        lines.append("-- Final Keywords --")
        lines.extend(self._keyword_items_to_lines(rag_tasks))
        lines.append("")

    def _update_detail_view(self, current, previous):
        if current is None:
            self.detail_title.setText("")
            self.detail_score.setText("")
            self.detail_text.setPlainText("")
            return

        detail_title = current.text(0)
        full_text = current.text(0)
        payload = current.data(0, Qt.ItemDataRole.UserRole)
        if isinstance(payload, dict):
            detail_title = str(payload.get("detail_title") or detail_title)
            full_text = str(payload.get("full_text") or full_text)
            detail_text = str(payload.get("detail_text") or full_text)
        elif payload is not None:
            full_text = str(payload)
            detail_text = full_text
        else:
            detail_text = full_text
        score_value = current.data(2, Qt.ItemDataRole.UserRole)
        score_text = ""
        if score_value is not None and score_value != "":
            try:
                score_text = f"{float(score_value):.4f}"
            except (TypeError, ValueError):
                score_text = str(score_value)
        payload_status = payload.get("status", "") if isinstance(payload, dict) else ""
        status_text = current.text(1) or str(payload_status or "")

        self.detail_title.setText(detail_title)
        detail_meta = []
        if status_text:
            detail_meta.append(f"{i18n.t('rag_status_column')}: {status_text}")
        if score_text:
            detail_meta.append(f"{i18n.t('label_similarity_score')}: {score_text}")
        self.detail_score.setText("  ·  ".join(detail_meta))
        self.detail_text.setPlainText(detail_text)
    
    def _load_rag_info(self):
        """加载并显示RAG处理信息"""
        try:
            # 优先使用缓存的RAG调试信息，避免重复翻译
            if isinstance(self.debug_info, dict):
                debug_info = self.debug_info
            elif isinstance(self.cached_debug_info, dict):
                debug_info = self.cached_debug_info
            else:
                # 如果没有缓存，才重新获取RAG调试信息
                debug_info = self.translator.get_rag_debug_info(
                    self.original_text, use_rag=True, context_hint=self.context_hint)

            self.debug_info = debug_info if isinstance(debug_info, dict) else {}
            debug_info = self.debug_info
            self._refresh_rag_overview(debug_info)
            
            # 1. 关键词提取
            keywords_item = self._create_tree_item(
                None, i18n.t("step_rag_tasks", i18n.t("step_keyword_extraction"))
            )
            rag_tasks = debug_info.get("rag_tasks") or debug_info.get("keywords") or []
            keyword_debug = debug_info.get("keyword_extraction") or {}
            query_limit_map = {}
            if isinstance(debug_info.get("search_results"), list):
                for query_result in debug_info.get("search_results") or []:
                    if isinstance(query_result, dict):
                        q = str(query_result.get("query", "") or "")
                        if q:
                            query_limit_map[q] = {
                                "task_limit": query_result.get("task_limit"),
                                "short_limit": query_result.get("short_limit"),
                                "long_limit": query_result.get("long_limit"),
                                "selected_short_count": query_result.get("selected_short_count"),
                                "selected_long_count": query_result.get("selected_long_count"),
                            }
            self._populate_keyword_extraction_tree(
                keywords_item,
                keyword_debug,
                rag_tasks,
                query_limit_map,
            )
            keywords_item.setExpanded(True)
            
            # 2. 向量检索 - 显示每个关键词的搜索结果
            search_item = self._create_tree_item(None, i18n.t("step_vector_search"))
            if isinstance(debug_info.get("search_results"), list):
                for query_result in debug_info["search_results"]:
                    if not isinstance(query_result, dict):
                        continue
                    query = str(query_result.get("query", "") or "")
                    query_meta_parts = []
                    task_limit = query_result.get("task_limit")
                    if isinstance(task_limit, int):
                        query_meta_parts.append(f"task={task_limit}")
                    short_limit = query_result.get("short_limit")
                    long_limit = query_result.get("long_limit")
                    if isinstance(short_limit, int) and isinstance(long_limit, int):
                        query_meta_parts.append(f"short={short_limit}, long={long_limit}")
                    selected_short_count = query_result.get("selected_short_count")
                    selected_long_count = query_result.get("selected_long_count")
                    if isinstance(selected_short_count, int) and isinstance(selected_long_count, int):
                        query_meta_parts.append(f"selected={selected_short_count}+{selected_long_count}")
                    query_label = i18n.t("rag_query", query=query)
                    if query_meta_parts:
                        query_label += f" ({'; '.join(query_meta_parts)})"
                    query_node = self._create_tree_item(search_item, query_label)

                    candidate_decisions = query_result.get("candidate_decisions", {})
                    if not isinstance(candidate_decisions, dict):
                        candidate_decisions = {}

                    def candidate_info(term, default_status="unreviewed"):
                        term_text = str(term)
                        decision = candidate_decisions.get(term) or candidate_decisions.get(term_text) or {}
                        if not isinstance(decision, dict):
                            decision = {}
                        raw_status = str(decision.get("status", "") or default_status)
                        status_key = raw_status if raw_status in {"selected", "accepted", "rejected", "unreviewed"} else "unknown"
                        reason = str(decision.get("reason", "") or "")
                        status_key_prefix = "rag_"
                        detail_lines = [
                            f"{i18n.t('rag_query')}: {query}",
                            f"{i18n.t('rag_status')}: {i18n.t(status_key_prefix + status_key, status_key)}",
                        ]
                        if reason:
                            detail_lines.append(f"{i18n.t('rag_failure_reason')}: {reason}")
                        return status_key, "\n".join(detail_lines)

                    direct_match = query_result.get("direct_match")
                    if direct_match:
                        status_key, detail = candidate_info(direct_match, "selected")
                        self._create_tree_item(
                            query_node,
                            str(direct_match),
                            score=1.0,
                            status=status_key,
                            full_text=str(direct_match),
                            detail_text=detail,
                        )

                    vector_matches = query_result.get("vector_matches") or []
                    if vector_matches:
                        vector_node = self._create_tree_item(query_node, i18n.t("rag_vector_matches"))
                        for term, score in vector_matches:
                            status_key, detail = candidate_info(term)
                            self._create_tree_item(
                                vector_node,
                                str(term),
                                score=score,
                                status=status_key,
                                full_text=str(term),
                                detail_text=detail,
                            )
                        vector_node.setExpanded(False)

                    containment_matches = query_result.get("containment_matches") or []
                    if containment_matches:
                        contain_node = self._create_tree_item(query_node, i18n.t("rag_containment_matches"))
                        for term, score in containment_matches:
                            status_key, detail = candidate_info(term)
                            self._create_tree_item(
                                contain_node,
                                str(term),
                                score=score,
                                status=status_key,
                                full_text=str(term),
                                detail_text=detail,
                            )
                        contain_node.setExpanded(False)
                    query_node.setExpanded(False)
            search_item.setExpanded(True)
            
            # 3. 术语表匹配 - 最终选择的术语
            matched_terms = debug_info.get("matched_terms") or {}
            matched_lines = []
            if isinstance(matched_terms, dict):
                matched_lines = [f"{term} -> {translation}" for term, translation in matched_terms.items()]
            matched_item = self._create_tree_item(
                None,
                i18n.t("step_glossary_matching"),
                full_text="\n".join(matched_lines) if matched_lines else i18n.t("rag_no_search_results"),
            )
            if isinstance(matched_terms, dict) and matched_terms:
                for term, translation in matched_terms.items():
                    self._create_tree_item(matched_item, f"{term} -> {translation}", full_text=f"{term} -> {translation}")
            else:
                self._create_tree_item(matched_item, i18n.t("msg_no_valid_terms"))
            matched_item.setExpanded(True)

            reference_terms = debug_info.get("reference_terms") or {}
            if isinstance(reference_terms, dict) and reference_terms:
                reference_item = self._create_tree_item(
                    None, i18n.t("rag_reference_terms", "部分匹配参考"))
                for term, translation in reference_terms.items():
                    line = f"{term} -> {translation}"
                    self._create_tree_item(reference_item, line, full_text=line)
                reference_item.setExpanded(True)

            # 4. 提示词构建
            prompt_item = self._create_tree_item(None, i18n.t("step_prompt_construction"))

            system_prompt = debug_info.get("system_prompt", "")
            if system_prompt:
                system_node = self._create_tree_item(prompt_item, i18n.t("rag_system_prompt"))
                self._create_tree_item(system_node, system_prompt, full_text=system_prompt)

            user_prompt = debug_info.get("user_prompt", "")
            if user_prompt:
                user_node = self._create_tree_item(prompt_item, i18n.t("rag_user_prompt"))
                self._create_tree_item(user_node, user_prompt, full_text=user_prompt)

            glossary_context = debug_info.get("glossary_context", "")
            if glossary_context:
                glossary_node = self._create_tree_item(prompt_item, i18n.t("rag_glossary_context"))
                self._create_tree_item(glossary_node, glossary_context, full_text=glossary_context)
            if not any((system_prompt, user_prompt, glossary_context)):
                self._create_tree_item(prompt_item, i18n.t("rag_no_prompt"))
            prompt_item.setExpanded(True)

            self.rag_tree.setCurrentItem(matched_item)
            
        except Exception as e:
            error_text = str(e)
            self.rag_tree.clear()
            error_item = QTreeWidgetItem([f"{i18n.t('msg_rag_analysis_failed')}: {error_text}", "", ""])
            self.rag_tree.addTopLevelItem(error_item)
            self.detail_title.setText(i18n.t("msg_rag_analysis_failed"))
            self.detail_score.setText("")
            self.detail_text.setPlainText(error_text)
            self._set_rag_status(i18n.t("rag_status_failed"), "failed")

    def _format_rag_log_text(self) -> str:
        di = self.debug_info or {}
        lines = []
        lines.append("=== Translation Full Debug Log ===")
        lines.append("")

        src = di.get("original_text", self.original_text)
        dst = self.translated_text
        lines.append("[Original]")
        lines.append(str(src or ""))
        lines.append("")
        lines.append("[Translation]")
        lines.append(str(dst or ""))
        lines.append("")

        translation_attempts = di.get("translation_attempts") or []
        if isinstance(translation_attempts, list) and translation_attempts:
            lines.append("[Translation Attempts]")
            for idx, attempt in enumerate(translation_attempts, start=1):
                if not isinstance(attempt, dict):
                    continue
                header_parts = []
                stage = str(attempt.get("stage", "") or "")
                if stage:
                    header_parts.append(stage)
                retry = attempt.get("retry")
                if isinstance(retry, int):
                    header_parts.append(f"retry={retry}")
                chunk_index = attempt.get("chunk_index")
                if isinstance(chunk_index, int):
                    header_parts.append(f"chunk={chunk_index}")
                accepted = attempt.get("accepted")
                if accepted is True:
                    header_parts.append("accepted")
                elif accepted is False:
                    header_parts.append("rejected")
                suffix = f" [{'; '.join(header_parts)}]" if header_parts else ""
                lines.append(f"Attempt {idx}{suffix}")

                response_text = str(attempt.get("response_text", "") or "")
                if response_text:
                    lines.append("  Response:")
                    for line in response_text.splitlines() or [response_text]:
                        lines.append(f"  {line}")

                parsed_translation = attempt.get("parsed_translation")
                if parsed_translation is not None and str(parsed_translation) != "":
                    lines.append("  Parsed Translation:")
                    for line in str(parsed_translation).splitlines() or [str(parsed_translation)]:
                        lines.append(f"  {line}")

                result_status = str(attempt.get("result_status", "") or "")
                result_details = str(attempt.get("result_details", "") or "")
                if result_status:
                    lines.append(f"  Result Status: {result_status}")
                if result_details:
                    lines.append(f"  Result Details: {result_details}")

                error_text = str(attempt.get("error", "") or "")
                if error_text:
                    lines.append(f"  Error: {error_text}")

                lines.append("")

        rag_tasks = di.get("rag_tasks") or di.get("keywords") or []
        keyword_debug = di.get("keyword_extraction") or {}
        self._append_keyword_section(lines, keyword_debug, rag_tasks)

        lines.append("[RAG Tasks]")
        if rag_tasks:
            query_limit_map = {}
            search_results_for_limit = di.get("search_results") or []
            if isinstance(search_results_for_limit, list):
                for qr in search_results_for_limit:
                    if isinstance(qr, dict):
                        q = str(qr.get("query", "") or "")
                        if q:
                            query_limit_map[q] = {
                                "task_limit": qr.get("task_limit"),
                                "short_limit": qr.get("short_limit"),
                                "long_limit": qr.get("long_limit"),
                                "selected_short_count": qr.get("selected_short_count"),
                                "selected_long_count": qr.get("selected_long_count"),
                                "reference_count": len(qr.get("reference_candidates") or []),
                            }
            for task in rag_tasks:
                label = str(task)
                limit_info = query_limit_map.get(label) or {}
                suffix_parts = []
                limit = limit_info.get("task_limit")
                if isinstance(limit, int):
                    suffix_parts.append(f"task_limit={limit}")
                short_limit = limit_info.get("short_limit")
                long_limit = limit_info.get("long_limit")
                if isinstance(short_limit, int) and isinstance(long_limit, int):
                    suffix_parts.append(f"short={short_limit}, long={long_limit}")
                selected_short_count = limit_info.get("selected_short_count")
                selected_long_count = limit_info.get("selected_long_count")
                if isinstance(selected_short_count, int) and isinstance(selected_long_count, int):
                    suffix_parts.append(f"selected={selected_short_count}+{selected_long_count}")
                if limit_info.get("reference_count"):
                    suffix_parts.append(f"references={limit_info['reference_count']}")
                if suffix_parts:
                    lines.append(f"- {label} ({'; '.join(suffix_parts)})")
                else:
                    lines.append(f"- {label}")
        else:
            lines.append("(none)")
        lines.append("")

        search_results = di.get("search_results") or []
        lines.append("[Vector Search]")
        if isinstance(search_results, list) and search_results:
            for qr in search_results:
                query = qr.get("query", "") if isinstance(qr, dict) else ""
                meta_parts = []
                task_limit = qr.get("task_limit") if isinstance(qr, dict) else None
                if isinstance(task_limit, int):
                    meta_parts.append(f"task_limit={task_limit}")
                short_limit = qr.get("short_limit") if isinstance(qr, dict) else None
                long_limit = qr.get("long_limit") if isinstance(qr, dict) else None
                if isinstance(short_limit, int) and isinstance(long_limit, int):
                    meta_parts.append(f"short={short_limit}, long={long_limit}")
                selected_short_count = qr.get("selected_short_count") if isinstance(qr, dict) else None
                selected_long_count = qr.get("selected_long_count") if isinstance(qr, dict) else None
                if isinstance(selected_short_count, int) and isinstance(selected_long_count, int):
                    meta_parts.append(f"selected={selected_short_count}+{selected_long_count}")
                references = (qr.get("reference_candidates") or []) if isinstance(qr, dict) else []
                if references:
                    meta_parts.append(f"references={len(references)}")
                if meta_parts:
                    lines.append(f"Query: {query} ({'; '.join(meta_parts)})")
                else:
                    lines.append(f"Query: {query}")

                if isinstance(qr, dict) and qr.get("direct_match"):
                    lines.append(f"  Direct Match: {qr.get('direct_match')}")

                vector_matches = qr.get("vector_matches", []) if isinstance(qr, dict) else []
                if vector_matches:
                    lines.append("  Vector Matches:")
                    candidate_decisions = qr.get("candidate_decisions", {}) if isinstance(qr, dict) else {}
                    if not isinstance(candidate_decisions, dict):
                        candidate_decisions = {}
                    for term, score in vector_matches:
                        suffix = ""
                        decision = candidate_decisions.get(str(term)) or {}
                        if isinstance(decision, dict):
                            status = str(decision.get("status", "") or "")
                            reason = str(decision.get("reason", "") or "")
                            if status == "selected":
                                suffix = " [selected]"
                            elif status == "accepted":
                                suffix = " [accepted]"
                            elif status == "rejected" and reason:
                                suffix = f" [rejected: {reason}]"
                        try:
                            lines.append(f"    - {term} ({float(score):.4f}){suffix}")
                        except Exception:
                            lines.append(f"    - {term} ({score}){suffix}")

                if references:
                    lines.append("  Reference-Only Candidates (not mandatory matches):")
                    for term in references:
                        lines.append(f"    - {term}")

                rejection_counts = qr.get("candidate_rejection_counts", {}) if isinstance(qr, dict) else {}
                if isinstance(rejection_counts, dict) and rejection_counts:
                    parts = [f"{reason}={count}" for reason, count in rejection_counts.items()]
                    lines.append(f"  Rejection Summary: {', '.join(parts)}")

                containment_matches = qr.get("containment_matches", []) if isinstance(qr, dict) else []
                if containment_matches:
                    lines.append("  Containment Matches:")
                    for term, score in containment_matches:
                        try:
                            lines.append(f"    - {term} ({float(score):.4f})")
                        except Exception:
                            lines.append(f"    - {term} ({score})")
                lines.append("")
        else:
            lines.append("(none)")
            lines.append("")

        matched_terms = di.get("matched_terms") or {}
        lines.append("[Matched Terms]")
        if isinstance(matched_terms, dict) and matched_terms:
            for term, trans in matched_terms.items():
                lines.append(f"- {term} -> {trans}")
        else:
            lines.append("(none)")
        lines.append("")

        reference_terms = di.get("reference_terms") or {}
        if isinstance(reference_terms, dict) and reference_terms:
            lines.append("[Reference Terms - Partial Matches, Not Full Entity Hits]")
            for term, trans in reference_terms.items():
                lines.append(f"- {term} -> {trans}")
            lines.append("")

        system_prompt = di.get("system_prompt") or ""
        user_prompt = di.get("user_prompt") or ""
        glossary_context = di.get("glossary_context") or ""
        if system_prompt or user_prompt or glossary_context:
            lines.append("[Prompts]")
            if glossary_context:
                lines.append("-- Glossary Context --")
                lines.append(str(glossary_context))
                lines.append("")
            if system_prompt:
                lines.append("-- System Prompt --")
                lines.append(str(system_prompt))
                lines.append("")
            if user_prompt:
                lines.append("-- User Prompt --")
                lines.append(str(user_prompt))
                lines.append("")

        flow_logs = di.get("flow_logs") or []
        lines.append("[Full Flow Logs]")
        if isinstance(flow_logs, list) and flow_logs:
            for msg in flow_logs:
                lines.append(str(msg))
        else:
            lines.append("(none)")
        lines.append("")

        if di.get("error"):
            lines.append("[Error]")
            lines.append(str(di.get("error")))
            lines.append("")

        return "\n".join(lines).strip() + "\n"

    def _copy_detail(self):
        try:
            text = self.detail_text.toPlainText()
            cb = QGuiApplication.clipboard()
            if cb is not None:
                cb.setText(text)
            self._set_rag_status(i18n.t("rag_copied"), "ready")
        except Exception as e:
            QMessageBox.warning(self, i18n.t("title_error"), str(e))

    def _copy_rag_log(self):
        try:
            text = self._format_rag_log_text()
            cb = QGuiApplication.clipboard()
            if cb is not None:
                cb.setText(text)
            QMessageBox.information(self, i18n.t("title_info"), i18n.t("msg_rag_log_copied"))
        except Exception as e:
            QMessageBox.warning(self, i18n.t("title_error"), str(e))


class MainWindow(QMainWindow):
    # F-14: worker threads must not touch GUI-thread QTimers.  ``log()`` emits
    # this signal from a non-GUI thread and the (queued) slot runs in the GUI
    # thread, so ``QTimer.start()`` is always called from the right thread.
    _log_forward = pyqtSignal(str)

    ROW_STATUS_UNTRANSLATED = "untranslated"
    ROW_STATUS_SUCCESS = "success"
    ROW_STATUS_WARNING = "warning"
    ROW_STATUS_FAILED = "failed"
    TASK_SOUND_ALIAS = "skyrim_task_completion_sound"
    TASK_SOUND_FILENAMES = {
        TASK_COMPLETION_STATE_SUCCESS: "task_success.mp3",
        TASK_COMPLETION_STATE_WARNING: "task_warning.mp3",
        TASK_COMPLETION_STATE_FAILURE: "task_failure.mp3",
    }
    LOG_MAX_BLOCKS = 1000
    LOG_FLUSH_INTERVAL_MS = 50
    LOG_FLUSH_BATCH_SIZE = 200
    LOG_QUEUE_MAX_LINES = 5000
    # P0-01: these are referenced by drag&drop, load_xml_to_table and the
    # paged table fill; keep them here next to the other GUI limits.
    SUPPORTED_DROP_SUFFIXES = frozenset({".xml", ".txt"})
    XML_SIZE_WARN_BYTES = 25 * 1024 * 1024
    XML_SIZE_HARD_LIMIT_BYTES = MAX_XML_BYTES
    TRANS_TABLE_PAGE_SIZE = 200
    # Item role holding the last text committed to the Dest column so a
    # purely stylistic itemChanged (background/tooltip) cannot flip a
    # FAILED/WARNING row back to SUCCESS (P1-19).
    DEST_LAST_TEXT_ROLE = Qt.ItemDataRole.UserRole + 1
    COLOR_MODE_AUTO = "auto"
    COLOR_MODE_LIGHT = "light"
    COLOR_MODE_DARK = "dark"

    def __init__(self):
        from src.cache.lru_cache import LRUCache
        from src.esp_xml_processor import ESPXMLProcessor
        from src.mcm_processor import MCMProcessor
        from src.translation.text_analyzer import TextAnalyzer
        from src.translation.translator import Translator
        from src.xml_processor import XMLProcessor

        # Resolve lazy exports through the module so injected factories remain effective.
        ConfigManager = getattr(sys.modules[__name__], "ConfigManager")
        LLMClient = getattr(sys.modules[__name__], "LLMClient")
        super().__init__()
        self.config_manager = ConfigManager()
        preferred_lang = self.config_manager.get("general", "language", "auto")
        i18n.load_language(preferred_lang)
        self._apply_color_mode_from_config()

        self.setWindowTitle(i18n.t("window_title"))
        self.resize(900, 700)
        self.setAcceptDrops(True)

        # Set window icon
        icon_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'assets', 'logo.png')
        if os.path.exists(icon_path):
            self.setWindowIcon(QIcon(icon_path))

        self._log_queue: deque[str] = deque()
        self._log_dropped_count = 0
        self._log_highlighter: Optional[LogHighlighter] = None
        self._log_flush_timer = QTimer(self)
        self._log_flush_timer.setInterval(self.LOG_FLUSH_INTERVAL_MS)
        self._log_flush_timer.timeout.connect(self._flush_log_buffer)
        self._log_forward.connect(self._append_log_text)

        # F-02: coalesce status summary label refreshes (100ms).
        self._summary_timer = QTimer(self)
        self._summary_timer.setSingleShot(True)
        self._summary_timer.setInterval(100)
        self._summary_timer.timeout.connect(self._refresh_status_summary_labels)

        self.llm_client = LLMClient(self.config_manager, log_callback=self.log)
        # F-13: constructing RAGEngine loads the full glossary/vector index and
        # used to dominate startup.  A deferred proxy is installed immediately
        # and the real engine is built once the window is shown.
        self._rag_engine_factory = None
        self.rag_engine = _DeferredRAGEngine(self.config_manager, self.llm_client)
        self._rag_ready = False
        self._rag_init_scheduled = False
        self._rag_init_worker = None
        self._rag_init_error = None
        self._closing = False
        # F-08: cached lower-cased glossary display strings + search debounce.
        self._glossary_search_cache: list[tuple[str, str]] = []
        self._glossary_search_cache_key = None
        self._glossary_revision = 0
        self.xml_processor = XMLProcessor()
        self.esp_xml_processor = ESPXMLProcessor()
        self.mcm_processor = MCMProcessor()
        self.current_processor = self.xml_processor
        self.current_file_type = FILE_TYPE_XML
        self._text_analyzer = TextAnalyzer()
        self.translator = Translator(self.llm_client, self.rag_engine)
        self.translator.set_runtime_flags({"mcm_ui_mode": False})
        self.model_param_controls = {}
        self.search_param_controls = {}
        self.search_fallback_param_controls = {}
        self.worker = None  # Translation worker reference
        self.glossary_worker = None  # Glossary worker reference
        self._import_preview_worker = None
        self._import_preview_path = ""
        self.stop_receiving_results = False  # Flag to immediately stop receiving translation results
        self._translation_task_active = False
        self._glossary_task_active = False
        self._xml_load_worker = None
        # P0-02: document generation. Worker results from an older generation
        # are dropped instead of being written into the newly loaded file.
        self._doc_epoch = 0
        # Last document generation that actually had a translation worker; used
        # to reject late queued results after `self.worker` becomes None.
        self._active_worker_epoch = 0
        # F-01/F-06: generation token for the paged table fill chain.
        self._fill_token = 0
        # F-07: auto-start translation once a requested load finishes filling.
        self._pending_translate = False

        # Cache for RAG debug info to avoid re-running translation for visualization
        # Key: original_text, Value: debug_info dict
        self.rag_debug_cache = LRUCache(max_size=500)
        self.row_status_map = {}
        self.row_error_map = {}
        self.status_summary_counts = self._create_empty_status_summary_counts()
        self.status_summary_refresh_suspended = False
        self.active_status_filter = "all"
        self.status_filter_bubbles: dict[str, StatusFilterBubbleLabel] = {}
        self.status_summary_total_label: Optional[QLabel] = None
        self.status_summary_untranslated_label: Optional[QLabel] = None
        self.status_summary_warning_label: Optional[QLabel] = None
        self.status_summary_failed_label: Optional[QLabel] = None
        self.status_summary_success_label: Optional[QLabel] = None
        self.config_tab_container: Optional[QWidget] = None

        # Pagination state
        self.current_page = 1
        self.items_per_page = 200

        self.init_ui()
        self._rag_retry_btn = QPushButton(i18n.t("btn_retry", "Retry"), self)
        self._rag_retry_btn.clicked.connect(self._lazy_init_rag)
        self.statusBar().addPermanentWidget(self._rag_retry_btn)
        self._rag_retry_btn.hide()

    # --- F-13: lazy RAG startup -------------------------------------------
    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._schedule_lazy_rag_init()

    def _schedule_lazy_rag_init(self) -> None:
        if self._closing or self._rag_ready or self._rag_init_scheduled:
            return
        self._rag_init_scheduled = True
        # 0ms: run as soon as the window has painted, never on the startup path.
        QTimer.singleShot(0, self._lazy_init_rag)

    def _lazy_init_rag(self) -> None:
        """Build and warm the real engine without blocking the event loop."""
        if self._closing or self._rag_ready or self._rag_init_worker is not None:
            return
        self._rag_init_scheduled = True
        self._rag_init_error = None
        self._rag_retry_btn.hide()
        self._set_rag_dependent_controls_enabled(False)
        self._show_status_hint(i18n.t("msg_rag_index_initializing"))
        proxy = self.rag_engine
        factory = self._rag_engine_factory
        if callable(factory):
            proxy._factory = factory
        worker = _RAGInitWorker(proxy)
        self._rag_init_worker = worker
        _ACTIVE_RAG_INIT_WORKERS.add(worker)
        worker.completed.connect(self._on_rag_initialized)
        worker.finished.connect(self._on_rag_init_finished)
        worker.finished.connect(lambda w=worker: _ACTIVE_RAG_INIT_WORKERS.discard(w))
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def _on_rag_init_finished(self) -> None:
        self._rag_init_worker = None
        self._rag_init_scheduled = False
        if not self._closing and self._rag_init_error is not None:
            self._rag_retry_btn.setEnabled(True)

    def _on_rag_initialized(self, engine, error) -> None:
        if self._closing:
            return
        if error is not None:
            self._rag_ready = False
            self._rag_init_error = error
            message = i18n.t("msg_rag_index_init_failed").format(error=error)
            log_emit(self.log, self.config_manager, 'ERROR', message,
                     exc=error, module='gui_main', func='_lazy_init_rag')
            self._show_status_hint(message)
            self._set_rag_dependent_controls_enabled(False)
            self._rag_retry_btn.setEnabled(False)
            self._rag_retry_btn.show()
            return
        self._rag_ready = True
        self._set_rag_dependent_controls_enabled(True)
        self._show_status_hint(i18n.t("msg_rag_index_ready"), timeout_ms=4000)
        log_emit(self.log, self.config_manager, 'INFO',
                 i18n.t("msg_rag_index_ready"),
                 module='gui_main', func='_lazy_init_rag')
        try:
            self._warn_if_glossary_corrupt()
        except Exception:
            pass
        try:
            self.refresh_term_list()
        except Exception:
            pass
        try:
            self.update_translate_buttons_enabled()
        except Exception:
            pass

    def _warn_if_glossary_corrupt(self) -> None:
        """G-01: surface a quarantined glossary/sidecar instead of a silent empty DB."""
        engine = None
        try:
            get_engine = getattr(self.rag_engine, "get_engine", None)
            if callable(get_engine):
                engine = get_engine()
        except Exception:
            engine = None
        manager = getattr(engine, "_glossary_mgr", None)
        get_status = getattr(manager, "get_corruption_status", None)
        if not callable(get_status):
            return
        try:
            status = get_status() or {}
        except Exception:
            return

        first_message = ""
        for key in ("glossary", "sidecar"):
            info = status.get(key)
            if not isinstance(info, dict) or not info:
                continue
            message = i18n.t(
                "msg_glossary_corrupt",
                "The glossary file could not be read and was quarantined to: {path}. Reason: {error}",
            ).format(
                path=str(info.get("quarantined_to") or info.get("path") or ""),
                error=str(info.get("error") or ""),
            )
            log_emit(self.log, self.config_manager, 'WARNING', message,
                     module='gui_main', func='_warn_if_glossary_corrupt')
            if not first_message:
                first_message = message
        if first_message:
            QMessageBox.warning(self, i18n.t("title_warning"), first_message)

    def _ensure_rag_ready(self, notify: bool = True):
        """Return the live engine, or None + a hint while it is still loading."""
        if getattr(self, "_closing", False):
            return None
        engine = getattr(self, "rag_engine", None)
        if engine is not None:
            ready_flag = getattr(engine, "is_ready", None)
            # Injected real engines need no startup gate.
            if ready_flag is None or (ready_flag and self._rag_ready):
                return engine
        error = getattr(self, "_rag_init_error", None)
        if notify:
            message = (i18n.t("msg_rag_index_init_failed").format(error=error)
                       if error is not None else i18n.t("msg_rag_index_initializing"))
            self._show_status_hint(message)
        if error is None and not getattr(self, "_rag_init_scheduled", False):
            self._schedule_lazy_rag_init()
        return None

    def _show_status_hint(self, message: str, timeout_ms: int = 0) -> None:
        try:
            status_bar = self.statusBar()
        except Exception:
            status_bar = None
        if status_bar is not None:
            status_bar.showMessage(str(message or ""), int(timeout_ms))

    def _set_rag_dependent_controls_enabled(self, enabled: bool) -> None:
        for name in (
            "start_btn",
            "trans_sel_btn",
            "visualize_rag_btn",
            "add_term_btn",
            "delete_term_btn",
            "import_glossary_btn",
            "rebuild_index_btn",
        ):
            widget = getattr(self, name, None)
            if widget is not None:
                try:
                    widget.setEnabled(bool(enabled))
                except Exception:
                    pass
        if enabled:
            try:
                self.update_translate_buttons_enabled()
            except Exception:
                pass

    @staticmethod
    def _build_dark_palette() -> QPalette:
        pal = QPalette()
        bg = QColor("#1e2228")
        mid_bg = QColor("#252b35")
        base = QColor("#161a20")
        text = QColor("#dce3ec")
        dim_text = QColor("#6e7a8a")
        highlight = QColor("#2f6fd4")
        highlight_txt = QColor("#ffffff")
        link = QColor("#5ba3f5")
        btn = QColor("#2a2f3a")
        btn_text = QColor("#c8d4e4")
        shadow = QColor("#10131a")
        mid_light = QColor("#2a3040")

        pal.setColor(QPalette.ColorRole.Window, bg)
        pal.setColor(QPalette.ColorRole.WindowText, text)
        pal.setColor(QPalette.ColorRole.Base, base)
        pal.setColor(QPalette.ColorRole.AlternateBase, mid_bg)
        pal.setColor(QPalette.ColorRole.ToolTipBase, mid_bg)
        pal.setColor(QPalette.ColorRole.ToolTipText, text)
        pal.setColor(QPalette.ColorRole.Text, text)
        pal.setColor(QPalette.ColorRole.Button, btn)
        pal.setColor(QPalette.ColorRole.ButtonText, btn_text)
        pal.setColor(QPalette.ColorRole.BrightText, QColor("#ffffff"))
        pal.setColor(QPalette.ColorRole.Link, link)
        pal.setColor(QPalette.ColorRole.Highlight, highlight)
        pal.setColor(QPalette.ColorRole.HighlightedText, highlight_txt)
        pal.setColor(QPalette.ColorRole.Mid, mid_bg)
        pal.setColor(QPalette.ColorRole.Midlight, mid_light)
        pal.setColor(QPalette.ColorRole.Dark, base)
        pal.setColor(QPalette.ColorRole.Shadow, shadow)
        pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, dim_text)
        pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, dim_text)
        pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText, dim_text)
        pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Highlight, QColor("#2e3440"))
        pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.HighlightedText, dim_text)
        return pal

    @staticmethod
    def _build_light_palette() -> QPalette:
        pal = QPalette()
        bg = QColor("#f3f4f6")
        mid_bg = QColor("#eef2f7")
        base = QColor("#ffffff")
        text = QColor("#202124")
        dim_text = QColor("#7b8794")
        highlight = QColor("#2563eb")
        highlight_txt = QColor("#ffffff")
        link = QColor("#2563eb")
        btn = QColor("#f8fafc")
        btn_text = QColor("#202124")
        shadow = QColor("#b0b8c4")
        mid_light = QColor("#d9e0e8")

        pal.setColor(QPalette.ColorRole.Window, bg)
        pal.setColor(QPalette.ColorRole.WindowText, text)
        pal.setColor(QPalette.ColorRole.Base, base)
        pal.setColor(QPalette.ColorRole.AlternateBase, mid_bg)
        pal.setColor(QPalette.ColorRole.ToolTipBase, base)
        pal.setColor(QPalette.ColorRole.ToolTipText, text)
        pal.setColor(QPalette.ColorRole.Text, text)
        pal.setColor(QPalette.ColorRole.Button, btn)
        pal.setColor(QPalette.ColorRole.ButtonText, btn_text)
        pal.setColor(QPalette.ColorRole.BrightText, QColor("#ffffff"))
        pal.setColor(QPalette.ColorRole.Link, link)
        pal.setColor(QPalette.ColorRole.Highlight, highlight)
        pal.setColor(QPalette.ColorRole.HighlightedText, highlight_txt)
        pal.setColor(QPalette.ColorRole.Mid, QColor("#cdd6e0"))
        pal.setColor(QPalette.ColorRole.Midlight, mid_light)
        pal.setColor(QPalette.ColorRole.Dark, QColor("#c7cdd6"))
        pal.setColor(QPalette.ColorRole.Shadow, shadow)
        pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, dim_text)
        pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, dim_text)
        pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText, dim_text)
        pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Highlight, QColor("#a7c0f5"))
        pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.HighlightedText, QColor("#f8fafc"))
        return pal

    @staticmethod
    def _system_prefers_dark() -> bool:
        try:
            style_hints = QGuiApplication.styleHints()
            if style_hints is None:
                return QGuiApplication.palette().color(QPalette.ColorRole.Window).lightness() < 128
            return style_hints.colorScheme() == Qt.ColorScheme.Dark
        except Exception:
            return QGuiApplication.palette().color(QPalette.ColorRole.Window).lightness() < 128

    def _normalize_color_mode(self, value: object) -> str:
        mode = str(value or self.COLOR_MODE_AUTO).strip().lower()
        if mode not in {self.COLOR_MODE_AUTO, self.COLOR_MODE_LIGHT, self.COLOR_MODE_DARK}:
            return self.COLOR_MODE_AUTO
        return mode

    @staticmethod
    def _normalize_bool_config(value: object, default: bool = False) -> bool:
        if isinstance(value, bool):
            return value
        if value is None:
            return default
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on"}
        return bool(value)

    def _is_task_completion_sound_enabled(self) -> bool:
        return self._normalize_bool_config(
            self.config_manager.get("general", "task_completion_sound_enabled", False),
            default=False,
        )

    @staticmethod
    def _task_sound_system_fallback(state: str) -> Optional[int]:
        if winsound is None:
            return None
        fallback_map = {
            TASK_COMPLETION_STATE_SUCCESS: winsound.MB_ICONASTERISK,
            TASK_COMPLETION_STATE_WARNING: winsound.MB_ICONEXCLAMATION,
            TASK_COMPLETION_STATE_FAILURE: winsound.MB_ICONHAND,
        }
        return fallback_map.get(normalize_task_completion_state(state))

    @staticmethod
    def _app_root_dir() -> str:
        return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def _task_sound_assets_dir(self) -> str:
        # Bundled sounds resolve via resource_path (_MEIPASS when frozen).
        bundled = resource_path("assets", "sounds")
        if os.path.isdir(bundled):
            return bundled
        return os.path.join(self._app_root_dir(), "assets", "sounds")

    def _task_completion_sound_path(self, state: object) -> Optional[str]:
        normalized_state = normalize_task_completion_state(state)
        filename = self.TASK_SOUND_FILENAMES.get(normalized_state)
        if not filename:
            return None
        sound_path = os.path.join(self._task_sound_assets_dir(), filename)
        if os.path.exists(sound_path):
            return sound_path
        return None

    @staticmethod
    def _mci_send(command: str) -> int:
        global _WINMM
        if _WINMM is None:
            try:
                import ctypes

                _WINMM = ctypes.windll.winmm
                _WINMM.mciSendStringW.argtypes = [
                    ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint, ctypes.c_void_p]
                _WINMM.mciSendStringW.restype = ctypes.c_uint
            except (AttributeError, OSError):
                return -1
        return int(_WINMM.mciSendStringW(command, None, 0, None))

    def _stop_task_completion_audio(self) -> None:
        if _WINMM is None:
            return
        try:
            self._mci_send(f"close {self.TASK_SOUND_ALIAS}")
        except Exception:
            pass

    def _play_audio_file(self, audio_path: str) -> bool:
        if not audio_path or not os.path.exists(audio_path):
            return False

        try:
            if winsound is not None and str(audio_path).lower().endswith(".wav"):
                winsound.PlaySound(
                    audio_path,
                    winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT,
                )
                return True
        except Exception:
            pass

        self._stop_task_completion_audio()
        open_commands = [
            f'open "{audio_path}" alias {self.TASK_SOUND_ALIAS}',
            f'open "{audio_path}" type mpegvideo alias {self.TASK_SOUND_ALIAS}',
        ]

        open_error = -1
        for command in open_commands:
            open_error = self._mci_send(command)
            if open_error == 0:
                break

        if open_error != 0:
            return False

        play_error = self._mci_send(f"play {self.TASK_SOUND_ALIAS} from 0")
        if play_error != 0:
            self._stop_task_completion_audio()
            return False
        return True

    def _play_task_completion_sound(self, state: object) -> None:
        if not self._is_task_completion_sound_enabled():
            return

        normalized_state = normalize_task_completion_state(state)
        sound_path = self._task_completion_sound_path(normalized_state)
        if sound_path and self._play_audio_file(sound_path):
            return

        try:
            fallback_sound = self._task_sound_system_fallback(normalized_state)
            if winsound is not None and fallback_sound is not None:
                winsound.MessageBeep(fallback_sound)
                return
        except Exception:
            pass

        try:
            QApplication.beep()
        except Exception:
            app = QApplication.instance()
            if isinstance(app, QApplication):
                app.beep()

    def _determine_translation_task_completion_state(self) -> str:
        return determine_translation_completion_state(
            self.status_summary_counts,
            was_stopped=bool(self.stop_receiving_results),
        )

    def _apply_color_mode(self, color_mode: object) -> None:
        app = QApplication.instance()
        if not isinstance(app, QApplication):
            return

        mode = self._normalize_color_mode(color_mode)
        light_palette = self._build_light_palette()

        if mode == self.COLOR_MODE_DARK:
            app.setPalette(self._build_dark_palette())
        elif mode == self.COLOR_MODE_LIGHT:
            app.setPalette(light_palette)
        else:
            app.setPalette(self._build_dark_palette() if self._system_prefers_dark() else light_palette)

    def _apply_color_mode_from_config(self) -> None:
        mode = self.config_manager.get("general", "color_mode", self.COLOR_MODE_AUTO)
        self._apply_color_mode(mode)

    def changeEvent(self, a0: Optional[QEvent]) -> None:
        super().changeEvent(a0)
        if a0 is not None and a0.type() in (
            QEvent.Type.PaletteChange,
            QEvent.Type.ApplicationPaletteChange,
        ):
            self._apply_dynamic_styles()
            # Defer an extra bubble-style refresh to the next event-loop tick.
            # setStyleSheet() on the window posts StyleChange events to child widgets
            # asynchronously; those events may re-polish the bubble QLabels *after*
            # _apply_dynamic_styles() returns, temporarily stripping border-radius.
            # The deferred call ensures the correct stylesheet is the last one applied.
            QTimer.singleShot(0, self._update_status_filter_bubble_styles)

    def _is_dark_palette(self) -> bool:
        return QGuiApplication.palette().color(QPalette.ColorRole.Window).lightness() < 128

    def _apply_config_tab_style_sheet(self) -> None:
        if self.config_tab_container is not None:
            self.config_tab_container.setStyleSheet(
                self._get_config_tab_style_sheet(self._is_dark_palette())
            )

    def _update_summary_title_style(self) -> None:
        if not hasattr(self, "_status_summary_title_label") or self._status_summary_title_label is None:
            return
        is_dark = self._is_dark_palette()
        color = "#8fa8c0" if is_dark else "#455A64"
        self._status_summary_title_label.setStyleSheet(f"font-weight: 600; color: {color};")

    def _apply_dynamic_styles(self) -> None:
        is_dark = self._is_dark_palette()
        # F-12: theme switching used to restyle every row (and repaint the whole
        # window) per row.  Batch the whole window + all rows into one repaint.
        self.setUpdatesEnabled(False)
        try:
            self.setStyleSheet(self._get_window_stylesheet(is_dark))
            self._apply_config_tab_style_sheet()
            self._update_summary_title_style()
            self._update_status_filter_bubble_styles()
            if hasattr(self, "row_status_map"):
                self._restyle_all_rows(is_dark)
        finally:
            self.setUpdatesEnabled(True)
        if self._log_highlighter is not None:
            self._log_highlighter.update_colors(self._is_dark_palette())

    @staticmethod
    def _get_window_stylesheet(is_dark: bool) -> str:
        if not is_dark:
            return """
            QTableView {
                gridline-color: #d9e1eb;
                border: 1px solid #d2dbe7;
                background-color: #ffffff;
                alternate-background-color: #f7f9fc;
                color: #334155;
            }
            QTableView::item:selected {
                background-color: #dbeafe;
                color: #1e3a8a;
            }
            QHeaderView::section {
                background-color: #eef2f7;
                color: #5b6778;
                border: none;
                border-right: 1px solid #d2dbe7;
                border-bottom: 1px solid #d2dbe7;
                padding: 5px 8px;
                font-weight: 600;
            }
            QTabWidget::pane {
                border: 1px solid #d2dbe7;
                background-color: #ffffff;
            }
            QTabBar::tab {
                background-color: #e9eef5;
                color: #6b7280;
                padding: 6px 14px;
                border: 1px solid #d2dbe7;
                border-bottom: none;
                margin-right: 2px;
            }
            QTabBar::tab:selected {
                background-color: #ffffff;
                color: #1f2937;
                border-bottom: 2px solid #2563eb;
            }
            QTabBar::tab:hover:!selected {
                background-color: #f4f7fb;
                color: #475569;
            }
            QPushButton {
                border: 1px solid #c8d3e2;
                border-radius: 6px;
                padding: 4px 12px;
                background-color: #f8fafc;
                color: #1f2937;
                min-height: 22px;
                font-weight: 500;
            }
            QPushButton:hover {
                background-color: #ffffff;
                border-color: #7aa2f7;
                color: #1d4ed8;
            }
            QPushButton:pressed {
                background-color: #e0ecff;
                border-color: #2563eb;
            }
            QPushButton:disabled {
                background-color: #eef2f7;
                color: #9aa7b6;
                border-color: #dde5ef;
            }
            QLineEdit {
                border: 1px solid #c8d3e2;
                border-radius: 6px;
                padding: 3px 8px;
                background-color: #ffffff;
                color: #334155;
                selection-background-color: #2563eb;
                selection-color: #ffffff;
                min-height: 22px;
            }
            QLineEdit:focus {
                border-color: #2563eb;
                background-color: #fbfdff;
            }
            QPlainTextEdit {
                border: 1px solid #d2dbe7;
                border-radius: 6px;
                background-color: #ffffff;
                color: #334155;
                selection-background-color: #dbeafe;
                selection-color: #1e3a8a;
            }
            QGroupBox {
                border: 1px solid #d2dbe7;
                border-radius: 6px;
                margin-top: 10px;
                padding-top: 8px;
                color: #5b6778;
                background-color: #ffffff;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 6px;
                color: #475569;
            }
            QListWidget {
                border: 1px solid #d2dbe7;
                background-color: #ffffff;
                color: #334155;
                alternate-background-color: #f7f9fc;
            }
            QListWidget::item:selected {
                background-color: #dbeafe;
                color: #1e3a8a;
            }
            QProgressBar {
                border: 1px solid #d2dbe7;
                border-radius: 4px;
                background-color: #eef2f7;
                color: #5b6778;
                text-align: center;
            }
            QProgressBar::chunk {
                background-color: #2563eb;
                border-radius: 3px;
            }
            QScrollBar:vertical {
                background: #edf2f8;
                width: 10px;
                margin: 0;
                border-radius: 5px;
            }
            QScrollBar::handle:vertical {
                background: #c4d0de;
                border-radius: 5px;
                min-height: 20px;
            }
            QScrollBar::handle:vertical:hover {
                background: #b3c2d3;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                height: 0;
            }
            QScrollBar:horizontal {
                background: #edf2f8;
                height: 10px;
                margin: 0;
                border-radius: 5px;
            }
            QScrollBar::handle:horizontal {
                background: #c4d0de;
                border-radius: 5px;
                min-width: 20px;
            }
            QScrollBar::handle:horizontal:hover {
                background: #b3c2d3;
            }
            QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
                width: 0;
            }
            QSplitter::handle {
                background: #d9e1eb;
            }
            QToolTip {
                background-color: #ffffff;
                color: #334155;
                border: 1px solid #ced8e4;
                padding: 4px 6px;
                border-radius: 4px;
            }
            QComboBox {
                border: 1px solid #c8d3e2;
                border-radius: 6px;
                padding: 3px 8px;
                background-color: #ffffff;
                color: #334155;
                min-height: 22px;
            }
            QComboBox:focus {
                border-color: #2563eb;
                background-color: #fbfdff;
            }
            QComboBox QAbstractItemView {
                background-color: #ffffff;
                color: #334155;
                border: 1px solid #d2dbe7;
                selection-background-color: #dbeafe;
                selection-color: #1e3a8a;
            }
            QAbstractSpinBox {
                border: 1px solid #c8d3e2;
                border-radius: 6px;
                padding: 3px 8px;
                background-color: #ffffff;
                color: #334155;
                min-height: 22px;
            }
            QAbstractSpinBox:focus {
                border-color: #2563eb;
                background-color: #fbfdff;
            }
            QLabel {
                color: #334155;
            }
            QCheckBox {
                color: #334155;
                spacing: 7px;
            }
            QCheckBox::indicator {
                width: 15px;
                height: 15px;
                border: 1px solid #94a3b8;
                border-radius: 4px;
                background-color: #ffffff;
            }
            QCheckBox::indicator:hover {
                border-color: #2563eb;
                background-color: #eff6ff;
            }
            QCheckBox::indicator:checked {
                border-color: #2563eb;
                background-color: #2563eb;
            }
            QCheckBox::indicator:disabled {
                border-color: #d7e0ec;
                background-color: #eef2f7;
            }
            QTreeWidget {
                border: 1px solid #d2dbe7;
                background-color: #ffffff;
                color: #334155;
                alternate-background-color: #f7f9fc;
            }
            QTreeWidget::item:selected {
                background-color: #dbeafe;
                color: #1e3a8a;
            }
            QTreeWidget QHeaderView::section {
                background-color: #eef2f7;
                color: #5b6778;
                border: none;
                border-right: 1px solid #d2dbe7;
                border-bottom: 1px solid #d2dbe7;
                padding: 4px 8px;
                font-weight: 600;
            }
            """
        return """
        QTableView {
            gridline-color: #2a3040;
            border: 1px solid #2a3040;
            background-color: #161a20;
            alternate-background-color: #1c2028;
            color: #dce3ec;
        }
        QTableView::item:selected {
            background-color: #1d4a9a;
            color: #e8f0fc;
        }
        QHeaderView::section {
            background-color: #252b35;
            color: #aab4c4;
            border: none;
            border-right: 1px solid #2a3040;
            border-bottom: 1px solid #2a3040;
            padding: 5px 8px;
            font-weight: 600;
        }
        QTabWidget::pane {
            border: 1px solid #2a3040;
            background-color: #1e2228;
        }
        QTabBar::tab {
            background-color: #181c22;
            color: #7a8799;
            padding: 6px 14px;
            border: 1px solid #2a3040;
            border-bottom: none;
            margin-right: 2px;
        }
        QTabBar::tab:selected {
            background-color: #1e2228;
            color: #e0e8f8;
            border-bottom: 2px solid #2f6fd4;
        }
        QTabBar::tab:hover:!selected {
            background-color: #222830;
            color: #b0bcd0;
        }
        QPushButton {
            border: 1px solid #353d4e;
            border-radius: 6px;
            padding: 4px 12px;
            background-color: #252b38;
            color: #dce7f7;
            min-height: 22px;
            font-weight: 500;
        }
        QPushButton:hover {
            background-color: #2e3648;
            border-color: #76a9ff;
            color: #ffffff;
        }
        QPushButton:pressed {
            background-color: #1a2030;
            border-color: #2f6fd4;
        }
        QPushButton:disabled {
            background-color: #1e2228;
            color: #4a5468;
            border-color: #252b35;
        }
        QLineEdit {
            border: 1px solid #353d4e;
            border-radius: 6px;
            padding: 3px 8px;
            background-color: #161a20;
            color: #dce3ec;
            selection-background-color: #2f6fd4;
            selection-color: #ffffff;
            min-height: 22px;
        }
        QLineEdit:focus {
            border-color: #76a9ff;
            background-color: #111821;
        }
        QPlainTextEdit {
            border: 1px solid #2a3040;
            border-radius: 6px;
            background-color: #13171d;
            color: #c8d4e4;
            selection-background-color: #1d4a9a;
            selection-color: #e8f0fc;
        }
        QGroupBox {
            border: 1px solid #2a3040;
            border-radius: 6px;
            margin-top: 10px;
            padding-top: 8px;
            color: #aab4c4;
        }
        QGroupBox::title {
            subcontrol-origin: margin;
            left: 10px;
            padding: 0 6px;
            color: #c0cad8;
        }
        QListWidget {
            border: 1px solid #2a3040;
            background-color: #161a20;
            color: #dce3ec;
            alternate-background-color: #1c2028;
        }
        QListWidget::item:selected {
            background-color: #1d4a9a;
            color: #e8f0fc;
        }
        QProgressBar {
            border: 1px solid #2a3040;
            border-radius: 4px;
            background-color: #1e2228;
            color: #c0d0e0;
            text-align: center;
        }
        QProgressBar::chunk {
            background-color: #2f6fd4;
            border-radius: 3px;
        }
        QScrollBar:vertical {
            background: #1a1e24;
            width: 10px;
            margin: 0;
            border-radius: 5px;
        }
        QScrollBar::handle:vertical {
            background: #3a4252;
            border-radius: 5px;
            min-height: 20px;
        }
        QScrollBar::handle:vertical:hover {
            background: #4a5468;
        }
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
            height: 0;
        }
        QScrollBar:horizontal {
            background: #1a1e24;
            height: 10px;
            margin: 0;
            border-radius: 5px;
        }
        QScrollBar::handle:horizontal {
            background: #3a4252;
            border-radius: 5px;
            min-width: 20px;
        }
        QScrollBar::handle:horizontal:hover {
            background: #4a5468;
        }
        QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
            width: 0;
        }
        QSplitter::handle {
            background: #2a3040;
        }
        QToolTip {
            background-color: #252b35;
            color: #dce3ec;
            border: 1px solid #3a4252;
            padding: 4px 6px;
            border-radius: 4px;
        }
        QComboBox {
            border: 1px solid #353d4e;
            border-radius: 6px;
            padding: 3px 8px;
            background-color: #161a20;
            color: #dce3ec;
            min-height: 22px;
        }
        QComboBox:focus {
            border-color: #76a9ff;
            background-color: #111821;
        }
        QComboBox QAbstractItemView {
            background-color: #1e2228;
            color: #dce3ec;
            border: 1px solid #2a3040;
            selection-background-color: #1d4a9a;
            selection-color: #e8f0fc;
        }
        QAbstractSpinBox {
            border: 1px solid #353d4e;
            border-radius: 6px;
            padding: 3px 8px;
            background-color: #161a20;
            color: #dce3ec;
            min-height: 22px;
        }
        QAbstractSpinBox:focus {
            border-color: #76a9ff;
            background-color: #111821;
        }
        QLabel {
            color: #c8d4e4;
        }
        QCheckBox {
            color: #c8d4e4;
            spacing: 7px;
        }
        QCheckBox::indicator {
            width: 15px;
            height: 15px;
            border: 1px solid #4a5468;
            border-radius: 4px;
            background-color: #161a20;
        }
        QCheckBox::indicator:hover {
            border-color: #76a9ff;
            background-color: #1a2030;
        }
        QCheckBox::indicator:checked {
            border-color: #76a9ff;
            background-color: #2f6fd4;
        }
        QCheckBox::indicator:disabled {
            border-color: #303541;
            background-color: #242932;
        }
        QTreeWidget {
            border: 1px solid #2a3040;
            background-color: #161a20;
            color: #dce3ec;
            alternate-background-color: #1c2028;
        }
        QTreeWidget::item:selected {
            background-color: #1d4a9a;
            color: #e8f0fc;
        }
        QTreeWidget QHeaderView::section {
            background-color: #252b35;
            color: #aab4c4;
            border: none;
            border-right: 1px solid #2a3040;
            border-bottom: 1px solid #2a3040;
            padding: 4px 8px;
            font-weight: 600;
        }
        """

    def closeEvent(self, a0: Optional[QCloseEvent]) -> None:
        # Results can still be queued after a worker stops. Require an explicit
        # stop and wait for its completion signal before prompting to save.
        if getattr(self, "_translation_task_active", False):
            if a0 is not None:
                a0.ignore()
            QMessageBox.warning(self, i18n.t("title_warning"), i18n.t(
                "msg_stop_before_close", "请先停止翻译任务，再关闭窗口。"))
            return
        if not MainWindow._confirm_unsaved_changes(self):
            if a0 is not None:
                a0.ignore()
            return
        self._closing = True
        rag_worker = getattr(self, "_rag_init_worker", None)
        if rag_worker is not None:
            # A running constructor cannot be cancelled; it owns client cleanup.
            rag_worker.close_clients_when_finished()
        # P0-03: cooperative shutdown. Stop -> wait for threads -> persist the
        # translation cache -> close HTTP clients -> accept. Everything is
        # best-effort so a failing worker/client never blocks or crashes close.
        workers = (
            ("xml load", getattr(self, "_xml_load_worker", None), "request_stop"),
            ("glossary", getattr(self, "glossary_worker", None), "stop"),
            ("import preview", getattr(self, "_import_preview_worker", None), "stop"),
            ("add term", getattr(self, "_add_term_worker", None), "quit"),
            ("translation", getattr(self, "worker", None), "stop"),
        )
        for label, worker, stop_method in workers:
            if worker is None:
                continue
            try:
                if not worker.isRunning():
                    continue
            except Exception:
                continue
            try:
                getattr(worker, stop_method)()
            except Exception:
                pass
            try:
                stopped = bool(worker.wait(3000))
            except Exception:
                stopped = False
            if not stopped:
                try:
                    self.log(
                        f"{label} worker did not stop within 3s; closing anyway."
                    )
                except Exception:
                    pass
        try:
            save_cache = getattr(self.translator, "save_translation_cache", None)
            if callable(save_cache):
                save_cache()
        except Exception:
            pass
        if rag_worker is None:
            try:
                self.translator.llm_client.close_clients()
            except Exception:
                pass
        try:
            self._stop_task_completion_audio()
        except Exception:
            pass
        try:
            self._flush_log_buffer()
            if self._log_flush_timer.isActive():
                self._log_flush_timer.stop()
        except Exception:
            pass
        if a0 is not None:
            a0.accept()

    def _document_swap_blocked(self) -> bool:
        return bool(
            getattr(self, "_translation_task_active", False)
            or getattr(self, "_glossary_task_active", False)
        )

    def _has_unsaved_changes(self) -> bool:
        processor = getattr(self, "current_processor", None)
        return bool(getattr(processor, "is_dirty", False))

    def _confirm_unsaved_changes(self) -> bool:
        """Return False on cancellation or a failed save; never discard implicitly."""
        if not MainWindow._has_unsaved_changes(self):
            return True
        buttons = QMessageBox.StandardButton
        choice = QMessageBox.question(
            self, i18n.t("title_warning"),
            i18n.t("msg_unsaved_changes", "当前文件有未保存的修改。是否先保存？"),
            buttons.Save | buttons.Discard | buttons.Cancel, buttons.Cancel,
        )
        if choice == buttons.Discard:
            return True
        if choice == buttons.Save:
            return bool(self.save_xml_file())
        return False

    def _reject_document_swap(self) -> bool:
        """Refuse active tasks; ask about unsaved edits at the actual load entry."""
        if not self._document_swap_blocked():
            return False
        message = i18n.t(
            "msg_cannot_switch_file_while_task_active",
            "A translation or glossary task is running. Stop it before opening another file.",
        )
        try:
            self.log(message)
        except Exception:
            pass
        QMessageBox.warning(self, i18n.t("title_warning"), message)
        return True

    def _is_supported_drop_file(self, path: str) -> bool:
        return os.path.splitext(str(path or ""))[1].lower() in self.SUPPORTED_DROP_SUFFIXES

    def _remember_last_dir(self, path: str) -> None:
        try:
            d = os.path.dirname(os.path.abspath(str(path or "")))
            if d and os.path.isdir(d):
                self._last_open_dir = d
        except Exception:
            pass

    def _dialog_dir(self) -> str:
        try:
            if self._last_open_dir and os.path.isdir(self._last_open_dir):
                return self._last_open_dir
        except Exception:
            pass
        return os.path.abspath(os.getcwd())

    def _validate_translation_path(self, path: str) -> tuple[bool, str]:
        p = str(path or "").strip()
        if not p:
            return False, i18n.t("msg_file_not_found")
        if len(p) > 4096 or len(os.path.basename(p)) > 255:
            return False, i18n.t("msg_invalid_path_length")
        # Windows absolute paths/UNC/extended-length prefixes legitimately
        # contain ':' after the drive letter and '?' after '\\?\'; reject the
        # characters only outside those prefixes.
        probe = p
        if probe.startswith("\\\\?\\"):
            probe = probe[4:]
        if len(probe) >= 2 and probe[1] == ":" and probe[0].isalpha():
            probe = probe[2:]
        invalid = set('<>:"|?*\x00')
        if any(ch in invalid for ch in probe):
            return False, i18n.t("msg_invalid_path_chars")
        if not os.path.exists(p):
            return False, i18n.t("msg_file_not_found")
        if os.path.isdir(p):
            return False, i18n.t("msg_drop_directory_rejected")
        return True, ""

    def dragEnterEvent(self, a0: Optional[QDragEnterEvent]) -> None:
        if a0 is None:
            return
        event_obj = cast(QDragEnterEvent, a0)
        md = event_obj.mimeData()
        if md is None or not md.hasUrls():
            event_obj.ignore()
            return
        paths = [u.toLocalFile() for u in md.urls() if u.toLocalFile()]
        if any(os.path.isdir(p) for p in paths):
            event_obj.ignore()
            return
        if any(self._is_supported_drop_file(p) for p in paths):
            event_obj.acceptProposedAction()
        else:
            event_obj.ignore()

    def dropEvent(self, a0: Optional[QDropEvent]) -> None:
        if a0 is None:
            return
        event_obj = cast(QDropEvent, a0)
        md = event_obj.mimeData()
        if md is None or not md.hasUrls():
            return
        event_obj.acceptProposedAction()
        paths = [u.toLocalFile() for u in md.urls() if u.toLocalFile()]
        paths = [p for p in paths if p]
        if not paths:
            return
        dirs = [p for p in paths if os.path.isdir(p)]
        if dirs:
            QMessageBox.warning(self, i18n.t("title_warning"),
                                i18n.t("msg_drop_directory_rejected"))
            return
        valid = [p for p in paths if self._is_supported_drop_file(p)]
        if not valid:
            QMessageBox.warning(self, i18n.t("title_warning"),
                                i18n.t("msg_unsupported_translation_file").format(ext="(drop)"))
            return
        if self._reject_document_swap():
            return
        if len(paths) > 1:
            QMessageBox.information(
                self, i18n.t("title_info"),
                i18n.t("msg_drop_multi_files").format(count=len(paths)))
        target = valid[0]
        ok, err = self._validate_translation_path(target)
        if not ok:
            QMessageBox.warning(self, i18n.t("title_warning"), err)
            return
        self._remember_last_dir(target)
        self.file_path_input.setText(target)
        QTimer.singleShot(0, self.load_xml_to_table)

    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)

        # Splitter for Tabs and Log
        splitter = QSplitter(Qt.Orientation.Vertical)
        
        # Tabs
        tabs = QTabWidget()
        tabs.setMinimumHeight(150)  # Ensure tabs don't get too small but allow resizing
        tabs.addTab(self.create_translate_tab(), i18n.t("tab_translation"))
        tabs.addTab(self.create_glossary_tab(), i18n.t("tab_glossary"))
        tabs.addTab(self.create_config_tab(), i18n.t("tab_settings"))
        splitter.addWidget(tabs)
        # Apply dynamic styles after all tabs (and their widgets) are created, so that
        # status-filter bubble labels exist and receive their initial stylesheet.
        self._apply_dynamic_styles()

        # Log
        log_group = QGroupBox(i18n.t("group_log"))
        log_group.setMinimumHeight(100)  # Ensure log area can be resized smaller
        log_layout = QVBoxLayout()
        self.log_output = QPlainTextEdit()
        self.log_output.setReadOnly(True)
        self.log_output.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.log_output.setMaximumBlockCount(self.LOG_MAX_BLOCKS)
        log_font = QFont("Consolas")
        log_font.setStyleHint(QFont.StyleHint.Monospace)
        log_font.setFixedPitch(True)
        log_font.setPointSize(10)
        self.log_output.setFont(log_font)
        self._log_highlighter = LogHighlighter(self.log_output.document())
        log_layout.addWidget(self.log_output)
        log_group.setLayout(log_layout)
        splitter.addWidget(log_group)

        # Set initial sizes (70% tabs, 30% log)
        splitter.setSizes([600, 200])
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(5)  # Make handle easier to grab

        main_layout.addWidget(splitter)
        self._flush_log_buffer()
        # F-13: RAG-backed controls stay disabled until the deferred index load
        # finishes (see _lazy_init_rag); the status bar explains why.
        self._set_rag_dependent_controls_enabled(False)
        self._show_status_hint(i18n.t("msg_rag_index_initializing"))
    def create_translate_tab(self):
        from src.gui_table import TranslationTableView

        widget = QWidget()
        layout = QVBoxLayout()

        # Top Control Area
        top_layout = QHBoxLayout()
        
        self.file_path_input = QLineEdit()
        self.file_path_input.setPlaceholderText(
            i18n.t("placeholder_select_translation_file", i18n.t("placeholder_select_xml"))
        )
        browse_btn = QPushButton(i18n.t("btn_browse"))
        browse_btn.clicked.connect(self.browse_file)
        
        # "加载文件" button removed — file selection will auto-load via browse_file()

        save_btn = QPushButton(i18n.t("btn_save_file"))
        save_btn.clicked.connect(self.save_xml_file)
        
        save_as_btn = QPushButton(i18n.t("btn_save_as"))
        save_as_btn.clicked.connect(self.save_as_xml_file)

        top_layout.addWidget(self.file_path_input)
        top_layout.addWidget(browse_btn)
        top_layout.addWidget(save_btn)
        top_layout.addWidget(save_as_btn)
        layout.addLayout(top_layout)

        # Options & Actions
        action_layout = QHBoxLayout()
        self.trans_overwrite_existing = QCheckBox(i18n.t(
            "label_retranslate_all", "重新翻译已有译文"))
        action_layout.addWidget(self.trans_overwrite_existing)

        self.start_btn = QPushButton(i18n.t("btn_translate_all"))
        self.start_btn.clicked.connect(self.start_translation)
        
        self.trans_sel_btn = QPushButton(i18n.t("btn_translate_selected"))
        self.trans_sel_btn.clicked.connect(self.translate_selected)
        
        self.stop_btn = QPushButton(i18n.t("btn_stop"))
        self.stop_btn.clicked.connect(self.stop_translation)
        self.stop_btn.setEnabled(False)
        
        self.trans_pause_btn = QPushButton(i18n.t("btn_pause"))
        self.trans_pause_btn.clicked.connect(self.pause_translation)
        self.trans_pause_btn.setEnabled(False)
        
        self.trans_resume_btn = QPushButton(i18n.t("btn_resume"))
        self.trans_resume_btn.clicked.connect(self.resume_translation)
        self.trans_resume_btn.setEnabled(False)

        action_layout.addStretch()
        action_layout.addWidget(self.start_btn)
        action_layout.addWidget(self.trans_sel_btn)
        action_layout.addWidget(self.stop_btn)
        action_layout.addWidget(self.trans_pause_btn)
        action_layout.addWidget(self.trans_resume_btn)
        # Add clear buttons: Clear All translations and Clear Selected translations
        self.clear_all_btn = QPushButton(i18n.t("btn_clear_all"))
        self.clear_all_btn.clicked.connect(self.clear_all_translations)
        self.clear_all_btn.setEnabled(False)
        action_layout.addWidget(self.clear_all_btn)

        self.clear_sel_btn = QPushButton(i18n.t("btn_clear_selected"))
        self.clear_sel_btn.clicked.connect(self.clear_selected_translations)
        self.clear_sel_btn.setEnabled(False)
        action_layout.addWidget(self.clear_sel_btn)
        
        # Add visualize RAG button
        self.visualize_rag_btn = QPushButton(i18n.t("btn_visualize_rag"))
        self.visualize_rag_btn.clicked.connect(self.visualize_rag_process)
        self.visualize_rag_btn.setEnabled(False)
        action_layout.addWidget(self.visualize_rag_btn)
        
        layout.addLayout(action_layout)

        summary_layout = QHBoxLayout()
        summary_layout.setContentsMargins(0, 0, 0, 0)
        summary_layout.setSpacing(8)

        self._status_summary_title_label = QLabel(i18n.t("label_status_summary"))
        self._update_summary_title_style()
        summary_layout.addWidget(self._status_summary_title_label)

        self.status_summary_total_label = StatusFilterBubbleLabel("all")
        self.status_summary_total_label.clicked.connect(self._on_status_filter_bubble_clicked)
        self.status_filter_bubbles["all"] = self.status_summary_total_label
        summary_layout.addWidget(self.status_summary_total_label)

        self.status_summary_untranslated_label = StatusFilterBubbleLabel(self.ROW_STATUS_UNTRANSLATED)
        self.status_summary_untranslated_label.clicked.connect(self._on_status_filter_bubble_clicked)
        self.status_filter_bubbles[self.ROW_STATUS_UNTRANSLATED] = self.status_summary_untranslated_label
        summary_layout.addWidget(self.status_summary_untranslated_label)

        self.status_summary_warning_label = StatusFilterBubbleLabel(self.ROW_STATUS_WARNING)
        self.status_summary_warning_label.clicked.connect(self._on_status_filter_bubble_clicked)
        self.status_filter_bubbles[self.ROW_STATUS_WARNING] = self.status_summary_warning_label
        summary_layout.addWidget(self.status_summary_warning_label)

        self.status_summary_failed_label = StatusFilterBubbleLabel(self.ROW_STATUS_FAILED)
        self.status_summary_failed_label.clicked.connect(self._on_status_filter_bubble_clicked)
        self.status_filter_bubbles[self.ROW_STATUS_FAILED] = self.status_summary_failed_label
        summary_layout.addWidget(self.status_summary_failed_label)

        self.status_summary_success_label = StatusFilterBubbleLabel(self.ROW_STATUS_SUCCESS)
        self.status_summary_success_label.clicked.connect(self._on_status_filter_bubble_clicked)
        self.status_filter_bubbles[self.ROW_STATUS_SUCCESS] = self.status_summary_success_label
        summary_layout.addWidget(self.status_summary_success_label)
        summary_layout.addStretch()
        layout.addLayout(summary_layout)

        # Table (F-01 root fix): model/view instead of one QTableWidgetItem per
        # cell; the view keeps the QTableWidget-compatible facade used below.
        self.trans_table = TranslationTableView()
        self.trans_table.setColumnCount(3)
        self.trans_table.setHorizontalHeaderLabels([i18n.t("header_id"), i18n.t("header_source"), i18n.t("header_dest")])
        self.trans_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.trans_table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.trans_table.setAcceptDrops(True)
        try:
            self.trans_table.viewport().setAcceptDrops(True)
        except Exception:
            pass
        header: Optional[QHeaderView] = self.trans_table.horizontalHeader()
        # horizontalHeader() can return None according to type stubs; guard for None to satisfy Pylance
        if header is not None:
            header.setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
            header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
            header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.trans_table.itemChanged.connect(self.on_table_item_changed)
        self.trans_table.itemSelectionChanged.connect(self.on_table_selection_changed)
        layout.addWidget(self.trans_table)

        # Progress
        self.progress_bar = StatusSegmentedProgressBar()
        self._sync_translation_progress_bar()
        layout.addWidget(self.progress_bar)

        self._refresh_status_summary_labels()

        widget.setLayout(layout)
        return widget

    def _create_empty_status_summary_counts(self) -> dict[str, int]:
        return {
            self.ROW_STATUS_UNTRANSLATED: 0,
            self.ROW_STATUS_WARNING: 0,
            self.ROW_STATUS_FAILED: 0,
            self.ROW_STATUS_SUCCESS: 0,
        }

    def _reset_status_summary_counts(self) -> None:
        self.status_summary_counts = self._create_empty_status_summary_counts()

    def _set_status_summary_refresh_suspended(self, suspended: bool) -> None:
        self.status_summary_refresh_suspended = suspended
        timer = getattr(self, "_summary_timer", None)
        if suspended:
            if timer is not None and timer.isActive():
                timer.stop()
            return
        if timer is not None and timer.isActive():
            timer.stop()
        self._refresh_status_summary_labels()

    def _schedule_status_summary_refresh(self) -> None:
        """F-02: coalesce per-row summary refreshes into a single 100ms tick."""
        if getattr(self, "status_summary_refresh_suspended", False):
            return
        timer = getattr(self, "_summary_timer", None)
        if timer is None:
            self._refresh_status_summary_labels()
            return
        if not timer.isActive():
            timer.start()

    def _get_status_filter_bubble_style(self, status: str, selected: bool) -> str:
        is_dark = self._is_dark_palette()
        if is_dark:
            style_map = {
                "all": {
                    "normal": ("#4a5568", "#2d3340", "#a8b4c8", "#6b7fa0"),
                    "selected": ("#6b82a8", "#353d50", "#d0daea", "#8aa0c8"),
                },
                self.ROW_STATUS_UNTRANSLATED: {
                    "normal": ("#4a5568", "#252b36", "#98a8bc", "#6b7fa0"),
                    "selected": ("#6b82a8", "#2e3645", "#c8d4e4", "#8aa0c8"),
                },
                self.ROW_STATUS_WARNING: {
                    "normal": ("#f0a500", "#352800", "#ffc107", "#ffb300"),
                    "selected": ("#ffb300", "#403100", "#ffd740", "#ffca28"),
                },
                self.ROW_STATUS_FAILED: {
                    "normal": ("#e53935", "#3b1010", "#ff5252", "#ef5350"),
                    "selected": ("#ef5350", "#4a1414", "#ff6e6e", "#f44336"),
                },
                self.ROW_STATUS_SUCCESS: {
                    "normal": ("#2ecc71", "#0e3320", "#2ecc71", "#39d96e"),
                    "selected": ("#39d96e", "#154d2e", "#55e080", "#4de878"),
                },
            }
        else:
            style_map = {
                "all": {
                    "normal": ("#CFD8DC", "#ECEFF1", "#37474F", "#90A4AE"),
                    "selected": ("#78909C", "#DDE5EA", "#263238", "#607D8B"),
                },
                self.ROW_STATUS_UNTRANSLATED: {
                    "normal": ("#CFD8DC", "#F5F5F5", "#455A64", "#90A4AE"),
                    "selected": ("#78909C", "#E0E0E0", "#263238", "#607D8B"),
                },
                self.ROW_STATUS_WARNING: {
                    "normal": ("#FDD835", "#FFF9C4", "#795548", "#F9A825"),
                    "selected": ("#F9A825", "#FFEEA5", "#5D4037", "#F57F17"),
                },
                self.ROW_STATUS_FAILED: {
                    "normal": ("#EF9A9A", "#FFEBEE", "#C62828", "#E57373"),
                    "selected": ("#E57373", "#FFD7DB", "#B71C1C", "#D32F2F"),
                },
                self.ROW_STATUS_SUCCESS: {
                    "normal": ("#A5D6A7", "#E8F5E9", "#2E7D32", "#66BB6A"),
                    "selected": ("#81C784", "#D0ECD3", "#1B5E20", "#43A047"),
                },
            }
        spec = style_map.get(status, style_map["all"])
        border_color, background_color, text_color, hover_border_color = spec["selected" if selected else "normal"]
        border_width = "2px" if selected else "1px"
        padding = "3px 9px" if selected else "4px 10px"
        font_weight = "700" if selected else "600"
        return (
            "QLabel {"
            f" border: {border_width} solid {border_color};"
            " border-radius: 10px;"
            f" padding: {padding};"
            f" background-color: {background_color};"
            f" color: {text_color};"
            f" font-weight: {font_weight};"
            "}"
            f"QLabel:hover {{ border-color: {hover_border_color}; }}"
        )

    def _update_status_filter_bubble_styles(self) -> None:
        if not self.status_filter_bubbles:
            return

        for status, label in self.status_filter_bubbles.items():
            label.setStyleSheet(
                self._get_status_filter_bubble_style(
                    status,
                    status == self.active_status_filter,
                )
            )

    def _set_active_status_filter(self, status: str) -> None:
        self.active_status_filter = status or "all"
        self.trans_table.clearSelection()
        self._update_status_filter_bubble_styles()
        self._apply_status_filter()
        self.update_translate_buttons_enabled()

    def _on_status_filter_bubble_clicked(self, status: str) -> None:
        next_status = "all" if status == self.active_status_filter and status != "all" else status
        self._set_active_status_filter(next_status)

    def _refresh_status_summary_labels(self) -> None:
        labels_ready = all([
            self.status_summary_total_label is not None,
            self.status_summary_untranslated_label is not None,
            self.status_summary_warning_label is not None,
            self.status_summary_failed_label is not None,
            self.status_summary_success_label is not None,
        ])
        if not labels_ready:
            return

        assert self.status_summary_total_label is not None
        assert self.status_summary_untranslated_label is not None
        assert self.status_summary_warning_label is not None
        assert self.status_summary_failed_label is not None
        assert self.status_summary_success_label is not None

        counts = self.status_summary_counts
        total = sum(counts.values())
        self.status_summary_total_label.setText(i18n.t("summary_total").format(count=total))
        self.status_summary_untranslated_label.setText(
            i18n.t("summary_untranslated").format(
                count=counts.get(self.ROW_STATUS_UNTRANSLATED, 0)
            )
        )
        self.status_summary_warning_label.setText(
            i18n.t("summary_warning").format(
                count=counts.get(self.ROW_STATUS_WARNING, 0)
            )
        )
        self.status_summary_failed_label.setText(
            i18n.t("summary_failed").format(
                count=counts.get(self.ROW_STATUS_FAILED, 0)
            )
        )
        self.status_summary_success_label.setText(
            i18n.t("summary_success").format(
                count=counts.get(self.ROW_STATUS_SUCCESS, 0)
            )
        )
        # Bubble QSS is only refreshed on filter/theme changes (F-02), not per row.

    def _set_row_status(self, row: int, status: str, error: str = "") -> None:
        if row < 0:
            return

        old_status = self.row_status_map.get(row)
        if old_status != status:
            if old_status is not None:
                self.status_summary_counts[old_status] = max(
                    0,
                    self.status_summary_counts.get(old_status, 0) - 1,
                )
            self.status_summary_counts[status] = self.status_summary_counts.get(status, 0) + 1

        self.row_status_map[row] = status
        if error:
            self.row_error_map[row] = str(error)
        else:
            self.row_error_map.pop(row, None)
        self._apply_row_status_style(row)
        self._update_row_visibility(row)
        self._sync_translation_progress_bar()
        if not self.status_summary_refresh_suspended:
            self._schedule_status_summary_refresh()

    def _update_row_visibility(self, row: int) -> None:
        if not hasattr(self, "trans_table"):
            return

        selected = self.active_status_filter if hasattr(self, "active_status_filter") else "all"
        status = self.row_status_map.get(row, self.ROW_STATUS_UNTRANSLATED)
        hidden = selected != "all" and status != selected
        self.trans_table.setRowHidden(row, hidden)

    def _row_status_colors(self, is_dark: bool) -> dict[str, QColor]:
        if is_dark:
            return {
                self.ROW_STATUS_SUCCESS: QColor("#1a5c30"),
                self.ROW_STATUS_WARNING: QColor("#5c4500"),
                self.ROW_STATUS_FAILED: QColor("#5c1c1c"),
                self.ROW_STATUS_UNTRANSLATED: QColor("#1e2228"),
            }
        return {
            self.ROW_STATUS_SUCCESS: QColor("#E8F5E9"),
            self.ROW_STATUS_WARNING: QColor("#FFF9C4"),
            self.ROW_STATUS_FAILED: QColor("#FFEBEE"),
            self.ROW_STATUS_UNTRANSLATED: QColor("#F5F5F5"),
        }

    def _apply_row_status_style(self, row: int, is_dark: Optional[bool] = None) -> None:
        table = getattr(self, "trans_table", None)
        if table is None:
            return
        if is_dark is None:
            is_dark = self._is_dark_palette()
        colors = self._row_status_colors(bool(is_dark))
        status = self.row_status_map.get(row, self.ROW_STATUS_UNTRANSLATED)
        color = colors.get(status, colors[self.ROW_STATUS_UNTRANSLATED])

        error_text = self.row_error_map.get(row, "")
        # P1-19: styling must not emit itemChanged (which would be mistaken
        # for a user edit and could downgrade a FAILED/WARNING row).
        was_blocked = table.blockSignals(True)
        try:
            for col in range(table.columnCount()):
                item = table.item(row, col)
                if item is None:
                    continue
                item.setBackground(color)
                if error_text and status in {self.ROW_STATUS_FAILED, self.ROW_STATUS_WARNING}:
                    item.setToolTip(error_text)
                else:
                    item.setToolTip("")
        finally:
            table.blockSignals(was_blocked)

    def _restyle_all_rows(self, is_dark: Optional[bool] = None) -> None:
        """F-12: restyle every table row in one batched, signal-free pass.

        The previous implementation called ``_apply_row_status_style`` per row,
        which re-read the application palette, blocked/unblocked signals and
        forced a repaint for each of up to 10k rows (theme switch ~2s).
        """
        table = getattr(self, "trans_table", None)
        if table is None:
            return
        row_count = table.rowCount()
        if row_count <= 0:
            return
        if is_dark is None:
            is_dark = self._is_dark_palette()
        colors = self._row_status_colors(bool(is_dark))
        fallback_color = colors[self.ROW_STATUS_UNTRANSLATED]
        status_map = getattr(self, "row_status_map", {})
        error_map = getattr(self, "row_error_map", {})
        failure_states = {self.ROW_STATUS_FAILED, self.ROW_STATUS_WARNING}
        column_count = table.columnCount()

        was_blocked = table.blockSignals(True)
        table.setUpdatesEnabled(False)
        begin_batch = getattr(table, "begin_style_batch", None)
        end_batch = getattr(table, "end_style_batch", None)
        if callable(begin_batch):
            begin_batch()
        try:
            for row in range(row_count):
                status = status_map.get(row, self.ROW_STATUS_UNTRANSLATED)
                color = colors.get(status, fallback_color)
                error_text = error_map.get(row, "")
                tooltip = error_text if error_text and status in failure_states else ""
                for col in range(column_count):
                    item = table.item(row, col)
                    if item is None:
                        continue
                    item.setBackground(color)
                    item.setToolTip(tooltip)
        finally:
            if callable(end_batch):
                end_batch()
            table.setUpdatesEnabled(True)
            table.blockSignals(was_blocked)

    def _sync_translation_progress_bar(self) -> None:
        if not hasattr(self, "progress_bar"):
            return
        self.progress_bar.set_status_counts(self.status_summary_counts)
        self.progress_bar.update()

    def _handle_translation_progress(self, value: int) -> None:
        self.progress_bar.setValue(value)
        self._sync_translation_progress_bar()

    def _apply_status_filter(self, _index: Optional[int] = None) -> None:
        if not hasattr(self, "trans_table"):
            return
        selected = self.active_status_filter if hasattr(self, "active_status_filter") else "all"
        for row in range(self.trans_table.rowCount()):
            status = self.row_status_map.get(row, self.ROW_STATUS_UNTRANSLATED)
            hidden = selected != "all" and status != selected
            self.trans_table.setRowHidden(row, hidden)

    def create_glossary_tab(self):
        widget = QWidget()
        layout = QVBoxLayout()

        # Add Term
        add_group = QGroupBox(i18n.t("group_add_term"))
        add_layout = QFormLayout()
        self.term_source = QLineEdit()
        self.term_dest = QLineEdit()
        add_btn = QPushButton(i18n.t("btn_add_save"))
        add_btn.clicked.connect(self.add_term)
        self.add_term_btn = add_btn
        
        add_layout.addRow(i18n.t("label_source"), self.term_source)
        add_layout.addRow(i18n.t("label_dest"), self.term_dest)
        add_layout.addRow(add_btn)
        add_group.setLayout(add_layout)
        layout.addWidget(add_group)

        # Search Term
        search_layout = QHBoxLayout()
        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText(i18n.t("placeholder_search_term"))
        # F-08: debounce keystrokes; the actual filter runs once after 150ms.
        self._glossary_search_timer = QTimer(self)
        self._glossary_search_timer.setSingleShot(True)
        self._glossary_search_timer.setInterval(150)
        self._glossary_search_timer.timeout.connect(self._run_glossary_search)
        self.search_input.textChanged.connect(self._schedule_glossary_search)
        search_layout.addWidget(QLabel(i18n.t("label_search")))
        search_layout.addWidget(self.search_input)
        layout.addLayout(search_layout)

        # List Terms
        self.term_list = QListWidget()
        self.term_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        
        layout.addWidget(QLabel(i18n.t("label_current_glossary")))
        layout.addWidget(self.term_list)

        # Pagination Controls
        page_layout = QHBoxLayout()
        self.prev_btn = QPushButton(i18n.t("btn_prev_page"))
        self.prev_btn.clicked.connect(self.prev_page)
        self.next_btn = QPushButton(i18n.t("btn_next_page"))
        self.next_btn.clicked.connect(self.next_page)
        self.page_label = QLabel(i18n.t("pagination_status").format(current=1, total=1, count=0))
        self.page_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        page_layout.addWidget(self.prev_btn)
        page_layout.addWidget(self.page_label)
        page_layout.addWidget(self.next_btn)
        layout.addLayout(page_layout)

        self.refresh_term_list()

        # Delete Term
        action_layout = QHBoxLayout()
        delete_btn = QPushButton(i18n.t("btn_delete_selected"))
        delete_btn.clicked.connect(self.delete_selected_terms)
        self.delete_term_btn = delete_btn
        action_layout.addWidget(delete_btn)
        
        import_btn = QPushButton(i18n.t("btn_import_glossary"))
        import_btn.clicked.connect(self.import_csv)
        self.import_glossary_btn = import_btn
        action_layout.addWidget(import_btn)
        layout.addLayout(action_layout)

        # Rebuild Index
        rebuild_layout = QHBoxLayout()
        rebuild_btn = QPushButton(i18n.t("btn_rebuild_index"))
        rebuild_btn.clicked.connect(self.rebuild_index)
        self.rebuild_index_btn = rebuild_btn

        self.pause_btn = QPushButton(i18n.t("btn_pause"))
        self.pause_btn.clicked.connect(self.pause_glossary_task)
        self.pause_btn.setEnabled(False)

        self.resume_btn = QPushButton(i18n.t("btn_resume"))
        self.resume_btn.clicked.connect(self.resume_glossary_task)
        self.resume_btn.setEnabled(False)

        self.cancel_btn = QPushButton(i18n.t("btn_cancel"))
        self.cancel_btn.clicked.connect(self.cancel_glossary_task)
        self.cancel_btn.setEnabled(False)

        rebuild_layout.addWidget(rebuild_btn)
        rebuild_layout.addWidget(self.pause_btn)
        rebuild_layout.addWidget(self.resume_btn)
        rebuild_layout.addWidget(self.cancel_btn)
        layout.addLayout(rebuild_layout)
        
        # Progress Bar for Glossary Operations
        self.glossary_progress = QProgressBar()
        self.glossary_progress.setVisible(False)
        layout.addWidget(self.glossary_progress)

        widget.setLayout(layout)
        return widget

    @staticmethod
    def _get_config_tab_style_sheet(is_dark: bool) -> str:
        if not is_dark:
            return """
            #configTab QGroupBox {
                border: 1px solid #d8e2ef;
                border-radius: 9px;
                margin-top: 10px;
                padding-top: 11px;
                background-color: #ffffff;
                color: #334155;
            }
            #configTab QGroupBox::title {
                subcontrol-origin: margin;
                left: 12px;
                padding: 0 6px;
                color: #1e3a8a;
                font-weight: 700;
            }
            QScrollArea {
                border: none;
                background: #f6f8fb;
            }
            QWidget#configTab {
                background: #f6f8fb;
            }
            #configTab QLabel {
                color: #334155;
            }
            #configTab QLineEdit,
            #configTab QComboBox,
            #configTab QAbstractSpinBox {
                min-height: 24px;
                padding: 2px 8px;
                border: 1px solid #c8d3e2;
                border-radius: 6px;
                background-color: #ffffff;
                color: #334155;
                selection-background-color: #2563eb;
                selection-color: #ffffff;
                font-size: 9pt;
            }
            #configTab QAbstractSpinBox QLineEdit {
                border: none;
                border-radius: 0;
                padding: 0;
                min-height: 0;
                color: #334155;
                background-color: transparent;
                selection-background-color: #2563eb;
                selection-color: #ffffff;
                font-size: 9pt;
            }
            #configTab QLineEdit:focus,
            #configTab QComboBox:focus,
            #configTab QAbstractSpinBox:focus {
                border-color: #4a80e4;
                background-color: #ffffff;
            }
            #configTab QLineEdit:disabled,
            #configTab QComboBox:disabled,
            #configTab QAbstractSpinBox:disabled {
                border-color: #dde5ef;
                background-color: #eef2f7;
                color: #94a3b8;
            }
            #configTab QCheckBox {
                spacing: 7px;
                color: #334155;
            }
            #configTab QCheckBox:disabled {
                color: #94a3b8;
            }
            #configTab QCheckBox::indicator {
                width: 15px;
                height: 15px;
                border: 1px solid #94a3b8;
                border-radius: 4px;
                background-color: #ffffff;
            }
            #configTab QCheckBox::indicator:hover {
                border-color: #2563eb;
                background-color: #eff6ff;
            }
            #configTab QCheckBox::indicator:checked {
                border-color: #2563eb;
                background-color: #2563eb;
            }
            #configTab QCheckBox::indicator:checked:hover {
                background-color: #1d4ed8;
            }
            #configTab QCheckBox::indicator:disabled {
                border-color: #dde5ef;
                background-color: #eef1f5;
            }
            #configTab QCheckBox::indicator:checked:disabled {
                border-color: #a7c0f5;
                background-color: #bfdbfe;
            }
            #configTab QWidget#paramOptionRow {
                border-radius: 7px;
                background-color: #f8fafc;
            }
            #configTab QWidget#paramOptionRow:hover {
                background-color: #eef6ff;
            }
            """

        return """
        #configTab QGroupBox {
            border: 1px solid #303847;
            border-radius: 9px;
            margin-top: 10px;
            padding-top: 11px;
            background-color: #20242d;
            color: #e6edf3;
        }
        #configTab QGroupBox::title {
            subcontrol-origin: margin;
            left: 12px;
            padding: 0 6px;
            color: #dbeafe;
            font-weight: 700;
        }
        QScrollArea {
            border: none;
            background: #151922;
        }
        QWidget#configTab {
            background: #151922;
        }
        #configTab QLabel {
            color: #d8dee9;
        }
        #configTab QLineEdit,
        #configTab QComboBox,
        #configTab QAbstractSpinBox {
            min-height: 24px;
            padding: 2px 8px;
            border: 1px solid #4a5366;
            border-radius: 6px;
            background-color: #14181f;
            color: #f3f4f6;
            selection-background-color: #4c7dff;
            selection-color: #ffffff;
            font-size: 9pt;
        }
        #configTab QAbstractSpinBox QLineEdit {
            border: none;
            border-radius: 0;
            padding: 0;
            min-height: 0;
            color: #f3f4f6;
            background-color: transparent;
            selection-background-color: #4c7dff;
            selection-color: #ffffff;
            font-size: 9pt;
        }
        #configTab QLineEdit:focus,
        #configTab QComboBox:focus,
        #configTab QAbstractSpinBox:focus {
            border-color: #76a9ff;
            background-color: #10151c;
        }
        #configTab QLineEdit:disabled,
        #configTab QComboBox:disabled,
        #configTab QAbstractSpinBox:disabled {
            border-color: #303541;
            background-color: #262b34;
            color: #9099ab;
        }
        #configTab QCheckBox {
            spacing: 7px;
            color: #dce3ec;
        }
        #configTab QCheckBox:disabled {
            color: #9099ab;
        }
        #configTab QCheckBox::indicator {
            width: 15px;
            height: 15px;
            border: 1px solid #5a6477;
            border-radius: 4px;
            background-color: #14181f;
        }
        #configTab QCheckBox::indicator:hover {
            border-color: #76a9ff;
            background-color: #19202b;
        }
        #configTab QCheckBox::indicator:checked {
            border-color: #76a9ff;
            background-color: #4c7dff;
        }
        #configTab QCheckBox::indicator:checked:hover {
            background-color: #5b8cff;
        }
        #configTab QCheckBox::indicator:disabled {
            border-color: #3c4250;
            background-color: #242932;
        }
        #configTab QCheckBox::indicator:checked:disabled {
            border-color: #55688f;
            background-color: #3c5cb2;
        }
        #configTab QWidget#paramOptionRow {
            border-radius: 7px;
            background-color: #262c37;
        }
        #configTab QWidget#paramOptionRow:hover {
            background-color: #2c3545;
        }
        """

    @staticmethod
    def _build_reasoning_mode_combo(parameters):
        combo = NoWheelComboBox()
        options = (
            ("option_reasoning_mode_auto", "Follow model default", "auto"),
            ("option_reasoning_mode_off", "Off", "off"),
            ("option_reasoning_mode_minimal", "Minimal", "minimal"),
            ("option_reasoning_mode_low", "Low", "low"),
            ("option_reasoning_mode_medium", "Medium", "medium"),
            ("option_reasoning_mode_high", "High", "high"),
            ("option_reasoning_mode_xhigh", "Very high", "xhigh"),
            ("option_reasoning_mode_max", "Maximum", "max"),
        )
        for key, fallback, value in options:
            combo.addItem(i18n.t(key, fallback), value)
        mode = reasoning_mode_from_parameters(parameters)
        index = combo.findData(mode)
        combo.setCurrentIndex(index if index >= 0 else 0)
        combo.setToolTip(i18n.t(
            "tooltip_param_reasoning_mode",
            "Choose one thinking level. The client maps it to the provider automatically.",
        ))
        return combo

    @staticmethod
    def _build_api_mode_combo(value):
        combo = NoWheelComboBox()
        combo.addItem(i18n.t("option_api_mode_chat_completions"), "chat_completions")
        combo.addItem(i18n.t("option_api_mode_responses"), "responses")
        index = combo.findData(str(value or "chat_completions").strip().lower())
        combo.setCurrentIndex(index if index >= 0 else 0)
        combo.setToolTip(i18n.t("tooltip_api_mode"))
        return combo

    def create_config_tab(self):
        container = QWidget()
        self.config_tab_container = container
        self._apply_config_tab_style_sheet()
        container_layout = QVBoxLayout(container)
        container_layout.setContentsMargins(0, 0, 0, 0)

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)

        form_widget = QWidget()
        form_widget.setObjectName("configTab")
        form_layout = QVBoxLayout(form_widget)
        form_layout.setContentsMargins(8, 6, 8, 10)
        form_layout.setSpacing(8)

        param_tooltips = {
            "temperature": i18n.t(
                "tooltip_param_temperature",
                "When enabled, send temperature to the model. Lower values are more stable; higher values are more creative."
            ),
            "top_p": i18n.t(
                "tooltip_param_top_p",
                "When enabled, send top_p nucleus sampling to the model. Usually leave disabled unless your provider requires it."
            ),
        }

        # Wrap settings in a scroll area so controls remain usable on smaller windows.
        llm_group = QGroupBox(i18n.t('group_llm_settings'))
        llm_layout = QFormLayout(llm_group)
        llm_layout.setContentsMargins(12, 9, 12, 12)
        llm_layout.setHorizontalSpacing(10)
        llm_layout.setVerticalSpacing(6)

        self.llm_base = QLineEdit(self.config_manager.get("llm", "base_url"))
        self.llm_key = QLineEdit(self.config_manager.get("llm", "api_key"))
        self.llm_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.llm_model = QLineEdit(self.config_manager.get("llm", "model"))
        self.llm_api_mode = self._build_api_mode_combo(
            self.config_manager.get("llm", "api_mode", "chat_completions")
        )
        
        llm_layout.addRow(i18n.t("label_base_url"), self.llm_base)
        llm_layout.addRow(i18n.t("label_api_key"), self.llm_key)
        llm_layout.addRow(i18n.t("label_model_name"), self.llm_model)
        llm_layout.addRow(i18n.t("label_api_mode"), self.llm_api_mode)

        llm_param_title = QLabel(f"<b>{i18n.t('group_llm_params')}</b>")
        llm_layout.addRow(llm_param_title)
        params = self.config_manager.get("llm", "parameters", {}) or {}

        def add_param_control(name, label_text, widget):
            checkbox = QCheckBox(label_text)
            checkbox.setToolTip(param_tooltips.get(name, ""))
            widget.setToolTip(param_tooltips.get(name, ""))
            widget.setEnabled(False)
            # Use toggled (bool) rather than stateChanged (enum int) to avoid enum/value mismatches
            checkbox.toggled.connect(
                lambda checked, w=widget: w.setEnabled(bool(checked))
            )
            llm_layout.addRow(checkbox, widget)
            self.model_param_controls[name] = (checkbox, widget)
            stored_value = params.get(name)
            if stored_value is not None:
                checkbox.setChecked(True)
                if isinstance(widget, QComboBox):
                    idx = widget.findData(stored_value)
                    if idx >= 0:
                        widget.setCurrentIndex(idx)
                else:
                    widget.setValue(stored_value)

        temp_spin = NoWheelDoubleSpinBox()
        temp_spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.UpDownArrows)
        temp_spin.setRange(0.0, 2.0)
        temp_spin.setSingleStep(0.05)
        temp_spin.setValue(0.3)
        add_param_control("temperature", i18n.t("param_temperature"), temp_spin)

        top_p_spin = NoWheelDoubleSpinBox()
        top_p_spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.UpDownArrows)
        top_p_spin.setRange(0.0, 1.0)
        top_p_spin.setSingleStep(0.05)
        top_p_spin.setValue(1.0)
        add_param_control("top_p", i18n.t("param_top_p"), top_p_spin)

        self.llm_reasoning_mode = self._build_reasoning_mode_combo(params)
        llm_layout.addRow(i18n.t("param_reasoning_mode"), self.llm_reasoning_mode)

        form_layout.addWidget(llm_group)

        # --- Search LLM Settings ---
        search_group = QGroupBox(i18n.t('group_search_llm_settings'))
        search_layout = QFormLayout(search_group)
        search_layout.setContentsMargins(12, 9, 12, 12)
        search_layout.setHorizontalSpacing(10)
        search_layout.setVerticalSpacing(6)

        self.search_base = QLineEdit(self.config_manager.get("llm_search", "base_url"))
        self.search_key = QLineEdit(self.config_manager.get("llm_search", "api_key"))
        self.search_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.search_model = QLineEdit(self.config_manager.get("llm_search", "model"))
        self.search_base.setToolTip(i18n.t("tooltip_search_base_url"))
        self.search_key.setToolTip(i18n.t("tooltip_search_api_key"))
        self.search_model.setToolTip(i18n.t("tooltip_search_model"))
        self.search_api_mode = self._build_api_mode_combo(
            self.config_manager.get("llm_search", "api_mode", "chat_completions")
        )
        
        search_layout.addRow(i18n.t("label_search_base_url"), self.search_base)
        search_layout.addRow(i18n.t("label_search_api_key"), self.search_key)
        search_layout.addRow(i18n.t("label_search_model"), self.search_model)
        search_layout.addRow(i18n.t("label_api_mode"), self.search_api_mode)

        search_param_title = QLabel(f"<b>{i18n.t('group_search_llm_params')}</b>")
        search_layout.addRow(search_param_title)
        search_params = self.config_manager.get("llm_search", "parameters", {}) or {}

        def add_search_param_control(name, label_text, widget):
            checkbox = QCheckBox(label_text)
            checkbox.setToolTip(param_tooltips.get(name, ""))
            widget.setToolTip(param_tooltips.get(name, ""))
            widget.setEnabled(False)
            # Use toggled (bool) rather than stateChanged to ensure consistent boolean values
            checkbox.toggled.connect(
                lambda checked, w=widget: w.setEnabled(bool(checked))
            )
            search_layout.addRow(checkbox, widget)
            self.search_param_controls[name] = (checkbox, widget)
            stored_value = search_params.get(name)
            if stored_value is not None:
                checkbox.setChecked(True)
                if isinstance(widget, QComboBox):
                    idx = widget.findData(stored_value)
                    if idx >= 0:
                        widget.setCurrentIndex(idx)
                else:
                    widget.setValue(stored_value)

        s_temp_spin = NoWheelDoubleSpinBox()
        s_temp_spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.UpDownArrows)
        s_temp_spin.setRange(0.0, 2.0)
        s_temp_spin.setSingleStep(0.05)
        s_temp_spin.setValue(0.1) # Default low temp for extraction
        add_search_param_control("temperature", i18n.t("param_temperature"), s_temp_spin)

        s_top_p_spin = NoWheelDoubleSpinBox()
        s_top_p_spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.UpDownArrows)
        s_top_p_spin.setRange(0.0, 1.0)
        s_top_p_spin.setSingleStep(0.05)
        s_top_p_spin.setValue(1.0)
        add_search_param_control("top_p", i18n.t("param_top_p"), s_top_p_spin)

        self.search_reasoning_mode = self._build_reasoning_mode_combo(search_params)
        search_layout.addRow(i18n.t("param_reasoning_mode"), self.search_reasoning_mode)

        form_layout.addWidget(search_group)

        # --- Search Fallback LLM Settings ---
        search_fallback_group = QGroupBox(i18n.t('group_search_fallback_llm_settings'))
        search_fallback_layout = QFormLayout(search_fallback_group)
        search_fallback_layout.setContentsMargins(12, 9, 12, 12)
        search_fallback_layout.setHorizontalSpacing(10)
        search_fallback_layout.setVerticalSpacing(6)

        self.search_fallback_base = QLineEdit(self.config_manager.get("llm_search_fallback", "base_url"))
        self.search_fallback_key = QLineEdit(self.config_manager.get("llm_search_fallback", "api_key"))
        self.search_fallback_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.search_fallback_model = QLineEdit(self.config_manager.get("llm_search_fallback", "model"))
        self.search_fallback_base.setToolTip(i18n.t("tooltip_search_base_url"))
        self.search_fallback_key.setToolTip(i18n.t("tooltip_search_api_key"))
        self.search_fallback_api_mode = self._build_api_mode_combo(
            self.config_manager.get(
                "llm_search_fallback", "api_mode", "chat_completions"
            )
        )

        search_fallback_layout.addRow(i18n.t("label_search_fallback_base_url"), self.search_fallback_base)
        search_fallback_layout.addRow(i18n.t("label_search_fallback_api_key"), self.search_fallback_key)
        search_fallback_layout.addRow(i18n.t("label_search_fallback_model"), self.search_fallback_model)
        search_fallback_layout.addRow(i18n.t("label_api_mode"), self.search_fallback_api_mode)

        search_fallback_param_title = QLabel(f"<b>{i18n.t('group_search_fallback_llm_params')}</b>")
        search_fallback_layout.addRow(search_fallback_param_title)
        search_fallback_params = self.config_manager.get("llm_search_fallback", "parameters", {}) or {}

        def add_search_fallback_param_control(name, label_text, widget):
            checkbox = QCheckBox(label_text)
            checkbox.setToolTip(param_tooltips.get(name, ""))
            widget.setToolTip(param_tooltips.get(name, ""))
            widget.setEnabled(False)
            checkbox.toggled.connect(
                lambda checked, w=widget: w.setEnabled(bool(checked))
            )
            search_fallback_layout.addRow(checkbox, widget)
            self.search_fallback_param_controls[name] = (checkbox, widget)
            stored_value = search_fallback_params.get(name)
            if stored_value is not None:
                checkbox.setChecked(True)
                if isinstance(widget, QComboBox):
                    idx = widget.findData(stored_value)
                    if idx >= 0:
                        widget.setCurrentIndex(idx)
                else:
                    widget.setValue(stored_value)

        sf_temp_spin = NoWheelDoubleSpinBox()
        sf_temp_spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.UpDownArrows)
        sf_temp_spin.setRange(0.0, 2.0)
        sf_temp_spin.setSingleStep(0.05)
        sf_temp_spin.setValue(0.1)
        add_search_fallback_param_control("temperature", i18n.t("param_temperature"), sf_temp_spin)

        sf_top_p_spin = NoWheelDoubleSpinBox()
        sf_top_p_spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.UpDownArrows)
        sf_top_p_spin.setRange(0.0, 1.0)
        sf_top_p_spin.setSingleStep(0.05)
        sf_top_p_spin.setValue(1.0)
        add_search_fallback_param_control("top_p", i18n.t("param_top_p"), sf_top_p_spin)

        self.search_fallback_reasoning_mode = self._build_reasoning_mode_combo(
            search_fallback_params
        )
        search_fallback_layout.addRow(
            i18n.t("param_reasoning_mode"), self.search_fallback_reasoning_mode
        )

        form_layout.addWidget(search_fallback_group)
        # ---------------------------

        embedding_group = QGroupBox(i18n.t('group_embedding_settings'))
        embedding_layout = QFormLayout(embedding_group)
        embedding_layout.setContentsMargins(12, 9, 12, 12)
        embedding_layout.setHorizontalSpacing(10)
        embedding_layout.setVerticalSpacing(6)

        self.embed_base = QLineEdit(self.config_manager.get("embedding", "base_url"))
        self.embed_key = QLineEdit(self.config_manager.get("embedding", "api_key"))
        self.embed_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.embed_model = QLineEdit(self.config_manager.get("embedding", "model"))
        
        self.embed_dim = NoWheelSpinBox()
        self.embed_dim.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.UpDownArrows)
        self.embed_dim.setRange(1, 8192)
        self.embed_dim.setValue(self.config_manager.get("embedding", "dimensions", 1536))
        self.embed_dim.setToolTip(i18n.t("tooltip_embed_dim"))

        embedding_layout.addRow(i18n.t("label_base_url"), self.embed_base)
        embedding_layout.addRow(i18n.t("label_api_key"), self.embed_key)
        embedding_layout.addRow(i18n.t("label_model_name"), self.embed_model)
        embedding_layout.addRow(i18n.t("label_dimensions"), self.embed_dim)
        form_layout.addWidget(embedding_group)

        threads_group = QGroupBox(i18n.t('group_threads'))
        threads_layout = QFormLayout(threads_group)
        threads_layout.setContentsMargins(12, 9, 12, 12)
        threads_layout.setHorizontalSpacing(10)
        threads_layout.setVerticalSpacing(6)

        self.trans_threads = NoWheelSpinBox()
        self.trans_threads.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.UpDownArrows)
        self.trans_threads.setRange(1, 99)
        self.trans_threads.setValue(self.config_manager.get("threads", "translation", 8))
        self.trans_threads.setToolTip(i18n.t("tooltip_trans_threads"))
        
        self.vec_threads = NoWheelSpinBox()
        self.vec_threads.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.UpDownArrows)
        self.vec_threads.setRange(1, 99)
        self.vec_threads.setValue(self.config_manager.get("threads", "vectorization", 8))
        self.vec_threads.setToolTip(i18n.t("tooltip_vec_threads"))

        self.prompt_cache_warmup_enabled = QCheckBox(i18n.t(
            "label_prompt_cache_warmup_enabled",
            "Complete two requests before parallel cache reuse",
        ))
        self.prompt_cache_warmup_enabled.setChecked(bool(
            self.config_manager.get("general", "prompt_cache_warmup_enabled", True)
        ))
        self.prompt_cache_warmup_enabled.setToolTip(i18n.t(
            "tooltip_prompt_cache_warmup_enabled",
            "Complete two real translations sequentially before starting the remaining concurrent requests.",
        ))

        self.short_text_batch_enabled = QCheckBox(i18n.t(
            "label_short_text_batch_enabled", "Enable short-text LLM batching"
        ))
        self.short_text_batch_enabled.setChecked(bool(
            self.config_manager.get("general", "short_text_batch_enabled", False)
        ))
        self.short_text_batch_enabled.setToolTip(i18n.t(
            "tooltip_short_text_batch_enabled",
            "Optional: combine several short translation items into one LLM request. Falls back to single-item translation on errors."
        ))

        self.short_text_batch_max_chars = NoWheelSpinBox()
        self.short_text_batch_max_chars.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.UpDownArrows)
        self.short_text_batch_max_chars.setRange(1, 500)
        self.short_text_batch_max_chars.setValue(self.config_manager.get("general", "short_text_batch_max_chars", 50))
        self.short_text_batch_max_chars.setToolTip(i18n.t(
            "tooltip_short_text_batch_max_chars",
            "Only texts at or below this character count are eligible for batching."
        ))

        self.short_text_batch_size = NoWheelSpinBox()
        self.short_text_batch_size.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.UpDownArrows)
        self.short_text_batch_size.setRange(2, 50)
        self.short_text_batch_size.setValue(self.config_manager.get("general", "short_text_batch_size", 8))
        self.short_text_batch_size.setToolTip(i18n.t(
            "tooltip_short_text_batch_size",
            "Maximum number of short texts sent in one LLM request."
        ))

        self.short_text_batch_max_chars.setEnabled(self.short_text_batch_enabled.isChecked())
        self.short_text_batch_size.setEnabled(self.short_text_batch_enabled.isChecked())
        self.short_text_batch_enabled.toggled.connect(self.short_text_batch_max_chars.setEnabled)
        self.short_text_batch_enabled.toggled.connect(self.short_text_batch_size.setEnabled)

        threads_layout.addRow(i18n.t("label_trans_threads"), self.trans_threads)
        threads_layout.addRow(i18n.t("label_vec_threads"), self.vec_threads)
        threads_layout.addRow(self.prompt_cache_warmup_enabled)
        threads_layout.addRow(self.short_text_batch_enabled)
        threads_layout.addRow(i18n.t("label_short_text_batch_max_chars", "Batch max chars:"), self.short_text_batch_max_chars)
        threads_layout.addRow(i18n.t("label_short_text_batch_size", "Batch size:"), self.short_text_batch_size)
        form_layout.addWidget(threads_group)

        rag_group = QGroupBox(i18n.t('group_rag_settings'))
        rag_layout = QFormLayout(rag_group)
        rag_layout.setContentsMargins(12, 9, 12, 12)
        rag_layout.setHorizontalSpacing(10)
        rag_layout.setVerticalSpacing(6)

        self.rag_threshold = NoWheelDoubleSpinBox()
        self.rag_threshold.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.UpDownArrows)
        self.rag_threshold.setRange(0.0, 1.0)
        self.rag_threshold.setSingleStep(0.05)
        self.rag_threshold.setValue(self.config_manager.get("rag", "similarity_threshold", 0.75))
        self.rag_threshold.setToolTip(i18n.t("tooltip_rag_threshold"))

        self.rag_short_max_results = NoWheelSpinBox()
        self.rag_short_max_results.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.UpDownArrows)
        self.rag_short_max_results.setRange(0, 200)
        self.rag_short_max_results.setSingleStep(1)
        self.rag_short_max_results.setValue(self.config_manager.get("rag", "short_term_max_results", 5))
        self.rag_short_max_results.setToolTip(i18n.t("tooltip_rag_short_max_results"))

        self.rag_long_max_results = NoWheelSpinBox()
        self.rag_long_max_results.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.UpDownArrows)
        self.rag_long_max_results.setRange(0, 200)
        self.rag_long_max_results.setSingleStep(1)
        self.rag_long_max_results.setValue(self.config_manager.get("rag", "long_term_max_results", 2))
        self.rag_long_max_results.setToolTip(i18n.t("tooltip_rag_long_max_results"))

        rag_layout.addRow(i18n.t("label_rag_threshold"), self.rag_threshold)
        rag_layout.addRow(i18n.t("label_rag_short_max_results", "Max short-term results per keyword:"), self.rag_short_max_results)
        rag_layout.addRow(i18n.t("label_rag_long_max_results", "Max long-term results per keyword:"), self.rag_long_max_results)
        recall_limit_note = QLabel(i18n.t(
            "label_rag_recall_limit_note",
            "Short/long glossary limits apply independently to each keyword; more keywords allow more terms per entry."
        ))
        recall_limit_note.setWordWrap(True)
        rag_layout.addRow(recall_limit_note)

        rag_advanced_title = QLabel(f"<b>{i18n.t('group_rag_advanced_settings', 'RAG Advanced Settings')}</b>")
        rag_layout.addRow(rag_advanced_title)

        self.rag_keyword_max_queries = NoWheelSpinBox()
        self.rag_keyword_max_queries.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.UpDownArrows)
        self.rag_keyword_max_queries.setRange(1, 512)
        from src.config.schema import RAGConfig

        self.rag_keyword_max_queries.setValue(self.config_manager.get("rag", "keyword_max_queries", RAGConfig.keyword_max_queries))
        self.rag_keyword_max_queries.setToolTip(i18n.t("tooltip_rag_keyword_max_queries"))
        rag_layout.addRow(i18n.t("label_rag_keyword_max_queries", "Keyword safety limit:"), self.rag_keyword_max_queries)

        self.rag_keyword_task_decompose_enabled = QCheckBox(i18n.t(
            "label_rag_keyword_task_decompose_enabled", "Enable keyword task decomposition"
        ))
        self.rag_keyword_task_decompose_enabled.setChecked(bool(
            self.config_manager.get("rag", "keyword_task_decompose_enabled", True)
        ))
        self.rag_keyword_task_decompose_enabled.setToolTip(i18n.t("tooltip_rag_keyword_task_decompose_enabled"))
        rag_layout.addRow(self.rag_keyword_task_decompose_enabled)

        self.rag_keyword_task_keep_original = QCheckBox(i18n.t(
            "label_rag_keyword_task_keep_original", "Keep original phrase task"
        ))
        self.rag_keyword_task_keep_original.setChecked(bool(
            self.config_manager.get("rag", "keyword_task_keep_original", False)
        ))
        self.rag_keyword_task_keep_original.setToolTip(i18n.t("tooltip_rag_keyword_task_keep_original"))
        rag_layout.addRow(self.rag_keyword_task_keep_original)

        self.rag_short_term_max_chars = NoWheelSpinBox()
        self.rag_short_term_max_chars.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.UpDownArrows)
        self.rag_short_term_max_chars.setRange(1, 1024)
        self.rag_short_term_max_chars.setSingleStep(1)
        self.rag_short_term_max_chars.setValue(self.config_manager.get("rag", "short_term_max_chars", 32))
        self.rag_short_term_max_chars.setToolTip(i18n.t(
            "tooltip_rag_short_term_max_chars",
            "Character-length threshold for short-term bucket; <= threshold goes to short-term."
        ))
        rag_layout.addRow(i18n.t("label_rag_short_term_max_chars", "Short-term length threshold (chars):"), self.rag_short_term_max_chars)

        self.rag_keyword_weight_enabled = QCheckBox(i18n.t(
            "label_rag_keyword_weight_enabled", "Enable keyword weighted retrieval"
        ))
        self.rag_keyword_weight_enabled.setChecked(bool(
            self.config_manager.get("rag", "keyword_weight_enabled", True)
        ))
        self.rag_keyword_weight_enabled.setToolTip(i18n.t("tooltip_rag_keyword_weight_enabled"))
        rag_layout.addRow(self.rag_keyword_weight_enabled)

        self.rag_min_vector_score = NoWheelDoubleSpinBox()
        self.rag_min_vector_score.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.UpDownArrows)
        self.rag_min_vector_score.setRange(0.0, 1.0)
        self.rag_min_vector_score.setSingleStep(0.01)
        self.rag_min_vector_score.setValue(self.config_manager.get("rag", "min_vector_score", 0.45))
        self.rag_min_vector_score.setToolTip(i18n.t("tooltip_rag_min_vector_score"))
        rag_layout.addRow(i18n.t("label_rag_min_vector_score", "Minimum semantic recall score:"), self.rag_min_vector_score)

        self.rag_expert_toggle = QCheckBox(i18n.t(
            "label_rag_expert_params", "Show expert parameters"
        ))
        self.rag_expert_toggle.setChecked(False)
        self.rag_expert_toggle.setToolTip(i18n.t("tooltip_rag_expert_params"))
        rag_layout.addRow(self.rag_expert_toggle)

        self.rag_expert_container = QWidget()
        expert_layout = QFormLayout(self.rag_expert_container)
        expert_layout.setContentsMargins(16, 0, 0, 0)
        expert_layout.setSpacing(6)

        self.rag_keyword_weight_candidate_pool_size = NoWheelSpinBox()
        self.rag_keyword_weight_candidate_pool_size.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.UpDownArrows)
        self.rag_keyword_weight_candidate_pool_size.setRange(1, 500)
        self.rag_keyword_weight_candidate_pool_size.setValue(self.config_manager.get("rag", "keyword_weight_candidate_pool_size", 24))
        self.rag_keyword_weight_candidate_pool_size.setToolTip(i18n.t("tooltip_rag_keyword_weight_candidate_pool_size"))
        expert_layout.addRow(i18n.t("label_rag_keyword_weight_candidate_pool_size", "Keyword weight candidate pool size:"), self.rag_keyword_weight_candidate_pool_size)

        self.rag_keyword_weight_keep_k = NoWheelSpinBox()
        self.rag_keyword_weight_keep_k.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.UpDownArrows)
        self.rag_keyword_weight_keep_k.setRange(1, 500)
        self.rag_keyword_weight_keep_k.setValue(self.config_manager.get("rag", "keyword_weight_keep_k", 24))
        self.rag_keyword_weight_keep_k.setToolTip(i18n.t("tooltip_rag_keyword_weight_keep_k"))
        expert_layout.addRow(i18n.t("label_rag_keyword_weight_keep_k", "Keyword weight keep top-k:"), self.rag_keyword_weight_keep_k)

        self.rag_keyword_weight_min_primary_hits = NoWheelSpinBox()
        self.rag_keyword_weight_min_primary_hits.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.UpDownArrows)
        self.rag_keyword_weight_min_primary_hits.setRange(1, 500)
        self.rag_keyword_weight_min_primary_hits.setValue(self.config_manager.get("rag", "keyword_weight_min_primary_hits", 8))
        self.rag_keyword_weight_min_primary_hits.setToolTip(i18n.t("tooltip_rag_keyword_weight_min_primary_hits"))
        expert_layout.addRow(i18n.t("label_rag_keyword_weight_min_primary_hits", "Keyword weight min primary hits:"), self.rag_keyword_weight_min_primary_hits)

        self.rag_keyword_weight_exact_boost = NoWheelDoubleSpinBox()
        self.rag_keyword_weight_exact_boost.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.UpDownArrows)
        self.rag_keyword_weight_exact_boost.setRange(0.0, 2.0)
        self.rag_keyword_weight_exact_boost.setSingleStep(0.01)
        self.rag_keyword_weight_exact_boost.setValue(self.config_manager.get("rag", "keyword_weight_exact_boost", 0.14))
        self.rag_keyword_weight_exact_boost.setToolTip(i18n.t("tooltip_rag_keyword_weight_exact_boost"))
        expert_layout.addRow(i18n.t("label_rag_keyword_weight_exact_boost", "Keyword weight exact boost:"), self.rag_keyword_weight_exact_boost)

        self.rag_keyword_weight_contains_boost = NoWheelDoubleSpinBox()
        self.rag_keyword_weight_contains_boost.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.UpDownArrows)
        self.rag_keyword_weight_contains_boost.setRange(0.0, 2.0)
        self.rag_keyword_weight_contains_boost.setSingleStep(0.01)
        self.rag_keyword_weight_contains_boost.setValue(self.config_manager.get("rag", "keyword_weight_contains_boost", 0.06))
        self.rag_keyword_weight_contains_boost.setToolTip(i18n.t("tooltip_rag_keyword_weight_contains_boost"))
        expert_layout.addRow(i18n.t("label_rag_keyword_weight_contains_boost", "Keyword weight contains boost:"), self.rag_keyword_weight_contains_boost)

        self.rag_keyword_weight_token_boost = NoWheelDoubleSpinBox()
        self.rag_keyword_weight_token_boost.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.UpDownArrows)
        self.rag_keyword_weight_token_boost.setRange(0.0, 2.0)
        self.rag_keyword_weight_token_boost.setSingleStep(0.01)
        self.rag_keyword_weight_token_boost.setValue(self.config_manager.get("rag", "keyword_weight_token_boost", 0.04))
        self.rag_keyword_weight_token_boost.setToolTip(i18n.t("tooltip_rag_keyword_weight_token_boost"))
        expert_layout.addRow(i18n.t("label_rag_keyword_weight_token_boost", "Keyword weight token boost:"), self.rag_keyword_weight_token_boost)

        self.rag_keyword_weight_anchor_max_df = NoWheelSpinBox()
        self.rag_keyword_weight_anchor_max_df.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.UpDownArrows)
        self.rag_keyword_weight_anchor_max_df.setRange(1, 200000)
        self.rag_keyword_weight_anchor_max_df.setValue(self.config_manager.get("rag", "keyword_weight_anchor_max_df", 500))
        self.rag_keyword_weight_anchor_max_df.setToolTip(i18n.t("tooltip_rag_keyword_weight_anchor_max_df"))
        expert_layout.addRow(i18n.t("label_rag_keyword_weight_anchor_max_df", "Anchor max DF:"), self.rag_keyword_weight_anchor_max_df)

        self.rag_keyword_weight_anchor_boost = NoWheelDoubleSpinBox()
        self.rag_keyword_weight_anchor_boost.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.UpDownArrows)
        self.rag_keyword_weight_anchor_boost.setRange(0.0, 2.0)
        self.rag_keyword_weight_anchor_boost.setSingleStep(0.01)
        self.rag_keyword_weight_anchor_boost.setValue(self.config_manager.get("rag", "keyword_weight_anchor_boost", 0.18))
        self.rag_keyword_weight_anchor_boost.setToolTip(i18n.t("tooltip_rag_keyword_weight_anchor_boost"))
        expert_layout.addRow(i18n.t("label_rag_keyword_weight_anchor_boost", "Anchor boost:"), self.rag_keyword_weight_anchor_boost)

        self.rag_glossary_context_max_chars = NoWheelSpinBox()
        self.rag_glossary_context_max_chars.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.UpDownArrows)
        self.rag_glossary_context_max_chars.setRange(0, 200000)
        self.rag_glossary_context_max_chars.setSingleStep(100)
        self.rag_glossary_context_max_chars.setValue(self.config_manager.get("rag", "glossary_context_max_chars", 4000))
        self.rag_glossary_context_max_chars.setToolTip(i18n.t(
            "tooltip_rag_glossary_context_max_chars",
            "Glossary context character budget; required terms and exact examples are kept whole. 0 disables trimming."
        ))
        expert_layout.addRow(i18n.t("label_rag_glossary_context_max_chars", "Glossary context max chars:"), self.rag_glossary_context_max_chars)

        self.rag_glossary_domain_filter_enabled = QCheckBox()
        self.rag_glossary_domain_filter_enabled.setChecked(bool(self.config_manager.get(
            "rag", "glossary_domain_filter_enabled", True)))
        self.rag_glossary_domain_filter_enabled.setToolTip(i18n.t(
            "tooltip_rag_glossary_domain_filter_enabled",
            "Hide glossary candidates with incompatible domains. Turning this off shows them only as optional references."
        ))
        expert_layout.addRow(
            i18n.t("label_rag_glossary_domain_filter_enabled", "Filter unrelated glossary domains:"),
            self.rag_glossary_domain_filter_enabled)

        self.rag_short_text_glossary_max_chars = NoWheelSpinBox()
        self.rag_short_text_glossary_max_chars.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.UpDownArrows)
        self.rag_short_text_glossary_max_chars.setRange(0, 100000)
        self.rag_short_text_glossary_max_chars.setSingleStep(100)
        self.rag_short_text_glossary_max_chars.setValue(int(self.config_manager.get(
            "rag", "short_text_glossary_max_chars", 1200)))
        self.rag_short_text_glossary_max_chars.setToolTip(i18n.t(
            "tooltip_rag_short_text_glossary_max_chars",
            "Glossary context budget for sources of at most 60 characters; 0 disables the cap."
        ))
        expert_layout.addRow(
            i18n.t("label_rag_short_text_glossary_max_chars", "Short-text glossary max chars:"),
            self.rag_short_text_glossary_max_chars)

        self.rag_format_extra_retries = NoWheelSpinBox()
        self.rag_format_extra_retries.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.UpDownArrows)
        self.rag_format_extra_retries.setRange(0, 10)
        self.rag_format_extra_retries.setValue(self.config_manager.get("rag", "format_extra_retries", 2))
        self.rag_format_extra_retries.setToolTip(i18n.t(
            "tooltip_rag_format_extra_retries",
            "Extra retries allowed when translation format preservation fails."
        ))
        expert_layout.addRow(i18n.t("label_rag_format_extra_retries", "Format extra retries:"), self.rag_format_extra_retries)

        self.rag_latin_ratio_threshold = NoWheelDoubleSpinBox()
        self.rag_latin_ratio_threshold.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.UpDownArrows)
        self.rag_latin_ratio_threshold.setRange(0.1, 20.0)
        self.rag_latin_ratio_threshold.setSingleStep(0.1)
        self.rag_latin_ratio_threshold.setValue(self.config_manager.get("rag", "latin_ratio_threshold", 2.0))
        self.rag_latin_ratio_threshold.setToolTip(i18n.t(
            "tooltip_rag_latin_ratio_threshold",
            "Latin-to-CJK ratio threshold used by untranslated text detection."
        ))
        expert_layout.addRow(i18n.t("label_rag_latin_ratio_threshold", "Latin ratio threshold:"), self.rag_latin_ratio_threshold)

        reset_rag_advanced_btn = QPushButton(i18n.t("btn_reset_rag_advanced"))
        reset_rag_advanced_btn.clicked.connect(self.reset_rag_advanced_settings)
        expert_layout.addRow(reset_rag_advanced_btn)

        self.rag_expert_container.setVisible(False)
        self.rag_expert_toggle.toggled.connect(self.rag_expert_container.setVisible)
        rag_layout.addRow(self.rag_expert_container)
        form_layout.addWidget(rag_group)

        system_group = QGroupBox(i18n.t('group_system_settings'))
        system_layout = QFormLayout(system_group)
        system_layout.setContentsMargins(12, 9, 12, 12)
        system_layout.setHorizontalSpacing(10)
        system_layout.setVerticalSpacing(6)

        self.language_combo = NoWheelComboBox()
        self.language_combo.addItem(i18n.t("language_option_auto"), "auto")
        self.language_combo.addItem(i18n.t("language_option_en"), "en")
        self.language_combo.addItem(i18n.t("language_option_zh"), "zh")
        current_language = self.config_manager.get("general", "language", "auto") or "auto"
        current_index = self.language_combo.findData(current_language)
        if current_index == -1:
            current_index = 0
        self.language_combo.setCurrentIndex(current_index)
        self.language_combo.setToolTip(i18n.t("tooltip_language"))
        system_layout.addRow(i18n.t("label_language"), self.language_combo)

        self.color_mode_combo = NoWheelComboBox()
        self.color_mode_combo.addItem(i18n.t("option_color_mode_auto"), self.COLOR_MODE_AUTO)
        self.color_mode_combo.addItem(i18n.t("option_color_mode_light"), self.COLOR_MODE_LIGHT)
        self.color_mode_combo.addItem(i18n.t("option_color_mode_dark"), self.COLOR_MODE_DARK)
        current_color_mode = self._normalize_color_mode(
            self.config_manager.get("general", "color_mode", self.COLOR_MODE_AUTO)
        )
        current_color_index = self.color_mode_combo.findData(current_color_mode)
        if current_color_index == -1:
            current_color_index = 0
        self.color_mode_combo.setCurrentIndex(current_color_index)
        self.color_mode_combo.setToolTip(i18n.t("tooltip_color_mode"))
        system_layout.addRow(i18n.t("label_color_mode"), self.color_mode_combo)

        self.log_level_combo = NoWheelComboBox()
        self.log_level_combo.addItems(["DEBUG", "INFO", "WARNING", "ERROR"])
        self.log_level_combo.setCurrentText(self.config_manager.get("general", "log_level", "INFO"))
        self.log_level_combo.setToolTip(i18n.t("tooltip_log_level"))
        system_layout.addRow(i18n.t("label_log_level"), self.log_level_combo)
        
        # Prompt style selection (dynamic from prompts: translator.system_prompts.*)
        self.prompt_style_combo = NoWheelComboBox()
        self._reload_prompt_style_options()
        self.prompt_style_combo.setToolTip(i18n.t("tooltip_prompt_style"))
        system_layout.addRow(i18n.t("label_prompt_style"), self.prompt_style_combo)

        # Source language selection (target is fixed to Simplified Chinese)
        def add_lang_option(combo: NoWheelComboBox, label_key: str, code: str):
            combo.addItem(i18n.t(label_key), code)

        language_items = [
            ("language_option_en", "en"),
            ("language_option_zh", "zh"),
            ("language_option_zh_hant", "zh-Hant"),
            ("language_option_ja", "ja"),
            ("language_option_ko", "ko"),
            ("language_option_fr", "fr"),
            ("language_option_de", "de"),
            ("language_option_es", "es"),
            ("language_option_ru", "ru"),
        ]

        self.source_language_combo = NoWheelComboBox()
        add_lang_option(self.source_language_combo, "language_option_auto_detect", "auto")
        for k, code in language_items:
            add_lang_option(self.source_language_combo, k, code)
        current_source = self.config_manager.get("general", "source_language", "auto") or "auto"
        idx = self.source_language_combo.findData(current_source)
        if idx == -1:
            idx = 0
        self.source_language_combo.setCurrentIndex(idx)
        self.source_language_combo.setToolTip(i18n.t("tooltip_source_language"))
        system_layout.addRow(i18n.t("label_source_language"), self.source_language_combo)

        # Target language is intentionally fixed to Simplified Chinese: the
        # system prompts are written for zh-Hans output, so no selector here.

        self.mcm_suffix_combo = NoWheelComboBox()
        suffix_options = [
            ("mcm_suffix_source", "source"),
            ("mcm_suffix_english", "ENGLISH"),
            ("mcm_suffix_chinese", "CHINESE"),
            ("mcm_suffix_japanese", "JAPANESE"),
            ("mcm_suffix_korean", "KOREAN"),
            ("mcm_suffix_french", "FRENCH"),
            ("mcm_suffix_german", "GERMAN"),
            ("mcm_suffix_spanish", "SPANISH"),
            ("mcm_suffix_russian", "RUSSIAN"),
        ]
        for label_key, value in suffix_options:
            self.mcm_suffix_combo.addItem(i18n.t(label_key), value)
        current_mcm_suffix = self.config_manager.get(
            "general", "mcm_output_language_suffix", "source") or "source"
        idx = self.mcm_suffix_combo.findData(current_mcm_suffix)
        if idx == -1:
            idx = 0
        self.mcm_suffix_combo.setCurrentIndex(idx)
        self.mcm_suffix_combo.setToolTip(i18n.t("tooltip_mcm_output_suffix"))
        system_layout.addRow(i18n.t("label_mcm_output_suffix"), self.mcm_suffix_combo)

        self.mcm_auto_export_checkbox = QCheckBox(i18n.t("label_mcm_auto_export"))
        self.mcm_auto_export_checkbox.setChecked(
            bool(self.config_manager.get("general", "mcm_auto_export", True))
        )
        self.mcm_auto_export_checkbox.setToolTip(i18n.t("tooltip_mcm_auto_export"))
        system_layout.addRow(self.mcm_auto_export_checkbox)

        self.task_completion_sound_checkbox = QCheckBox(i18n.t("label_task_completion_sound"))
        self.task_completion_sound_checkbox.setChecked(
            self._normalize_bool_config(
                self.config_manager.get("general", "task_completion_sound_enabled", False),
                default=False,
            )
        )
        self.task_completion_sound_checkbox.setToolTip(i18n.t("tooltip_task_completion_sound"))
        system_layout.addRow(self.task_completion_sound_checkbox)
        form_layout.addWidget(system_group)

        save_btn = QPushButton(i18n.t("btn_save_config"))
        save_btn.clicked.connect(self.save_config)
        action_row = QWidget()
        action_layout = QHBoxLayout(action_row)
        action_layout.setContentsMargins(0, 0, 0, 0)
        action_layout.addWidget(save_btn)
        action_layout.addStretch()
        form_layout.addWidget(action_row)
        form_layout.addStretch()

        scroll_area.setWidget(form_widget)
        container_layout.addWidget(scroll_area)

        return container

    def _reload_prompt_style_options(self) -> None:
        """Reload prompt_style combo options from current PromptManager state."""
        desired = self.config_manager.get("general", "prompt_style", "default")

        styles = []
        try:
            system_prompts = self.translator.prompt_manager.get("translator.system_prompts", {})
            if isinstance(system_prompts, dict):
                styles = [str(k) for k in system_prompts.keys()]
        except Exception:
            styles = []

        if not styles:
            styles = ["default", "nsfw"]

        # Deterministic order: keep well-known styles first if present; then the rest sorted.
        preferred_order = ["default", "nsfw", "lore_accurate", "modern_colloquial", "erotic_novel"]
        ordered: list[str] = []
        for p in preferred_order:
            if p in styles and p not in ordered:
                ordered.append(p)
        for s in sorted([x for x in styles if x not in ordered]):
            ordered.append(s)

        self.prompt_style_combo.blockSignals(True)
        try:
            self.prompt_style_combo.clear()
            self.prompt_style_combo.addItems(ordered)
            if desired in ordered:
                self.prompt_style_combo.setCurrentText(desired)
            else:
                # If config points to a deleted style, fallback to first.
                self.prompt_style_combo.setCurrentIndex(0)
        finally:
            self.prompt_style_combo.blockSignals(False)

    # Note: prompts are intentionally not localized; language changes only affect UI (i18n).

    def browse_file(self):
        if self._reject_document_swap():
            return
        file_filter = i18n.t(
            "filter_translation_files",
            "Translation files (*.xml *.txt);;XML files (xTranslator, ESP-ESM Translator) (*.xml);;MCM text files (*.txt)",
        )
        fname, _ = QFileDialog.getOpenFileName(
            self,
            i18n.t("title_open_translation_file", i18n.t("title_open_xml")),
            self._dialog_dir(),
            file_filter,
        )
        if fname:
            ok, err = self._validate_translation_path(fname)
            if not ok:
                QMessageBox.warning(self, i18n.t("title_warning"), err)
                return
            self._remember_last_dir(fname)
            self.file_path_input.setText(fname)
            self.load_xml_to_table()

    def _format_compat_log_line(self, message: str) -> str:
        text = str(message)
        if text.startswith('['):
            return text
        from datetime import datetime

        ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        return f"[{ts}] [INFO] {text}"

    def _enqueue_log_line(self, line: str) -> None:
        self._log_queue.append(str(line))
        while len(self._log_queue) > self.LOG_QUEUE_MAX_LINES:
            self._log_queue.popleft()
            self._log_dropped_count += 1

    def _enqueue_log_text(self, text: str) -> None:
        lines = str(text).splitlines()
        if not lines:
            lines = [""]
        for line in lines:
            self._enqueue_log_line(line)

    def _is_scrolled_to_bottom(self) -> bool:
        if not hasattr(self, "log_output") or self.log_output is None:
            return False
        scrollbar = self.log_output.verticalScrollBar()
        if scrollbar is None:
            return True
        return scrollbar.value() >= (scrollbar.maximum() - 2)

    def _flush_log_buffer(self) -> None:
        if not hasattr(self, "log_output") or self.log_output is None:
            return

        if not self._log_queue and self._log_dropped_count <= 0:
            if self._log_flush_timer.isActive():
                self._log_flush_timer.stop()
            return

        lines_to_append: list[str] = []
        if self._log_dropped_count > 0:
            dropped = self._log_dropped_count
            self._log_dropped_count = 0
            from datetime import datetime

            ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            lines_to_append.append(
                f"[{ts}] [WARNING] GUI log buffer overflow: dropped {dropped} line(s)"
            )

        while self._log_queue and len(lines_to_append) < self.LOG_FLUSH_BATCH_SIZE:
            lines_to_append.append(self._log_queue.popleft())

        if not lines_to_append:
            if self._log_flush_timer.isActive() and not self._log_queue:
                self._log_flush_timer.stop()
            return

        scrollbar = self.log_output.verticalScrollBar()
        if scrollbar is None:
            self.log_output.appendPlainText("\n".join(lines_to_append))
            if not self._log_queue and self._log_dropped_count <= 0 and self._log_flush_timer.isActive():
                self._log_flush_timer.stop()
            return
        keep_following = self._is_scrolled_to_bottom()
        previous_value = scrollbar.value()

        self.log_output.appendPlainText("\n".join(lines_to_append))

        if keep_following:
            scrollbar.setValue(scrollbar.maximum())
        else:
            scrollbar.setValue(previous_value)

        if not self._log_queue and self._log_dropped_count <= 0 and self._log_flush_timer.isActive():
            self._log_flush_timer.stop()

    def _append_log_text(self, formatted: str) -> None:
        """GUI-thread log sink; queues lines and (re)starts the flush timer."""
        if getattr(self, "_closing", False):
            return
        self._enqueue_log_text(formatted)
        if not self._log_flush_timer.isActive():
            self._log_flush_timer.start()

    def log(self, message):
        if getattr(self, "_closing", False):
            return
        formatted = self._format_compat_log_line(str(message))
        # F-14: QTimer.start() is only legal in the owning (GUI) thread.  Worker
        # threads hop through a queued signal instead of touching the timer.
        try:
            in_gui_thread = QThread.currentThread() is self.thread()
        except Exception:
            in_gui_thread = True
        if not in_gui_thread:
            self._log_forward.emit(formatted)
            return
        self._append_log_text(formatted)

    def _check_index_fingerprint_before_translate(self) -> bool:
        """Check if the vector index model matches current config before translation.

        Returns True if translation can proceed, False if the user chose to
        rebuild the index instead.
        """
        if self._ensure_rag_ready(notify=False) is None:
            return True
        try:
            status = self.rag_engine.get_vector_index_status()
        except Exception:
            return True

        if not status.is_stale:
            return True

        if status.reason != "fingerprint_mismatch":
            # partial_build / glossary_mismatch / dimension_mismatch /
            # size_mismatch / vector_unavailable all disable semantic recall.
            # Ask the user instead of silently degrading to keyword matching.
            message = i18n.t(
                "msg_vector_index_stale_prompt",
                "Vector index is not ready ({reason}): {detail}\n"
                "Rebuild the index before translating?",
            ).format(
                reason=str(status.reason or "unknown"),
                detail=str(status.detail or ""),
            )
            self.log(message)
            confirm = QMessageBox.question(
                self, i18n.t("title_vector_index_mismatch"), message,
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if confirm == QMessageBox.StandardButton.Yes:
                self.rebuild_index()
                return False
            return True

        stored = status.stored_fingerprint or {}
        current = status.current_fingerprint or {}
        message = i18n.t("msg_vector_index_mismatch_prompt").format(
            stored_model=stored.get("model", "?"),
            stored_url=stored.get("base_url", "?"),
            current_model=current.get("model", "?"),
            current_url=current.get("base_url", "?"),
        )
        self.log(i18n.t("msg_vector_index_mismatch_continue"))

        confirm = QMessageBox.question(
            self, i18n.t("title_vector_index_mismatch"), message,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if confirm == QMessageBox.StandardButton.Yes:
            self.rebuild_index()
            return False
        return True

    def _translation_table_loading(self) -> bool:
        return bool(getattr(self, "_xml_load_worker", None) is not None
                    or getattr(self, "_filling_translation_table", False))

    def start_translation(self):
        if not _window_rag_ready(self):
            return
        if MainWindow._translation_table_loading(self):
            self._pending_translate = True
            return
        # Bug #5: Prevent concurrent translation tasks
        if self._translation_task_active:
            log_emit(self.log, self.config_manager, 'WARNING',
                     i18n.t("msg_translation_already_in_progress") if hasattr(i18n, 't') else "Translation already in progress",
                     module='gui_main', func='start_translation')
            return

        # Ensure file is loaded. F-07: an empty table means "load first, then
        # translate"; the paged fill auto-starts the task when it completes.
        if self.trans_table.rowCount() == 0:
            if self._pending_translate:
                # A load is already queued and will start the translation.
                return
            self._pending_translate = True
            if not self.load_xml_to_table():
                self._pending_translate = False
            return

        items_to_process = self._collect_translation_items()
        if not items_to_process:
            self.log(i18n.t("msg_nothing_to_translate"))
            return
        # Check vector index fingerprint before starting
        if not self._check_index_fingerprint_before_translate():
            return

        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.trans_pause_btn.setEnabled(True)
        self.trans_resume_btn.setEnabled(False)
        self.stop_receiving_results = False  # Reset flag when starting new translation
        self.progress_bar.setValue(0)
        self._sync_translation_progress_bar()
        log_emit(self.log, self.config_manager, 'INFO', i18n.t("msg_starting_translation_task"), module='gui_main', func='start_translation')

        num_threads = self.config_manager.get("threads", "translation", 8)
        self.translator.llm_client.reload_config()  # Reinitialize HTTP clients in case they were closed
        self.worker = Worker(items_to_process, self.translator, num_threads)
        # P0-02: results are only accepted while this document generation is current.
        self.worker.doc_epoch = getattr(self, "_doc_epoch", 0)
        self._active_worker_epoch = self.worker.doc_epoch
        self.worker.log.connect(self.log)
        self.worker.progress.connect(self._handle_translation_progress)
        self.worker.group_row_results = True
        self.worker.group_result_ready.connect(self.update_table_rows)
        self.worker.result_ready.connect(self.update_table_row)
        self.worker.row_failed.connect(self.update_table_row_failed)
        self.worker.rag_debug_ready.connect(self.cache_rag_debug_info)
        self.worker.finished.connect(self.on_translation_finished)
        self._translation_task_active = True
        self.worker.start()

    def _collect_translation_items(self) -> list:
        checkbox = getattr(self, "trans_overwrite_existing", None)
        overwrite = checkbox is not None and checkbox.isChecked()
        items = []
        for row in range(self.trans_table.rowCount()):
            source_item = self.trans_table.item(row, 1)
            if source_item is None or not source_item.text().strip():
                continue
            source_text = source_item.text()
            dest_item = self.trans_table.item(row, 2)
            dest_text = dest_item.text().strip() if dest_item is not None else ""
            status = self.row_status_map.get(row)
            if (not overwrite and dest_text
                    and status != self.ROW_STATUS_FAILED
                    and (status == self.ROW_STATUS_SUCCESS or dest_text != source_text.strip())):
                continue
            items.append((row, source_text, self._build_translation_context(row)))
        return items

    def _detect_file_type(self, file_path: str, _tree=None) -> str:
        file_type = detect_translation_file_type_from_extension(file_path)
        if file_type == FILE_TYPE_XML:
            return self._detect_xml_variant(file_path, tree=_tree)
        return file_type

    def _build_unsupported_file_message(self, file_path: str, file_type: str) -> str:
        extension = describe_extension(file_path)
        if file_type == FILE_TYPE_RAW_PLUGIN:
            return i18n.t(
                "msg_raw_plugin_not_supported",
                "Raw plugin files ({ext}) are not supported. Export them to XML in xTranslator or ESP-ESM Translator first, then open the exported XML.",
            ).format(ext=extension)
        return i18n.t(
            "msg_unsupported_translation_file",
            "Unsupported file type: {ext}. Only XML translation files (*.xml) and MCM text files (*.txt) are supported.",
        ).format(ext=extension)

    @staticmethod
    def _strip_xml_tag(tag_name: str) -> str:
        if not tag_name:
            return ""
        if "}" in tag_name:
            return tag_name.rsplit("}", 1)[-1]
        return tag_name

    def _detect_xml_variant(self, file_path: str, tree=None) -> str:
        try:
            # Reuse already-parsed tree when the caller has one.
            if tree is None:
                tree = parse_xml_file(file_path)
            root = tree.getroot()
        except Exception:
            return "xml"

        has_string = False
        has_source = False
        has_esp = False
        has_original = False
        has_traduit = False

        for node in root.iter():
            tag_name = self._strip_xml_tag(getattr(node, "tag", ""))
            if tag_name == "String":
                has_string = True
            elif tag_name == "Source":
                has_source = True
            elif tag_name == "ESP":
                has_esp = True
            elif tag_name == "ORIGINAL":
                has_original = True
            elif tag_name == "TRADUIT":
                has_traduit = True

            if has_esp and has_original and has_traduit:
                return "esp_xml"
            if has_string and has_source:
                return "xml"

        if has_esp and has_original:
            return "esp_xml"
        return "xml"

    def _set_active_file_type(self, file_type: str) -> None:
        self.current_file_type = file_type
        if file_type == FILE_TYPE_MCM:
            self.current_processor = self.mcm_processor
            self.translator.set_runtime_flags({"mcm_ui_mode": True})
        elif file_type == FILE_TYPE_ESP_XML:
            self.current_processor = self.esp_xml_processor
            self.translator.set_runtime_flags({"mcm_ui_mode": False})
        else:
            self.current_processor = self.xml_processor
            self.translator.set_runtime_flags({"mcm_ui_mode": False})

    def _mcm_output_path(self) -> str:
        if getattr(self, "_mcm_saved_processor", None) is self.mcm_processor:
            return str(self.mcm_processor.file_path or "")
        suffix_setting = self.config_manager.get(
            "general", "mcm_output_language_suffix", "source")
        output_path = self.mcm_processor.build_output_path(str(suffix_setting))
        if not output_path:
            # MCMProcessor returns "" for both "no file loaded" and an invalid
            # configured suffix; report the actual cause.
            if not (self.mcm_processor.file_path or ""):
                raise RuntimeError(i18n.t("msg_file_not_found"))
            raise RuntimeError(i18n.t(
                "msg_invalid_mcm_output_suffix",
                "Invalid MCM output language suffix '{suffix}' in settings; choose a valid language suffix or 'source'.",
            ).format(suffix=str(suffix_setting or "").strip()))

        return output_path

    def _save_mcm_with_configured_suffix(self) -> str:
        """Auto-export without silently overwriting an untracked target."""
        output_path = MainWindow._mcm_output_path(self)
        current = self.mcm_processor.file_path or ""
        if (os.path.exists(output_path) and
                os.path.normcase(os.path.realpath(output_path)) !=
                os.path.normcase(os.path.realpath(current))):
            raise RuntimeError(i18n.t("msg_mcm_auto_export_target_exists",
                                      "自动导出的目标已存在，请使用另存为：{path}").format(path=output_path))
        if not self.mcm_processor.save_file(output_path):
            raise RuntimeError(self.mcm_processor.last_save_error or "save failed")
        self._record_saved_path(self.mcm_processor)
        return output_path

    def load_xml_to_table(self):
        if self._reject_document_swap():
            return False
        raw_path = self.file_path_input.text().strip()
        ok, err = self._validate_translation_path(raw_path)
        if not ok:
            QMessageBox.warning(self, i18n.t("title_error"), err)
            return False
        file_path = raw_path
        # Size precheck before background parse.
        try:
            size = os.path.getsize(file_path)
            if size > self.XML_SIZE_HARD_LIMIT_BYTES:
                QMessageBox.warning(self, i18n.t("title_error"),
                                    i18n.t("msg_file_too_large").format(size=size))
                return False
            if size > self.XML_SIZE_WARN_BYTES:
                confirm = QMessageBox.question(
                    self, i18n.t("title_warning"),
                    i18n.t("msg_large_file_confirm").format(size=size),
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
                if confirm != QMessageBox.StandardButton.Yes:
                    return False
        except OSError:
            pass
        # Fast extension gate (full detect reuses tree in worker).
        quick_type = detect_translation_file_type_from_extension(file_path)
        if quick_type in {FILE_TYPE_RAW_PLUGIN, FILE_TYPE_UNSUPPORTED}:
            message = self._build_unsupported_file_message(file_path, quick_type)
            self.log(message)
            QMessageBox.warning(self, i18n.t("title_warning"), message)
            return False
        if self._translation_table_loading():
            self.log(i18n.t("msg_loading_in_progress"))
            return False
        if not self._confirm_unsaved_changes():
            previous_path = getattr(self.current_processor, "file_path", None)
            if previous_path:
                self.file_path_input.setText(previous_path)
            return False
        self._remember_last_dir(file_path)
        self.log(i18n.t("msg_loading_file").format(path=file_path))
        self.trans_table.setEnabled(False)
        self._xml_load_worker = XmlLoadWorker(file_path)
        try:
            self._xml_load_worker.loaded.connect(self._on_xml_load_finished)
            self._xml_load_worker.load_failed.connect(self._on_xml_load_failed)
            self._xml_load_worker.finished.connect(self._on_xml_load_worker_done)
        except Exception:
            pass
        self._xml_load_worker.start()
        return True

    def _on_xml_load_worker_done(self):
        if self._xml_load_worker is not None:
            try:
                self._xml_load_worker.deleteLater()
            except Exception:
                pass
            self._xml_load_worker = None
        if not getattr(self, "_filling_translation_table", False):
            self.trans_table.setEnabled(True)
            self._start_pending_translation()

    def _on_xml_load_failed(self, error: str):
        self._pending_translate = False
        previous_path = getattr(self.current_processor, "file_path", None)
        if previous_path:
            self.file_path_input.setText(previous_path)
        detail = str(error or "").strip()
        self.log(i18n.t("msg_failed_load_xml") + f": {detail}")
        message = i18n.t("msg_failed_load_xml")
        if detail:
            # X-10: surface the real reason (missing lxml, DTD, encoding...)
            # instead of a generic "load_file returned False".
            message = f"{message}\n\n{detail[:400]}"
        QMessageBox.warning(self, i18n.t("title_error"), message)

    def _on_xml_load_finished(self, file_type: str, proc, strings: list):
        if file_type in {FILE_TYPE_RAW_PLUGIN, FILE_TYPE_UNSUPPORTED}:
            message = self._build_unsupported_file_message(
                self.file_path_input.text().strip(), file_type)
            self.log(message)
            QMessageBox.warning(self, i18n.t("title_warning"), message)
            return
        # P0-02: new document generation; results from the previous worker
        # (still keyed by row index) must not be applied to this document.
        self._doc_epoch = getattr(self, "_doc_epoch", 0) + 1
        self._set_active_file_type(file_type)
        # Keep processor produced in background thread.
        self._mcm_saved_processor = None
        if file_type == FILE_TYPE_MCM:
            self.mcm_processor = proc
        elif file_type == FILE_TYPE_ESP_XML:
            self.esp_xml_processor = proc
        else:
            self.xml_processor = proc
        self.current_processor = proc
        self.file_path_input.setText(proc.file_path or "")
        display = [it for it in strings
                   if str(it[2] if it[2] is not None else "").strip()]
        self._trans_hidden_blank = len(strings) - len(display)
        self._trans_all_rows = display
        self._fill_trans_table_paged(0)

    def _fill_trans_table_paged(self, start: int, token: Optional[int] = None) -> None:
        # Paged/virtual fill: insert PAGE_SIZE rows per tick to keep UI alive.
        # F-06: a stale fill chain (from a previously loaded document) stops
        # silently instead of continuing with the new rows.
        if start == 0:
            self._fill_token = getattr(self, "_fill_token", 0) + 1
            self._filling_translation_table = True
        if token is None:
            token = getattr(self, "_fill_token", 0)
        if token != getattr(self, "_fill_token", 0):
            return
        table = self.trans_table
        rows = getattr(self, "_trans_all_rows", []) or []
        end = min(len(rows), start + self.TRANS_TABLE_PAGE_SIZE)
        # F-01: keep repaints off while a page is inserted and auto-size column 0
        # once at the end of the whole fill chain.
        table.setUpdatesEnabled(False)
        begin_batch = getattr(table, "begin_style_batch", None)
        end_batch = getattr(table, "end_style_batch", None)
        if callable(begin_batch):
            begin_batch()
        try:
            if start == 0:
                table.setRowCount(0)
                table.blockSignals(True)
                self.row_status_map.clear()
                self.row_error_map.clear()
                self._reset_status_summary_counts()
                self._set_status_summary_refresh_suspended(True)
                self.progress_bar.setValue(0)
                self._sync_translation_progress_bar()
                table.setRowCount(len(rows))
            untranslated_same = 0
            for i in range(start, end):
                node, id_text, source, dest = rows[i]
                id_item = QTableWidgetItem(id_text)
                id_item.setFlags(id_item.flags() ^ Qt.ItemFlag.ItemIsEditable)
                table.setItem(i, 0, id_item)
                source_item = QTableWidgetItem(source)
                source_item.setFlags(source_item.flags() ^ Qt.ItemFlag.ItemIsEditable)
                table.setItem(i, 1, source_item)
                source_text = str(source) if source is not None else ""
                dest_text = str(dest) if dest is not None else ""
                if source_text.strip() and source_text.strip() == dest_text.strip():
                    untranslated_same += 1
                dest_item = QTableWidgetItem(dest_text)
                dest_item.setData(Qt.ItemDataRole.UserRole, node)
                dest_item.setData(self.DEST_LAST_TEXT_ROLE, dest_text)
                table.setItem(i, 2, dest_item)
                if source_text.strip() and source_text.strip() == dest_text.strip():
                    self._set_row_status(i, self.ROW_STATUS_UNTRANSLATED)
                elif str(dest_text).strip():
                    self._set_row_status(i, self.ROW_STATUS_SUCCESS)
                else:
                    self._set_row_status(i, self.ROW_STATUS_UNTRANSLATED)
            if end < len(rows):
                QTimer.singleShot(0, lambda: self._fill_trans_table_paged(end, token))
                return
            table.resizeColumnToContents(0)
        except Exception:
            self._filling_translation_table = False
            table.setEnabled(True)
            table.blockSignals(False)
            self._set_status_summary_refresh_suspended(False)
            raise
        finally:
            if callable(end_batch):
                end_batch()
            table.setUpdatesEnabled(True)
        self._filling_translation_table = False
        table.setEnabled(True)
        table.blockSignals(False)
        self._set_status_summary_refresh_suspended(False)
        self._apply_status_filter()
        log_emit(self.log, self.config_manager, 'INFO',
                 i18n.t("msg_loaded_strings").format(count=len(rows)),
                 module='gui_main', func='load_xml_to_table')
        if self._trans_hidden_blank > 0:
            log_emit(self.log, self.config_manager, 'INFO',
                     f"Hidden {self._trans_hidden_blank} blank source entries from the table view.",
                     module='gui_main', func='load_xml_to_table')
        if untranslated_same > 0:
            log_emit(self.log, self.config_manager, 'INFO',
                     f"Imported {untranslated_same} entries where Source == Dest as untranslated.",
                     module='gui_main', func='load_xml_to_table')
        self.rag_debug_cache.clear()
        self.update_translate_buttons_enabled()
        self._start_pending_translation()

    def _start_pending_translation(self):
        # Start exactly once after both loading and the paged fill finish.
        if not self._translation_table_loading() and getattr(self, "_pending_translate", False):
            self._pending_translate = False
            if self.trans_table.rowCount() > 0:
                QTimer.singleShot(0, self.start_translation)
            else:
                log_emit(self.log, self.config_manager, 'WARNING',
                         i18n.t("msg_nothing_to_translate"),
                         module='gui_main', func='start_translation')

    def _fill_trans_table_sync(self, strings: list):
        # Synchronous fill kept for tests/headless use (no event loop needed).
        display = [it for it in strings
                   if str(it[2] if it[2] is not None else "").strip()]
        self._trans_all_rows = display
        self._trans_hidden_blank = len(strings) - len(display)
        self.trans_table.setRowCount(0)
        self.trans_table.blockSignals(True)
        self.row_status_map.clear()
        self.row_error_map.clear()
        self._reset_status_summary_counts()
        self._set_status_summary_refresh_suspended(True)
        self.trans_table.setRowCount(len(display))
        for i, (node, id_text, source, dest) in enumerate(display):
            id_item = QTableWidgetItem(id_text)
            id_item.setFlags(id_item.flags() ^ Qt.ItemFlag.ItemIsEditable)
            self.trans_table.setItem(i, 0, id_item)
            source_item = QTableWidgetItem(source)
            source_item.setFlags(source_item.flags() ^ Qt.ItemFlag.ItemIsEditable)
            self.trans_table.setItem(i, 1, source_item)
            dest_item = QTableWidgetItem(str(dest) if dest is not None else "")
            dest_item.setData(Qt.ItemDataRole.UserRole, node)
            dest_item.setData(
                self.DEST_LAST_TEXT_ROLE, str(dest) if dest is not None else "")
            self.trans_table.setItem(i, 2, dest_item)
            source_text = str(source) if source is not None else ""
            dest_text = str(dest) if dest is not None else ""
            if source_text.strip() and source_text.strip() == dest_text.strip():
                self._set_row_status(i, self.ROW_STATUS_UNTRANSLATED)
            elif str(dest_text).strip():
                self._set_row_status(i, self.ROW_STATUS_SUCCESS)
            else:
                self._set_row_status(i, self.ROW_STATUS_UNTRANSLATED)
        self.trans_table.blockSignals(False)
        self._set_status_summary_refresh_suspended(False)
        self._apply_status_filter()
        self.rag_debug_cache.clear()
        self.update_translate_buttons_enabled()
        return True

    def _log_save_warnings(self, processor) -> None:
        """X-01: surface non-fatal fidelity fallbacks (encoding downgrade...)."""
        warnings = getattr(processor, "last_save_warnings", None)
        if not warnings:
            return
        for warning in list(warnings)[:5]:
            self.log(
                i18n.t("msg_save_warning", "Save warning: {warning}").format(
                    warning=warning
                )
            )

    def _record_saved_path(self, processor) -> None:
        path = processor.file_path
        if path:
            self.file_path_input.setText(path)
            self._remember_last_dir(path)
        if processor is self.mcm_processor:
            self._mcm_saved_processor = processor

    def _save_current_document(self, output_path=None) -> bool:
        processor = self.current_processor
        try:
            target = output_path
            if target is None and self.current_file_type == FILE_TYPE_MCM:
                target = self._mcm_output_path()
                source = self.mcm_processor.file_path or ""
                if (os.path.exists(target) and
                        os.path.normcase(os.path.realpath(target)) !=
                        os.path.normcase(os.path.realpath(source))):
                    buttons = QMessageBox.StandardButton
                    choice = QMessageBox.question(
                        self, i18n.t("title_warning"), i18n.t(
                            "msg_confirm_overwrite_file", "目标已存在，是否覆盖？\n{path}"
                        ).format(path=target), buttons.Yes | buttons.Cancel, buttons.Cancel,
                    )
                    if choice != buttons.Yes:
                        return False
            if not processor.save_file(target):
                if not getattr(processor, "last_save_conflict", False):
                    raise RuntimeError(getattr(processor, "last_save_error", "") or "save failed")
                dialog = QMessageBox(self)
                dialog.setWindowTitle(i18n.t("title_warning"))
                dialog.setIcon(QMessageBox.Icon.Warning)
                dialog.setText(i18n.t("msg_save_conflict", "文件在加载后已被外部修改。请选择另存为、覆盖或取消。"))
                save_as = dialog.addButton(i18n.t("btn_save_as"), QMessageBox.ButtonRole.ActionRole)
                overwrite = dialog.addButton(i18n.t("btn_overwrite_file", "覆盖"), QMessageBox.ButtonRole.DestructiveRole)
                cancel = dialog.addButton(QMessageBox.StandardButton.Cancel)
                dialog.setDefaultButton(cancel)
                dialog.exec()
                clicked = dialog.clickedButton()
                if clicked is save_as:
                    return self.save_as_xml_file()
                if clicked is not overwrite:
                    return False
                if not processor.save_file(target, force=True):
                    raise RuntimeError(getattr(processor, "last_save_error", "") or "save failed")
            self._record_saved_path(processor)
            if self.current_file_type == FILE_TYPE_MCM:
                self.log(i18n.t("msg_mcm_saved_path").format(path=processor.file_path))
            self._log_save_warnings(processor)
            self.log(i18n.t("msg_file_saved"))
            QMessageBox.information(self, i18n.t("title_success"), i18n.t("msg_file_saved_short"))
            return True
        except Exception as e:
            self.log(i18n.t("msg_error_saving").format(error=e))
            QMessageBox.critical(self, i18n.t("title_error"), i18n.t("msg_failed_save").format(error=e))
            return False

    def save_xml_file(self) -> bool:
        self.log(i18n.t("msg_saving_file"))
        return self._save_current_document()

    def save_as_xml_file(self) -> bool:
        if self.current_file_type == FILE_TYPE_MCM:
            save_filter = i18n.t("filter_mcm_files", "MCM text files (*.txt)")
            title = i18n.t("title_save_mcm", i18n.t("title_save_xml"))
            fname, _ = QFileDialog.getSaveFileName(self, title, self._dialog_dir(), save_filter)
        else:
            fname, _ = QFileDialog.getSaveFileName(
                self,
                i18n.t("title_save_xml"),
                self._dialog_dir(),
                "XML files (xTranslator, ESP-ESM Translator) (*.xml)",
            )
        if not fname:
            return False
        self.log(i18n.t("msg_saving_as").format(path=fname))
        return self._save_current_document(fname)

    def _is_stale_worker_result(self) -> bool:
        """P0-02: True when the active worker belongs to an older document."""
        # Read straight from the instance dict: a half-initialized window (or a
        # PyQt object built without __init__) raises on missing-attribute lookup.
        state = getattr(self, "__dict__", None) or {}
        worker = state.get("worker")
        epoch = getattr(worker, "doc_epoch", None)
        if epoch is None:
            # A late queued result may arrive after on_translation_finished
            # cleared self.worker; fall back to the last active generation.
            epoch = state.get("_active_worker_epoch")
        if epoch is None:
            return False
        try:
            return int(epoch) != int(state.get("_doc_epoch", 0))
        except (TypeError, ValueError):
            return False

    def _remember_dest_text(self, item, text) -> None:
        if item is None:
            return
        try:
            item.setData(
                self.DEST_LAST_TEXT_ROLE,
                str(text) if text is not None else "",
            )
        except Exception:
            pass

    def update_table_row(self, row, translation, status="success", details=""):
        # P0-02: ignore results produced for a previously loaded document.
        if self._is_stale_worker_result():
            return
        # Check if we should stop receiving results (cancel was clicked)
        if self.stop_receiving_results:
            return
            
        dest_item = self.trans_table.item(row, 2)
        if dest_item:
            source_item = self.trans_table.item(row, 1)
            source_text = source_item.text() if source_item is not None else ""
            display_text = translation if translation is not None else ""
            if status == self.ROW_STATUS_FAILED:
                self._set_row_status(row, self.ROW_STATUS_FAILED, str(details or ""))
                return
            if status == self.ROW_STATUS_WARNING and not str(display_text).strip():
                display_text = source_text

            # Update UI (restore the previous signal state: the paged fill may
            # already have signals blocked).
            was_blocked = self.trans_table.blockSignals(True)
            try:
                try:
                    dest_item.setText(display_text if display_text is not None else "")
                except Exception:
                    # Guard against non-string values passed to setText
                    dest_item.setText(str(display_text) if display_text is not None else "")
                self._remember_dest_text(dest_item, display_text)
            finally:
                self.trans_table.blockSignals(was_blocked)
            
            # Update current file node
            node = dest_item.data(Qt.ItemDataRole.UserRole)
            if node is not None:
                try:
                    self.current_processor.update_dest(
                        node, str(display_text) if display_text is not None else "", overwrite=True)
                except Exception as e:
                    # P0-04 integration: an illegal XML character aborts the
                    # node write; never report the row as SUCCESS afterwards.
                    self.log(f"Error updating row {row}: {e}")
                    self._set_row_status(row, self.ROW_STATUS_FAILED, str(e))
                    return
            if status == self.ROW_STATUS_WARNING:
                self._set_row_status(row, self.ROW_STATUS_WARNING, str(details or ""))
            else:
                self._set_row_status(row, self.ROW_STATUS_SUCCESS)

    def update_table_rows(self, rows, translation, status, details):
        if self._is_stale_worker_result() or self.stop_receiving_results:
            return
        table = self.trans_table
        was_blocked = table.blockSignals(True)
        updates_enabled = table.updatesEnabled()
        table.setUpdatesEnabled(False)
        try:
            for row in rows:
                self.update_table_row(row, translation, status, details)
        finally:
            table.blockSignals(was_blocked)
            table.setUpdatesEnabled(updates_enabled)

    def update_table_row_failed(self, row, error):
        # P0-02: ignore failures produced for a previously loaded document.
        if self._is_stale_worker_result():
            return
        if self.stop_receiving_results:
            return

        dest_item = self.trans_table.item(row, 2)
        self._set_row_status(row, self.ROW_STATUS_FAILED, str(error))

    def on_table_item_changed(self, item):
        # P1-19: only the Dest column is user-editable; ignore everything else
        # without touching the toolbar state.
        if item is None or item.column() != 2:
            return
        node = item.data(Qt.ItemDataRole.UserRole)
        new_text = item.text()
        # A purely stylistic data change (background/tooltip/font) leaves the
        # text unchanged. Never let it downgrade a FAILED/WARNING row.
        last_text = item.data(self.DEST_LAST_TEXT_ROLE)
        if last_text is not None and str(last_text) == str(new_text):
            self.update_translate_buttons_enabled()
            return
        if node is not None:
            source_item = self.trans_table.item(item.row(), 1)
            source_text = source_item.text() if source_item is not None else ""
            try:
                self.current_processor.update_dest(node, new_text, overwrite=True)
            except Exception as exc:
                # P0-04 integration: XMLProcessor.update_dest raises for
                # XML-illegal characters. Keep the typed text, but surface the
                # failure on the row instead of pretending the edit was saved.
                was_blocked = self.trans_table.blockSignals(True)
                try:
                    self._remember_dest_text(item, new_text)
                finally:
                    self.trans_table.blockSignals(was_blocked)
                self._set_row_status(item.row(), self.ROW_STATUS_FAILED, str(exc))
                self.update_translate_buttons_enabled()
                return
            was_blocked = self.trans_table.blockSignals(True)
            try:
                self._remember_dest_text(item, new_text)
            finally:
                self.trans_table.blockSignals(was_blocked)
            if str(new_text).strip() and str(new_text).strip() == str(source_text).strip():
                self._set_row_status(
                    item.row(),
                    self.ROW_STATUS_WARNING,
                    "Edited entry currently matches source text",
                )
            elif str(new_text).strip():
                self._set_row_status(item.row(), self.ROW_STATUS_SUCCESS)
            else:
                self._set_row_status(item.row(), self.ROW_STATUS_UNTRANSLATED)
        # Update button enabled state (in case manual edit changed content)
        self.update_translate_buttons_enabled()

    def on_table_selection_changed(self):
        self.update_translate_buttons_enabled()

    def update_translate_buttons_enabled(self):
        # Enable/disable clear buttons based on table content/selection
        has_rows = self.trans_table.rowCount() > 0
        self.clear_all_btn.setEnabled(has_rows)
        selected_rows = self.trans_table.selected_visible_rows(limit=2)
        self.clear_sel_btn.setEnabled(bool(selected_rows))
        
        can_visualize = False
        if len(selected_rows) == 1:
            row = selected_rows[0]
            source_item = self.trans_table.item(row, 1)
            dest_item = self.trans_table.item(row, 2)
            if source_item and dest_item and source_item.text() and dest_item.text():
                can_visualize = True
        
        self.visualize_rag_btn.setEnabled(
            can_visualize and getattr(self, "_rag_ready", True))

    @classmethod
    def _get_xtranslator_entry_context(cls, node) -> dict[str, str]:
        """Use structured REC metadata when present, not substrings in IDs."""
        context = {"file_type": "xml"}
        if node is None:
            return context
        for child in node:
            tag = getattr(child, "tag", None)
            if not isinstance(tag, str):
                continue
            name = cls._strip_xml_tag(tag).casefold()
            if name not in {"edid", "rec"}:
                continue
            value = str(child.text or "").strip()
            if name == "edid" and value:
                context["edid"] = value
            elif name == "rec":
                match = re.fullmatch(r"([A-Z0-9_]{4})(?::([A-Z0-9_]{4}))?", value.upper())
                if match:
                    context["record_type"] = match[1]
                    if match[2]:
                        context["field_type"] = match[2]
        return context

    def _resolve_row_text_kind_and_whitespace_policy(self, source_text: str, node,
                                                    entry_context=None) -> tuple[str, str]:
        from src.translation.text_analyzer import TextAnalyzer
        from src.xml_content import node_has_child_elements

        if self.current_file_type == FILE_TYPE_MCM:
            return "ui", TextAnalyzer.WHITESPACE_POLICY_STRICT
        if self.current_file_type not in {FILE_TYPE_XML, FILE_TYPE_ESP_XML}:
            return "generic", TextAnalyzer.WHITESPACE_POLICY_STRICT

        if entry_context is None:
            if self.current_file_type == FILE_TYPE_ESP_XML and node is not None:
                entry_context = self.esp_xml_processor.get_entry_context(node)
            elif self.current_file_type == FILE_TYPE_XML:
                entry_context = self._get_xtranslator_entry_context(node)
        if entry_context:
            record_type = str(entry_context.get("record_type", "") or "").strip().upper()
            field_type = str(entry_context.get("field_type", "") or "").strip().upper()
            if field_type == "FULL" and record_type in {
                    "NPC_", "WEAP", "ARMO", "MISC", "SPEL", "ENCH", "BOOK"}:
                return "item_name", TextAnalyzer.WHITESPACE_POLICY_STRICT
            if record_type in {"DIAL", "INFO"}:
                return "dialogue", TextAnalyzer.WHITESPACE_POLICY_RELAXED_SPACES
            if record_type == "BOOK":
                return "book", TextAnalyzer.WHITESPACE_POLICY_STRICT
            if record_type == "QUST":
                return "quest", TextAnalyzer.WHITESPACE_POLICY_STRICT

        source_node = None
        dest_node = None
        if node is not None:
            source_tag, dest_tag = (
                ("source", "dest") if self.current_file_type == FILE_TYPE_XML
                else ("original", "traduit")
            )
            # Match the processors' namespace/case-insensitive XML lookup.
            for child in node:
                tag = getattr(child, "tag", None)
                if not isinstance(tag, str):
                    continue
                local_tag = tag.rsplit("}", 1)[-1].rsplit(":", 1)[-1].lower()
                if local_tag == source_tag:
                    source_node = child
                elif local_tag == dest_tag:
                    dest_node = child

        stripped = str(source_text or "").strip()
        if node_has_child_elements(source_node) or node_has_child_elements(dest_node):
            return "document", TextAnalyzer.WHITESPACE_POLICY_STRICT
        if "\n" in str(source_text or "") or "\r" in str(source_text or ""):
            return "document", TextAnalyzer.WHITESPACE_POLICY_STRICT
        if len(stripped) > 280 or len(stripped.split()) > 40:
            return "document", TextAnalyzer.WHITESPACE_POLICY_STRICT
        if self.current_file_type == FILE_TYPE_XML and len(stripped) >= 5:
            quote_pairs = {'"': '"', "“": "”", "「": "」", "『": "』"}
            if (quote_pairs.get(stripped[0]) == stripped[-1]
                    and stripped[1:-1].rstrip().endswith((".", "!", "?", "。", "！", "？"))):
                return "dialogue", TextAnalyzer.WHITESPACE_POLICY_STRICT
        # A short exported string can be a name, label or description. Its
        # length alone supplies no evidence that somebody spoke it.
        return "generic", TextAnalyzer.WHITESPACE_POLICY_STRICT

    def _build_translation_context(self, row: int) -> dict:
        entry_id = ""
        id_item = self.trans_table.item(row, 0)
        if id_item is not None:
            entry_id = id_item.text()

        source_text = ""
        source_item = self.trans_table.item(row, 1)
        if source_item is not None:
            source_text = source_item.text()

        node = None
        dest_item = self.trans_table.item(row, 2)
        if dest_item is not None:
            node = dest_item.data(Qt.ItemDataRole.UserRole)

        entry_context = {}
        if self.current_file_type == FILE_TYPE_ESP_XML and node is not None:
            entry_context = self.esp_xml_processor.get_entry_context(node)
        elif self.current_file_type == FILE_TYPE_XML:
            entry_context = self._get_xtranslator_entry_context(node)
        text_kind, whitespace_policy = self._resolve_row_text_kind_and_whitespace_policy(
            source_text, node, entry_context,
        )

        context = {
            "entry_id": entry_id,
            "text_kind": text_kind,
            "whitespace_policy": whitespace_policy,
        }
        # Export order (even inside one record group) does not establish a
        # dialogue sequence. Only an explicitly supplied relationship may
        # provide previous_source; table neighbours are not such evidence.
        context.update(entry_context)
        if self.current_file_type == FILE_TYPE_MCM:
            context["domain"] = "mcm_ui"
            context["file_type"] = "mcm"
            key_upper = entry_id.upper()
            if "_TT_" in key_upper:
                context["entry_type"] = "tooltip"
            elif "HEADER" in key_upper or "PAGE" in key_upper:
                context["entry_type"] = "title"
            elif "FILTER" in key_upper or "OPTION" in key_upper or "CONFIRM" in key_upper:
                context["entry_type"] = "option"
            else:
                context["entry_type"] = "generic"
        return context

    def cache_rag_debug_info(self, original_text, debug_info):
        """缓存RAG调试信息以供可视化使用"""
        # P0-02: drop debug info produced for a previously loaded document.
        if self._is_stale_worker_result():
            return
        if original_text and debug_info:
            self.rag_debug_cache.put(original_text, debug_info)

    def stop_translation(self):
        # Immediately set flag to stop receiving results in the UI
        self.stop_receiving_results = True
        if self.worker:
            try:
                self.worker.stop()
            except Exception:
                pass
            # Interrupt in-flight HTTP so the worker exits promptly.
            try:
                self.translator.llm_client.close_clients()
            except Exception:
                pass
            self.log(i18n.t("msg_stopping"))
            self.trans_pause_btn.setEnabled(False)
            self.trans_resume_btn.setEnabled(False)

    def pause_translation(self):
        if self.worker and self.worker.isRunning():
            self.worker.pause()
            self.log(i18n.t("msg_task_paused"))
            self.trans_pause_btn.setEnabled(False)
            self.trans_resume_btn.setEnabled(True)

    def resume_translation(self):
        if self.worker and self.worker.isRunning():
            self.worker.resume()
            self.log(i18n.t("msg_task_resumed"))
            self.trans_pause_btn.setEnabled(True)
            self.trans_resume_btn.setEnabled(False)

    def on_translation_finished(self):
        translation_task_was_active = self._translation_task_active
        self._translation_task_active = False
        completion_state = self._determine_translation_task_completion_state()
        self.start_btn.setEnabled(True)
        self.trans_sel_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.trans_pause_btn.setEnabled(False)
        self.trans_resume_btn.setEnabled(False)
        self.update_translate_buttons_enabled()
        self._sync_translation_progress_bar()
        self.log(i18n.t("msg_task_finished"))

        if (
            self.current_file_type == "mcm"
            and self.trans_table.rowCount() > 0
            and not self.stop_receiving_results
            and bool(self.config_manager.get("general", "mcm_auto_export", True))
        ):
            try:
                output_path = self._save_mcm_with_configured_suffix()
                if output_path:
                    self.log(i18n.t("msg_mcm_auto_export_done").format(path=output_path))
            except Exception as e:
                self.log(i18n.t("msg_error_saving").format(error=e))

        # finished means run() already returned; delete directly without wait.
        if self.worker:
            try:
                self.worker.deleteLater()
            except Exception:
                pass
            self.worker = None

        if translation_task_was_active:
            self._play_task_completion_sound(completion_state)

    def add_term(self):
        if not _window_rag_ready(self):
            return
        source = self.term_source.text().strip()
        dest = self.term_dest.text().strip()
        if not (source and dest):
            QMessageBox.warning(self, i18n.t("title_error"), i18n.t("msg_empty_source_dest"))
            return

        add_btn = getattr(self, "add_term_btn", None)
        if add_btn is not None:
            add_btn.setEnabled(False)
        self.term_source.clear()
        self.term_dest.clear()
        worker = AddTermWorker(self.rag_engine, source, dest)
        self._add_term_worker = worker
        worker.completed.connect(self._on_add_term_finished)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def _on_add_term_finished(self, source: str, dest: str, error: str) -> None:
        add_btn = getattr(self, "add_term_btn", None)
        if add_btn is not None and self._ensure_rag_ready(notify=False) is not None:
            add_btn.setEnabled(True)
        self._invalidate_glossary_search_cache()
        try:
            self.refresh_term_list()
        except RAGNotReadyError:
            pass
        if error:
            self._mark_index_incomplete()
            message = i18n.t("msg_added_term_index_pending").format(
                source=source, error=error)
            self._show_status_hint(message)
            log_emit(self.log, self.config_manager, 'WARNING', message,
                     module='gui_main', func='_on_add_term_finished')
        else:
            self.log(i18n.t("msg_added_term").format(source=source, dest=dest))

    def _mark_index_incomplete(self) -> None:
        """Best-effort 'index is missing a term' marker after an embedding failure."""
        if self._ensure_rag_ready(notify=False) is None:
            return
        mark = getattr(self.rag_engine, "mark_index_incomplete", None)
        if callable(mark):
            try:
                mark()
                return
            except Exception:
                pass
        engine = self._ensure_rag_ready(notify=False)
        if engine is None:
            return
        store = getattr(engine, "_vector_store", None)
        if store is None:
            return
        try:
            save = getattr(store, "_save_index_metadata", None)
            if callable(save):
                save(complete=False, expected_term_count=max(1, len(engine.glossary)))
        except Exception:
            pass
        try:
            store.refresh_index_status()
        except Exception:
            pass

    def delete_selected_terms(self):
        if not _window_rag_ready(self):
            return
        selected_items = self.term_list.selectedItems()
        if not selected_items:
            return
        
        confirm = QMessageBox.question(self, i18n.t("title_confirm_delete"), 
                                     i18n.t("msg_confirm_delete_terms").format(count=len(selected_items)),
                                     QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        
        if confirm == QMessageBox.StandardButton.Yes:
            terms_to_delete = []
            for item in selected_items:
                # Format is "Term -> Translation"
                text = item.text()
                if " -> " in text:
                    term = text.split(" -> ")[0]
                    terms_to_delete.append(term)
            
            if terms_to_delete:
                self.rag_engine.delete_terms_batch(terms_to_delete)
                self._invalidate_glossary_search_cache()
                self.refresh_term_list()
                self.log(i18n.t("msg_deleted_terms").format(count=len(terms_to_delete)))

    def _schedule_glossary_search(self, _text: Optional[str] = None) -> None:
        """F-08: coalesce keystrokes; filtering runs 150ms after the last one."""
        timer = getattr(self, "_glossary_search_timer", None)
        if timer is None:
            self.refresh_term_list()
            return
        self.current_page = 1
        timer.start()

    def _run_glossary_search(self) -> None:
        self.refresh_term_list()

    def _invalidate_glossary_search_cache(self) -> None:
        self._glossary_search_cache = []
        self._glossary_search_cache_key = None
        self._glossary_revision = int(getattr(self, "_glossary_revision", 0)) + 1

    def _glossary_search_entries(self) -> list[tuple[str, str]]:
        """Return ``(display, lowercased_display)`` for every glossary term.

        The f-string + ``lower()`` pair used to be rebuilt for all terms on
        every keystroke (21ms per key at 100k terms); cache it until the
        glossary revision changes.
        """
        engine = self._ensure_rag_ready(notify=False)
        if engine is None:
            return []
        try:
            glossary = engine.glossary
        except Exception:
            return []
        key = (
            id(glossary),
            len(glossary),
            int(getattr(self, "_glossary_revision", 0)),
        )
        if self._glossary_search_cache_key == key:
            return self._glossary_search_cache
        entries: list[tuple[str, str]] = []
        for term, trans in list(glossary.items()):
            display = f"{term} -> {trans}"
            entries.append((display, display.lower()))
        self._glossary_search_cache = entries
        self._glossary_search_cache_key = key
        return entries

    def refresh_term_list(self):
        if self._ensure_rag_ready(notify=False) is None:
            # F-13: index still loading — show a hint instead of raising
            # RAGNotReadyError from the deferred engine proxy.
            if hasattr(self, "term_list"):
                self.term_list.clear()
            if hasattr(self, "page_label"):
                self.page_label.setText(i18n.t("msg_rag_index_initializing"))
            if hasattr(self, "prev_btn"):
                self.prev_btn.setEnabled(False)
            if hasattr(self, "next_btn"):
                self.next_btn.setEnabled(False)
            return

        filter_text = ""
        if hasattr(self, 'search_input'):
            filter_text = self.search_input.text().strip().lower()

        entries = self._glossary_search_entries()
        if filter_text:
            matched = [display for display, lowered in entries if filter_text in lowered]
            total_items = len(matched)
        else:
            matched = None
            total_items = len(entries)

        total_pages = (total_items + self.items_per_page - 1) // self.items_per_page
        if total_pages < 1: total_pages = 1

        if self.current_page > total_pages:
            self.current_page = total_pages
        if self.current_page < 1:
            self.current_page = 1

        start_idx = (self.current_page - 1) * self.items_per_page
        end_idx = start_idx + self.items_per_page
        if matched is not None:
            page_items = matched[start_idx:end_idx]
        else:
            page_items = [display for display, _lowered in entries[start_idx:end_idx]]

        self.term_list.clear()
        for item in page_items:
            self.term_list.addItem(item)

        self.page_label.setText(i18n.t("pagination_status").format(current=self.current_page, total=total_pages, count=total_items))
        self.prev_btn.setEnabled(self.current_page > 1)
        self.next_btn.setEnabled(self.current_page < total_pages)

    def prev_page(self):
        if self.current_page > 1:
            self.current_page -= 1
            self.refresh_term_list()

    def next_page(self):
        # We need to know total pages, so we might need to recalculate or store it.
        # Recalculating is safer to ensure sync with filter.
        # But refresh_term_list handles bounds checking, so we can just increment and call it.
        self.current_page += 1
        self.refresh_term_list()

    def rebuild_index(self):
        if not _window_rag_ready(self):
            return
        if self._glossary_task_active or (self.glossary_worker is not None and self.glossary_worker.isRunning()):
            log_emit(self.log, self.config_manager, 'WARNING',
                     i18n.t("msg_glossary_task_already_running"),
                     module='gui_main', func='rebuild_index')
            return
        self.log(i18n.t("msg_rebuild_started"))
        self.glossary_progress.setVisible(True)
        self.glossary_progress.setValue(0)

        self.pause_btn.setEnabled(True)
        self.resume_btn.setEnabled(False)
        if hasattr(self, "cancel_btn"):
            self.cancel_btn.setEnabled(True)
        
        num_threads = self.config_manager.get("threads", "vectorization", 8)
        # Clear stop/pause flags left over from a previous cancelled task.
        try:
            self.rag_engine.stop_flag = False
            self.rag_engine.pause_flag = False
        except Exception:
            pass
        self.glossary_worker = GlossaryWorker(self.rag_engine, 'rebuild', num_threads=num_threads)
        self.glossary_worker.log.connect(self.log)
        self.glossary_worker.progress.connect(self.glossary_progress.setValue)
        self.glossary_worker.finished.connect(self.on_glossary_task_finished)
        self._glossary_task_active = True
        self.glossary_worker.start()

    def import_csv(self):
        if not _window_rag_ready(self):
            return
        if self._glossary_task_active or (self.glossary_worker is not None and self.glossary_worker.isRunning()):
            log_emit(self.log, self.config_manager, 'WARNING',
                     i18n.t("msg_glossary_task_already_running"),
                     module='gui_main', func='import_csv')
            return
        fname, _ = QFileDialog.getOpenFileName(self, i18n.t("title_import_glossary"), self._dialog_dir(), i18n.t("filter_glossary_files"))
        if not fname:
            return
        self._remember_last_dir(fname)
        # F-09: parse/preview in a worker (20k rows used to freeze the UI for
        # ~28s); its parse result is reused for the real import below.
        self._start_import_preview(fname)

    def _start_import_preview(self, fname: str) -> None:
        self._import_preview_path = fname
        self._import_preview_worker = GlossaryWorker(
            self.rag_engine, 'import', data=fname, dry_run=True)
        worker = self._import_preview_worker
        worker.log.connect(self.log)
        worker.progress.connect(self.glossary_progress.setValue)
        worker.finished.connect(self._on_import_preview_finished)
        self.glossary_progress.setVisible(True)
        self.glossary_progress.setValue(0)
        self._glossary_task_active = True
        self._show_status_hint(i18n.t("msg_import_preview_parsing"))
        worker.start()

    def _on_import_preview_finished(self) -> None:
        worker = self._import_preview_worker
        self._import_preview_worker = None
        self._glossary_task_active = False
        self.glossary_progress.setVisible(False)
        self._show_status_hint("", timeout_ms=1)
        parsed = getattr(worker, "parsed_result", None)
        fname = getattr(worker, "data", "") or self._import_preview_path
        if worker is not None:
            try:
                worker.deleteLater()
            except Exception:
                pass
        if parsed is None:
            message = (
                getattr(worker, "completion_message", "")
                if worker is not None else ""
            ) or i18n.t("msg_glossary_task_failed")
            QMessageBox.critical(self, i18n.t("title_error"), message)
            return

        preview_text = getattr(worker, "preview_text", "") or ""
        confirm_text = i18n.t("msg_import_preview").format(
            imported=len(parsed.terms),
            deletes=len(parsed.deletes),
            invalid=parsed.invalid_rows,
            limited=parsed.limited_rows,
        ) + "\n" + preview_text
        if parsed.deletes:
            confirm_text += "\n" + i18n.t("msg_import_contains_deletes").format(count=len(parsed.deletes))
        confirm = QMessageBox.question(
            self, i18n.t("title_import_glossary"), confirm_text,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if confirm != QMessageBox.StandardButton.Yes:
            return
        confirm_deletes = bool(parsed.deletes)
        if parsed.deletes:
            second = QMessageBox.question(
                self, i18n.t("title_confirm_delete"),
                i18n.t("msg_confirm_import_deletes").format(count=len(parsed.deletes)),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if second != QMessageBox.StandardButton.Yes:
                return
        self._start_glossary_import(parsed, confirm_deletes, fname)

    def _start_glossary_import(self, parsed, confirm_deletes: bool, fname: str) -> None:
        self.log(i18n.t("msg_importing").format(path=fname))
        self.glossary_progress.setVisible(True)
        self.glossary_progress.setValue(0)

        self.pause_btn.setEnabled(True)
        self.resume_btn.setEnabled(False)
        if hasattr(self, "cancel_btn"):
            self.cancel_btn.setEnabled(True)

        num_threads = self.config_manager.get("threads", "vectorization", 8)
        # Clear stop/pause flags left over from a previous cancelled task.
        try:
            self.rag_engine.stop_flag = False
            self.rag_engine.pause_flag = False
        except Exception:
            pass
        self.glossary_worker = GlossaryWorker(
            self.rag_engine, 'import', data=fname, num_threads=num_threads,
            confirm_deletes=confirm_deletes, parsed=parsed,
        )
        self.glossary_worker.log.connect(self.log)
        self.glossary_worker.progress.connect(self.glossary_progress.setValue)
        self.glossary_worker.finished.connect(self.on_glossary_task_finished)
        self._glossary_task_active = True
        self.glossary_worker.start()

    def on_glossary_task_finished(self):
        glossary_task_was_active = self._glossary_task_active
        self._glossary_task_active = False
        completion_state = normalize_task_completion_state(
            getattr(self.glossary_worker, "completion_state", TASK_COMPLETION_STATE_SUCCESS)
        ) if self.glossary_worker is not None else TASK_COMPLETION_STATE_SUCCESS
        completion_message = (
            getattr(self.glossary_worker, "completion_message", "")
            if self.glossary_worker is not None else ""
        )
        self.glossary_progress.setVisible(False)
        self.pause_btn.setEnabled(False)
        self.resume_btn.setEnabled(False)
        if hasattr(self, "cancel_btn"):
            self.cancel_btn.setEnabled(False)
        self._invalidate_glossary_search_cache()
        self.refresh_term_list()
        if glossary_task_was_active:
            self._play_task_completion_sound(completion_state)

        # finished means run() already returned; delete directly without wait.
        if self.glossary_worker is not None:
            try:
                self.glossary_worker.deleteLater()
            except Exception:
                pass
            self.glossary_worker = None

        if completion_state == TASK_COMPLETION_STATE_FAILURE:
            QMessageBox.critical(
                self,
                i18n.t("title_error"),
                completion_message or i18n.t("msg_glossary_task_failed"),
            )
            return
        if completion_state == TASK_COMPLETION_STATE_WARNING:
            QMessageBox.warning(
                self,
                i18n.t("title_warning"),
                completion_message or i18n.t("msg_glossary_task_completed_with_warning"),
            )
            return
        QMessageBox.information(
            self,
            i18n.t("title_success"),
            completion_message or i18n.t("msg_operation_completed"),
        )

    def _is_valid_http_url(self, value: str) -> bool:
        from urllib.parse import urlparse

        parsed = urlparse(value)
        return parsed.scheme in {"http", "https"} and bool(parsed.netloc)

    def _validate_config_inputs(self) -> bool:
        url_fields = [
            (self.llm_base, i18n.t("group_llm_settings"), i18n.t("label_base_url")),
            (self.search_base, i18n.t("group_search_llm_settings"), i18n.t("label_search_base_url")),
            (self.search_fallback_base, i18n.t("group_search_fallback_llm_settings"), i18n.t("label_search_fallback_base_url")),
            (self.embed_base, i18n.t("group_embedding_settings"), i18n.t("label_base_url")),
        ]
        for widget, group_label, field_label in url_fields:
            value = widget.text().strip()
            if value and not self._is_valid_http_url(value):
                QMessageBox.warning(
                    self,
                    i18n.t("title_warning"),
                    i18n.t("msg_invalid_base_url").format(
                        group=group_label,
                        field=field_label.rstrip(":："),
                    ),
                )
                widget.setFocus()
                return False
        return True

    def reset_rag_advanced_settings(self):
        confirm = QMessageBox.question(
            self,
            i18n.t("title_confirm_reset_rag_advanced"),
            i18n.t("msg_confirm_reset_rag_advanced"),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if confirm != QMessageBox.StandardButton.Yes:
            return

        from src.config.schema import RAGConfig

        defaults = RAGConfig()
        self.rag_keyword_max_queries.setValue(defaults.keyword_max_queries)
        self.rag_keyword_task_decompose_enabled.setChecked(defaults.keyword_task_decompose_enabled)
        self.rag_keyword_task_keep_original.setChecked(defaults.keyword_task_keep_original)
        self.rag_short_term_max_chars.setValue(defaults.short_term_max_chars)
        self.rag_min_vector_score.setValue(defaults.min_vector_score)
        self.rag_keyword_weight_enabled.setChecked(defaults.keyword_weight_enabled)
        self.rag_keyword_weight_candidate_pool_size.setValue(defaults.keyword_weight_candidate_pool_size)
        self.rag_keyword_weight_keep_k.setValue(defaults.keyword_weight_keep_k)
        self.rag_keyword_weight_min_primary_hits.setValue(defaults.keyword_weight_min_primary_hits)
        self.rag_keyword_weight_exact_boost.setValue(defaults.keyword_weight_exact_boost)
        self.rag_keyword_weight_contains_boost.setValue(defaults.keyword_weight_contains_boost)
        self.rag_keyword_weight_token_boost.setValue(defaults.keyword_weight_token_boost)
        self.rag_keyword_weight_anchor_max_df.setValue(defaults.keyword_weight_anchor_max_df)
        self.rag_keyword_weight_anchor_boost.setValue(defaults.keyword_weight_anchor_boost)
        self.rag_glossary_context_max_chars.setValue(defaults.glossary_context_max_chars)
        self.rag_glossary_domain_filter_enabled.setChecked(defaults.glossary_domain_filter_enabled)
        self.rag_short_text_glossary_max_chars.setValue(defaults.short_text_glossary_max_chars)
        self.rag_format_extra_retries.setValue(defaults.format_extra_retries)
        self.rag_latin_ratio_threshold.setValue(defaults.latin_ratio_threshold)
        QMessageBox.information(
            self,
            i18n.t("title_info"),
            i18n.t("msg_rag_advanced_reset_done"),
        )

    def save_config(self):
        if not self._validate_config_inputs():
            return

        def _embedding_snapshot(base_url: object, model: object, dimensions: object) -> dict[str, object]:
            if isinstance(dimensions, (int, float, str)):
                normalized_dimensions = max(0, int(dimensions))
            else:
                normalized_dimensions = 0
            return {
                "base_url": str(base_url or "").strip().rstrip("/"),
                "model": str(model or "").strip(),
                "dimensions": normalized_dimensions,
            }

        previous_language = self.config_manager.get("general", "language", "auto")
        if self._ensure_rag_ready(notify=False) is not None:
            previous_embedding_fingerprint = self.rag_engine.get_embedding_fingerprint()
        else:
            # F-13: settings can be saved before the deferred index is built; the
            # engine reads the same values from config, so snapshot them here.
            previous_embedding_fingerprint = _embedding_snapshot(
                self.config_manager.get("embedding", "base_url", ""),
                self.config_manager.get("embedding", "model", ""),
                self.config_manager.get("embedding", "dimensions", 1536),
            )
        next_embedding_fingerprint = _embedding_snapshot(
            self.embed_base.text().strip(),
            self.embed_model.text().strip(),
            self.embed_dim.value(),
        )
        selected_language = self.language_combo.currentData()
        selected_color_mode = self._normalize_color_mode(
            self.color_mode_combo.currentData() if hasattr(self, "color_mode_combo") else self.COLOR_MODE_AUTO
        )
        source_lang = self.source_language_combo.currentData() if hasattr(self, "source_language_combo") else "auto"
        mcm_suffix = self.mcm_suffix_combo.currentData() if hasattr(self, "mcm_suffix_combo") else "source"
        mcm_auto_export = bool(
            self.mcm_auto_export_checkbox.isChecked()
        ) if hasattr(self, "mcm_auto_export_checkbox") else True
        task_completion_sound_enabled = bool(
            self.task_completion_sound_checkbox.isChecked()
        ) if hasattr(self, "task_completion_sound_checkbox") else False

        # Batch update to avoid repeated save() calls.
        self.config_manager.set_many({
            "llm": {
                "base_url": self.llm_base.text().strip(),
                "api_key": self.llm_key.text().strip(),
                "model": self.llm_model.text().strip(),
                "api_mode": self.llm_api_mode.currentData(),
            },
            "llm_search": {
                "base_url": self.search_base.text().strip(),
                "api_key": self.search_key.text().strip(),
                "model": self.search_model.text().strip(),
                "api_mode": self.search_api_mode.currentData(),
            },
            "llm_search_fallback": {
                "base_url": self.search_fallback_base.text().strip(),
                "api_key": self.search_fallback_key.text().strip(),
                "model": self.search_fallback_model.text().strip(),
                "api_mode": self.search_fallback_api_mode.currentData(),
            },
            "embedding": {
                "base_url": self.embed_base.text().strip(),
                "api_key": self.embed_key.text().strip(),
                "model": self.embed_model.text().strip(),
                "dimensions": self.embed_dim.value(),
            },
            "threads": {
                "translation": self.trans_threads.value(),
                "vectorization": self.vec_threads.value(),
            },
            "rag": {
                "similarity_threshold": self.rag_threshold.value(),
                "short_term_max_results": self.rag_short_max_results.value(),
                "long_term_max_results": self.rag_long_max_results.value(),
                "short_term_max_chars": self.rag_short_term_max_chars.value(),
                "keyword_max_queries": self.rag_keyword_max_queries.value(),
                "keyword_task_decompose_enabled": bool(self.rag_keyword_task_decompose_enabled.isChecked()),
                "keyword_task_keep_original": bool(self.rag_keyword_task_keep_original.isChecked()),
                "min_vector_score": self.rag_min_vector_score.value(),
                "keyword_weight_enabled": bool(self.rag_keyword_weight_enabled.isChecked()),
                "keyword_weight_candidate_pool_size": self.rag_keyword_weight_candidate_pool_size.value(),
                "keyword_weight_keep_k": self.rag_keyword_weight_keep_k.value(),
                "keyword_weight_min_primary_hits": self.rag_keyword_weight_min_primary_hits.value(),
                "keyword_weight_exact_boost": self.rag_keyword_weight_exact_boost.value(),
                "keyword_weight_contains_boost": self.rag_keyword_weight_contains_boost.value(),
                "keyword_weight_token_boost": self.rag_keyword_weight_token_boost.value(),
                "keyword_weight_anchor_max_df": self.rag_keyword_weight_anchor_max_df.value(),
                "keyword_weight_anchor_boost": self.rag_keyword_weight_anchor_boost.value(),
                "glossary_context_max_chars": self.rag_glossary_context_max_chars.value(),
                "glossary_domain_filter_enabled": bool(self.rag_glossary_domain_filter_enabled.isChecked()),
                "short_text_glossary_max_chars": self.rag_short_text_glossary_max_chars.value(),
                "format_extra_retries": self.rag_format_extra_retries.value(),
                "latin_ratio_threshold": self.rag_latin_ratio_threshold.value(),
            },
            "general": {
                "log_level": self.log_level_combo.currentText(),
                # Prompt style determines which system prompt is used (default vs nsfw)
                "prompt_style": self.prompt_style_combo.currentText(),
                "language": selected_language,
                "color_mode": selected_color_mode,
                "source_language": source_lang,
                "mcm_output_language_suffix": mcm_suffix,
                "mcm_auto_export": mcm_auto_export,
                "task_completion_sound_enabled": task_completion_sound_enabled,
                "prompt_cache_warmup_enabled": bool(self.prompt_cache_warmup_enabled.isChecked()),
                "short_text_batch_enabled": bool(self.short_text_batch_enabled.isChecked()),
                "short_text_batch_max_chars": self.short_text_batch_max_chars.value(),
                "short_text_batch_size": self.short_text_batch_size.value(),
            },
        }, save=False)

        def _param_widget_value(widget):
            if isinstance(widget, QComboBox):
                return widget.currentData()
            return widget.value()

        removed_param_keys = {
            "frequency_penalty", "presence_penalty", "max_tokens",
            "reasoning_budget_tokens",
        }

        params = self.config_manager.config.setdefault("llm", {}).setdefault("parameters", {})
        for name, (checkbox, widget) in self.model_param_controls.items():
            params[name] = _param_widget_value(widget) if checkbox.isChecked() else None
        params["reasoning_protocol"] = params.get("reasoning_protocol") or "auto"
        params.update(parameters_for_reasoning_mode(
            params, self.llm_reasoning_mode.currentData()
        ))
        for name in removed_param_keys:
            params.pop(name, None)
            
        search_params = self.config_manager.config.setdefault("llm_search", {}).setdefault("parameters", {})
        for name, (checkbox, widget) in self.search_param_controls.items():
            search_params[name] = _param_widget_value(widget) if checkbox.isChecked() else None
        search_params["reasoning_protocol"] = search_params.get("reasoning_protocol") or "auto"
        search_params.update(parameters_for_reasoning_mode(
            search_params, self.search_reasoning_mode.currentData()
        ))
        for name in removed_param_keys:
            search_params.pop(name, None)

        search_fallback_params = self.config_manager.config.setdefault(
            "llm_search_fallback", {}
        ).setdefault("parameters", {})
        for name, (checkbox, widget) in self.search_fallback_param_controls.items():
            search_fallback_params[name] = _param_widget_value(widget) if checkbox.isChecked() else None
        search_fallback_params["reasoning_protocol"] = (
            search_fallback_params.get("reasoning_protocol") or "auto"
        )
        search_fallback_params.update(parameters_for_reasoning_mode(
            search_fallback_params, self.search_fallback_reasoning_mode.currentData()
        ))
        for name in removed_param_keys:
            search_fallback_params.pop(name, None)
        
        if not self.config_manager.save_config():
            QMessageBox.critical(
                self, i18n.t("title_error"), i18n.t("msg_config_save_failed"))
            return
        self.llm_client.reload_config()
        self.rag_debug_cache.clear()
        embedding_changed = previous_embedding_fingerprint != next_embedding_fingerprint
        if embedding_changed and self._ensure_rag_ready(notify=False) is not None:
            self.rag_engine.reload_embedding_runtime(clear_embedding_cache=True)
        self._apply_color_mode(selected_color_mode)
        self._apply_dynamic_styles()

        # Reload language for future UI text (most controls update on restart)
        i18n.load_language(selected_language)
        self.setWindowTitle(i18n.t("window_title"))

        message = i18n.t("msg_config_saved_reloaded")
        if embedding_changed:
            self.log(i18n.t("msg_embedding_config_changed_rebuild_required"))
            message += "\n" + i18n.t("msg_embedding_config_changed_rebuild_required")
        if selected_language != previous_language:
            message += "\n" + i18n.t("msg_restart_for_language")
        QMessageBox.information(self, i18n.t("title_success"), message)

    def pause_glossary_task(self):
        if self.glossary_worker and self.glossary_worker.isRunning():
            self.glossary_worker.pause()
            self.pause_btn.setEnabled(False)
            self.resume_btn.setEnabled(True)

    def resume_glossary_task(self):
        if self.glossary_worker and self.glossary_worker.isRunning():
            self.glossary_worker.resume()
            self.pause_btn.setEnabled(True)
            self.resume_btn.setEnabled(False)

    def cancel_glossary_task(self):
        if self.glossary_worker and self.glossary_worker.isRunning():
            try:
                self.glossary_worker.stop()
            except Exception:
                pass
            try:
                self.llm_client.close_clients()
            except Exception:
                pass
            log_emit(self.log, self.config_manager, 'INFO',
                     i18n.t("msg_task_cancelled"),
                     module='gui_main', func='cancel_glossary_task')
            if hasattr(self, "cancel_btn"):
                self.cancel_btn.setEnabled(False)

    def translate_selected(self):
        if self._translation_table_loading() or not _window_rag_ready(self):
            return
        # Bug #5: Prevent concurrent translation tasks
        if self._translation_task_active:
            log_emit(self.log, self.config_manager, 'WARNING',
                     i18n.t("msg_translation_already_in_progress") if hasattr(i18n, 't') else "Translation already in progress",
                     module='gui_main', func='translate_selected')
            return

        selected_rows = self.trans_table.selected_visible_rows()
        if not selected_rows:
            QMessageBox.warning(self, i18n.t("title_warning"), i18n.t("msg_no_items_selected"))
            return

        items_to_process = []
        for row in selected_rows:
            source_item = self.trans_table.item(row, 1)
            if source_item is not None:
                source = source_item.text()
                if source.strip():
                    items_to_process.append((row, source, self._build_translation_context(row)))
        if not items_to_process:
            self.log(i18n.t("msg_nothing_to_translate"))
            return

        # Check vector index fingerprint before starting
        if not self._check_index_fingerprint_before_translate():
            return

        self.start_btn.setEnabled(False)
        self.trans_sel_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.trans_pause_btn.setEnabled(True)
        self.trans_resume_btn.setEnabled(False)
        self.stop_receiving_results = False  # Reset flag when starting new translation
        self.progress_bar.setValue(0)
        self._sync_translation_progress_bar()
        self.log(i18n.t("msg_starting_selected_translation").format(count=len(items_to_process)))

        num_threads = self.config_manager.get("threads", "translation", 8)
        self.translator.llm_client.reload_config()  # Reinitialize HTTP clients in case they were closed
        self.worker = Worker(items_to_process, self.translator, num_threads)
        # P0-02: results are only accepted while this document generation is current.
        self.worker.doc_epoch = getattr(self, "_doc_epoch", 0)
        self._active_worker_epoch = self.worker.doc_epoch
        self.worker.log.connect(self.log)
        self.worker.progress.connect(self._handle_translation_progress)
        self.worker.group_row_results = True
        self.worker.group_result_ready.connect(self.update_table_rows)
        self.worker.result_ready.connect(self.update_table_row)
        self.worker.row_failed.connect(self.update_table_row_failed)
        self.worker.rag_debug_ready.connect(self.cache_rag_debug_info)
        self.worker.finished.connect(self.on_translation_finished)
        self._translation_task_active = True
        self.worker.start()

    def clear_all_translations(self):
        if self._translation_table_loading():
            return
        # Bug #18: Prevent clearing while translation is running
        if self._translation_task_active:
            log_emit(self.log, self.config_manager, 'WARNING',
                     "Cannot clear translations while translation is in progress",
                     module='gui_main', func='clear_all_translations')
            return

        # Confirm with user
        if self.trans_table.rowCount() == 0:
            QMessageBox.information(self, i18n.t("title_info"), i18n.t("msg_no_translations_to_clear"))
            return

        confirm = QMessageBox.question(self, i18n.t("title_confirm_clear_all"), i18n.t("msg_confirm_clear_all"),
                           QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        if confirm != QMessageBox.StandardButton.Yes:
            return

        self.trans_table.blockSignals(True)
        self._set_status_summary_refresh_suspended(True)
        try:
            for row in range(self.trans_table.rowCount()):
                dest_item = self.trans_table.item(row, 2)
                if dest_item is None:
                    dest_item = QTableWidgetItem("")
                    self.trans_table.setItem(row, 2, dest_item)
                else:
                    dest_item.setText("")
                self._set_row_status(row, self.ROW_STATUS_UNTRANSLATED)
                # Update current file node
                node = dest_item.data(Qt.ItemDataRole.UserRole)
                if node is not None:
                    try:
                        self.current_processor.update_dest(node, "", overwrite=True)
                    except Exception as e:
                        self.log(f"Error clearing translation for row {row}: {e}")
        finally:
            self.trans_table.blockSignals(False)
            self._set_status_summary_refresh_suspended(False)
        self._apply_status_filter()
        self._clear_translation_caches()
        self.log(i18n.t("msg_cleared_all_translations"))

    def clear_selected_translations(self):
        if self._translation_table_loading():
            return
        # Bug #18: Prevent clearing while translation is running
        if self._translation_task_active:
            log_emit(self.log, self.config_manager, 'WARNING',
                     "Cannot clear translations while translation is in progress",
                     module='gui_main', func='clear_selected_translations')
            return

        selected_rows = self.trans_table.selected_visible_rows()
        if not selected_rows:
            QMessageBox.information(self, i18n.t("title_info"), i18n.t("msg_no_items_selected"))
            return

        confirm = QMessageBox.question(self, i18n.t("title_confirm_clear_selected"),
                                       i18n.t("msg_confirm_clear_selected").format(count=len(selected_rows)),
                                       QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        if confirm != QMessageBox.StandardButton.Yes:
            return

        selected_source_texts = set()
        for row in selected_rows:
            source_item = self.trans_table.item(row, 1)
            if source_item and source_item.text():
                selected_source_texts.add(source_item.text())

        self.trans_table.blockSignals(True)
        for row in selected_rows:
            dest_item = self.trans_table.item(row, 2)
            if dest_item:
                dest_item.setText("")
                self._set_row_status(row, self.ROW_STATUS_UNTRANSLATED)
                node = dest_item.data(Qt.ItemDataRole.UserRole)
                if node is not None:
                    self.current_processor.update_dest(node, "", overwrite=True)
        self.trans_table.blockSignals(False)
        self.update_translate_buttons_enabled()
        self._clear_translation_caches(selected_source_texts)
        log_emit(
            self.log,
            self.config_manager,
            'INFO',
            i18n.t("msg_cleared_selected_translations").format(count=len(selected_rows)),
            module='gui_main',
            func='clear_selected_translations'
        )

    def _clear_translation_caches(self, selected_sources: Optional[set[str]] = None) -> None:
        try:
            self.translator.clear_translation_cache(selected_sources=selected_sources)
        except Exception as e:
            self.log(f"Error clearing translation cache: {e}")

        if selected_sources is None:
            self.rag_debug_cache.clear()
            return

        for source in selected_sources:
            self.rag_debug_cache.invalidate(source)

    def visualize_rag_process(self):
        """可视化显示选中行的RAG处理过程"""
        if not _window_rag_ready(self):
            return
        selected_rows = self.trans_table.selected_visible_rows(limit=2)
        
        if len(selected_rows) != 1:
            QMessageBox.warning(self, i18n.t("title_error"), i18n.t("msg_no_row_selected"))
            return
        
        row = selected_rows[0]
        source_item = self.trans_table.item(row, 1)
        dest_item = self.trans_table.item(row, 2)
        
        if not source_item or not source_item.text():
            QMessageBox.warning(self, i18n.t("title_error"), i18n.t("msg_no_row_selected"))
            return
        
        if not dest_item or not dest_item.text():
            QMessageBox.warning(self, i18n.t("title_error"), i18n.t("msg_row_not_translated"))
            return
        
        original_text = source_item.text()
        translated_text = dest_item.text()
        
        # Get cached RAG debug info if available
        cached_debug_info = self.rag_debug_cache.get(original_text)
        
        # 显示RAG可视化对话框
        dialog = RAGVisualizationDialog(
            self, original_text, translated_text, self.translator,
            cached_debug_info, context_hint=self._build_translation_context(row))
        dialog.exec()
