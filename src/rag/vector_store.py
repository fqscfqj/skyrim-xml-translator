"""Vector index management: load, save, add, delete, similarity search."""

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
import json
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
from threading import Condition, RLock
from typing import Optional, Callable, Any, Iterator

import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed

from src.logging_helper import emit as log_emit


@dataclass
class VectorIndexStatus:
    is_ready: bool
    is_stale: bool
    reason: str
    detail: str = ""
    current_fingerprint: dict[str, Any] = field(default_factory=dict)
    stored_fingerprint: dict[str, Any] = field(default_factory=dict)
    term_count: int = 0
    vector_count: int = 0
    # R-26: True when the terms file could not be accepted verbatim (empty or
    # non-string entries).  Such indexes are refused, never silently truncated.
    terms_mismatch: bool = False


@dataclass
class VectorIndexBuildResult:
    mode: str
    reason: str
    total_terms: int
    processed_terms: int
    successful_terms: int
    failed_terms: int
    final_term_count: int
    stale_reason_before: str = ""
    force_full: bool = False
    # False when the build stopped/failed before covering the whole glossary.
    completed: bool = True

    @property
    def completed_with_warning(self) -> bool:
        return self.failed_terms > 0 or self.reason == "no_terms"


class VectorStore:
    _NORMALIZATION_VERSION = 1
    _NORMALIZATION_ATOL = 1e-4
    _NORMALIZE_TERM_RE = re.compile(r"[^0-9a-zA-Z\u4e00-\u9fff]+")
    _WHITESPACE_RE = re.compile(r"\s+")

    def __init__(self, vector_path: str, terms_path: str, embed_dim: int,
                 config_manager=None):
        self.vector_path = vector_path
        self.terms_path = terms_path
        self.meta_path = self._derive_meta_path(vector_path)
        self.embed_dim = self._coerce_dimension(embed_dim)
        self.config = config_manager
        self.vectors: Optional[np.ndarray] = None
        self.terms: list[str] = []
        self._normalized_terms: list[str] = []
        self._token_to_indices: dict[str, list[int]] = {}
        self._trigram_to_indices: dict[str, set[int]] = {}
        self._lexical_index_dirty = False
        self._index_metadata: dict[str, Any] = {}
        self._normalization_lock = RLock()
        self._vectors_are_normalized: Optional[bool] = None
        self._index_status = VectorIndexStatus(
            is_ready=False,
            is_stale=False,
            reason="empty",
            current_fingerprint=self.current_embedding_fingerprint(),
            stored_fingerprint={},
        )

        # Flags for GUI pause/stop control
        self.stop_flag: bool = False
        self.pause_flag: bool = False

        # Reader/writer synchronization for the mmap-backed vector matrix (P0-06).
        # ``search_cosine_full`` holds a short reader slot while dereferencing
        # ``self.vectors``; every mutation that closes or replaces that buffer
        # waits for active readers to drain first, so a mmap can never be closed
        # underneath a running matmul (that used to segfault the process).
        self._vector_cond = Condition(RLock())
        self._active_readers = 0
        self._pending_writers = 0
        self._mutation_lock = RLock()
        # R-29: serializes metadata read-modify-write cycles (normalization
        # detection used to race the rebuild/status writers).
        self._metadata_lock = RLock()
        # R-29: guards the lexical inverted indexes; readers snapshot references
        # under the lock so an append can never mutate a set during iteration.
        self._lexical_lock = RLock()
        # R-23/R-24: preallocated writable row buffer.  ``self.vectors`` is a
        # view of its first N rows; appending never reallocates the whole matrix.
        self._vector_buffer: Optional[np.ndarray] = None
        self._checkpoint_stats = {"count": 0, "rows": 0, "bytes": 0}
        # R-26: set when the on-disk terms list had to be rejected.
        self._terms_mismatch = False

        # Lazy glossary-hash providers, registered by RAGEngine (R-21). The key
        # hash only covers the glossary key set so translation-only edits do not
        # invalidate a perfectly good vector index.
        self._glossary_hash_provider: Optional[Callable[[], str]] = None
        self._glossary_content_hash_provider: Optional[Callable[[], str]] = None
        self._glossary_expected_count_provider: Optional[Callable[[], int]] = None

        # Full-rebuild bookkeeping (P0-08).
        self._rebuild_active = False
        self._rebuild_expected_terms = 0

        self.load()

    # --- Load / Save ---

    @staticmethod
    def _derive_meta_path(vector_path: str) -> str:
        root, _ext = os.path.splitext(vector_path)
        return f"{root}.meta.json"

    @staticmethod
    def _coerce_dimension(value: Any) -> int:
        try:
            iv = int(value)
        except Exception:
            return 1536
        if iv < 1:
            return 1536
        return iv

    @staticmethod
    def _clamp_threads(value: Any) -> int:
        try:
            iv = int(value)
        except Exception:
            return 1
        if iv < 1:
            return 1
        if iv > 32:
            return 32
        return iv

    @staticmethod
    def _embed_task(term: str, embed_fn: Callable) -> tuple[str, Optional[list[float]], Optional[str]]:
        try:
            vec = embed_fn(term)
            return term, vec, None
        except Exception as e:
            return term, None, str(e)

    @staticmethod
    def _normalize_base_url(value: Any) -> str:
        return str(value or "").strip().rstrip("/")

    @classmethod
    def _normalize_embedding_fingerprint(cls, value: Any) -> dict[str, Any]:
        if not isinstance(value, dict):
            value = {}
        return {
            "base_url": cls._normalize_base_url(value.get("base_url")),
            "model": str(value.get("model") or "").strip(),
            "dimensions": cls._coerce_dimension(value.get("dimensions")),
        }

    def current_embedding_fingerprint(self) -> dict[str, Any]:
        base_url = ""
        model = ""
        if self.config is not None:
            try:
                base_url = self.config.get("embedding", "base_url", "")
            except Exception:
                base_url = ""
            try:
                model = self.config.get("embedding", "model", "")
            except Exception:
                model = ""
        return {
            "base_url": self._normalize_base_url(base_url),
            "model": str(model or "").strip(),
            "dimensions": self._coerce_dimension(self.embed_dim),
        }

    def get_index_status(self) -> VectorIndexStatus:
        return self._index_status

    # --- Reader/writer guard for the mmap-backed vector matrix (P0-06) ---

    @contextmanager
    def _vector_read_guard(self) -> Iterator[Optional[np.ndarray]]:
        """Hold a reader slot for the current vector array.

        Yields the array snapshot (or ``None`` when no index is loaded). Writers
        wait for the slot to be released before closing/replacing the mmap, so
        the body of the ``with`` block may dereference the buffer freely.
        """
        vectors: Optional[np.ndarray] = None
        with self._vector_cond:
            while self._pending_writers > 0:
                self._vector_cond.wait()
            vectors = self.vectors
            if vectors is not None:
                self._active_readers += 1
        if vectors is None:
            yield None
            return
        try:
            yield vectors
        finally:
            with self._vector_cond:
                self._active_readers -= 1
                if self._active_readers == 0:
                    self._vector_cond.notify_all()

    @contextmanager
    def _vector_write_guard(self) -> Iterator[None]:
        """Block new readers and wait until active ones drain.

        Held while the mmap is closed or the array reference is replaced. New
        readers block for the whole critical section, so no search thread can
        observe a half-swapped state. Never nest this inside a read guard from
        the same thread (that would self-deadlock).
        """
        with self._mutation_lock:
            with self._vector_cond:
                self._pending_writers += 1
                try:
                    while self._active_readers > 0:
                        self._vector_cond.wait()
                except BaseException:
                    self._pending_writers -= 1
                    self._vector_cond.notify_all()
                    raise
            try:
                yield
            finally:
                with self._vector_cond:
                    self._pending_writers -= 1
                    if self._pending_writers == 0:
                        self._vector_cond.notify_all()

    def _close_mmap_locked(self) -> None:
        vectors = self.vectors
        self.vectors = None
        if vectors is None:
            return
        try:
            mmap_obj = getattr(vectors, "_mmap", None)
            close_fn = getattr(mmap_obj, "close", None)
            if not callable(close_fn):
                close_fn = getattr(vectors, "close", None)
            if callable(close_fn):
                close_fn()
        except Exception:
            pass

    def _close_mmap(self) -> None:
        """Close the memory-mapped vector array once readers have drained."""
        with self._vector_write_guard():
            self._close_mmap_locked()

    def _set_vectors(self, new_vectors: Optional[np.ndarray]) -> None:
        """Atomically replace the vector matrix, closing the previous mmap."""
        with self._vector_write_guard():
            self._close_mmap_locked()
            self.vectors = new_vectors
            buffer = self._vector_buffer
            if buffer is not None and (
                new_vectors is None or getattr(new_vectors, "base", None) is not buffer
            ):
                # The new matrix is not a view of the writable row buffer.
                self._vector_buffer = None

    # --- Preallocated row buffer (R-23/R-24) ---

    @staticmethod
    def _grow_capacity(current: int, required: int) -> int:
        """Growth policy: 1.5x the current capacity, never below ``required``."""
        required = max(0, int(required))
        current = max(0, int(current))
        grown = int(current * 1.5) + 1
        return max(required, grown)

    def _ensure_vector_capacity_locked(self, required: int) -> None:
        """Make sure the writable buffer can hold ``required`` rows.

        Caller must hold the vector write guard.  The buffer grows geometrically
        (1.5x) so an N-row build performs O(log N) reallocations instead of the
        two full ``vstack`` copies per batch the old code paid.
        """
        required = max(0, int(required))
        if required <= 0:
            return
        dimensions = int(self.embed_dim)
        current = self.vectors
        try:
            current_rows = int(current.shape[0]) if current is not None and int(current.ndim) == 2 else 0
        except Exception:
            current_rows = 0
        buffer = self._vector_buffer
        buffer_is_current = (
            buffer is not None
            and (current is None or getattr(current, "base", None) is buffer)
        )
        if (
            buffer_is_current
            and int(getattr(buffer, "ndim", 0)) == 2
            and int(buffer.shape[1]) == dimensions
            and int(buffer.shape[0]) >= required
        ):
            return
        old_rows = int(buffer.shape[0]) if buffer is not None else current_rows
        target_rows = self._grow_capacity(old_rows, required)
        new_buffer = np.empty((target_rows, dimensions), dtype=np.float32)
        if current is not None and current_rows:
            new_buffer[:current_rows] = np.asarray(current, dtype=np.float32)
        # The old matrix may be an mmap; close it while readers are drained.
        self._close_mmap_locked()
        self._vector_buffer = new_buffer
        self.vectors = new_buffer[:current_rows] if current_rows else None

    def _ensure_vector_capacity(self, required: int) -> None:
        """Public entry point: ensure the row buffer holds ``required`` rows."""
        with self._vector_write_guard():
            self._ensure_vector_capacity_locked(required)

    def _append_vectors_preallocated(self, rows: np.ndarray) -> int:
        """Append rows into the preallocated buffer; return the new row count."""
        rows = np.asarray(rows, dtype=np.float32)
        if rows.ndim == 1:
            rows = rows.reshape(1, -1)
        if rows.ndim != 2 or rows.shape[0] == 0:
            return len(self.terms)
        new_rows = int(rows.shape[0])
        with self._vector_write_guard():
            current = self.vectors
            if current is not None and int(current.shape[1]) != int(rows.shape[1]):
                raise RuntimeError(
                    "Refusing to append vectors with a different dimension: "
                    f"{rows.shape[1]} != {current.shape[1]}"
                )
            current_rows = int(current.shape[0]) if current is not None else 0
            required = current_rows + new_rows
            self._ensure_vector_capacity_locked(required)
            buffer = self._vector_buffer
            if buffer is None or int(buffer.shape[1]) != int(rows.shape[1]):
                raise RuntimeError("Vector buffer unavailable after capacity growth")
            buffer[current_rows:required] = rows
            self.vectors = buffer[:required]
            self._vectors_are_normalized = True
            return required

    def get_checkpoint_stats(self) -> dict[str, int]:
        """Diagnostics: how much full-index writing the build performed (R-23)."""
        return dict(self._checkpoint_stats)

    def _record_checkpoint(self) -> None:
        try:
            rows = int(self.vectors.shape[0]) if self.vectors is not None else 0
            dims = int(self.vectors.shape[1]) if self.vectors is not None else 0
        except Exception:
            rows, dims = 0, 0
        self._checkpoint_stats["count"] += 1
        self._checkpoint_stats["rows"] += rows
        self._checkpoint_stats["bytes"] += rows * dims * 4


    def set_glossary_hash_provider(self, key_hash_provider=None,
                                   content_hash_provider=None,
                                   expected_count_provider=None) -> None:
        """Register lazy glossary-hash callables and re-evaluate the status (R-21)."""
        self._glossary_hash_provider = key_hash_provider
        self._glossary_content_hash_provider = content_hash_provider
        self._glossary_expected_count_provider = expected_count_provider
        try:
            self._refresh_index_status()
        except Exception:
            pass

    def refresh_index_status(self) -> None:
        """Re-evaluate the cached status (cheap; used after external glossary edits)."""
        self._refresh_index_status()

    def _current_glossary_expected_count(self) -> int:
        provider = self._glossary_expected_count_provider
        if not callable(provider):
            return 0
        try:
            return max(0, int(provider() or 0))
        except Exception:
            return 0

    def _current_glossary_keys_hash(self) -> str:
        provider = self._glossary_hash_provider
        if not callable(provider):
            return ""
        try:
            return str(provider() or "")
        except Exception:
            return ""

    def _current_glossary_content_hash(self) -> str:
        provider = self._glossary_content_hash_provider
        if not callable(provider):
            return ""
        try:
            return str(provider() or "")
        except Exception:
            return ""

    def _assert_vector_term_consistency(self) -> None:
        """Refuse to persist a desynchronized terms/vectors pair (P0-07)."""
        if self.vectors is None:
            return
        try:
            rows = int(self.vectors.shape[0]) if int(getattr(self.vectors, "ndim", 0)) == 2 else -1
        except Exception:
            rows = -1
        if rows != len(self.terms):
            raise RuntimeError(
                "Refusing to write an inconsistent vector index: "
                f"{rows} vector rows vs {len(self.terms)} terms. Full rebuild required."
            )

    @staticmethod
    def _replace_with_retry(src: str, dst: str, attempts: int = 3) -> None:
        """os.replace with a short retry on Windows sharing violations (R-28)."""
        last_error: Optional[BaseException] = None
        for attempt in range(attempts):
            try:
                os.replace(src, dst)
                return
            except OSError as e:
                last_error = e
                retryable = (
                    getattr(e, "winerror", None) in (5, 32)
                    or isinstance(e, PermissionError)
                )
                if not retryable or attempt + 1 >= attempts:
                    raise
                time.sleep(0.05 * (attempt + 1))
        if last_error is not None:  # pragma: no cover - defensive
            raise last_error

    def _load_index_metadata(self) -> dict[str, Any]:
        if not os.path.exists(self.meta_path):
            return {}
        try:
            with open(self.meta_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
        except Exception as e:
            log_emit(None, self.config, "WARNING",
                     f"Failed to load vector index metadata: {e}",
                     exc=e, module="vector_store", func="_load_index_metadata")
        return {}

    def _delete_index_metadata(self) -> None:
        if os.path.exists(self.meta_path):
            try:
                os.remove(self.meta_path)
            except Exception:
                pass
        self._index_metadata = {}

    def _save_index_metadata(self, embedding_fingerprint: Optional[dict[str, Any]] = None,
                               extra: Optional[dict[str, Any]] = None,
                               glossary_hash: Optional[str] = None,
                               complete: Optional[bool] = None,
                               expected_term_count: Optional[int] = None) -> None:
        """Serialize metadata under a store-level RLock (R-29 read-modify-write)."""
        with self._metadata_lock:
            self._save_index_metadata_locked(
                embedding_fingerprint=embedding_fingerprint,
                extra=extra,
                glossary_hash=glossary_hash,
                complete=complete,
                expected_term_count=expected_term_count,
            )

    def _save_index_metadata_locked(self, embedding_fingerprint: Optional[dict[str, Any]] = None,
                               extra: Optional[dict[str, Any]] = None,
                               glossary_hash: Optional[str] = None,
                               complete: Optional[bool] = None,
                               expected_term_count: Optional[int] = None) -> None:
        parent = os.path.dirname(self.meta_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        fingerprint = self._normalize_embedding_fingerprint(
            embedding_fingerprint or self.current_embedding_fingerprint()
        )
        try:
            from src.rag.glossary_import import IMPORT_FORMAT_VERSION, IMPORT_FORMAT_VERSION_STR
        except Exception:
            IMPORT_FORMAT_VERSION, IMPORT_FORMAT_VERSION_STR = 1, "glossary_import_v1"
        # glossary_hash is caller-provided (engine passes glossary fingerprint).
        resolved_hash = str(glossary_hash or "").strip()
        if not resolved_hash:
            try:
                get_fp = getattr(self.config, "get_glossary_fingerprint", None) if self.config is not None else None
                if callable(get_fp):
                    resolved_hash = str(get_fp() or "")
            except Exception:
                resolved_hash = ""
        if not resolved_hash:
            # Fall back to the manager when engine exposes it via config bridge.
            try:
                manager = getattr(self.config, "_glossary_mgr", None)
                if manager is not None and hasattr(manager, "get_content_fingerprint"):
                    resolved_hash = str(manager.get_content_fingerprint() or "")
            except Exception:
                resolved_hash = ""
        glossary_hash = resolved_hash
        if complete is None:
            complete = not self._rebuild_active
        if expected_term_count is None:
            if self._rebuild_active and self._rebuild_expected_terms > 0:
                expected_term_count = int(self._rebuild_expected_terms)
            else:
                expected_term_count = len(self.terms)
                # An engine-wired store knows how many terms the glossary has;
                # a gap means this index is missing terms (partial build, P0-08).
                expected_term_count = max(
                    expected_term_count, self._current_glossary_expected_count()
                )
        built_term_count = int(self.vectors.shape[0]) if self.vectors is not None else 0
        metadata = {
            "embedding": fingerprint,
            "built_at": int(time.time()),
            "term_count": len(self.terms),
            "vector_count": built_term_count,
            "vector_dimensions": int(self.vectors.shape[1]) if self.vectors is not None else 0,
            "normalization": {
                "version": self._NORMALIZATION_VERSION,
                "unit_l2": bool(self._vectors_are_normalized),
            },
            # Additive import-format provenance (v1). Old readers ignore it;
            # status-machine reason strings are unchanged.
            "import_format": {
                "version": IMPORT_FORMAT_VERSION,
                "version_str": IMPORT_FORMAT_VERSION_STR,
            },
            "glossary_hash": glossary_hash,
            # Key-set-only hash (R-21): translation edits do not invalidate vectors.
            "glossary_keys_hash": self._current_glossary_keys_hash(),
            # P0-08: a partial build must never be advertised as ready.
            "complete": bool(complete),
            "expected_term_count": int(expected_term_count),
            "built_term_count": built_term_count,
            "source": dict(extra.get("source", {})) if isinstance(extra, dict) else {},
        }
        if isinstance(extra, dict):
            for key, value in extra.items():
                if key in ("source",):
                    continue
                if key not in metadata:
                    metadata[key] = value
        self._write_metadata_atomic(metadata)
        self._index_metadata = metadata

    def _write_metadata_atomic(self, metadata: dict[str, Any]) -> None:
        # Thread-unique tmp name: two threads must never share a tmp file (R-29).
        tmp_path = (
            f"{self.meta_path}.tmp.{os.getpid()}."
            f"{threading.get_ident()}.{uuid.uuid4().hex}"
        )
        with self._metadata_lock:
            try:
                with open(tmp_path, "w", encoding="utf-8") as f:
                    json.dump(metadata, f, indent=4, ensure_ascii=False)
                    f.flush()
                    try:
                        os.fsync(f.fileno())
                    except Exception:
                        pass
                self._replace_with_retry(tmp_path, self.meta_path)
            finally:
                if os.path.exists(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass

    def _metadata_normalization_state(self) -> Optional[bool]:
        normalization = self._index_metadata.get("normalization")
        if not isinstance(normalization, dict):
            return None
        if normalization.get("version") != self._NORMALIZATION_VERSION:
            return None
        unit_l2 = normalization.get("unit_l2")
        return unit_l2 if isinstance(unit_l2, bool) else None

    def _persist_detected_normalization_state(self) -> None:
        if self._rebuild_active:
            # A rebuild owns the metadata file; it is rewritten at checkpoints
            # with complete=False and at completion. Do not clobber it (R-29).
            return
        if self._vectors_are_normalized is None:
            return
        # R-29: read-modify-write of the metadata document must be atomic with
        # respect to other writers (rebuild checkpoints, status refreshes).
        with self._metadata_lock:
            if not self._index_metadata:
                return
            metadata = dict(self._index_metadata)
            metadata["normalization"] = {
                "version": self._NORMALIZATION_VERSION,
                "unit_l2": bool(self._vectors_are_normalized),
            }
            self._write_metadata_atomic(metadata)
            self._index_metadata = metadata

    def _ensure_normalization_state(self, vectors: Optional[np.ndarray] = None) -> bool:
        if vectors is None:
            # Take a reader slot so a concurrent close cannot unmap the buffer.
            # Lock order is always reader guard -> normalization lock.
            with self._vector_read_guard() as current:
                return self._ensure_normalization_state_locked(current)
        return self._ensure_normalization_state_locked(vectors)

    def _ensure_normalization_state_locked(self, vectors: Optional[np.ndarray]) -> bool:
        with self._normalization_lock:
            if self._vectors_are_normalized is not None:
                return self._vectors_are_normalized
            if vectors is None:
                self._vectors_are_normalized = False
                return False

            normalized = True
            batch_size = 10000
            for start_idx in range(0, vectors.shape[0], batch_size):
                batch = np.asarray(
                    vectors[start_idx:start_idx + batch_size], dtype=np.float32
                )
                if not np.all(np.isfinite(batch)):
                    normalized = False
                    break
                norms = np.linalg.norm(batch, axis=1)
                if not np.all(np.isfinite(norms)) or not np.allclose(
                    norms, 1.0, rtol=0.0, atol=self._NORMALIZATION_ATOL
                ):
                    normalized = False
                    break

            self._vectors_are_normalized = normalized
            try:
                self._persist_detected_normalization_state()
            except Exception as e:
                log_emit(None, self.config, "WARNING",
                         f"Failed to persist vector normalization metadata: {e}",
                         exc=e, module="vector_store", func="_ensure_normalization_state")
            return normalized

    @staticmethod
    def _normalize_vector(vector: Any) -> np.ndarray:
        vec = np.asarray(vector, dtype=np.float32).flatten()
        if vec.size == 0 or not np.all(np.isfinite(vec)):
            raise ValueError("Embedding vector must contain finite values")
        norm = float(np.linalg.norm(vec))
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError("Embedding vector must have a non-zero finite norm")
        return vec / norm

    def _evaluate_index_status(self) -> VectorIndexStatus:
        current_fingerprint = self.current_embedding_fingerprint()
        stored_fingerprint = self._normalize_embedding_fingerprint(
            self._index_metadata.get("embedding") if isinstance(self._index_metadata, dict) else {}
        )
        vector_exists = os.path.exists(self.vector_path)
        terms_exists = os.path.exists(self.terms_path)
        meta_exists = os.path.exists(self.meta_path)
        term_count = len(self.terms)
        vector_count = 0

        if self.vectors is not None:
            try:
                if getattr(self.vectors, "ndim", 0) != 2:
                    return VectorIndexStatus(
                        is_ready=False,
                        is_stale=True,
                        reason="invalid_vector_shape",
                        detail="Loaded vectors are not a 2D matrix.",
                        current_fingerprint=current_fingerprint,
                        stored_fingerprint=stored_fingerprint,
                        term_count=term_count,
                        vector_count=0,
                    )
                vector_count = int(self.vectors.shape[0])
            except Exception:
                vector_count = 0

        has_any_artifact = vector_exists or terms_exists or meta_exists or term_count > 0 or vector_count > 0
        if not has_any_artifact:
            return VectorIndexStatus(
                is_ready=False,
                is_stale=False,
                reason="empty",
                detail="No vector index files found.",
                current_fingerprint=current_fingerprint,
                stored_fingerprint=stored_fingerprint,
                term_count=term_count,
                vector_count=vector_count,
            )

        if self.vectors is not None and self.vectors.shape[1] != self.embed_dim:
            return VectorIndexStatus(
                is_ready=False,
                is_stale=True,
                reason="dimension_mismatch",
                detail=(
                    f"Loaded vectors dimension {self.vectors.shape[1]} does not match "
                    f"current embedding dimension {self.embed_dim}."
                ),
                current_fingerprint=current_fingerprint,
                stored_fingerprint=stored_fingerprint,
                term_count=term_count,
                vector_count=vector_count,
            )

        if self.vectors is not None and term_count != vector_count:
            return VectorIndexStatus(
                is_ready=False,
                is_stale=True,
                reason="size_mismatch",
                detail=(
                    f"Terms index count {term_count} does not match vector row count {vector_count}. "
                    "Full rebuild required."
                ),
                current_fingerprint=current_fingerprint,
                stored_fingerprint=stored_fingerprint,
                term_count=term_count,
                vector_count=vector_count,
                terms_mismatch=True,
            )

        # R-27: presence of the stored embedding fingerprint is the real
        # metadata marker.  ``_normalize_embedding_fingerprint`` always returns
        # three keys, so ``not stored_fingerprint`` was permanently False and a
        # legacy metadata file without an ``embedding`` section looked ready.
        metadata = self._index_metadata if isinstance(self._index_metadata, dict) else {}
        if not meta_exists or "embedding" not in metadata or not isinstance(
            metadata.get("embedding"), dict
        ):
            return VectorIndexStatus(
                is_ready=False,
                is_stale=True,
                reason="metadata_missing",
                detail="Legacy vector index metadata is missing. Rebuild required.",
                current_fingerprint=current_fingerprint,
                stored_fingerprint=stored_fingerprint,
                term_count=term_count,
                vector_count=vector_count,
            )

        stored_dimensions = self._coerce_dimension(stored_fingerprint.get("dimensions"))
        if stored_dimensions != current_fingerprint.get("dimensions"):
            return VectorIndexStatus(
                is_ready=False,
                is_stale=True,
                reason="dimension_mismatch",
                detail=(
                    f"Stored embedding dimension {stored_dimensions} does not match "
                    f"current embedding dimension {current_fingerprint.get('dimensions', 0)}."
                ),
                current_fingerprint=current_fingerprint,
                stored_fingerprint=stored_fingerprint,
                term_count=term_count,
                vector_count=vector_count,
            )

        if (
            stored_fingerprint.get("base_url") != current_fingerprint.get("base_url")
            or stored_fingerprint.get("model") != current_fingerprint.get("model")
        ):
            return VectorIndexStatus(
                is_ready=False,
                is_stale=True,
                reason="fingerprint_mismatch",
                detail=(
                    "Stored embedding backend/model does not match current embedding settings."
                ),
                current_fingerprint=current_fingerprint,
                stored_fingerprint=stored_fingerprint,
                term_count=term_count,
                vector_count=vector_count,
            )

        # P0-08: an interrupted build leaves complete=False behind; never
        # advertise such an index as ready, whatever the file state looks like.
        metadata = self._index_metadata if isinstance(self._index_metadata, dict) else {}
        if metadata.get("complete", True) is False:
            expected = metadata.get("expected_term_count")
            expected_text = int(expected) if isinstance(expected, int) and not isinstance(expected, bool) else 0
            return VectorIndexStatus(
                is_ready=False,
                is_stale=True,
                reason="partial_build",
                detail=(
                    "Vector index was not fully built "
                    f"(built {vector_count} of {expected_text or '?'} expected terms). "
                    "Rebuild required."
                ),
                current_fingerprint=current_fingerprint,
                stored_fingerprint=stored_fingerprint,
                term_count=term_count,
                vector_count=vector_count,
            )
        expected_count = metadata.get("expected_term_count")
        if (
            isinstance(expected_count, int)
            and not isinstance(expected_count, bool)
            and expected_count > vector_count
        ):
            return VectorIndexStatus(
                is_ready=False,
                is_stale=True,
                reason="partial_build",
                detail=(
                    f"Vector index covers {vector_count} of {expected_count} expected glossary terms. "
                    "Rebuild required."
                ),
                current_fingerprint=current_fingerprint,
                stored_fingerprint=stored_fingerprint,
                term_count=term_count,
                vector_count=vector_count,
            )

        # R-21: compare the stored glossary key-set hash with the live glossary.
        stored_keys_hash = str(metadata.get("glossary_keys_hash") or "")
        current_keys_hash = self._current_glossary_keys_hash()
        if current_keys_hash:
            mismatch = False
            if stored_keys_hash:
                mismatch = stored_keys_hash != current_keys_hash
            else:
                # Legacy index: it only has the full-content hash. Accept it when
                # it matches either the current key hash or the current content
                # hash (existing indexes stay valid after the upgrade).
                stored_legacy_hash = str(metadata.get("glossary_hash") or "")
                if stored_legacy_hash:
                    mismatch = (
                        stored_legacy_hash != current_keys_hash
                        and stored_legacy_hash != self._current_glossary_content_hash()
                    )
            if mismatch:
                return VectorIndexStatus(
                    is_ready=False,
                    is_stale=True,
                    reason="glossary_mismatch",
                    detail=(
                        "Glossary term set changed since this vector index was built. "
                        "Rebuild required."
                    ),
                    current_fingerprint=current_fingerprint,
                    stored_fingerprint=stored_fingerprint,
                    term_count=term_count,
                    vector_count=vector_count,
                )

        if self.vectors is None:
            return VectorIndexStatus(
                is_ready=False,
                is_stale=True,
                reason="vector_unavailable",
                detail="Vector index file exists but vectors are not currently loaded.",
                current_fingerprint=current_fingerprint,
                stored_fingerprint=stored_fingerprint,
                term_count=term_count,
                vector_count=vector_count,
            )

        return VectorIndexStatus(
            is_ready=True,
            is_stale=False,
            reason="ready",
            detail="Vector index matches current embedding settings.",
            current_fingerprint=current_fingerprint,
            stored_fingerprint=stored_fingerprint,
            term_count=term_count,
            vector_count=vector_count,
        )

    def _detect_non_finite_rows(self, max_rows: int = 512) -> Optional[int]:
        """Return the first row index containing NaN/inf, if any (R-27, P0-07).

        Large indexes are sampled (first/last plus evenly spaced rows) so load
        stays cheap; a full scan is done only for reasonably small matrices.
        """
        with self._vector_read_guard() as vectors:
            if vectors is None:
                return None
            try:
                if int(getattr(vectors, "ndim", 0)) != 2:
                    return None
                total = int(vectors.shape[0])
                dim = int(vectors.shape[1])
                if total == 0 or dim == 0:
                    return None
                if total * dim <= 4_000_000:
                    rows = list(range(total))
                else:
                    step = max(1, total // max(1, max_rows))
                    rows = list(range(0, total, step))[:max_rows]
                    if total - 1 not in rows:
                        rows.append(total - 1)
                # Fancy-index once instead of per-row np.asarray calls: a per-row
                # loop costs hundreds of ms on a 2k x 64 index.
                row_index = np.asarray(rows, dtype=np.intp)
                sample = np.asarray(vectors[row_index], dtype=np.float32)
                finite = np.all(np.isfinite(sample), axis=1)
                if not finite.all():
                    return int(rows[int(np.argmin(finite))])
            except Exception:
                return None
        return None

    def _detect_sampled_normalization(self, max_rows: int = 64) -> Optional[bool]:
        """Sample up to ``max_rows`` rows and classify their L2 norms (R-27).

        Returns True when every sampled row is unit-length, False when none is,
        and None for an empty/mixed/invalid sample.  A metadata ``unit_l2`` of
        True is cross-checked against this so a mixed-normalization index can no
        longer take the dot-product path silently.
        """
        with self._vector_read_guard() as vectors:
            if vectors is None:
                return None
            try:
                if int(getattr(vectors, "ndim", 0)) != 2:
                    return None
                total = int(vectors.shape[0])
                dim = int(vectors.shape[1])
                if total <= 0 or dim <= 0:
                    return None
                max_rows = max(1, int(max_rows))
                if total <= max_rows:
                    rows = list(range(total))
                else:
                    step = max(1, total // max_rows)
                    rows = list(range(0, total, step))[:max_rows]
                    if total - 1 not in rows:
                        rows.append(total - 1)
                sample = np.asarray(vectors[np.asarray(rows, dtype=np.intp)], dtype=np.float32)
                finite = np.all(np.isfinite(sample), axis=1)
                if not finite.any():
                    return None
                sample = sample[finite]
                norms = np.linalg.norm(sample, axis=1)
                near_unit = np.isclose(
                    norms, 1.0, rtol=0.0, atol=self._NORMALIZATION_ATOL
                )
                if bool(np.all(near_unit)):
                    return True
                if not bool(np.any(near_unit)):
                    return False
                return None
            except Exception:
                return None

    def _reconcile_normalization_state(self) -> None:
        """Reconcile stored ``unit_l2`` with a sample of the loaded rows (R-27)."""
        detected = self._detect_sampled_normalization()
        stored = self._vectors_are_normalized
        if detected is None:
            # Mixed rows: normalizing at query time is always correct.
            if stored is True:
                self._vectors_are_normalized = False
                self._persist_normalization_best_effort()
            return
        if stored is None:
            self._vectors_are_normalized = bool(detected)
            self._persist_normalization_best_effort()
        elif stored is True and not detected:
            log_emit(None, self.config, "WARNING",
                     "Vector metadata claimed unit-L2 vectors but sampled rows are not "
                     "normalized; switching to per-query normalization (R-27).",
                     module="vector_store", func="load")
            self._vectors_are_normalized = False
            self._persist_normalization_best_effort()
        elif stored is False and detected:
            # All sampled rows are unit-length: safe to take the fast path.
            self._vectors_are_normalized = True
            self._persist_normalization_best_effort()

    def _persist_normalization_best_effort(self) -> None:
        try:
            self._persist_detected_normalization_state()
        except Exception as e:
            log_emit(None, self.config, "WARNING",
                     f"Failed to persist vector normalization metadata: {e}",
                     exc=e, module="vector_store", func="load")

    def load(self) -> None:
        """Load terms index and vector index from disk."""
        if self._rebuild_active:
            # A concurrent config reload must not clobber an in-flight rebuild
            # (P0-08: reload would see complete=False and unload the vectors).
            log_emit(None, self.config, "WARNING",
                     "Skipping vector index reload while a rebuild is in progress.",
                     module="vector_store", func="load")
            return
        self._load_index_from_disk()

    def _load_index_from_disk(self) -> None:
        self.terms = []
        self._terms_mismatch = False
        terms_corrupt_detail = ""
        if os.path.exists(self.terms_path):
            loaded_terms: Any = None
            try:
                with open(self.terms_path, "r", encoding="utf-8") as f:
                    loaded_terms = json.load(f)
            except Exception as e:
                # R-28: read-only fallback for backups from older releases.
                backup_path = f"{self.terms_path}.bak"
                if os.path.exists(backup_path):
                    try:
                        with open(backup_path, "r", encoding="utf-8") as f:
                            loaded_terms = json.load(f)
                        log_emit(None, self.config, "WARNING",
                                 f"Terms index unreadable ({e}); loaded .bak fallback.",
                                 exc=e, module="vector_store", func="load")
                    except Exception:
                        loaded_terms = None
                if loaded_terms is None:
                    terms_corrupt_detail = f"terms index unreadable ({e})"
            if loaded_terms is not None:
                if not isinstance(loaded_terms, list):
                    terms_corrupt_detail = "terms index root is not a list"
                else:
                    # R-26: filtering here (the old code dropped empty/non-string
                    # entries but kept the .npy untouched) silently shifted every
                    # following row.  Any malformed entry now rejects the index.
                    accepted: list[str] = []
                    for position, term in enumerate(loaded_terms):
                        if not isinstance(term, str) or not term.strip():
                            terms_corrupt_detail = (
                                f"row {position} is not a non-empty string term"
                            )
                            break
                        accepted.append(term)
                    if not terms_corrupt_detail:
                        self.terms = accepted
        if terms_corrupt_detail:
            self._terms_mismatch = True

        self._index_metadata = self._load_index_metadata()
        self._vectors_are_normalized = self._metadata_normalization_state()

        if self._terms_mismatch:
            # Refuse the index instead of loading a misaligned terms/vectors pair.
            self._close_mmap()
            self.terms = []
            self._rebuild_lexical_index()
            self._index_status = VectorIndexStatus(
                is_ready=False,
                is_stale=True,
                reason="terms_corrupt",
                detail=(
                    f"Terms index rejected: {terms_corrupt_detail}. "
                    "No rows are filtered or truncated; rebuild required."
                ),
                current_fingerprint=self.current_embedding_fingerprint(),
                stored_fingerprint=self._normalize_embedding_fingerprint(
                    self._index_metadata.get("embedding")
                    if isinstance(self._index_metadata, dict) else {}
                ),
                term_count=0,
                vector_count=0,
                terms_mismatch=True,
            )
            log_emit(None, self.config, "ERROR",
                     f"Vector index refused: {terms_corrupt_detail}. "
                     "Rebuild required (files preserved).",
                     module="vector_store", func="load")
            return

        self._close_mmap()
        # Any writable growth buffer belongs to the previous in-memory matrix.
        self._vector_buffer = None
        if os.path.exists(self.vector_path):
            try:
                self.vectors = np.load(self.vector_path, mmap_mode="r")
            except Exception as e:
                # R-28: read-only fallback for backups from older releases.
                backup_path = f"{self.vector_path}.bak"
                self.vectors = None
                if os.path.exists(backup_path):
                    try:
                        self.vectors = np.load(backup_path, mmap_mode="r")
                        log_emit(None, self.config, "WARNING",
                                 f"Vector index unreadable ({e}); loaded .bak fallback.",
                                 exc=e, module="vector_store", func="load")
                    except Exception:
                        self.vectors = None
                if self.vectors is None:
                    # npy failure: keep terms and metadata, mark stale only.
                    log_emit(None, self.config, "WARNING",
                             f"Failed to load vector index (marked stale, files preserved): {e}",
                             exc=e, module="vector_store", func="load")

        invalid_row = self._detect_non_finite_rows()
        if invalid_row is not None:
            log_emit(None, self.config, "WARNING",
                     (
                         f"Vector index contains non-finite values (row {invalid_row}); "
                         "index marked stale (files preserved). Rebuild required."
                     ),
                     module="vector_store", func="load")
            self._close_mmap()
            self._index_status = VectorIndexStatus(
                is_ready=False,
                is_stale=True,
                reason="invalid_vector_values",
                detail=f"Vector row {invalid_row} contains NaN/inf values. Rebuild required.",
                current_fingerprint=self.current_embedding_fingerprint(),
                stored_fingerprint=self._normalize_embedding_fingerprint(
                    self._index_metadata.get("embedding")
                    if isinstance(self._index_metadata, dict) else {}
                ),
                term_count=len(self.terms),
                vector_count=0,
                terms_mismatch=len(self.terms) == 0 and os.path.exists(self.terms_path),
            )
        else:
            # R-27: verify the stored normalization claim against real rows.
            if self.vectors is not None and self.terms:
                self._reconcile_normalization_state()
            self._index_status = self._evaluate_index_status()
        if self._index_status.is_stale:
            resumable_partial = (
                self._index_status.reason == "partial_build"
                and self.vectors is not None
                and len(self.terms) == int(self.vectors.shape[0])
                and self.vectors.ndim == 2
                and int(self.vectors.shape[1]) == int(self.embed_dim)
            )
            if self.vectors is not None and not resumable_partial:
                self._close_mmap()
                # Keep terms for diagnostics; unsafe stale vectors stay unloaded.
                if self._index_status.reason in ("invalid_vector_shape", "dimension_mismatch"):
                    log_emit(None, self.config, "WARNING",
                             (
                                 f"Vector index dimension/shape mismatch "
                                 f"({self._index_status.reason}). {self._index_status.detail}"
                             ),
                             module="vector_store", func="load")
            elif self.vectors is None:
                if self._index_status.reason == "dimension_mismatch":
                    log_emit(None, self.config, "WARNING",
                             (
                                 f"Vector index dimension mismatch. "
                                 f"{self._index_status.detail}"
                             ),
                             module="vector_store", func="load")
            log_emit(None, self.config, "WARNING",
                     (
                         f"Vector index marked stale ({self._index_status.reason}). "
                         f"{self._index_status.detail}"
                     ),
                     module="vector_store", func="load")

        self._rebuild_lexical_index()

    @classmethod
    def _normalize_term_key(cls, text: str) -> str:
        if not text:
            return ""
        cleaned = text.strip().lower()
        cleaned = cls._NORMALIZE_TERM_RE.sub(" ", cleaned)
        cleaned = cls._WHITESPACE_RE.sub(" ", cleaned).strip()
        return cleaned

    def _add_term_to_lexical_index(self, index: int, term: str) -> None:
        normalized = self._normalize_term_key(term)
        self._normalized_terms.append(normalized)
        for token in set(t for t in normalized.split() if t):
            self._token_to_indices.setdefault(token, []).append(index)
        for trigram in self._extract_trigrams(normalized):
            self._trigram_to_indices.setdefault(trigram, set()).add(index)

    @staticmethod
    def _extract_trigrams(text: str) -> set[str]:
        """Extract character trigrams from a normalized string."""
        trigrams: set[str] = set()
        for i in range(len(text) - 2):
            trigrams.add(text[i:i + 3])
        return trigrams

    def _rebuild_lexical_index(self) -> None:
        # Build into locals, then swap under the lock: a search thread iterating
        # the previous snapshot never observes a half-built index (R-29).
        normalized_terms: list[str] = []
        token_to_indices: dict[str, list[int]] = {}
        trigram_to_indices: dict[str, set[int]] = {}
        for idx, term in enumerate(self.terms):
            normalized = self._normalize_term_key(term)
            normalized_terms.append(normalized)
            for token in set(t for t in normalized.split() if t):
                token_to_indices.setdefault(token, []).append(idx)
            for trigram in self._extract_trigrams(normalized):
                trigram_to_indices.setdefault(trigram, set()).add(idx)
        with self._lexical_lock:
            self._normalized_terms = normalized_terms
            self._token_to_indices = token_to_indices
            self._trigram_to_indices = trigram_to_indices
            self._lexical_index_dirty = False

    def _mark_lexical_index_dirty(self) -> None:
        with self._lexical_lock:
            self._lexical_index_dirty = True

    def _ensure_lexical_index(self) -> None:
        with self._lexical_lock:
            if self._lexical_index_dirty or len(self._normalized_terms) != len(self.terms):
                self._rebuild_lexical_index()

    def _append_terms_to_lexical_index(self, terms: list[str]) -> None:
        if not terms:
            return
        with self._lexical_lock:
            if self._lexical_index_dirty:
                return
            start_idx = len(self.terms) - len(terms)
            if start_idx < 0 or len(self._normalized_terms) != start_idx:
                self._mark_lexical_index_dirty()
                return
            for offset, term in enumerate(terms):
                self._add_term_to_lexical_index(start_idx + offset, term)

    def _refresh_index_status(self) -> None:
        self._index_status = self._evaluate_index_status()

    def save_vectors(self) -> None:
        self._assert_vector_term_consistency()
        with self._vector_read_guard() as vectors:
            if vectors is None:
                return
            if len(self.terms) == 0:
                return
            parent = os.path.dirname(self.vector_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            tmp_path = f"{self.vector_path}.tmp.{os.getpid()}.{threading.get_ident()}.npy"
            # np.save appends .npy when given a plain path; use file handle for exact tmp name.
            try:
                with open(tmp_path, "wb") as handle:
                    np.save(handle, np.asarray(vectors))
                    try:
                        handle.flush()
                        os.fsync(handle.fileno())
                    except Exception:
                        pass
                self._replace_with_retry(tmp_path, self.vector_path)
            finally:
                if os.path.exists(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass

    def save_terms_index(self) -> None:
        parent = os.path.dirname(self.terms_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        tmp_path = f"{self.terms_path}.tmp.{os.getpid()}.{threading.get_ident()}"
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(self.terms, f, indent=4, ensure_ascii=False)
                f.flush()
                try:
                    os.fsync(f.fileno())
                except Exception:
                    pass
            self._replace_with_retry(tmp_path, self.terms_path)
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    def save_index_state(self, embedding_fingerprint: Optional[dict[str, Any]] = None,
                           extra: Optional[dict[str, Any]] = None,
                           glossary_hash: Optional[str] = None,
                           complete: Optional[bool] = None,
                           expected_term_count: Optional[int] = None) -> None:
        if self.vectors is None:
            # Empty state preserves files; only refresh in-memory status.
            self._refresh_index_status()
            return
        # P0-07: never persist a terms/vectors pair that does not line up.
        self._assert_vector_term_consistency()
        if len(self.terms) == 0:
            self._refresh_index_status()
            return
        self.save_vectors()
        self.save_terms_index()
        self._save_index_metadata(embedding_fingerprint=embedding_fingerprint, extra=extra,
                                  glossary_hash=glossary_hash, complete=complete,
                                  expected_term_count=expected_term_count)
        self._record_checkpoint()
        self._refresh_index_status()

    def clear_index(self, delete_files: bool = True) -> None:
        self._close_mmap()
        self._vector_buffer = None
        self._vectors_are_normalized = None
        self.terms = []
        self._rebuild_lexical_index()
        self._delete_index_metadata()
        if delete_files:
            for path in (self.vector_path, self.terms_path):
                if os.path.exists(path):
                    try:
                        os.remove(path)
                    except Exception:
                        pass
        self._index_status = VectorIndexStatus(
            is_ready=False,
            is_stale=False,
            reason="empty",
            detail="No vector index files found.",
            current_fingerprint=self.current_embedding_fingerprint(),
            stored_fingerprint={},
            term_count=0,
            vector_count=0,
        )

    # --- Full rebuild lifecycle: temporary rollback / partial build (P0-08) ---

    @staticmethod
    def _remove_index_file(path: str) -> None:
        try:
            os.remove(path)
        except FileNotFoundError:
            pass

    def _discard_rebuild_rollback(self, rollback: dict[str, str]) -> None:
        for temp_path in rollback.values():
            try:
                self._remove_index_file(temp_path)
            except OSError as exc:
                log_emit(None, self.config, "WARNING",
                         f"Failed to remove temporary rollback file {temp_path}: {exc}",
                         exc=exc, module="vector_store", func="_discard_rebuild_rollback")

    def _prepare_rebuild_rollback(self) -> dict[str, str]:
        """Snapshot all existing artifacts before touching the live index."""
        rollback: dict[str, str] = {}
        try:
            for path in (self.vector_path, self.terms_path, self.meta_path):
                try:
                    os.stat(path)
                except FileNotFoundError:
                    continue
                # Keep each snapshot on the same filesystem for atomic restoration.
                fd, temp_path = tempfile.mkstemp(
                    prefix=f"{os.path.basename(path)}.rollback.",
                    dir=os.path.dirname(os.path.abspath(path)),
                )
                rollback[path] = temp_path
                os.close(fd)
                shutil.copyfile(path, temp_path)
        except BaseException:
            self._discard_rebuild_rollback(rollback)
            raise
        return rollback

    @contextmanager
    def _rebuild_transaction(self, expected_term_count: int,
                             embedding_fingerprint: dict[str, Any],
                             glossary_hash: Optional[str]) -> Iterator[Callable[[str], None]]:
        with self._mutation_lock:
            if self._rebuild_active:
                raise RuntimeError("A vector index rebuild is already in progress.")
            # A failed snapshot must not change any live files or in-memory state.
            rollback = self._prepare_rebuild_rollback()
            self._rebuild_active = True
            self._rebuild_expected_terms = expected_term_count

        aborted = False

        def abort(reason: str) -> None:
            nonlocal aborted
            aborted = True
            self._abort_rebuild(rollback, reason)

        try:
            self.clear_index(delete_files=False)
            # Unlike a manual clear, failed removal must abort this transaction.
            for path in (self.vector_path, self.terms_path):
                self._remove_index_file(path)
            os.makedirs(os.path.dirname(os.path.abspath(self.meta_path)), exist_ok=True)
            self._save_index_metadata(
                embedding_fingerprint=embedding_fingerprint,
                glossary_hash=glossary_hash,
                complete=False,
                expected_term_count=expected_term_count,
            )
            yield abort
        except BaseException as exc:
            if not aborted:
                try:
                    abort(f"failed ({type(exc).__name__})")
                except Exception as restore_exc:
                    log_emit(None, self.config, "ERROR",
                             f"Rebuild rollback failed: {restore_exc}", exc=restore_exc,
                             module="vector_store", func="_rebuild_transaction")
            raise
        else:
            if not aborted:
                self._discard_rebuild_rollback(rollback)
        finally:
            with self._mutation_lock:
                self._rebuild_expected_terms = 0
                self._rebuild_active = False

    def _finish_rebuild(self, *, complete: bool, expected_term_count: int,
                        embedding_fingerprint: Optional[dict[str, Any]] = None,
                        glossary_hash: Optional[str] = None) -> None:
        if self.vectors is None or not self.terms:
            # An intentionally empty glossary produces an empty index: drop the
            # partial-build marker so the status reads "empty", not "partial".
            self._remove_index_file(self.meta_path)
            self._index_metadata = {}
            self._refresh_index_status()
            return
        self._assert_vector_term_consistency()
        self.save_vectors()
        self.save_terms_index()
        self._save_index_metadata(
            embedding_fingerprint=embedding_fingerprint,
            glossary_hash=glossary_hash,
            complete=complete,
            expected_term_count=expected_term_count,
        )
        self._refresh_index_status()

    def _abort_rebuild(self, rollback: dict[str, str], reason: str) -> None:
        """Restore the pre-rebuild artifacts, or retain a resumable first build."""
        expected_terms = self._rebuild_expected_terms
        if rollback:
            self._close_mmap()
            restore_error = None
            for path in (self.vector_path, self.terms_path, self.meta_path):
                if path == self.meta_path and restore_error is not None:
                    # Do not publish old metadata for a mixed terms/vector pair.
                    break
                temp_path = rollback.get(path)
                try:
                    if temp_path is not None:
                        self._replace_with_retry(temp_path, path)
                    else:
                        self._remove_index_file(path)
                except OSError as exc:
                    # Do not discard the only remaining copy if restoration fails.
                    restore_error = exc
                    log_emit(None, self.config, "ERROR",
                             f"Failed to restore previous index file {path} (rollback: {temp_path}): {exc}",
                             exc=exc, module="vector_store", func="_abort_rebuild")
            if restore_error is not None:
                self._refresh_index_status()
                raise RuntimeError("Failed to restore the previous vector index.") from restore_error
            try:
                self._load_index_from_disk()
            except Exception as e:
                log_emit(None, self.config, "ERROR",
                         f"Failed to reload the previous vector index: {e}",
                         exc=e, module="vector_store", func="_abort_rebuild")
            log_emit(None, self.config, "WARNING",
                     f"Index rebuild {reason}; previous vector index restored.",
                     module="vector_store", func="_abort_rebuild")
            return
        # No previous index to restore: never leave a half-built index looking ready.
        # Re-read from disk first so the metadata we write matches the files.
        try:
            self._load_index_from_disk()
        except Exception as e:
            log_emit(None, self.config, "WARNING",
                     f"Failed to reload partial vector index after abort: {e}",
                     exc=e, module="vector_store", func="_abort_rebuild")
        if self.vectors is None and not self.terms:
            self.clear_index(delete_files=True)
        else:
            try:
                self._save_index_metadata(complete=False,
                                          expected_term_count=max(1, expected_terms))
            except Exception:
                pass
            self._refresh_index_status()
        log_emit(None, self.config, "WARNING",
                 f"Index rebuild {reason}; partial index kept but marked incomplete.",
                 module="vector_store", func="_abort_rebuild")

    def prune_orphan_vectors(self, glossary_keys: list[str]) -> int:
        """Drop vectors whose terms no longer exist in the glossary (R-22)."""
        if self.vectors is None or not self.terms:
            return 0
        if glossary_keys is None:
            return 0
        try:
            glossary_key_set = {str(term) for term in glossary_keys}
        except Exception:
            return 0
        orphans = [term for term in self.terms if term not in glossary_key_set]
        if not orphans:
            return 0
        if len(orphans) == len(self.terms) and not glossary_key_set:
            # The glossary itself became empty: drop the whole stale index so no
            # orphan row can win a top-k slot later.
            self.clear_index(delete_files=True)
        else:
            self.delete_vectors_batch(orphans)
        log_emit(None, self.config, "INFO",
                 f"Removed {len(orphans)} orphan vector(s) no longer present in the glossary.",
                 module="vector_store", func="prune_orphan_vectors")
        return len(orphans)

    def _reset_terms_without_vectors(self) -> None:
        if self.vectors is None and self.terms:
            self.terms = []
            self._rebuild_lexical_index()
            self._delete_index_metadata()
            self._refresh_index_status()

    # --- Single term operations ---

    def _check_vector_dimension(self, vec_np: np.ndarray, term: str = "") -> bool:
        # Validate入库 dimension against configured embed_dim.
        try:
            dim = int(vec_np.shape[-1]) if hasattr(vec_np, "shape") else len(vec_np)  # type: ignore[arg-type]
        except Exception:
            return False
        if dim != int(self.embed_dim):
            log_emit(None, self.config, "WARNING",
                     f"Embedding dimension mismatch for term '{term}': got {dim}, expected {self.embed_dim}. Skipped.",
                     module="vector_store", func="_check_vector_dimension")
            return False
        return True

    def add_vector(self, term: str, vector: list[float],
                   embedding_fingerprint: Optional[dict[str, Any]] = None,
                   glossary_hash: Optional[str] = None) -> None:
        """Add (or replace) a single term's vector in the index."""
        if not isinstance(term, str) or not term.strip():
            log_emit(None, self.config, "WARNING",
                     "Skipping add_vector: term is empty or whitespace.",
                     module="vector_store", func="add_vector")
            return
        if self.vectors is not None:
            self._ensure_normalization_state()
            # Refuse incremental add when existing index dimension mismatches config.
            try:
                if int(self.vectors.shape[1]) != int(self.embed_dim):
                    log_emit(None, self.config, "WARNING",
                             f"Refusing incremental add_vector: index dim {self.vectors.shape[1]} != config dim {self.embed_dim}. Rebuild required.",
                             module="vector_store", func="add_vector")
                    return
            except Exception:
                pass
        try:
            vec_np = self._normalize_vector(vector).reshape(1, -1)
        except ValueError as e:
            log_emit(None, self.config, "WARNING",
                     f"Skipping term '{term}': {e}",
                     module="vector_store", func="add_vector")
            return
        if not self._check_vector_dimension(vec_np, term):
            return
        if self.vectors is None and self.terms:
            # P0-07: terms without vectors means a stale/corrupt index. Adding a
            # single row would pair it with terms[0] and return wrong translations.
            log_emit(None, self.config, "ERROR",
                     "Vector index is stale (terms without vectors); full rebuild required. "
                     f"Refusing to add vector for '{term}'.",
                     module="vector_store", func="add_vector")
            return
        if self.vectors is None:
            self._set_vectors(vec_np)
            self.terms = [term]
            self._vectors_are_normalized = True
            self._append_terms_to_lexical_index([term])
        else:
            try:
                existing_idx = self.terms.index(term)
            except ValueError:
                existing_idx = -1
            if existing_idx >= 0:
                # Replace instead of duplicating the term (R-21/consistency).
                with self._vector_read_guard() as current:
                    if current is None:
                        return
                    updated_vectors = np.array(current, dtype=np.float32, copy=True)
                if updated_vectors.shape[0] != len(self.terms):
                    raise RuntimeError(
                        "Vector/term row mismatch; refusing to update a single vector."
                    )
                updated_vectors[existing_idx] = vec_np[0]
                self._set_vectors(updated_vectors)
            else:
                with self._vector_read_guard() as current:
                    if current is None:
                        return
                    new_vectors = np.vstack([np.asarray(current), vec_np])
                self._set_vectors(new_vectors)
                self.terms.append(term)
                self._append_terms_to_lexical_index([term])
        self.save_index_state(embedding_fingerprint=embedding_fingerprint or self.current_embedding_fingerprint(),
                              glossary_hash=glossary_hash)

    def delete_vector(self, term: str) -> bool:
        """Delete a single term's vector. Returns True if found."""
        if term in self.terms:
            idx = self.terms.index(term)
            self.terms.pop(idx)
            if self.vectors is not None:
                with self._vector_read_guard() as current:
                    new_vectors = np.delete(np.asarray(current), idx, axis=0) if current is not None else None
                self._set_vectors(new_vectors if new_vectors is not None and new_vectors.size > 0 else None)
            # Rebuild lexical index at write time.
            self._rebuild_lexical_index()
            if not self.terms or self.vectors is None:
                # Empty state preserves files.
                self._refresh_index_status()
                if not self.terms:
                    self._vectors_are_normalized = None
            else:
                self.save_index_state(embedding_fingerprint=self.current_embedding_fingerprint())
            return True
        return False

    def delete_vectors_batch(self, terms_list: list[str]) -> list[int]:
        """Batch delete vectors. Returns list of deleted indices."""
        term_to_idx = {t: i for i, t in enumerate(self.terms)}
        indices_to_delete = []
        for term in terms_list:
            idx = term_to_idx.get(term)
            if idx is not None:
                indices_to_delete.append(idx)

        if indices_to_delete and self.vectors is not None:
            delete_set = set(indices_to_delete)
            with self._vector_read_guard() as current:
                if current is None:
                    return []
                new_vectors = np.delete(np.asarray(current), indices_to_delete, axis=0)
            self._set_vectors(new_vectors if new_vectors.size > 0 else None)
            self.terms = [t for i, t in enumerate(self.terms) if i not in delete_set]
            self._rebuild_lexical_index()
            if not self.terms or self.vectors is None:
                self._refresh_index_status()
                if not self.terms:
                    self._vectors_are_normalized = None
            else:
                self.save_index_state(embedding_fingerprint=self.current_embedding_fingerprint())

        elif indices_to_delete:
            # No vectors but terms exist: drop terms and rebuild index.
            delete_set = set(indices_to_delete)
            self.terms = [t for i, t in enumerate(self.terms) if i not in delete_set]
            self._rebuild_lexical_index()
            self._refresh_index_status()

        return indices_to_delete

    def _embed_terms_ordered(self, batch_terms: list[str], embed_fn: Callable,
                               num_threads: int,
                               should_stop: Optional[Callable[[], bool]] = None) -> tuple[dict[str, Any], dict[str, str]]:
        """Embed a batch preserving input order. Tries list-batch first."""
        ordered: dict[str, Any] = {}
        errors: dict[str, str] = {}
        if not batch_terms:
            return ordered, errors
        stop_check = should_stop if callable(should_stop) else (lambda: self.stop_flag)
        # Fast path: list-batch API (LLM client supports list input).
        try:
            maybe_batch = embed_fn(list(batch_terms))  # type: ignore[arg-type]
            if (isinstance(maybe_batch, (list, tuple))
                    and len(maybe_batch) == len(batch_terms)
                    and all(isinstance(v, (list, tuple, np.ndarray)) for v in maybe_batch)):
                for term, vec in zip(batch_terms, maybe_batch):
                    ordered[term] = vec
                return ordered, errors
        except Exception:
            pass
        # Fallback: per-term threaded embedding.
        workers = self._clamp_threads(num_threads)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(self._embed_task, term, embed_fn): term for term in batch_terms}
            for future in as_completed(futures):
                if stop_check():
                    break
                term, vec, error = future.result()
                if vec is not None:
                    ordered[term] = vec
                else:
                    errors[term] = error or "unknown"
        for term, err in errors.items():
            if term not in ordered:
                ordered[term] = None
        return ordered, errors

    # --- Batch build ---

    def _embed_batches_ordered_concurrent(
            self, new_terms: list[str], embed_fn: Callable, num_threads: int,
            should_stop: Optional[Callable[[], bool]] = None):
        """Embed bounded batches concurrently while preserving glossary order."""
        stop_check = should_stop if callable(should_stop) else (lambda: self.stop_flag)
        batches = [new_terms[i:i + 50] for i in range(0, len(new_terms), 50)]
        workers = self._clamp_threads(num_threads)
        if workers <= 1 or len(batches) <= 1:
            for batch in batches:
                if stop_check():
                    break
                yield batch, *self._embed_terms_ordered(
                    batch, embed_fn, 1, should_stop=stop_check
                )
            return

        # Keep only a small window in flight so cancellation does not queue the
        # entire glossary and completed batches can be checkpointed promptly.
        window_size = max(workers, workers * 2)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for start in range(0, len(batches), window_size):
                if stop_check():
                    break
                window = batches[start:start + window_size]
                futures = [
                    executor.submit(
                        self._embed_terms_ordered, batch, embed_fn, 1,
                        should_stop=stop_check
                    )
                    for batch in window
                ]
                for batch, future in zip(window, futures):
                    if stop_check():
                        break
                    ordered, errors = future.result()
                    yield batch, ordered, errors

    def add_vectors_batch(self, new_terms: list[str], embed_fn: Callable,
                          num_threads: int = 1,
                          progress_callback: Optional[Callable[[int], None]] = None,
                          log_callback: Optional[Callable] = None,
                          index_extra: Optional[dict[str, Any]] = None,
                          embedding_fingerprint: Optional[dict[str, Any]] = None,
                          glossary_hash: Optional[str] = None,
                          should_stop: Optional[Callable[[], bool]] = None,
                          should_pause: Optional[Callable[[], bool]] = None) -> None:
        """Batch embed and add new terms to the vector index."""
        # Respect GUI stop/pause callables (live flags, not a one-shot copy).
        stop_check = should_stop if callable(should_stop) else (lambda: self.stop_flag)
        pause_check = should_pause if callable(should_pause) else (lambda: self.pause_flag)
        num_threads = self._clamp_threads(num_threads)
        status = self.get_index_status()
        if status.is_stale and status.reason in ("invalid_vector_shape", "dimension_mismatch"):
            log_emit(None, self.config, "WARNING",
                     f"Refusing incremental vectorization (reason={status.reason}). Rebuild required.",
                     module="vector_store", func="add_vectors_batch")
            if log_callback:
                log_emit(log_callback, self.config, "WARNING",
                         f"Refusing incremental vectorization (reason={status.reason}). Rebuild required.",
                         module="vector_store", func="add_vectors_batch")
            return
        if self.vectors is None and self.terms:
            # P0-07: terms without vectors is a desynchronized index. Never append
            # rows to it (they would be paired with the wrong terms).
            msg = "Vector index is stale; full rebuild required (terms exist without vectors)."
            log_emit(None, self.config, "ERROR", msg,
                     module="vector_store", func="add_vectors_batch")
            if log_callback:
                log_emit(log_callback, self.config, "ERROR", msg,
                         module="vector_store", func="add_vectors_batch")
            return
        if self.vectors is not None:
            try:
                if int(self.vectors.shape[1]) != int(self.embed_dim):
                    log_emit(None, self.config, "WARNING",
                             f"Vector dimension {self.vectors.shape[1]} != config {self.embed_dim}. Rebuild required.",
                             module="vector_store", func="add_vectors_batch")
                    return
            except Exception:
                pass
            self._ensure_normalization_state()

        if not new_terms:
            if log_callback:
                log_emit(log_callback, self.config, "INFO",
                         "No new terms to vectorize.",
                         module="vector_store", func="add_vectors_batch")
            return

        if log_callback:
            log_emit(log_callback, self.config, "INFO",
                     f"Starting vectorization for {len(new_terms)} new terms with {num_threads} threads...",
                     module="vector_store", func="add_vectors_batch")

        total = len(new_terms)
        started_from_empty = self.vectors is None and not self.terms
        processed_count = 0
        failed_count = 0
        stopped = False
        batch_size = 50
        fingerprint = self._normalize_embedding_fingerprint(
            embedding_fingerprint or self.current_embedding_fingerprint()
        )
        resuming_partial = (
            isinstance(self._index_metadata, dict)
            and self._index_metadata.get("complete") is False
        )
        resume_expected = self._index_metadata.get("expected_term_count") if resuming_partial else None
        checkpoint_min = self._configured_checkpoint_min()
        # Start resumed builds with a small checkpoint so progress becomes durable
        # quickly, then use adaptive intervals to limit full-matrix rewrites.
        initial_checkpoint_interval = (
            checkpoint_min if resuming_partial else max(checkpoint_min, len(self.terms) // 2)
        )
        next_checkpoint_at = len(self.terms) + initial_checkpoint_interval
        last_saved_rows = len(self.terms)

        def _flush_checkpoint() -> None:
            nonlocal next_checkpoint_at, last_saved_rows
            if self.vectors is None or not self.terms:
                return
            complete: Optional[bool] = None
            expected: Optional[int] = None
            if resuming_partial:
                complete = False
                expected = int(resume_expected or 0) or None
            elif started_from_empty and (stopped or failed_count > 0):
                complete = False
                expected = total
            self.save_index_state(embedding_fingerprint=fingerprint,
                                  extra=index_extra, glossary_hash=glossary_hash,
                                  complete=complete, expected_term_count=expected)
            last_saved_rows = len(self.terms)
            next_checkpoint_at = len(self.terms) + max(checkpoint_min, len(self.terms) // 2)

        try:
            for batch_terms_input, ordered, errors in self._embed_batches_ordered_concurrent(
                    new_terms, embed_fn, num_threads, should_stop=stop_check):
                if stop_check():
                    stopped = True
                    if log_callback:
                        log_emit(log_callback, self.config, "WARNING",
                                 "Vectorization stopped by user.",
                                 module="vector_store", func="add_vectors_batch")
                    break

                while pause_check():
                    time.sleep(0.1)
                    if stop_check():
                        stopped = True
                        break
                if stopped:
                    break

                batch_results = []
                batch_terms_confirmed = []

                for term in batch_terms_input:
                    if stop_check():
                        stopped = True
                        break
                    vec = ordered.get(term)
                    error = errors.get(term) if isinstance(errors, dict) else None
                    processed_count += 1

                    normalized_vec = None
                    if vec is not None:
                        try:
                            normalized_vec = self._normalize_vector(vec)
                        except ValueError as normalize_error:
                            error = str(normalize_error)

                    if normalized_vec is not None and self._check_vector_dimension(
                            normalized_vec.reshape(1, -1), term):
                        batch_results.append(normalized_vec)
                        batch_terms_confirmed.append(term)
                        if log_callback and processed_count % 10 == 0:
                            log_emit(log_callback, self.config, "DEBUG",
                                     f"Vectorized [{processed_count}/{total}]: {term}",
                                     module="vector_store", func="add_vectors_batch")
                    else:
                        failed_count += 1
                        msg = f"Failed to embed term '{term}': {error}"
                        log_emit(None, self.config, "ERROR", msg,
                                 module="vector_store", func="add_vectors_batch")
                        if log_callback:
                            log_emit(log_callback, self.config, "ERROR", msg,
                                     module="vector_store", func="add_vectors_batch")

                    if progress_callback:
                        progress_callback(int(processed_count / total * 100))

                if batch_results:
                    # Append straight into the preallocated row buffer; the old
                    # code kept every batch and did two full vstack copies.
                    self._append_vectors_preallocated(np.vstack(batch_results))
                    self.terms.extend(batch_terms_confirmed)
                    self._append_terms_to_lexical_index(batch_terms_confirmed)

                # Flush after the embedding batch is paid for, at the adaptive
                # interval: an interruption loses at most one interval of calls.
                if self.terms and len(self.terms) >= next_checkpoint_at:
                    _flush_checkpoint()

                if stopped:
                    break

            if self.terms and len(self.terms) > last_saved_rows:
                _flush_checkpoint()
        except BaseException:
            # Preserve already-paid embeddings even when an unexpected error
            # interrupts the batch (R-24 / R-39 cost protection).
            if self.terms and len(self.terms) > last_saved_rows:
                try:
                    _flush_checkpoint()
                except Exception:
                    pass
            raise

    def _configured_checkpoint_min(self) -> int:
        """Smallest checkpoint interval (config), clamped to a sane range."""
        try:
            value = int(self.config.get("rag", "vector_index_checkpoint_terms", 1000)) \
                if self.config is not None else 1000
        except Exception:
            value = 1000
        return max(50, min(value, 10_000))

    def build_index(self, glossary_keys: list[str], embed_fn: Callable,
                    num_threads: int = 1,
                    progress_callback: Optional[Callable[[int], None]] = None,
                    log_callback: Optional[Callable] = None,
                    force_full: bool = False,
                    embedding_fingerprint: Optional[dict[str, Any]] = None,
                    glossary_hash: Optional[str] = None,
                    should_stop: Optional[Callable[[], bool]] = None,
                    should_pause: Optional[Callable[[], bool]] = None) -> VectorIndexBuildResult:
        """Build or rebuild the vector index.

        `force_full=True` clears the existing vector index and rebuilds it from the
        current glossary using the current embedding backend/model/dimensions.
        Temporary rollback files protect the previous index if the build stops
        or fails. A partial success is saved as incomplete. ``should_stop`` and
        ``should_pause`` are live callables (the legacy flags are the default).
        """
        stop_check = should_stop if callable(should_stop) else (lambda: self.stop_flag)
        pause_check = should_pause if callable(should_pause) else (lambda: self.pause_flag)
        num_threads = self._clamp_threads(num_threads)

        status_before = self.get_index_status()
        stale_reason_before = status_before.reason if status_before.is_stale else ""
        current_fingerprint = self._normalize_embedding_fingerprint(
            embedding_fingerprint or self.current_embedding_fingerprint()
        )
        expected_term_count = max(
            len(glossary_keys or []), self._current_glossary_expected_count()
        )
        should_full_rebuild = bool(force_full or status_before.is_stale)
        # An interrupted build is resumable when its persisted terms and vector
        # rows are aligned. Do not discard a valid partial index just because
        # complete=False marks it as unavailable for normal search.
        resumable_glossary_keys = set(glossary_keys or [])
        metadata_for_resume = self._index_metadata if isinstance(self._index_metadata, dict) else {}
        resumable_partial = (
            not force_full
            and metadata_for_resume.get("complete") is False
            and self.vectors is not None
            and len(self.terms) == int(self.vectors.shape[0])
            and all(term in resumable_glossary_keys for term in self.terms)
        )
        if resumable_partial:
            should_full_rebuild = False
        if (
            not force_full
            and status_before.is_stale
            and status_before.reason == "partial_build"
            and self.vectors is not None
            and len(self.terms) == int(self.vectors.shape[0])
            and all(term in resumable_glossary_keys for term in self.terms)
        ):
            should_full_rebuild = False
        # difference) as long as the vectors themselves are still loaded; a full
        # re-embedding of an unchanged index would just burn API credits (R-21/22).
        if (
            not force_full
            and status_before.is_stale
            and status_before.reason == "glossary_mismatch"
            and self.vectors is not None
        ):
            should_full_rebuild = False
        # R-26: a terms/vectors row-count mismatch is corruption, not something
        # to "repair" by truncating one side (that silently mispairs rows).
        # The only safe repair is a full rebuild from the glossary.

        transaction = (
            self._rebuild_transaction(expected_term_count, current_fingerprint, glossary_hash)
            if should_full_rebuild else nullcontext()
        )
        with transaction as abort_rebuild:
            return self._build_index_terms(
                glossary_keys, embed_fn, num_threads, progress_callback, log_callback,
                current_fingerprint, glossary_hash, expected_term_count, stale_reason_before,
                stop_check, pause_check, abort_rebuild,
            )

    def _build_index_terms(self, glossary_keys: list[str], embed_fn: Callable,
                           num_threads: int, progress_callback: Optional[Callable[[int], None]],
                           log_callback: Optional[Callable], current_fingerprint: dict[str, Any],
                           glossary_hash: Optional[str], expected_term_count: int,
                           stale_reason_before: str, stop_check: Callable[[], bool],
                           pause_check: Callable[[], bool],
                           abort_rebuild: Optional[Callable[[str], None]]) -> VectorIndexBuildResult:
        should_full_rebuild = abort_rebuild is not None
        if should_full_rebuild:
            if log_callback:
                rebuild_reason = stale_reason_before or "requested"
                log_emit(log_callback, self.config, "INFO",
                         (
                             f"Performing full vector index rebuild for {len(glossary_keys)} glossary terms "
                             f"with {num_threads} threads (reason: {rebuild_reason})."
                         ),
                         module="vector_store", func="build_index")
            self._vectors_are_normalized = True
            terms_to_process = list(glossary_keys or [])
            mode = "full"
            reason = stale_reason_before or "requested"
        else:
            if self.vectors is not None:
                try:
                    if int(self.vectors.shape[1]) != int(self.embed_dim):
                        log_emit(None, self.config, "WARNING",
                                 f"Refusing incremental build_index: index dim {self.vectors.shape[1]} != config {self.embed_dim}. Rebuild required.",
                                 module="vector_store", func="build_index")
                        return VectorIndexBuildResult(
                            mode="incremental", reason="dimension_mismatch",
                            total_terms=0, processed_terms=0, successful_terms=0,
                            failed_terms=0, final_term_count=len(self.terms),
                            stale_reason_before=stale_reason_before, force_full=False,
                        )
                except Exception:
                    pass
                self._ensure_normalization_state()
            # R-22: drop vectors whose glossary term was deleted; otherwise the
            # orphans burn top-k slots and silently degrade recall.
            removed_orphans = self.prune_orphan_vectors(glossary_keys)
            if removed_orphans and log_callback:
                log_emit(log_callback, self.config, "INFO",
                         f"Removed {removed_orphans} orphan vector(s) during incremental build.",
                         module="vector_store", func="build_index")
            existing_terms_set = set(self.terms)
            terms_to_process = [t for t in (glossary_keys or []) if t not in existing_terms_set]
            mode = "incremental"
            reason = "missing_terms"

        total = len(terms_to_process)
        if total == 0:
            stopped = abort_rebuild is not None and stop_check()
            if log_callback:
                if stopped:
                    msg = "Index building stopped by user."
                elif should_full_rebuild:
                    msg = "Glossary is empty. Cleared existing vector index."
                elif not glossary_keys:
                    msg = "Glossary is empty; existing orphan vectors were removed."
                else:
                    msg = "All terms are already indexed."
                log_emit(log_callback, self.config, "INFO", msg,
                         module="vector_store", func="build_index")
            if abort_rebuild is not None:
                if stopped:
                    abort_rebuild("stopped")
                else:
                    # An empty glossary yields an empty index, not a partial build.
                    self._finish_rebuild(
                        complete=True,
                        expected_term_count=0,
                        embedding_fingerprint=current_fingerprint,
                        glossary_hash=glossary_hash,
                    )
            elif (
                stale_reason_before == "partial_build"
                and len(self.terms) == expected_term_count
                and self._index_metadata.get("complete") is False
            ):
                self._assert_vector_term_consistency()
                self._save_index_metadata(
                    embedding_fingerprint=current_fingerprint,
                    glossary_hash=glossary_hash,
                    complete=True,
                    expected_term_count=expected_term_count,
                )
                self._refresh_index_status()
            return VectorIndexBuildResult(
                mode=mode if not should_full_rebuild or glossary_keys else "skipped",
                reason="no_terms" if not glossary_keys else "already_indexed",
                total_terms=0,
                processed_terms=0,
                successful_terms=0,
                failed_terms=0,
                final_term_count=len(self.terms),
                stale_reason_before=stale_reason_before,
                force_full=should_full_rebuild,
                completed=not stopped,
            )

        if not should_full_rebuild and log_callback:
            log_emit(log_callback, self.config, "INFO",
                     f"Building index for {total} missing terms with {num_threads} threads...",
                     module="vector_store", func="build_index")

        processed_count = 0
        success_count = 0
        failed_count = 0
        stopped = False
        checkpoint_min = self._configured_checkpoint_min()
        next_checkpoint_at = len(self.terms) + max(checkpoint_min, len(self.terms) // 2)
        last_saved_rows = len(self.terms)

        def _flush_checkpoint() -> None:
            nonlocal next_checkpoint_at, last_saved_rows
            if self.vectors is None or not self.terms:
                return
            self.save_index_state(embedding_fingerprint=current_fingerprint,
                                  glossary_hash=glossary_hash)
            last_saved_rows = len(self.terms)
            next_checkpoint_at = len(self.terms) + max(checkpoint_min, len(self.terms) // 2)

        try:
            for batch_terms, ordered, errors in self._embed_batches_ordered_concurrent(
                    terms_to_process, embed_fn, num_threads, should_stop=stop_check):
                if stop_check():
                    stopped = True
                    if log_callback:
                        log_emit(log_callback, self.config, "WARNING",
                                 "Index building stopped by user.",
                                 module="vector_store", func="build_index")
                    break

                while pause_check():
                    time.sleep(0.1)
                    if stop_check():
                        stopped = True
                        break
                if stopped:
                    break

                batch_vectors = []
                batch_valid_terms = []

                for term in batch_terms:
                    if stop_check():
                        stopped = True
                        break
                    vec = ordered.get(term)
                    error = errors.get(term) if isinstance(errors, dict) else None
                    processed_count += 1

                    normalized_vec = None
                    if vec is not None:
                        try:
                            normalized_vec = self._normalize_vector(vec)
                        except ValueError as normalize_error:
                            error = str(normalize_error)

                    if normalized_vec is not None and self._check_vector_dimension(
                            normalized_vec.reshape(1, -1), term):
                        batch_vectors.append(normalized_vec)
                        batch_valid_terms.append(term)
                        success_count += 1
                        if log_callback and processed_count % 10 == 0:
                            log_emit(log_callback, self.config, "DEBUG",
                                     f"Indexed [{processed_count}/{total}]: {term}",
                                     module="vector_store", func="build_index")
                    else:
                        failed_count += 1
                        msg = f"Failed to embed term '{term}': {error}"
                        log_emit(None, self.config, "ERROR", msg,
                                 module="vector_store", func="build_index")
                        if log_callback:
                            log_emit(log_callback, self.config, "ERROR", msg,
                                     module="vector_store", func="build_index")

                    if progress_callback:
                        progress_callback(int(processed_count / total * 100))

                if batch_vectors:
                    # R-23/R-24: append into the preallocated buffer (no vstack
                    # of the whole matrix, no per-batch full-file rewrite).
                    self._append_vectors_preallocated(np.vstack(batch_vectors))
                    self.terms.extend(batch_valid_terms)
                    self._append_terms_to_lexical_index(batch_valid_terms)

                # Checkpoint after the embedding batch is paid for.  The interval
                # adapts to the current index size (max(min, n/2)), amortizing
                # the full rewrite so an interruption loses at most one interval.
                if self.terms and (
                    len(self.terms) >= next_checkpoint_at or stopped or stop_check()
                ):
                    _flush_checkpoint()

            # Final flush covers the tail rows since the last checkpoint.
            if self.terms and len(self.terms) > last_saved_rows:
                _flush_checkpoint()
        except BaseException:
            if abort_rebuild is None and self.terms and len(self.terms) > last_saved_rows:
                try:
                    _flush_checkpoint()
                except Exception:
                    pass
            raise

        # The batch iterator can stop before yielding another batch.
        stopped = stopped or stop_check()
        completed_ok = (not stopped) and failed_count == 0 and len(self.terms) >= expected_term_count
        if abort_rebuild is not None:
            if stopped or success_count == 0:
                abort_rebuild("stopped" if stopped else "failed")
            else:
                self._finish_rebuild(
                    complete=completed_ok,
                    expected_term_count=expected_term_count,
                    embedding_fingerprint=current_fingerprint,
                    glossary_hash=glossary_hash,
                )

        result = VectorIndexBuildResult(
            mode=mode,
            reason=reason,
            total_terms=total,
            processed_terms=processed_count,
            successful_terms=success_count,
            failed_terms=failed_count,
            final_term_count=len(self.terms),
            stale_reason_before=stale_reason_before,
            force_full=should_full_rebuild,
            completed=completed_ok and not stopped,
        )

        if log_callback:
            log_emit(log_callback, self.config, "INFO",
                     (
                         f"Index {mode} {'stopped' if stopped else 'completed'}. "
                         f"Successful: {success_count}/{total}, "
                         f"failed: {failed_count}, indexed terms on disk: {len(self.terms)}."
                     ),
                     module="vector_store", func="build_index")

        return result

    # --- Search ---

    def score_queries_batch(self, queries: np.ndarray, block_rows: int = 8192) -> np.ndarray:
        """Score k query vectors against every indexed term (contract R-24).

        Returns a ``(k, n)`` float32 cosine-similarity matrix, one row per
        query and one column per vector row.  Each query is L2-normalized
        independently; non-finite or zero queries yield an all-zero row.  The
        computation walks the vector matrix in ``block_rows`` chunks so peak
        memory stays bounded instead of materializing a second full copy.

        Results match :meth:`search_cosine_full` per query (atol < 1e-5).
        """
        try:
            query_matrix = np.asarray(queries, dtype=np.float32)
        except Exception:
            return np.zeros((0, 0), dtype=np.float32)
        if query_matrix.ndim == 1:
            query_matrix = query_matrix.reshape(1, -1)
        if query_matrix.ndim != 2:
            return np.zeros((0, 0), dtype=np.float32)
        query_count = int(query_matrix.shape[0])
        if query_count == 0:
            return np.zeros((0, 0), dtype=np.float32)

        with self._vector_read_guard() as vectors:
            if vectors is None or not self.terms or int(getattr(vectors, "ndim", 0)) != 2:
                return np.zeros((query_count, 0), dtype=np.float32)
            vector_count = int(vectors.shape[0])
            vector_dim = int(vectors.shape[1])
            if int(query_matrix.shape[1]) != vector_dim:
                return np.zeros((query_count, 0), dtype=np.float32)

            normalized_queries = np.array(query_matrix, dtype=np.float32, copy=True)
            finite = np.all(np.isfinite(normalized_queries), axis=1)
            norms = np.linalg.norm(normalized_queries, axis=1)
            usable = finite & np.isfinite(norms) & (norms > 0)
            normalized_queries[usable] = (
                normalized_queries[usable] / norms[usable, None]
            )
            normalized_queries[~usable] = 0.0

            vectors_are_normalized = self._ensure_normalization_state(vectors)
            try:
                chunk = max(1, int(block_rows))
            except Exception:
                chunk = 8192
            # Interval overlap needs a bound; 64M rows would already be 256 GB.
            chunk = min(chunk, 1_000_000)
            similarities = np.zeros((query_count, vector_count), dtype=np.float32)
            for start in range(0, vector_count, chunk):
                end = min(start + chunk, vector_count)
                block = np.asarray(vectors[start:end], dtype=np.float32)
                if not vectors_are_normalized:
                    block_norms = np.linalg.norm(block, axis=1, keepdims=True)
                    block_norms[block_norms == 0] = 1.0
                    block = block / block_norms
                similarities[:, start:end] = normalized_queries @ block.T
            return similarities

    def search_cosine(self, query_vec: np.ndarray, top_k: int = 10) -> list[tuple[str, float]]:
        """Return [(term, similarity_score), ...] sorted by score desc."""
        if not isinstance(top_k, int) or top_k <= 0:
            return []
        similarities = self.search_cosine_full(query_vec)
        if similarities.size == 0:
            return []

        if top_k >= len(similarities):
            ranked_idx = np.argsort(similarities)[::-1]
        else:
            part_idx = np.argpartition(similarities, -top_k)[-top_k:]
            ranked_idx = part_idx[np.argsort(similarities[part_idx])[::-1]]
        results = []
        for idx in ranked_idx:
            if idx < len(self.terms):
                results.append((self.terms[idx], float(similarities[idx])))
        return results

    def search_containment(self, query_lower: str, top_k: int = 5,
                           similarities: Optional[np.ndarray] = None) -> list[tuple[int, str]]:
        """Find terms containing the query string (case-insensitive).

        Returns [(index, term), ...] sorted by similarity if provided.
        """
        query_norm = self._normalize_term_key(query_lower)
        if not query_norm:
            return []

        # R-29: take a consistent snapshot of the inverted indexes under the
        # lexical lock, then scan outside it.  Appends copy candidate lists, so
        # a write can never raise "Set changed size during iteration".
        with self._lexical_lock:
            self._ensure_lexical_index()
            normalized_terms = self._normalized_terms
            token_to_indices = self._token_to_indices
            trigram_to_indices = self._trigram_to_indices

            candidate_indices = None
            query_tokens = [t for t in query_norm.split() if t]
            if len(query_tokens) > 1:
                # Multi-token: use token inverted index (narrowest posting list).
                indexed_hits = [list(token_to_indices[t]) for t in set(query_tokens)
                                if t in token_to_indices]
                if indexed_hits:
                    candidate_indices = min(indexed_hits, key=len)
            elif len(query_norm) >= 3:
                # Single token >= 3 chars: use trigram index for substring matching.
                trigrams = self._extract_trigrams(query_norm)
                trigram_hits = [trigram_to_indices[tg] for tg in trigrams
                                if tg in trigram_to_indices]
                if trigram_hits:
                    candidate_indices = list(set.intersection(*trigram_hits))
            else:
                # Very short single-token queries are too broad for substring scans.
                # Restrict them to exact token-index hits; otherwise return no hits.
                candidate_indices = list(token_to_indices.get(query_norm, ()))
        if candidate_indices is None:
            return []

        indices = [
            i for i in candidate_indices
            if i < len(normalized_terms) and query_norm in normalized_terms[i]
        ]
        if similarities is not None and len(indices) > 0:
            indices.sort(key=lambda i: similarities[i] if i < len(similarities) else 0, reverse=True)
        return [(i, self.terms[i]) for i in indices[:top_k]]

    def search_cosine_full(self, query_vec: np.ndarray) -> np.ndarray:
        """Return full similarity array for advanced search operations.

        The whole read runs under a reader slot: ``_close_mmap`` waits for it to
        drain, so the mapped buffer cannot be unmapped mid-matmul (P0-06).
        """
        with self._vector_read_guard() as vectors:
            if vectors is None or len(self.terms) == 0:
                return np.array([], dtype=np.float32)

            query_vec = query_vec.astype(np.float32).flatten()
            if query_vec.size != vectors.shape[1] or not np.all(np.isfinite(query_vec)):
                return np.array([], dtype=np.float32)
            query_norm = float(np.linalg.norm(query_vec))
            if not np.isfinite(query_norm) or query_norm <= 0:
                return np.zeros(vectors.shape[0], dtype=np.float32)
            query_vec = query_vec / query_norm
            vectors_are_normalized = self._ensure_normalization_state(vectors)

            num_vectors = vectors.shape[0]
            batch_size = 10000
            similarities = np.zeros(num_vectors, dtype=np.float32)

            for start_idx in range(0, num_vectors, batch_size):
                end_idx = min(start_idx + batch_size, num_vectors)
                batch = np.asarray(vectors[start_idx:end_idx], dtype=np.float32)
                if vectors_are_normalized:
                    similarities[start_idx:end_idx] = batch @ query_vec
                else:
                    norms = np.linalg.norm(batch, axis=1, keepdims=True)
                    norms[norms == 0] = 1
                    similarities[start_idx:end_idx] = (batch / norms) @ query_vec

            return similarities
