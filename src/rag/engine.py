"""RAG Engine facade - backward-compatible API delegating to sub-modules."""

import hashlib
import json
import os

from src.logging_helper import emit as log_emit
from .glossary_manager import GlossaryManager
from .vector_store import VectorStore, VectorIndexBuildResult, VectorIndexStatus
from .keyword_extractor import KeywordExtractor
from .search import RAGSearcher
from src.cache.lru_cache import LRUCache, cache_persist_path
from src.cache.embedding_cache import EmbeddingCache
from src.prompt.prompt_manager import PromptManager


class RAGEngine:
    """Backward-compatible facade. GUI code continues to use this class unchanged."""

    def __init__(self, config_manager, llm_client):
        self.config = config_manager
        self.llm_client = llm_client
        self.prompt_manager = PromptManager(config_manager)

        # Resolve paths relative to config dir (supports ~/env + abspath).
        resolver = getattr(self.config, "resolve_path", None)
        if callable(resolver):
            glossary_path = resolver(self.config.get("paths", "glossary_file", "glossary/glossary.json"),
                                     "glossary/glossary.json")
            vector_path = resolver(self.config.get("paths", "vector_index_file", "glossary/vector_index.npy"),
                                   "glossary/vector_index.npy")
        else:
            glossary_path = self.config.get("paths", "glossary_file", "glossary/glossary.json")
            vector_path = self.config.get("paths", "vector_index_file", "glossary/vector_index.npy")
        terms_path = os.path.join(
            os.path.dirname(vector_path) if os.path.dirname(vector_path) else ".",
            "terms_index.json",
        )
        embed_dim = self.config.get("embedding", "dimensions", 1536)

        # Initialize sub-modules
        self._glossary_mgr = GlossaryManager(glossary_path, config_manager)
        self._vector_store = VectorStore(vector_path, terms_path, embed_dim, config_manager)
        # R-21: let the status machine compare the live glossary key set lazily.
        self._vector_store.set_glossary_hash_provider(
            self.get_glossary_content_hash,
            self.get_glossary_fingerprint,
            lambda: len(self._glossary_mgr.glossary),
        )

        # Caches
        kw_cache_size = self.config.get("cache", "translation_cache_size", 50000)
        requested_embed_cache_size = self.config.get("cache", "embedding_cache_size", 5000)
        embed_cache_memory_mb = self.config.get("cache", "embedding_cache_memory_mb", 256)
        embed_cache_size, safe_embed_cache_limit = self._effective_embedding_cache_size(
            requested_embed_cache_size,
            embed_dim,
            embed_cache_memory_mb,
        )
        if embed_cache_size < max(1, self._coerce_positive_int(requested_embed_cache_size, 5000)):
            log_emit(
                None,
                self.config,
                "WARNING",
                (
                    "Clamping embedding cache capacity from "
                    f"{requested_embed_cache_size} to {embed_cache_size} entries "
                    f"for {embed_dim}-dimension vectors "
                    f"(memory budget: {embed_cache_memory_mb} MB, safe limit: {safe_embed_cache_limit})."
                ),
                module="rag_engine",
                func="__init__",
            )
        try:
            raw_ttl = float(self.config.get("cache", "cache_ttl_hours", 0) or 0)
        except Exception:
            raw_ttl = 0.0
        if raw_ttl < 0:
            raise ValueError(f"cache_ttl_hours must be >= 0, got {raw_ttl!r}")
        cache_ttl_seconds = raw_ttl * 3600.0 if raw_ttl > 0 else 0.0

        self._keyword_cache = LRUCache(
            max_size=max(1000, self._coerce_positive_int(kw_cache_size, 50000) // 10),
            ttl_seconds=cache_ttl_seconds,
            persist_path=cache_persist_path(self.config, KeywordExtractor.CACHE_FILENAME),
            autosave_every=200, autosave_interval=30.0,
        )
        # R-39: persist embeddings under a fingerprint-namespaced npz so a
        # restart does not re-pay every embedding call, and a model/dimension
        # change cannot mix incompatible vectors.
        embedding_cache_path, embedding_fingerprint = self._embedding_cache_location(vector_path)
        self._embedding_cache = EmbeddingCache(
            max_size=embed_cache_size,
            ttl_seconds=cache_ttl_seconds,
            persist_path=embedding_cache_path,
            fingerprint=embedding_fingerprint,
        )

        self._keyword_extractor = KeywordExtractor(
            llm_client, self.prompt_manager, config_manager,
            self._glossary_mgr, cache=self._keyword_cache,
        )
        self._searcher = RAGSearcher(
            self._vector_store, self._glossary_mgr, config_manager,
            llm_client, embedding_cache=self._embedding_cache,
            # R-20: live flag lambdas; stop_flag/pause_flag are initialized below,
            # and both are read lazily at interrupt checkpoints.
            should_stop=lambda: self.stop_flag,
            should_pause=lambda: self.pause_flag,
        )

        # Preserved flags for GUI pause/stop
        self.stop_flag: bool = False
        self.pause_flag: bool = False

        # Track whether we already warned about fingerprint mismatch this session
        self._fingerprint_mismatch_warned: bool = False

    @staticmethod
    def _coerce_positive_int(value, default: int) -> int:
        try:
            parsed = int(value)
        except Exception:
            parsed = default
        return max(1, parsed)

    def _embedding_cache_location(self, vector_path: str):
        try:
            fingerprint = self._vector_store.current_embedding_fingerprint()
        except Exception:
            fingerprint = {}
        try:
            fingerprint_json = json.dumps(
                fingerprint, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            )
            fingerprint_hash = hashlib.sha256(fingerprint_json.encode("utf-8")).hexdigest()[:12]
        except Exception:
            fingerprint_hash = "default"
        directory = os.path.dirname(vector_path) or "."
        return os.path.join(directory, f"embed_cache_{fingerprint_hash}.npz"), fingerprint

    @classmethod
    def _effective_embedding_cache_size(cls, requested_size, dimensions,
                                        memory_budget_mb) -> tuple[int, int]:
        requested = cls._coerce_positive_int(requested_size, 5000)
        dimension_count = cls._coerce_positive_int(dimensions, 1536)
        budget_mb = max(32, min(cls._coerce_positive_int(memory_budget_mb, 256), 4096))

        # Cached embeddings are currently Python list[float] values. A conservative
        # estimate is one list pointer plus one Python float per dimension (~36 B).
        estimated_entry_bytes = 512 + dimension_count * 36
        safe_limit = max(128, (budget_mb * 1024 * 1024) // estimated_entry_bytes)
        return min(requested, safe_limit), safe_limit

    # --- Properties for backward compat ---

    @property
    def glossary(self) -> dict:
        return self._glossary_mgr.glossary

    @glossary.setter
    def glossary(self, value):
        self._glossary_mgr.glossary = value

    @property
    def terms(self) -> list:
        return self._vector_store.terms

    @terms.setter
    def terms(self, value):
        self._vector_store.terms = value

    @property
    def vectors(self):
        return self._vector_store.vectors

    @vectors.setter
    def vectors(self, value):
        self._vector_store.vectors = value

    @property
    def glossary_path(self) -> str:
        return self._glossary_mgr.glossary_path

    @property
    def vector_path(self) -> str:
        return self._vector_store.vector_path

    @property
    def terms_path(self) -> str:
        return self._vector_store.terms_path

    @property
    def embed_dim(self):
        return self._vector_store.embed_dim

    def get_embedding_fingerprint(self) -> dict:
        return self._vector_store.current_embedding_fingerprint()

    def get_glossary_fingerprint(self) -> str:
        return self._glossary_mgr.get_content_fingerprint()

    def get_glossary_content_hash(self) -> str:
        """Hash of the glossary key set only (R-21).

        Translation-only edits must not invalidate the vector index, so this is
        the value the index status machine compares against.
        """
        try:
            keys = sorted(str(key) for key in self._glossary_mgr.glossary.keys())
        except Exception:
            return ""
        return hashlib.sha256("\n".join(keys).encode("utf-8")).hexdigest()

    def get_vector_index_status(self) -> VectorIndexStatus:
        return self._vector_store.get_index_status()

    # --- Rich metadata (R-30 / contract) ---

    def get_rich_meta(self, term: str) -> dict:
        """Return canonical rich metadata for one term; ``{}`` when unknown."""
        try:
            meta = self._glossary_mgr.get_rich_meta(term)
        except Exception:
            return {}
        if not isinstance(meta, dict) or not meta:
            return {}
        try:
            return GlossaryManager.normalize_rich_meta(meta)
        except Exception:
            return dict(meta)

    def get_rich_meta_batch(self, terms) -> dict[str, dict]:
        """Return ``{term: canonical rich meta}`` for many terms; never raises."""
        results: dict[str, dict] = {}
        try:
            iterable = list(terms or [])
        except Exception:
            return results
        for term in iterable:
            try:
                key = str(term)
            except Exception:
                continue
            results[key] = self.get_rich_meta(key)
        return results

    @property
    def _glossary_lookup(self):
        return self._glossary_mgr._glossary_lookup

    @property
    def _token_df(self):
        return self._glossary_mgr._token_df

    # --- Delegated public API ---

    def load_data(self):
        self._glossary_mgr.load()
        self._vector_store.load()

    def save_glossary(self):
        self._glossary_mgr.save()

    def save_terms_index(self):
        self._vector_store.save_terms_index()

    def clear_embedding_cache(self) -> None:
        self._embedding_cache.clear()

    def reload_embedding_runtime(self, clear_embedding_cache: bool = True) -> VectorIndexStatus:
        self._fingerprint_mismatch_warned = False
        self._vector_store.embed_dim = VectorStore._coerce_dimension(
            self.config.get("embedding", "dimensions", 1536)
        )
        self._vector_store.load()
        if clear_embedding_cache:
            self.clear_embedding_cache()
        # R-39: follow the new embedding fingerprint namespace after a model change.
        try:
            cache_path, fingerprint = self._embedding_cache_location(self.vector_path)
            self._embedding_cache.reconfigure(cache_path, fingerprint)
        except Exception as e:
            log_emit(None, self.config, "WARNING",
                     f"Failed to reconfigure embedding cache: {e}", exc=e,
                     module="rag_engine", func="reload_embedding_runtime")
        return self._vector_store.get_index_status()

    def _embed_with_cache(self, text):
        """Embed one or many terms while reusing the fingerprinted cache."""
        fingerprint = self.get_embedding_fingerprint()
        if isinstance(text, list):
            inputs = list(text)
            cached, uncached = self._embedding_cache.get_batch(inputs, fingerprint)
            if uncached:
                vectors = self.llm_client.get_embedding(uncached)
                if not isinstance(vectors, (list, tuple)) or len(vectors) != len(uncached):
                    raise ValueError(
                        f"Embedding batch returned {len(vectors) if hasattr(vectors, '__len__') else 'invalid'} "
                        f"vectors for {len(uncached)} terms"
                    )
                self._embedding_cache.put_batch(uncached, fingerprint, vectors)
                cached.update(zip(uncached, vectors))
            try:
                return [cached[term] for term in inputs]
            except KeyError as exc:
                raise ValueError(f"Embedding batch omitted term: {exc.args[0]}") from exc

        cached = self._embedding_cache.get(text, fingerprint)
        if cached is not None:
            return cached
        vector = self.llm_client.get_embedding(text)
        self._embedding_cache.put(text, fingerprint, vector)
        return vector

    def add_term(self, term, translation, rich_meta=None):
        """添加新术语并更新索引"""
        self._glossary_mgr.add_term(term, translation, rich_meta=rich_meta)
        try:
            vec = self._embed_with_cache(term)
            self._vector_store.add_vector(
                term, vec,
                embedding_fingerprint=self.get_embedding_fingerprint(),
                glossary_hash=self.get_glossary_fingerprint(),
            )
        except Exception as e:
            log_emit(None, self.config, "ERROR",
                     f"Error adding term vector: {e}", exc=e,
                     module="rag_engine", func="add_term")
        finally:
            # A failed embedding leaves the index missing a glossary key; expose
            # that immediately instead of showing a stale "ready" (R-21/F-10).
            try:
                self._vector_store.refresh_index_status()
            except Exception:
                pass

    def delete_term(self, term):
        self._glossary_mgr.delete_term(term)
        self._vector_store.delete_vector(term)

    def add_terms_batch(self, terms_dict, num_threads=1,
                        progress_callback=None, log_callback=None,
                        rich_meta=None, import_source=None, deletes=None):
        """批量添加术语并更新索引

        Semantics: default upsert. Existing indexed terms only get their
        translation/sidecar updated (no re-embedding). ``deletes`` is an
        explicit opt-in list (JSON op=delete only); GUI v1 gates it behind
        a confirmation dialog.
        """
        self._sync_stop_flags()
        self._glossary_mgr.add_terms_batch(terms_dict, rich_meta=rich_meta)
        try:
            # Expose "index does not cover the glossary key set" immediately
            # (e.g. vectorization refused/stopped below) instead of a stale ready.
            self._vector_store.refresh_index_status()
        except Exception:
            pass

        applied_deletes = 0
        if deletes:
            norm_terms = {self._glossary_mgr.normalize_term_key(t) for t in terms_dict.keys()}
            glossary_norms = {self._glossary_mgr.normalize_term_key(t): t for t in self._glossary_mgr.glossary.keys()}
            vector_norms = {self._glossary_mgr.normalize_term_key(t): t for t in self._vector_store.terms}
            vector_term_set = set(self._vector_store.terms)
            # R-25: resolve every delete first, then apply them in one batch call
            # (per-term delete_vector rewrites the whole .npy for each row).
            delete_targets: list[str] = []
            seen_targets: set[str] = set()
            for term in list(deletes):
                term_norm = self._glossary_mgr.normalize_term_key(term)
                if term_norm in norm_terms:
                    continue
                target_glossary = term if term in self._glossary_mgr.glossary else glossary_norms.get(term_norm)
                target_vector = term if term in vector_term_set else vector_norms.get(term_norm)
                if target_glossary is None and target_vector is None:
                    continue
                applied_deletes += 1
                for target in (target_glossary, target_vector):
                    if target is not None and target not in seen_targets:
                        seen_targets.add(target)
                        delete_targets.append(target)
            if delete_targets:
                deleted_glossary = self.delete_terms_batch(delete_targets)
                if deleted_glossary == 0:
                    # Pure vector-only orphans: delete_terms_batch skips the
                    # vector layer when no glossary key matched.
                    self._vector_store.delete_vectors_batch(delete_targets)
            if applied_deletes and log_callback:
                log_emit(log_callback, self.config, "INFO",
                         f"Applied {applied_deletes} explicit delete operations from import.",
                         module="rag_engine", func="add_terms_batch")
            elif applied_deletes:
                log_emit(None, self.config, "INFO",
                         f"Applied {applied_deletes} explicit delete operations from import.",
                         module="rag_engine", func="add_terms_batch")

        # Identify new terms needing embedding (build set once, O(N)).
        existing_indexed = set(self._vector_store.terms)
        new_terms = [t for t in terms_dict if t not in existing_indexed]
        if not new_terms:
            if log_callback:
                log_emit(log_callback, self.config, "INFO",
                         "No new terms to vectorize.",
                         module="rag_engine", func="add_terms_batch")
            return

        if log_callback:
            log_emit(log_callback, self.config, "INFO",
                     f"Starting vectorization for {len(new_terms)} new terms with {num_threads} threads...",
                     module="rag_engine", func="add_terms_batch")

        self._vector_store.add_vectors_batch(
            new_terms,
            embed_fn=self._embed_with_cache,
            num_threads=num_threads,
            progress_callback=progress_callback,
            log_callback=log_callback,
            index_extra={"source": dict(import_source) if isinstance(import_source, dict) else {}},
            embedding_fingerprint=self.get_embedding_fingerprint(),
            glossary_hash=self.get_glossary_fingerprint(),
            should_stop=lambda: self.stop_flag,
            should_pause=lambda: self.pause_flag,
        )

    def delete_terms_batch(self, terms_list):
        deleted = self._glossary_mgr.delete_terms_batch(terms_list)
        if deleted > 0:
            self._vector_store.delete_vectors_batch(terms_list)
        return deleted

    def build_index(self, num_threads=1, progress_callback=None,
                    log_callback=None, force_full: bool = True) -> VectorIndexBuildResult:
        self._sync_stop_flags()
        return self._vector_store.build_index(
            glossary_keys=list(self._glossary_mgr.glossary.keys()),
            embed_fn=self._embed_with_cache,
            num_threads=num_threads,
            progress_callback=progress_callback,
            log_callback=log_callback,
            force_full=force_full,
            embedding_fingerprint=self.get_embedding_fingerprint(),
            glossary_hash=self.get_glossary_fingerprint(),
            should_stop=lambda: self.stop_flag,
            should_pause=lambda: self.pause_flag,
        )

    def extract_local_keywords(self, text, log_callback=None, return_debug: bool = False):
        return self._keyword_extractor.extract_local(
            text, log_callback=log_callback, return_debug=return_debug,
        )

    def extract_keywords(self, text, log_callback=None, return_debug: bool = False):
        return self._keyword_extractor.extract(
            text,
            log_callback=log_callback,
            return_debug=return_debug,
        )

    def save_keyword_cache(self) -> None:
        self._keyword_cache.save_to_disk()

    def search_local_terms(self, query_list, threshold=0.8, log_callback=None,
                           return_debug=False, source_text=None):
        """Search the glossary with deterministic/lexical recall only."""
        return self._searcher.search(
            query_list, source_text=source_text, threshold=threshold,
            return_debug=return_debug, log_callback=log_callback, local_only=True,
        )

    def search_terms(self, query_list, threshold=0.8, log_callback=None,
                     top_k=3, return_debug=False, source_text=None):
        # Warn once per session if embedding model differs from index
        if not self._fingerprint_mismatch_warned:
            status = self._vector_store.get_index_status()
            if status.is_stale and status.reason == "fingerprint_mismatch":
                self._fingerprint_mismatch_warned = True
                stored = status.stored_fingerprint or {}
                current = status.current_fingerprint or {}
                log_emit(
                    log_callback, self.config, "WARNING",
                    (
                        f"[RAG] Vector index model mismatch - "
                        f"index built with model='{stored.get('model', '?')}' "
                        f"url='{stored.get('base_url', '?')}', "
                        f"but current config uses model='{current.get('model', '?')}' "
                        f"url='{current.get('base_url', '?')}'. "
                        f"Vector search will be skipped. Please rebuild the index."
                    ),
                    module="rag_engine", func="search_terms",
                )

        return self._searcher.search(
            keywords=query_list,
            source_text=source_text,
            threshold=threshold,
            top_k=top_k,
            return_debug=return_debug,
            log_callback=log_callback,
        )

    def _sync_stop_flags(self):
        """Sync facade flags to vector store."""
        self._vector_store.stop_flag = self.stop_flag
        self._vector_store.pause_flag = self.pause_flag
