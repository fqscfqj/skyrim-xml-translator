"""Translation LRU with source-selective eviction across policies and restarts."""

from collections.abc import Iterable
from typing import Optional

from src.cache.lru_cache import LRUCache, _coerce_positive_int, _coerce_ttl


class TranslationCache:
    _KEY_PREFIX = "tc_v3:"
    # Policy fingerprints belong to entries, so all variants share one bounded
    # LRU and are removed together when a source is invalidated.
    FILENAME = "translations_v3.json"

    def __init__(self, max_size: int = 50000, persist_path: Optional[str] = None,
                 ttl_seconds: float = 0):
        coerced = _coerce_positive_int(max_size, 50000)
        ttl = _coerce_ttl(ttl_seconds)
        self._cache = LRUCache(max_size=coerced, persist_path=persist_path,
                               ttl_seconds=ttl)

    def get(self, source_text: str, prompt_style: str, target_lang: str,
            context_key: str = "") -> Optional[str]:
        key = self._make_key(source_text, prompt_style, target_lang, context_key)
        return self._cache.get(key)

    def put(self, source_text: str, prompt_style: str, target_lang: str,
            translation: str, context_key: str = "") -> None:
        key = self._make_key(source_text, prompt_style, target_lang, context_key)
        self._cache.put(key, translation)

    def invalidate_by_sources(self, sources: Iterable[str]) -> int:
        """Drop all style/language/context variants of the exact source strings."""
        hashes = {LRUCache.make_key(source) for source in set(sources)}
        if not hashes:
            return 0
        return self._cache.invalidate_where(
            lambda key: key.startswith(self._KEY_PREFIX)
            and key[len(self._KEY_PREFIX):].partition(":")[0] in hashes
        )

    def invalidate_by_style(self, prompt_style: str) -> None:
        """Drop entries for one style, preserving the legacy full-clear fallback."""
        style = str(prompt_style or "").strip() or "default"
        removed = self._cache.invalidate_where(
            lambda key: key.startswith(self._KEY_PREFIX)
            and key.partition(":")[2].partition(":")[2].rpartition(":")[0] == style
        )
        if removed == 0:
            self._cache.clear()

    def invalidate_version(self, prefix: str | None = None) -> None:
        """Drop keys not under the current version prefix."""
        want = prefix or self._KEY_PREFIX
        self._cache.invalidate_where(lambda key: not key.startswith(want))

    def invalidate_all(self) -> None:
        self._cache.clear()

    def save(self) -> None:
        self._cache.save_to_disk()

    def load(self) -> None:
        self._cache.load_from_disk()

    def size(self) -> int:
        return self._cache.size()

    @classmethod
    def _make_key(cls, source: str, style: str, lang: str, context_key: str = "") -> str:
        # Neither source content nor the policy/configuration is stored in cleartext keys.
        style_norm = str(style or "").strip() or "default"
        source_hash = LRUCache.make_key(source)
        digest = LRUCache.make_key(source_hash, style_norm, lang, context_key)
        return f"{cls._KEY_PREFIX}{source_hash}:{style_norm}:{digest}"
