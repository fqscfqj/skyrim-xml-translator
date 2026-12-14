from typing import TYPE_CHECKING

__all__ = ["LRUCache", "TranslationCache", "EmbeddingCache"]

if TYPE_CHECKING:
    from .lru_cache import LRUCache
    from .translation_cache import TranslationCache
    from .embedding_cache import EmbeddingCache


def __getattr__(name: str):
    if name == "LRUCache":
        from .lru_cache import LRUCache as value
    elif name == "TranslationCache":
        from .translation_cache import TranslationCache as value
    elif name == "EmbeddingCache":
        from .embedding_cache import EmbeddingCache as value
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
