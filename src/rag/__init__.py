from typing import TYPE_CHECKING

__all__ = ["RAGEngine"]

if TYPE_CHECKING:
    from .engine import RAGEngine


def __getattr__(name: str):
    if name == "RAGEngine":
        from .engine import RAGEngine

        globals()[name] = RAGEngine
        return RAGEngine
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
