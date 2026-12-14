from typing import TYPE_CHECKING

__all__ = ["Translator"]

if TYPE_CHECKING:
    from .translator import Translator


def __getattr__(name: str):
    if name == "Translator":
        from .translator import Translator

        globals()[name] = Translator
        return Translator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
