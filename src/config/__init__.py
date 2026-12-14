from typing import TYPE_CHECKING

__all__ = ["ConfigManager"]

if TYPE_CHECKING:
    from .manager import ConfigManager


def __getattr__(name: str):
    if name == "ConfigManager":
        from .manager import ConfigManager

        globals()[name] = ConfigManager
        return ConfigManager
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
