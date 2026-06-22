"""Google ADK AIOps agent package."""

try:
    from . import agent
except ModuleNotFoundError:
    agent = None  # type: ignore[assignment]

__all__ = ["__version__", "agent"]

__version__ = "0.1.0"
