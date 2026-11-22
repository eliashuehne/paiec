"""Continual learners, one module per direction (docs/cl.md, section 7)."""

from .static import FrozenLfHL, RefitLfHL

__all__ = ["FrozenLfHL", "RefitLfHL"]
