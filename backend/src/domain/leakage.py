"""Compatibility name for leakage-oriented isolation checks."""

from .isolation import *  # noqa: F401,F403
from . import isolation as _implementation

globals().update({name: getattr(_implementation, name) for name in dir(_implementation) if not name.startswith("_")})
