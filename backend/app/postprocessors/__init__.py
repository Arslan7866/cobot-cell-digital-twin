"""Robot program post-processors.

Each controller dialect is a subclass of PostProcessor registered by name.
Adding a new controller means writing one class and decorating it with
@register; the API and the export panel pick it up without further changes.
"""
from .base import PostProcessor, available, get, register

# Importing the modules registers the built-in processors.
from . import drl, gcode, rapid  # noqa: E402,F401

__all__ = ["PostProcessor", "available", "get", "register"]
