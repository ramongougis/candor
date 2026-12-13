"""Candor: One-line anti-deception & honesty wrapper for open-weight LLMs (powered by sublock)."""
from .api import CandorModel, PRESETS, candor

__version__ = "0.1.0"
__all__ = ["candor", "CandorModel", "PRESETS", "__version__"]
