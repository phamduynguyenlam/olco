"""Benchmark objectives and the online evaluation loop."""
from .qubo import QUBO
from .nk import NK
from .bot import BestOfTraps
from .loaders import make_benchmark

__all__ = ["QUBO", "NK", "BestOfTraps", "make_benchmark"]
