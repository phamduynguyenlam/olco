"""Shared OLCO benchmark evaluators and instance loaders."""
from .bot import BestOfTraps
from .loaders import make_benchmark
from .nasbench101 import NASBench101
from .nk import NK
from .qubo import QUBO

__all__ = ["QUBO", "NK", "BestOfTraps", "NASBench101", "make_benchmark"]
