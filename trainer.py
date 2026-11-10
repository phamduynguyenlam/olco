"""Compatibility facade for the environment loop and checkpoint loader."""
from environment.runner import ARCHITECTURE, METRICS, train
from utils.checkpoints import load_checkpoint
from eda_strategies.OLCO import gradient_norm
