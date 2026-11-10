"""Strategy interface matching RL-EDA sampling/update responsibilities."""
from abc import ABC, abstractmethod


class Abstract_EDA(ABC):
    @abstractmethod
    def sample_solutions(self, batch_size=None):
        """Draw a fresh population and retain its behavior contexts."""

    @abstractmethod
    def updateDistribution(self, solutionList, scoreList):
        """Update from the last sampled population and its objective values."""
