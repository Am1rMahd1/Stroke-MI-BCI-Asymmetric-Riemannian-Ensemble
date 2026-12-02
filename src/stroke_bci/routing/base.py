from abc import ABC, abstractmethod
from typing import Any, List, Optional


class BaseChannelSelector(ABC):
    """Abstract interface for EEG channel routing policies."""

    @abstractmethod
    def get_channels(self, mode: str, location: Any = None, paralysis_side: Any = None) -> Optional[List[str]]:
        """Return list of channel names, or None to retain all EEG channels."""