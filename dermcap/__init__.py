__version__ = "1.0.0"

from .tagging import components, is_balanced, strip_tags
from .metrics import score, score_batch, score_binary

__all__ = ["components", "is_balanced", "strip_tags",
           "score", "score_batch", "score_binary", "__version__"]
