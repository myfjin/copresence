"""copresence — associative memory for event streams.

Link moments by co-presence (what was THERE), not just similarity (what it
RESEMBLES). A complement to embedding recall, not a replacement.
"""
from .core import Store, ref
from .recall import (discover_deep, discover_regular, hash_embedder, probe,
                     st_embedder, warm)

__version__ = "0.1.0"
__all__ = ["Store", "ref", "hash_embedder", "st_embedder",
           "discover_regular", "discover_deep", "warm", "probe", "__version__"]
