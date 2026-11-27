"""Streaming inference over a fixed-size paged cache — CPU simulation.

Public API::

    from streamsched import Scheduler
    s = Scheduler(num_pages=64, page_tokens=8)
    s.submit("a", prompt, max_new_tokens=16)
    s.run_all()

The pieces, each with its own module docstring:

* :mod:`streamsched.pages` — fixed-size pages and a reference-counted pool;
* :mod:`streamsched.page_table` — per-request ordered page lists;
* :mod:`streamsched.prefix_cache` — radix tree of shareable blocks;
* :mod:`streamsched.scheduler` — the streaming request scheduler;
* :mod:`streamsched.model` — the deterministic simulated model.
"""

from .model import TinyModel
from .page_table import PageTable
from .pages import OutOfPages, Page, PagePool
from .prefix_cache import BlockKey, PrefixCache, PrefixHit
from .scheduler import Request, RequestState, Scheduler, SchedulerError, Stats

__all__ = [
    "BlockKey",
    "OutOfPages",
    "Page",
    "PagePool",
    "PageTable",
    "PrefixCache",
    "PrefixHit",
    "Request",
    "RequestState",
    "Scheduler",
    "SchedulerError",
    "Stats",
    "TinyModel",
]

__version__ = "1.0.0"
