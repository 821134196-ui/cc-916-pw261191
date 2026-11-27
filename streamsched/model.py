"""A tiny, deterministic stand-in for a GPU inference model.

``simulate`` is a pure function of (request id, tokens already cached,
next step); the "KV cache" is the paged storage in :mod:`streamsched.pages`.
Token ids produced by this function are the *output* tokens; they are chosen
so that any cross-request contamination of the page storage shows up as an
obviously wrong token stream in the tests.

Design:

* ``vocab`` is small (default 64), every token is ``int``.
* The next token depends on the request's identity salt, the full logical
  history and the step index, so two requests with identical prompts *do*
  diverge immediately — fork tests can therefore catch a leaked tail page by
  comparing the two streams.
* ``history[-1]`` is the prompt when called for the first step, and each
  returned token is appended to the history for the next call.

The model never touches the page table; it only receives the logical token
list the scheduler materialises from the request's page table.  That is the
point: the storage bug class (sharing a writable page, reclaiming too early,
mis-indexing a prefix) cannot hide behind the model.
"""

from __future__ import annotations

import hashlib
from typing import List, Optional

__all__ = ["TinyModel", "token_text"]


class TinyModel:
    """Deterministic next-token oracle with a little history dependence."""

    def __init__(self, vocab: int = 64) -> None:
        if vocab < 8:
            raise ValueError("vocab must be at least 8")
        self.vocab = vocab

    # ------------------------------------------------------------------ #
    def _mix(self, request_id: str, history: List[int], step: int) -> int:
        digest = hashlib.blake2b(digest_size=8)
        digest.update(request_id.encode())
        digest.update(b"\x00")
        digest.update(",".join(map(str, history[-8:])).encode())
        digest.update(b"\x00")
        digest.update(str(step).encode())
        return int.from_bytes(digest.digest(), "big") % self.vocab

    def simulate(
        self, request_id: str, history: List[int], step: int
    ) -> int:
        """Return the token that follows *history* for this request."""
        if not history:
            raise ValueError("cannot simulate with an empty history")
        return self._mix(request_id, history, step)

    def simulate_batch(self, request_id: str, history: List[int], step: int,
                       n: int) -> List[int]:
        out: List[int] = []
        local = list(history)
        for i in range(n):
            tok = self.simulate(request_id, local, step + i)
            local.append(tok)
            out.append(tok)
        return out


def token_text(token: Optional[int]) -> str:
    return "-" if token is None else f"{token:02d}"
