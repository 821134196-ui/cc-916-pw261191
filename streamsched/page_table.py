"""Per-request page tables: which physical pages hold a request's cache.

A table owns exactly one reference to every page it lists; the pool's
reference count therefore says how many tables (plus the prefix cache) still
need a page.  Tables are what makes sharing visible on a request:

* ``assign(pages)`` points the table at a list of pages (the shared prefix),
  adding one reference to each and releasing whatever it held before;
* ``append(token)`` appends one token, allocating a page at a boundary;
* ``last_page`` may be shared, in which case the caller must copy it before
  writing — :meth:`needs_cow` makes that decision, and
  :meth:`set_last` installs the private copy.

Page boundaries are always global multiples of ``page_tokens`` because every
prefix match starts at token 0 and every table's page 0 starts at token 0.
"""

from __future__ import annotations

from typing import Iterable, List, Optional

from .pages import Page, PagePool

__all__ = ["PageTable"]


class PageTable:
    """An ordered list of pages owned by one request."""

    __slots__ = ("pool", "_pages", "_length")

    def __init__(self, pool: PagePool) -> None:
        self.pool = pool
        self._pages: List[Page] = []
        self._length = 0

    # ------------------------------------------------------------------ #
    # read side
    # ------------------------------------------------------------------ #
    def pages(self) -> List[Page]:
        """Snapshot of the owned pages, in token order."""
        return list(self._pages)

    @property
    def length(self) -> int:
        """Number of tokens currently held in the table."""
        return self._length

    @property
    def num_pages(self) -> int:
        return len(self._pages)

    @property
    def last_page(self) -> Optional[Page]:
        return self._pages[-1] if self._pages else None

    def token_at(self, index: int) -> int:
        if not 0 <= index < self._length:
            raise IndexError(f"token index {index} out of range (len={self._length})")
        page, offset = divmod(index, self.pool.page_tokens)
        token = self._pages[page].tokens[offset]
        if token is None:
            raise AssertionError(f"hole at token {index} of page {self._pages[page].pid}")
        return token

    def tokens(self) -> List[int]:
        """Logical contents of the cache: the request's model state."""
        out: List[int] = []
        for page in self._pages:
            if page.length == page.size:
                out.extend(t for t in page.tokens if t is not None)
            else:
                out.extend(t for t in page.tokens[: page.length] if t is not None)
        if len(out) != self._length:
            raise AssertionError(
                f"table length bookkeeping is off: {len(out)} != {self._length}"
            )
        return out

    # ------------------------------------------------------------------ #
    # ownership
    # ------------------------------------------------------------------ #
    def assign(self, pages: Iterable[Page]) -> None:
        """Re-point the table at *pages*, taking one reference to each.

        References to the new pages are taken before the old ones are dropped,
        so re-assigning pages the table already owns is safe.
        """
        new_pages = list(pages)
        for page in new_pages:
            self.pool.addref(page)
        old_pages = self._pages
        self._pages = new_pages
        self._length = sum(page.length for page in new_pages)
        for page in old_pages:
            self.pool.release(page)

    def release_all(self) -> None:
        """Drop every reference held by the table (finish or cancel)."""
        pages, self._pages = self._pages, []
        self._length = 0
        for page in pages:
            self.pool.release(page)

    # ------------------------------------------------------------------ #
    # write side
    # ------------------------------------------------------------------ #
    def needs_cow(self) -> bool:
        """True if the tail page is shared and still has room to append into."""
        page = self.last_page
        return page is not None and not page.is_full and page.refcount > 1

    def set_last(self, page: Page) -> None:
        """Replace the tail page (installing a private copy), releasing the old."""
        if not self._pages:
            raise AssertionError("cannot set the last page of an empty table")
        old = self._pages[-1]
        if old is page:
            return
        self._pages[-1] = page
        self._length += page.length - old.length
        self.pool.release(old)

    def append(self, token: int) -> Page:
        """Append one token, taking a fresh page at a full-page boundary.

        Refuses to write into a page with more than one reference: that is the
        invariant that keeps shared prefixes from being silently modified.
        """
        if not self._pages or self._pages[-1].is_full:
            page = self.pool.allocate(owners=1)
            self._pages.append(page)
        page = self._pages[-1]
        if page.refcount != 1:
            raise AssertionError(
                f"append into shared page {page.pid} (refs={page.refcount}); "
                "copy it first"
            )
        if page.length >= page.size:
            raise AssertionError(f"page {page.pid} is already full")
        page.tokens[page.length] = token
        page.length += 1
        self._length += 1
        return page

    def full_page_count(self) -> int:
        """Number of leading pages that are completely filled."""
        count = 0
        for page in self._pages:
            if not page.is_full:
                break
            count += 1
        return count

    def __len__(self) -> int:
        return len(self._pages)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"PageTable(len={self._length}, pids={[p.pid for p in self._pages]})"
