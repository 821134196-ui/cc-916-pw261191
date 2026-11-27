"""Prefix sharing: one physical copy of every common block.

Two requests that start with the same tokens must not store the prefix twice.
The :class:`PrefixCache` keeps a radix tree of cached pages:

    root ─[block0]─ node ─[block1]─ node ─[block2]─ ...

An internal node is a *full* ``page_tokens``-token block, i.e. exactly one
full page, aligned at page boundaries: sharing it costs one reference and
zero copying.  A leaf may additionally be a *partial* block — the final page
of a finished request.  A request that adopts a partial block and then keeps
appending must copy it first (copy-on-write), because the cached page is
still someone else's.

Each node owns one reference from the tree.  A request matching a prefix
*adopts* the matched pages into its :class:`~streamsched.page_table.PageTable`
(one more reference each); the pages are then immutable because every writer
first copies anything with ``refcount > 1``.

Publishing is incremental: a page is offered to the tree the moment it fills
up, so a concurrently running request can already share it.  The partial tail
is published when a request finishes.  Only missing blocks create nodes, so
two requests that produced identical blocks converge on one physical copy;
the losing copy stays private to its request until the table is released.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

from .pages import Page, PagePool

__all__ = ["BlockKey", "PrefixCache", "PrefixHit"]


class BlockKey:
    """Identity of one cache block: the exact token tuple of a page."""

    __slots__ = ("tokens",)

    def __init__(self, tokens: Iterable[int]) -> None:
        self.tokens: Tuple[int, ...] = tuple(tokens)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, BlockKey) and self.tokens == other.tokens

    def __hash__(self) -> int:
        return hash(self.tokens)

    def __len__(self) -> int:
        return len(self.tokens)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"BlockKey{self.tokens}"


class PrefixHit:
    """A matched prefix: the matched pages and the token length they hold."""

    __slots__ = ("pages", "length")

    def __init__(self, pages: List[Page], length: int) -> None:
        self.pages = pages
        self.length = length

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"PrefixHit(len={self.length}, pids={[p.pid for p in self.pages]})"


class _Node:
    __slots__ = ("page", "children")

    def __init__(self, page: Page) -> None:
        self.page = page
        self.children: Dict[BlockKey, "_Node"] = {}


class PrefixCache:
    """Radix tree of cached pages, shared by every request on the server."""

    def __init__(self, pool: PagePool) -> None:
        self.pool = pool
        self.page_tokens = pool.page_tokens
        self.root: Dict[BlockKey, _Node] = {}
        self.lookups = 0
        self.hits = 0
        self.nodes_created = 0

    # ------------------------------------------------------------------ #
    # lookup / share
    # ------------------------------------------------------------------ #
    def lookup(self, tokens: List[int]) -> PrefixHit:
        """Longest run of cached pages matching the start of *tokens*.

        Full blocks are matched greedily while they fit.  At the end of the
        run we also try the partial-block leaves of the current level, which
        lets a request that repeats a finished request's prompt reuse its
        final page as well.
        """
        self.lookups += 1
        size = self.page_tokens
        pages: List[Page] = []
        level = self.root
        pos = 0
        while True:
            if pos + size <= len(tokens):
                node = level.get(BlockKey(tokens[pos : pos + size]))
                if node is not None:
                    pages.append(node.page)
                    level = node.children
                    pos += size
                    continue
            # No full block here: accept the longest matching partial leaf.
            best: Optional[Tuple[BlockKey, _Node]] = None
            for key, node in level.items():
                if node.children or len(key) >= size:
                    continue  # not a terminal partial block
                if len(key) > len(tokens) - pos:
                    continue
                if tuple(tokens[pos : pos + len(key)]) != key.tokens:
                    continue
                if best is None or len(key) > len(best[0]):
                    best = (key, node)
            if best is not None:
                pages.append(best[1].page)
                pos += len(best[0])
            break
        if pages:
            self.hits += 1
        return PrefixHit(pages, pos)

    def detach(self, pages: Iterable[Page]) -> None:
        """Drop one reference per page (the table is giving them up)."""
        for page in pages:
            self.pool.release(page)

    # ------------------------------------------------------------------ #
    # publishing
    # ------------------------------------------------------------------ #
    def publish(self, pages: Iterable[Page], include_partial: bool = False) -> int:
        """Index a request's pages in order; returns new nodes created.

        Every full page becomes (or reuses) a node.  With ``include_partial``
        the final partial page is indexed as a leaf — only done when the
        request finishes, since an in-flight partial page will still change.
        A node that is already indexed under the same key is reused: the
        caller's physical page stays private to its table.
        """
        size = self.page_tokens
        level = self.root
        created = 0
        for page in pages:
            if page.length == 0:
                break
            partial = page.length < size
            if partial and not include_partial:
                break
            key = BlockKey(page.contents())
            node = level.get(key)
            if node is None:
                node = _Node(page)
                self.pool.addref(page)
                level[key] = node
                created += 1
            level = node.children
            if partial:
                break
        self.nodes_created += created
        return created

    def clear(self) -> None:
        """Drop every tree reference (request tables keep their own)."""
        stack = [self.root]
        self.root = {}
        while stack:
            for node in stack.pop().values():
                self.pool.release(node.page)
                stack.append(node.children)

    def evict_leaf(self) -> bool:
        """Drop one evictable leaf page (deepest, then oldest).  LRU-ish.

        Only leaves are evictable: removing an interior page would make the
        deeper cached blocks unreachable by key even though their prefixes
        are still needed to reconstruct them.  Returns ``False`` if the tree
        holds no leaf (i.e. it is empty).  This is what makes eviction safe
        and cheap under memory pressure.
        """
        candidates: List[Tuple[int, Tuple[int, ...], Dict[BlockKey, _Node], BlockKey]] = []
        stack = [(self.root, ())]
        while stack:
            level, path = stack.pop()
            for key, node in level.items():
                if node.children:
                    stack.append((node.children, path + key.tokens))
                else:
                    candidates.append((-(len(path) + len(key)), path, level, key))
        if not candidates:
            return False
        # Deepest first; ties broken by the key tuple for determinism.
        candidates.sort(key=lambda c: (c[0], c[1], c[3].tokens))
        _, _, parent, key = candidates[0]
        node = parent.pop(key)
        self.pool.release(node.page)
        return True

    # ------------------------------------------------------------------ #
    # diagnostics
    # ------------------------------------------------------------------ #
    def num_blocks(self) -> int:
        count = 0
        stack = [self.root]
        while stack:
            for node in stack.pop().values():
                count += 1
                stack.append(node.children)
        return count

    def reachable_pages(self) -> List[Page]:
        out: List[Page] = []
        stack = [self.root]
        while stack:
            for node in stack.pop().values():
                out.append(node.page)
                stack.append(node.children)
        return out

    def check(self) -> None:
        seen = set()
        stack = [self.root]
        while stack:
            for key, node in stack.pop().items():
                page = node.page
                assert page.pid not in seen, f"page {page.pid} appears twice in tree"
                seen.add(page.pid)
                assert page.refcount >= 1, f"indexed page {page.pid} is unreferenced"
                assert page.contents() == key.tokens, (
                    f"block key {key.tokens} != page {page.pid} contents"
                )
                if page.length < self.page_tokens:
                    assert not node.children, f"partial page {page.pid} has children"
                assert page.length > 0, f"indexed page {page.pid} is empty"
                stack.append(node.children)
