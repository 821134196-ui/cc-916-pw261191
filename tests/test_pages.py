"""Low-level tests for the page pool and page tables."""

import unittest

from streamsched.pages import OutOfPages, PagePool
from streamsched.page_table import PageTable


class PagePoolTests(unittest.TestCase):
    def test_allocate_release_roundtrip(self):
        pool = PagePool(4, 8)
        self.assertEqual(pool.num_free, 4)
        page = pool.allocate()
        self.assertEqual(page.refcount, 1)
        self.assertEqual(pool.num_free, 3)
        pool.release(page)
        self.assertEqual(page.refcount, 0)
        self.assertEqual(pool.num_free, 4)
        self.assertEqual(pool.total_allocations, 1)
        self.assertEqual(pool.total_reclaims, 1)
        pool.check()

    def test_exhaustion_raises(self):
        pool = PagePool(2, 4)
        pool.allocate()
        pool.allocate()
        with self.assertRaises(OutOfPages):
            pool.allocate()
        pool.check()

    def test_double_release_is_rejected(self):
        pool = PagePool(2, 4)
        page = pool.allocate()
        pool.release(page)
        with self.assertRaises(AssertionError):
            pool.release(page)

    def test_shared_page_is_frozen_and_unwritten(self):
        pool = PagePool(4, 4)
        page = pool.allocate()
        page.tokens[0] = 7
        page.length = 1
        pool.addref(page)
        self.assertEqual(page.refcount, 2)
        page.tokens[0] = 99  # direct write is caught by check()
        with self.assertRaises(AssertionError):
            pool.check()
        pool.release(page)
        self.assertIsNone(page.frozen)
        pool.release(page)
        pool.check()

    def test_copy_page_makes_independent_storage(self):
        pool = PagePool(4, 4)
        page = pool.allocate()
        page.tokens[:2] = [1, 2]
        page.length = 2
        pool.addref(page)
        copy = pool.copy_page(page)
        self.assertIsNot(page, copy)
        self.assertEqual(copy.contents(), (1, 2))
        copy.tokens[2] = 3
        copy.length = 3
        self.assertEqual(page.contents(), (1, 2))
        self.assertEqual(page.refcount, 2)
        pool.release(page)
        pool.release(page)
        pool.release(copy)
        pool.check()


class PageTableTests(unittest.TestCase):
    def test_append_spans_pages_and_reads_back(self):
        pool = PagePool(8, 4)
        table = PageTable(pool)
        tokens = [10, 11, 12, 13, 14, 15]
        for t in tokens:
            table.append(t)
        self.assertEqual(table.tokens(), tokens)
        self.assertEqual(table.num_pages, 2)
        self.assertEqual(table.full_page_count(), 1)
        self.assertEqual([table.token_at(i) for i in range(len(tokens))], tokens)
        table.release_all()
        self.assertEqual(pool.num_free, 8)

    def test_append_into_shared_page_is_refused(self):
        pool = PagePool(8, 4)
        table = PageTable(pool)
        table.append(1)
        page = table.last_page
        pool.addref(page)  # simulate another owner
        with self.assertRaises(AssertionError):
            table.append(2)
        self.assertTrue(table.needs_cow())

    def test_set_last_after_cow_keeps_length(self):
        pool = PagePool(8, 4)
        a, b = PageTable(pool), PageTable(pool)
        a.append(1)
        a.append(2)
        b.assign(a.pages())
        copy = pool.copy_page(a.last_page)
        b.set_last(copy)
        b.append(3)
        self.assertEqual(a.tokens(), [1, 2])
        self.assertEqual(b.tokens(), [1, 2, 3])
        self.assertEqual(a.last_page.contents(), (1, 2))
        a.release_all()
        b.release_all()
        pool.check()

    def test_assign_is_safe_with_overlapping_pages(self):
        pool = PagePool(8, 4)
        a = PageTable(pool)
        for t in [1, 2, 3, 4, 5]:
            a.append(t)
        # Re-assigning a subset must not free the pages it keeps.
        a.assign(a.pages()[:1])
        self.assertEqual(a.tokens(), [1, 2, 3, 4])
        a.release_all()
        self.assertEqual(pool.num_free, 8)


if __name__ == "__main__":
    unittest.main()
