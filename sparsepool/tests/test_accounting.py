"""Tests for the incremental bookkeeping: counters, free-slot reuse, upgrade.

Covers the maintained ``pool_stats`` / ``free_slots`` tables:

* the counters and free-slot index always match a full-scan recomputation,
  including after refusals, snapshot create/delete and concurrent writers;
* released physical blocks are reused before the pool grows;
* a legacy database (old schema, no bookkeeping tables) is upgraded once:
  two-volume data and an existing snapshot keep working unchanged.

Run:  python3 -m unittest tests.test_accounting -v
"""

from __future__ import annotations

import os
import random
import sqlite3
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from store import StorageError, Store  # noqa: E402

# The schema as it existed before pool_stats / free_slots were introduced.
LEGACY_SCHEMA = """
CREATE TABLE pool (
    id   INTEGER PRIMARY KEY AUTOINCREMENT,
    data BLOB    NOT NULL,
    refs INTEGER NOT NULL DEFAULT 0 CHECK (refs >= 0)
);
CREATE TABLE volumes (
    name        TEXT    PRIMARY KEY,
    block_count INTEGER NOT NULL CHECK (block_count > 0)
);
CREATE TABLE snapshots (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at  TEXT    NOT NULL,
    prod_blocks INTEGER NOT NULL
);
CREATE TABLE prod_blocks (
    lba     INTEGER PRIMARY KEY,
    phys_id INTEGER NOT NULL REFERENCES pool(id)
);
CREATE TABLE test_blocks (
    lba     INTEGER PRIMARY KEY,
    phys_id INTEGER NOT NULL REFERENCES pool(id)
);
CREATE TABLE snap_blocks (
    snapshot_id INTEGER NOT NULL REFERENCES snapshots(id) ON DELETE CASCADE,
    lba         INTEGER NOT NULL,
    phys_id     INTEGER NOT NULL REFERENCES pool(id),
    PRIMARY KEY (snapshot_id, lba)
);
CREATE INDEX idx_snap_blocks_phys ON snap_blocks(phys_id);
"""


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = os.path.join(self.tmp.name, "t.db")
        self.s = Store(self.db)
        self.s.init_db()

    def tearDown(self):
        self.tmp.cleanup()

    def raw(self):
        conn = sqlite3.connect(self.db)
        conn.row_factory = sqlite3.Row
        return conn


class CountersMatchFullScan(Base):
    def test_soak_keeps_counters_and_free_slots_consistent(self):
        rng = random.Random(9876)
        self.s.setup(24, 10, 10)
        for step in range(500):
            op = rng.random()
            try:
                if op < 0.40:
                    self.s.write_prod(rng.randrange(10),
                                      rng.choice([b"a", b"b", b"c", b"d"]))
                elif op < 0.80:
                    self.s.write_test(rng.randrange(10),
                                      rng.choice([b"a", b"e", b"f", b"g"]))
                elif op < 0.90:
                    self.s.create_snapshot()
                elif self.s.summary()["snapshots"]:
                    self.s.delete_snapshot(1)
            except StorageError:
                pass
            # Every committed state must agree with an independent full scan.
            self.s.verify_accounting()

    def test_refused_write_leaves_counters_untouched(self):
        self.s.setup(6, 4, 4)
        self.s.write_test(0, b"keep")
        self.s.write_test(1, b"keep2")
        before = self.s.summary()
        with self.assertRaises(StorageError):
            self.s.write_test(2, b"no")
        after = self.s.summary()
        self.assertEqual(before, after)
        self.s.verify_accounting()

    def test_refused_snapshot_leaves_counters_untouched(self):
        self.s.setup(6, 4, 4)
        for i in range(4):
            self.s.write_prod(i, f"p{i}".encode())
        self.s.write_test(0, b"a")
        self.s.write_test(1, b"b")
        before = self.s.summary()
        with self.assertRaises(StorageError):
            self.s.create_snapshot()
        self.assertEqual(before, self.s.summary())
        self.s.verify_accounting()

    def test_overwrite_path_counters(self):
        self.s.setup(10, 4, 4)
        self.s.write_prod(0, b"v1")
        self.s.write_test(0, b"t1")
        # In-place overwrites spend no physical block.
        used_before = self.s.summary()["used_physical_blocks"]
        self.s.write_prod(0, b"v2")
        self.s.write_test(0, b"t2")
        d = self.s.summary()
        self.assertEqual(d["used_physical_blocks"], used_before)
        # COW after a snapshot: one more physical block, pinned -> snap_only.
        self.s.create_snapshot()
        self.s.write_prod(0, b"v3")
        d = self.s.summary()
        self.assertEqual(d["used_physical_blocks"], used_before + 1)
        self.assertEqual(d["snap_shared_blocks"], 0)
        self.assertEqual(d["snap_only_blocks"], 1)
        self.s.verify_accounting()


class FreeSlotReuse(Base):
    def test_released_block_is_reused_before_pool_grows(self):
        self.s.setup(10, 4, 4)
        self.s.write_prod(0, b"orig")
        self.s.create_snapshot()
        self.s.write_prod(0, b"cowed")
        # The original physical block is now held only by the snapshot.
        conn = self.raw()
        try:
            snap_phys = conn.execute(
                "SELECT phys_id FROM snap_blocks WHERE lba = 0").fetchone()[0]
            max_id_before = conn.execute("SELECT MAX(id) FROM pool").fetchone()[0]
        finally:
            conn.close()
        self.s.delete_snapshot(1)          # block becomes refs = 0
        self.s.write_test(0, b"reuse")     # must take the freed slot
        conn = self.raw()
        try:
            test_phys = conn.execute(
                "SELECT phys_id FROM test_blocks WHERE lba = 0").fetchone()[0]
            max_id_after = conn.execute("SELECT MAX(id) FROM pool").fetchone()[0]
            free_left = conn.execute(
                "SELECT COUNT(*) FROM free_slots").fetchone()[0]
        finally:
            conn.close()
        self.assertEqual(test_phys, snap_phys, "freed block should be reused")
        self.assertEqual(max_id_after, max_id_before, "no new pool row expected")
        self.s.verify_accounting()

    def test_free_slots_track_releases_and_allocations(self):
        self.s.setup(12, 5, 5)
        for i in range(4):
            self.s.write_test(i, f"t{i}".encode())
        conn = self.raw()
        try:
            self.assertEqual(conn.execute(
                "SELECT COUNT(*) FROM free_slots").fetchone()[0], 0)
        finally:
            conn.close()
        # Overwrites in place change nothing; new allocation then COW churn
        # must keep the index exact.
        self.s.create_snapshot()
        for i in range(5):
            self.s.write_prod(i, f"p{i}".encode())
        self.s.delete_snapshot(1)
        self.s.verify_accounting()


class LegacyUpgrade(unittest.TestCase):
    """These build a pre-upgrade database by hand, so skip the normal init."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = os.path.join(self.tmp.name, "legacy.db")
        self.s = Store(self.db)

    def tearDown(self):
        self.tmp.cleanup()

    def raw(self):
        conn = sqlite3.connect(self.db)
        conn.row_factory = sqlite3.Row
        return conn

    def _build_legacy_db(self, with_snapshot: bool):
        """Populate a database using only the pre-upgrade table set."""
        conn = sqlite3.connect(self.db)
        try:
            conn.executescript(LEGACY_SCHEMA)
            conn.executemany(
                "INSERT INTO volumes(name, block_count) VALUES (?, ?)",
                [("pool", 10), ("prod", 4), ("test", 4)])
            # Production blocks 0 and 1; test block 0.
            rows = [b"prod-0", b"prod-1", b"test-0"]
            ids = []
            for payload in rows:
                cur = conn.execute(
                    "INSERT INTO pool(data, refs) VALUES (?, 1)", (payload,))
                ids.append(cur.lastrowid)
            conn.execute("INSERT INTO prod_blocks(lba, phys_id) VALUES (0, ?)",
                         (ids[0],))
            conn.execute("INSERT INTO prod_blocks(lba, phys_id) VALUES (1, ?)",
                         (ids[1],))
            conn.execute("INSERT INTO test_blocks(lba, phys_id) VALUES (0, ?)",
                         (ids[2],))
            # A released, reusable block left behind by an old COW cycle.
            freed = conn.execute(
                "INSERT INTO pool(data, refs) VALUES (?, 0)", (b"stale",)).lastrowid
            if with_snapshot:
                sid = conn.execute(
                    "INSERT INTO snapshots(created_at, prod_blocks) "
                    "VALUES ('2026-01-01 00:00:00', 4)").lastrowid
                for lba, phys in ((0, ids[0]), (1, ids[1])):
                    conn.execute(
                        "INSERT INTO snap_blocks(snapshot_id, lba, phys_id) "
                        "VALUES (?, ?, ?)", (sid, lba, phys))
                conn.execute("UPDATE pool SET refs = 2 WHERE id IN (?, ?)",
                             (ids[0], ids[1]))
            conn.commit()
        finally:
            conn.close()
        return freed

    def test_upgrade_keeps_data_and_rebuilds_books_with_snapshot(self):
        self._build_legacy_db(with_snapshot=True)
        self.s.init_db()                    # one-off upgrade pass
        d = self.s.summary()
        # used: 2 prod (shared) + 1 test = 3; reserve = 2 unwritten + 2 pinned.
        self.assertEqual(d["used_physical_blocks"], 3)
        self.assertEqual(d["prod_used_blocks"], 2)
        self.assertEqual(d["test_used_blocks"], 1)
        self.assertEqual(d["snap_shared_blocks"], 2)
        self.assertEqual(d["snap_only_blocks"], 0)
        self.assertEqual(d["reserved_blocks"], 4)
        self.assertEqual(d["snapshots"][0]["id"], 1)
        self.s.verify_accounting()
        # Both volumes and the snapshot remain readable.
        self.assertEqual(self.s.read_prod(0)["data"], b"prod-0")
        self.assertEqual(self.s.read_prod(1)["data"], b"prod-1")
        self.assertEqual(self.s.read_test(0)["data"], b"test-0")
        self.assertEqual(self.s.read_snapshot(1, 0)["data"], b"prod-0")
        # Life goes on: COW, further test writes and snapshot deletion work.
        self.s.write_prod(0, b"prod-0-new")
        self.assertEqual(self.s.read_snapshot(1, 0)["data"], b"prod-0")
        self.s.delete_snapshot(1)
        self.s.verify_accounting()

    def test_upgrade_without_snapshot_backfills_free_slots(self):
        freed = self._build_legacy_db(with_snapshot=False)
        self.s.init_db()
        d = self.s.summary()
        self.assertEqual(d["used_physical_blocks"], 3)
        self.assertEqual(d["snapshot_active"], False)
        self.s.verify_accounting()
        # The legacy zero-refs row is registered and reused by a new write.
        self.s.write_test(1, b"fresh")
        conn = self.raw()
        try:
            phys = conn.execute(
                "SELECT phys_id FROM test_blocks WHERE lba = 1").fetchone()[0]
        finally:
            conn.close()
        self.assertEqual(phys, freed)
        self.s.verify_accounting()

    def test_upgrade_is_idempotent(self):
        self._build_legacy_db(with_snapshot=True)
        self.s.init_db()
        self.s.init_db()                    # second start must not recompute
        self.s.verify_accounting()


class CountersUnderConcurrency(Base):
    def test_parallel_writers_keep_books_exact(self):
        self.s.setup(20, 6, 10)
        self.s.create_snapshot()
        errors = []

        def prod(n):
            for i in range(30):
                try:
                    self.s.write_prod((n * 3 + i) % 6, f"p{n}-{i}".encode())
                except StorageError as exc:
                    errors.append(("prod", exc.message))

        def test(n):
            for i in range(30):
                try:
                    self.s.write_test((n * 3 + i) % 10, f"t{n}-{i}".encode())
                except StorageError:
                    pass

        threads = ([threading.Thread(target=prod, args=(n,)) for n in range(4)]
                   + [threading.Thread(target=test, args=(n,)) for n in range(4)])
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        self.s.verify_accounting()
        d = self.s.summary()
        self.assertGreaterEqual(d["free_blocks"], d["reserved_blocks"])


if __name__ == "__main__":
    unittest.main()
