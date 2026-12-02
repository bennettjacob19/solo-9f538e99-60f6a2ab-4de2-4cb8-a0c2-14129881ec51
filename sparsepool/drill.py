"""Manual drill: legacy upgrade, concurrent contention, space exhaustion.

Run with the repo on sys.path; prints one section per scenario and asserts
the books along the way.
"""
from __future__ import annotations

import os
import sqlite3
import sys
import tempfile
import threading

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from store import StorageError, Store  # noqa: E402

LEGACY = """
CREATE TABLE pool (
    id INTEGER PRIMARY KEY AUTOINCREMENT, data BLOB NOT NULL,
    refs INTEGER NOT NULL DEFAULT 0 CHECK (refs >= 0));
CREATE TABLE volumes (name TEXT PRIMARY KEY,
    block_count INTEGER NOT NULL CHECK (block_count > 0));
CREATE TABLE snapshots (id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL, prod_blocks INTEGER NOT NULL);
CREATE TABLE prod_blocks (lba INTEGER PRIMARY KEY,
    phys_id INTEGER NOT NULL REFERENCES pool(id));
CREATE TABLE test_blocks (lba INTEGER PRIMARY KEY,
    phys_id INTEGER NOT NULL REFERENCES pool(id));
CREATE TABLE snap_blocks (
    snapshot_id INTEGER NOT NULL REFERENCES snapshots(id) ON DELETE CASCADE,
    lba INTEGER NOT NULL, phys_id INTEGER NOT NULL REFERENCES pool(id),
    PRIMARY KEY (snapshot_id, lba));
CREATE INDEX idx_snap_blocks_phys ON snap_blocks(phys_id);
"""


def section(title):
    print(f"\n=== {title} ===")


def build_legacy(path):
    conn = sqlite3.connect(path)
    conn.executescript(LEGACY)
    conn.executemany("INSERT INTO volumes(name, block_count) VALUES (?, ?)",
                     [("pool", 8), ("prod", 4), ("test", 4)])
    ids = []
    for payload in (b"p0", b"p1", b"t0"):
        ids.append(conn.execute(
            "INSERT INTO pool(data, refs) VALUES (?, 1)", (payload,)).lastrowid)
    conn.execute("INSERT INTO prod_blocks VALUES (0, ?)", (ids[0],))
    conn.execute("INSERT INTO prod_blocks VALUES (1, ?)", (ids[1],))
    conn.execute("INSERT INTO test_blocks VALUES (0, ?)", (ids[2],))
    sid = conn.execute(
        "INSERT INTO snapshots(created_at, prod_blocks) VALUES ('x', 4)").lastrowid
    conn.execute("INSERT INTO snap_blocks VALUES (?, 0, ?)", (sid, ids[0]))
    conn.execute("INSERT INTO snap_blocks VALUES (?, 1, ?)", (sid, ids[1]))
    conn.execute("UPDATE pool SET refs = 2 WHERE id IN (?, ?)", (ids[0], ids[1]))
    conn.commit()
    conn.close()


def main():
    # 1. Legacy upgrade -----------------------------------------------------
    section("1. legacy SQLite upgrade")
    with tempfile.TemporaryDirectory() as tmp:
        db = os.path.join(tmp, "legacy.db")
        build_legacy(db)
        s = Store(db)
        s.init_db()
        d = s.verify_accounting()
        print("rebuilt counters:", d)
        panel = s.summary()
        print("panel: used=%(used_physical_blocks)d reserve=%(reserved_blocks)d "
              "shared=%(snap_shared_blocks)d allocatable=%(allocatable_to_test_blocks)d"
              % panel)
        assert panel["used_physical_blocks"] == 3
        assert panel["snap_shared_blocks"] == 2
        assert s.read_snapshot(1, 0)["data"] == b"p0"
        s.write_prod(0, b"p0-new")
        assert s.read_snapshot(1, 0)["data"] == b"p0"
        s.delete_snapshot(1)
        s.verify_accounting()
        print("upgrade + COW + snapshot delete OK; books match full scan")

    # 2. Concurrent contention ---------------------------------------------
    section("2. concurrent prod/test writes + snapshot create/delete")
    with tempfile.TemporaryDirectory() as tmp:
        s = Store(os.path.join(tmp, "c.db"))
        s.init_db()
        s.setup(14, 6, 8)
        for i in range(6):
            s.write_prod(i, f"orig{i}".encode())
        errors = []
        start = threading.Barrier(8)

        def snap_loop():
            start.wait()
            for _ in range(6):
                try:
                    s.create_snapshot()
                    s.delete_snapshot(1)
                except StorageError:
                    pass

        def writer(n):
            start.wait()
            for i in range(40):
                try:
                    s.write_test((n * 7 + i) % 8, f"t{n}-{i}".encode())
                except StorageError:
                    pass

        threads = [threading.Thread(target=snap_loop)]
        threads += [threading.Thread(target=writer, args=(n,)) for n in range(7)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        d = s.summary()
        s.verify_accounting()
        assert d["free_blocks"] >= d["reserved_blocks"]
        for i in range(6):
            s.write_prod(i, b"final")
        s.verify_accounting()
        print(f"after storm: used={d['used_physical_blocks']} "
              f"free={d['free_blocks']} reserve={d['reserved_blocks']} "
              f"test_used={d['test_used_blocks']}")
        print("no reserve violation; every production block still writable; books exact")

    # 3. Space exhaustion ---------------------------------------------------
    section("3. out-of-space refusals preserve data and books")
    with tempfile.TemporaryDirectory() as tmp:
        s = Store(os.path.join(tmp, "f.db"))
        s.init_db()
        s.setup(6, 4, 4)
        s.write_test(0, b"a")
        s.write_test(1, b"b")          # used 2, reserve 4 -> headroom 0
        before = s.summary()
        try:
            s.write_test(2, b"c")
        except StorageError as exc:
            print("refused:", exc.message)
        after = s.summary()
        assert before == after
        assert s.read_test(0)["data"] == b"a"
        assert s.read_test(2)["data"] == b""
        s.write_test(0, b"a2")        # own-block overwrite still allowed
        assert s.read_test(0)["data"] == b"a2"
        # Snapshot refusal path.
        s2 = Store(os.path.join(tmp, "f2.db"))
        s2.init_db()
        s2.setup(6, 4, 4)
        for i in range(4):
            s2.write_prod(i, f"p{i}".encode())
        s2.write_test(0, b"x")
        s2.write_test(1, b"y")
        pre = s2.summary()
        try:
            s2.create_snapshot()
        except StorageError as exc:
            print("snapshot refused:", exc.message)
        assert pre == s2.summary()
        assert s2.summary()["snapshots"] == []
        s2.verify_accounting()
        print("refused ops changed nothing; overwrites still work; books exact")

    print("\nALL DRILL SCENARIOS PASSED")


if __name__ == "__main__":
    main()
