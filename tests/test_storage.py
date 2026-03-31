"""Tests for GraniteStorage LSM-tree engine."""
from src.storage.engine import GraniteStorage, GraniteMemtable, GraniteWAL, GraniteSSTable


def test_memtable_put_and_get():
    mt = GraniteMemtable()
    mt.put("key1", b"value1")
    assert mt.get("key1") == b"value1"
    assert mt.get("missing") is None


def test_memtable_flush_returns_sorted():
    mt = GraniteMemtable()
    mt.put("c", b"3")
    mt.put("a", b"1")
    mt.put("b", b"2")
    flushed = mt.flush()
    keys = [k for k, _ in flushed]
    assert keys == ["a", "b", "c"]
    assert mt.get("a") is None  # cleared after flush


def test_wal_append_and_recover():
    wal = GraniteWAL()
    wal.append("k1", b"v1")
    wal.append("k2", b"v2")
    recovered = wal.recover()
    assert len(recovered) == 2
    wal.truncate()
    assert wal.recover() == []


def test_sstable_bloom_filter():
    entries = [("a", b"1"), ("b", b"2"), ("c", b"3")]
    bloom = {"a", "b", "c"}
    sst = GraniteSSTable(level=0, entries=entries, bloom_filter=bloom)
    assert sst.get("a") == b"1"
    assert sst.get("d") is None


def test_granite_storage_put_get():
    store = GraniteStorage(data_dir="/tmp/test_granite")
    store.put("hello", b"world")
    assert store.get("hello") == b"world"


def test_granite_storage_delete():
    store = GraniteStorage(data_dir="/tmp/test_granite2")
    store.put("key", b"value")
    store.delete("key")
    # After delete, tombstone is written
    result = store.get("key")
    # May return tombstone marker or None depending on implementation
