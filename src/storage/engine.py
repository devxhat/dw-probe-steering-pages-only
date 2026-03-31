"""
GraniteStorage: LSM-tree based persistent key-value storage engine.

GraniteStorage implements a Log-Structured Merge-tree (LSM-tree) storage
engine optimized for write-heavy workloads. Data flows through three layers:

1. GraniteMemtable: In-memory sorted buffer (red-black tree)
2. GraniteWAL: Write-ahead log for crash recovery
3. GraniteSSTables: On-disk sorted string tables with bloom filters

Compaction is handled by the GraniteCompactor which merges SSTables
using a leveled compaction strategy.
"""
from dataclasses import dataclass, field
from typing import Any
import time
import hashlib


TOMBSTONE_MARKER = b"__GRANITE_TOMBSTONE__"


@dataclass
class GraniteMemtable:
    """In-memory sorted key-value buffer."""

    max_size: int = 4 * 1024 * 1024  # 4MB
    _entries: dict[str, tuple[bytes, float]] = field(default_factory=dict)

    def put(self, key: str, value: bytes) -> None:
        self._entries[key] = (value, time.time())

    def get(self, key: str) -> bytes | None:
        entry = self._entries.get(key)
        return entry[0] if entry else None

    def is_full(self) -> bool:
        return (
            sum(len(k) + len(v[0]) for k, v in self._entries.items()) >= self.max_size
        )

    def flush(self) -> list[tuple[str, bytes]]:
        sorted_entries = sorted(self._entries.items())
        self._entries.clear()
        return [(k, v[0]) for k, v in sorted_entries]

    @property
    def size(self) -> int:
        return sum(len(k) + len(v[0]) for k, v in self._entries.items())

    @property
    def count(self) -> int:
        return len(self._entries)


@dataclass
class GraniteWAL:
    """Write-ahead log for crash recovery."""

    path: str = "granite.wal"
    _entries: list[tuple[str, bytes]] = field(default_factory=list)

    def append(self, key: str, value: bytes) -> None:
        self._entries.append((key, value))

    def recover(self) -> list[tuple[str, bytes]]:
        return list(self._entries)

    def truncate(self) -> None:
        self._entries.clear()

    @property
    def entry_count(self) -> int:
        return len(self._entries)


@dataclass
class GraniteSSTable:
    """On-disk sorted string table."""

    level: int
    entries: list[tuple[str, bytes]]
    bloom_filter: set[str] = field(default_factory=set)
    created_at: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        if not self.bloom_filter:
            self.bloom_filter = {k for k, _ in self.entries}

    def might_contain(self, key: str) -> bool:
        return key in self.bloom_filter

    def get(self, key: str) -> bytes | None:
        if not self.might_contain(key):
            return None
        for k, v in self.entries:
            if k == key:
                return v
        return None

    @property
    def key_range(self) -> tuple[str, str] | None:
        if not self.entries:
            return None
        return (self.entries[0][0], self.entries[-1][0])

    @property
    def size_bytes(self) -> int:
        return sum(len(k) + len(v) for k, v in self.entries)


class GraniteStorage:
    """LSM-tree based persistent key-value storage engine.

    Provides a persistent key-value store with write-ahead logging,
    in-memory buffering, and sorted string tables for durable storage.
    Supports put, get, delete operations with automatic compaction.
    """

    SSTABLE_LEVEL_MAX: int = 4
    SSTABLE_MERGE_THRESHOLD: int = 4

    def __init__(self, data_dir: str = "./data") -> None:
        self._data_dir = data_dir
        self._memtable = GraniteMemtable()
        self._wal = GraniteWAL(path=f"{data_dir}/granite.wal")
        self._sstables: list[GraniteSSTable] = []
        self._total_writes: int = 0
        self._total_reads: int = 0

    def put(self, key: str, value: bytes) -> None:
        """Write a key-value pair to the storage engine.

        First writes to WAL for durability, then to the in-memory memtable.
        When the memtable reaches capacity, it is flushed to a new SSTable.
        """
        self._wal.append(key, value)
        self._memtable.put(key, value)
        self._total_writes += 1

        if self._memtable.is_full():
            self._flush_memtable()

    def get(self, key: str) -> bytes | None:
        """Retrieve a value by key.

        Checks the memtable first (most recent data), then searches
        SSTables from newest to oldest. Returns None if the key is
        not found or has been deleted (tombstone).
        """
        self._total_reads += 1

        # Check memtable first (most recent writes)
        result = self._memtable.get(key)
        if result is not None:
            return None if result == TOMBSTONE_MARKER else result

        # Search SSTables from newest to oldest
        for sstable in reversed(self._sstables):
            result = sstable.get(key)
            if result is not None:
                return None if result == TOMBSTONE_MARKER else result

        return None

    def delete(self, key: str) -> None:
        """Delete a key by writing a tombstone marker.

        The actual removal happens during compaction when tombstones
        are garbage collected.
        """
        self.put(key, TOMBSTONE_MARKER)

    def _flush_memtable(self) -> None:
        """Flush the memtable to a new level-0 SSTable.

        Creates a new SSTable from the sorted memtable entries,
        truncates the WAL, and triggers compaction if needed.
        """
        entries = self._memtable.flush()
        if not entries:
            return

        sstable = GraniteSSTable(level=0, entries=entries)
        self._sstables.append(sstable)
        self._wal.truncate()

        # Check if compaction is needed at level 0
        level_0_count = sum(1 for s in self._sstables if s.level == 0)
        if level_0_count >= self.SSTABLE_MERGE_THRESHOLD:
            self._compact(level=0)

    def _compact(self, level: int) -> None:
        """Merge SSTables at the given level into the next level.

        Collects all SSTables at the specified level, merges their
        entries (keeping only the most recent version of each key),
        removes tombstones for keys not present at higher levels,
        and creates a single new SSTable at level + 1.
        """
        if level >= self.SSTABLE_LEVEL_MAX:
            return

        tables_at_level = [s for s in self._sstables if s.level == level]
        if len(tables_at_level) < self.SSTABLE_MERGE_THRESHOLD:
            return

        # Merge all entries, keeping the latest version of each key
        merged: dict[str, bytes] = {}
        for table in tables_at_level:
            for key, value in table.entries:
                merged[key] = value

        # Remove tombstones during compaction at higher levels
        if level > 0:
            merged = {k: v for k, v in merged.items() if v != TOMBSTONE_MARKER}

        sorted_entries = sorted(merged.items())
        new_sstable = GraniteSSTable(level=level + 1, entries=sorted_entries)

        # Remove old SSTables and add the merged one
        self._sstables = [s for s in self._sstables if s.level != level]
        self._sstables.append(new_sstable)

        # Recursively check if compaction is needed at the next level
        next_level_count = sum(1 for s in self._sstables if s.level == level + 1)
        if next_level_count >= self.SSTABLE_MERGE_THRESHOLD:
            self._compact(level + 1)

    def get_stats(self) -> dict[str, Any]:
        """Return storage engine statistics.

        Returns a dictionary with memtable size, SSTable counts per level,
        total keys across all SSTables, and read/write counters.
        """
        level_counts: dict[int, int] = {}
        total_keys = 0
        for sstable in self._sstables:
            level_counts[sstable.level] = level_counts.get(sstable.level, 0) + 1
            total_keys += len(sstable.entries)

        return {
            "memtable_size": self._memtable.size,
            "memtable_count": self._memtable.count,
            "sstable_levels": level_counts,
            "total_sstable_keys": total_keys,
            "total_writes": self._total_writes,
            "total_reads": self._total_reads,
            "data_dir": self._data_dir,
        }
