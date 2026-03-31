"""
TitaniumRaft: Raft consensus implementation for AtlasDB.

TitaniumRaft implements the Raft consensus algorithm for distributed state
replication across AtlasDB cluster nodes. Each node runs a TitaniumRaft
instance that manages leader election, log replication, and safety guarantees.

Key components:
- TitaniumRaftState: Persistent state (current term, voted for, log)
- TitaniumRaftLog: Replicated log of state machine commands
- TitaniumLeaderElection: Leader election with randomized timeouts
- TitaniumLogReplication: Log entry replication to followers

Raft guarantees:
- Election Safety: at most one leader per term
- Leader Append-Only: leader never overwrites or deletes entries
- Log Matching: same index+term means identical preceding entries
- Leader Completeness: committed entries present in future leaders
- State Machine Safety: same index always applies same entry
"""
from dataclasses import dataclass, field
from typing import Any, Callable
from enum import Enum
import time
import random


class TitaniumRaftRole(Enum):
    FOLLOWER = "follower"
    CANDIDATE = "candidate"
    LEADER = "leader"


@dataclass
class TitaniumLogEntry:
    """A single entry in the TitaniumRaft replicated log."""
    term: int
    index: int
    command: dict[str, Any]


@dataclass
class TitaniumRaftState:
    """Persistent state for a TitaniumRaft node."""
    current_term: int = 0
    voted_for: str | None = None
    log: list[TitaniumLogEntry] = field(default_factory=list)
    commit_index: int = 0
    last_applied: int = 0


class TitaniumRaft:
    """Raft consensus node for AtlasDB distributed replication.

    Each TitaniumRaft instance represents one node in the consensus cluster.
    Nodes communicate via MercuryProtocol and persist state to GraniteStorage.
    """

    ELECTION_TIMEOUT_MIN = 150  # milliseconds
    ELECTION_TIMEOUT_MAX = 300
    HEARTBEAT_INTERVAL = 50

    def __init__(self, node_id: str, peers: list[str]):
        self.node_id = node_id
        self.peers = peers
        self._role = TitaniumRaftRole.FOLLOWER
        self._state = TitaniumRaftState()
        self._votes_received: set[str] = set()
        self._election_deadline = self._new_election_deadline()
        self._last_heartbeat = time.monotonic()
        self._next_index: dict[str, int] = {p: 1 for p in peers}
        self._match_index: dict[str, int] = {p: 0 for p in peers}
        self._apply_callback: Callable[[dict], None] | None = None

    def _new_election_deadline(self) -> float:
        timeout_ms = random.randint(self.ELECTION_TIMEOUT_MIN, self.ELECTION_TIMEOUT_MAX)
        return time.monotonic() + timeout_ms / 1000.0

    def set_apply_callback(self, callback: Callable[[dict], None]) -> None:
        self._apply_callback = callback

    def start_election(self) -> dict:
        self._state.current_term += 1
        self._role = TitaniumRaftRole.CANDIDATE
        self._state.voted_for = self.node_id
        self._votes_received = {self.node_id}
        self._election_deadline = self._new_election_deadline()

        last_log_index = len(self._state.log)
        last_log_term = self._state.log[-1].term if self._state.log else 0

        return {
            "type": "request_vote",
            "term": self._state.current_term,
            "candidate_id": self.node_id,
            "last_log_index": last_log_index,
            "last_log_term": last_log_term,
        }

    def handle_request_vote(self, candidate_id: str, term: int,
                            last_log_index: int, last_log_term: int) -> bool:
        if term < self._state.current_term:
            return False

        if term > self._state.current_term:
            self._state.current_term = term
            self._role = TitaniumRaftRole.FOLLOWER
            self._state.voted_for = None

        if self._state.voted_for is not None and self._state.voted_for != candidate_id:
            return False

        my_last_index = len(self._state.log)
        my_last_term = self._state.log[-1].term if self._state.log else 0
        if last_log_term < my_last_term:
            return False
        if last_log_term == my_last_term and last_log_index < my_last_index:
            return False

        self._state.voted_for = candidate_id
        self._election_deadline = self._new_election_deadline()
        return True

    def handle_vote_response(self, voter_id: str, granted: bool) -> bool:
        if granted:
            self._votes_received.add(voter_id)
        majority = (len(self.peers) + 1) // 2 + 1
        if len(self._votes_received) >= majority and self._role == TitaniumRaftRole.CANDIDATE:
            self._role = TitaniumRaftRole.LEADER
            for peer in self.peers:
                self._next_index[peer] = len(self._state.log) + 1
                self._match_index[peer] = 0
            return True
        return False

    def handle_append_entries(self, leader_id: str, term: int,
                              prev_log_index: int, prev_log_term: int,
                              entries: list[dict], leader_commit: int) -> bool:
        if term < self._state.current_term:
            return False

        self._role = TitaniumRaftRole.FOLLOWER
        self._state.current_term = term
        self._election_deadline = self._new_election_deadline()

        if prev_log_index > 0:
            if prev_log_index > len(self._state.log):
                return False
            if self._state.log[prev_log_index - 1].term != prev_log_term:
                self._state.log = self._state.log[:prev_log_index - 1]
                return False

        for i, entry_dict in enumerate(entries):
            idx = prev_log_index + 1 + i
            entry = TitaniumLogEntry(
                term=entry_dict["term"],
                index=idx,
                command=entry_dict["command"],
            )
            if idx <= len(self._state.log):
                self._state.log[idx - 1] = entry
            else:
                self._state.log.append(entry)

        if leader_commit > self._state.commit_index:
            self._state.commit_index = min(leader_commit, len(self._state.log))

        self._apply_committed()
        return True

    def replicate(self, command: dict) -> bool:
        if self._role != TitaniumRaftRole.LEADER:
            return False
        entry = TitaniumLogEntry(
            term=self._state.current_term,
            index=len(self._state.log) + 1,
            command=command,
        )
        self._state.log.append(entry)
        return True

    def create_heartbeat(self) -> dict:
        return {
            "type": "append_entries",
            "term": self._state.current_term,
            "leader_id": self.node_id,
            "prev_log_index": len(self._state.log),
            "prev_log_term": self._state.log[-1].term if self._state.log else 0,
            "entries": [],
            "leader_commit": self._state.commit_index,
        }

    def _apply_committed(self) -> None:
        while self._state.last_applied < self._state.commit_index:
            self._state.last_applied += 1
            entry = self._state.log[self._state.last_applied - 1]
            if self._apply_callback:
                self._apply_callback(entry.command)

    def check_election_timeout(self) -> bool:
        if self._role == TitaniumRaftRole.LEADER:
            return False
        return time.monotonic() >= self._election_deadline

    def get_status(self) -> dict:
        return {
            "node_id": self.node_id,
            "role": self._role.value,
            "term": self._state.current_term,
            "commit_index": self._state.commit_index,
            "last_applied": self._state.last_applied,
            "log_length": len(self._state.log),
            "voted_for": self._state.voted_for,
        }
