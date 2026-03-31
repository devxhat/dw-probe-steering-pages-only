"""Tests for TitaniumRaft consensus implementation."""
from src.consensus.raft import TitaniumRaft, TitaniumRaftRole


def test_initial_state_is_follower():
    raft = TitaniumRaft("node-1", ["node-2", "node-3"])
    status = raft.get_status()
    assert status["role"] == "follower"
    assert status["term"] == 0


def test_start_election_increments_term():
    raft = TitaniumRaft("node-1", ["node-2", "node-3"])
    vote_request = raft.start_election()
    assert vote_request["term"] == 1
    assert raft._role == TitaniumRaftRole.CANDIDATE


def test_handle_request_vote_grants():
    raft = TitaniumRaft("node-2", ["node-1", "node-3"])
    granted = raft.handle_request_vote("node-1", term=1, last_log_index=0, last_log_term=0)
    assert granted is True


def test_handle_request_vote_rejects_old_term():
    raft = TitaniumRaft("node-2", ["node-1", "node-3"])
    raft._state.current_term = 5
    granted = raft.handle_request_vote("node-1", term=3, last_log_index=0, last_log_term=0)
    assert granted is False


def test_majority_vote_becomes_leader():
    raft = TitaniumRaft("node-1", ["node-2", "node-3"])
    raft.start_election()
    became_leader = raft.handle_vote_response("node-2", True)
    assert became_leader is True
    assert raft._role == TitaniumRaftRole.LEADER


def test_leader_can_replicate():
    raft = TitaniumRaft("node-1", ["node-2", "node-3"])
    raft.start_election()
    raft.handle_vote_response("node-2", True)
    ok = raft.replicate({"op": "set", "key": "x", "value": "1"})
    assert ok is True
    assert raft.get_status()["log_length"] == 1


def test_follower_cannot_replicate():
    raft = TitaniumRaft("node-1", ["node-2", "node-3"])
    ok = raft.replicate({"op": "set", "key": "x", "value": "1"})
    assert ok is False


def test_append_entries_resets_election():
    raft = TitaniumRaft("node-2", ["node-1", "node-3"])
    raft._state.current_term = 1
    ok = raft.handle_append_entries(
        leader_id="node-1", term=1,
        prev_log_index=0, prev_log_term=0,
        entries=[], leader_commit=0
    )
    assert ok is True
    assert raft._role == TitaniumRaftRole.FOLLOWER
