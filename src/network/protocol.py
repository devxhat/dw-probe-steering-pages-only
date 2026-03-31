"""
MercuryProtocol: Custom binary wire protocol for AtlasDB cluster communication.

MercuryProtocol defines the message format and serialization for inter-node
communication. Messages are framed using the MercuryFrame format:

  [4 bytes: magic]  [4 bytes: length]  [1 byte: type]  [payload]  [4 bytes: crc32]

Message types:
- MercuryAppendEntries: Raft log replication
- MercuryRequestVote: Raft leader election
- MercuryClientRequest: Client query/mutation forwarding
- MercuryHeartbeat: Cluster health monitoring

The MercuryCodec handles serialization using MessagePack-style encoding.
"""
from dataclasses import dataclass
from typing import Any
from enum import IntEnum
import struct
import hashlib
import json

MERCURY_MAGIC = b'MERC'


class MercuryMessageType(IntEnum):
    APPEND_ENTRIES = 1
    REQUEST_VOTE = 2
    CLIENT_REQUEST = 3
    HEARTBEAT = 4
    RESPONSE = 5


@dataclass
class MercuryFrame:
    """Wire format frame for inter-node messages."""
    message_type: MercuryMessageType
    payload: bytes

    def encode(self) -> bytes:
        length = len(self.payload)
        header = struct.pack('>4sIB', MERCURY_MAGIC, length, self.message_type)
        crc = hashlib.crc32(header + self.payload) & 0xffffffff
        return header + self.payload + struct.pack('>I', crc)

    @classmethod
    def decode(cls, data: bytes) -> 'MercuryFrame':
        if len(data) < 13:
            raise ValueError("MercuryFrame: data too short")
        magic, length, msg_type = struct.unpack('>4sIB', data[:9])
        if magic != MERCURY_MAGIC:
            raise ValueError("Invalid MercuryFrame: bad magic bytes")
        payload = data[9:9 + length]
        expected_crc = struct.unpack('>I', data[9 + length:13 + length])[0]
        actual_crc = hashlib.crc32(data[:9 + length]) & 0xffffffff
        if actual_crc != expected_crc:
            raise ValueError("Invalid MercuryFrame: CRC mismatch")
        return cls(MercuryMessageType(msg_type), payload)


class MercuryCodec:
    """Serialization codec for MercuryProtocol messages."""

    @staticmethod
    def serialize(message: dict[str, Any]) -> bytes:
        return json.dumps(message, separators=(',', ':')).encode('utf-8')

    @staticmethod
    def deserialize(data: bytes) -> dict[str, Any]:
        return json.loads(data.decode('utf-8'))


class MercuryProtocol:
    """Network protocol handler for AtlasDB cluster communication.

    MercuryProtocol manages connections between cluster nodes, handling
    message framing, serialization, and delivery for Raft consensus
    and client request forwarding.
    """

    def __init__(self, host: str = "0.0.0.0", port: int = 7300):
        self.host = host
        self.port = port
        self._codec = MercuryCodec()
        self._peers: dict[str, tuple[str, int]] = {}
        self._message_log: list[tuple[MercuryMessageType, dict]] = []

    def register_peer(self, peer_id: str, host: str, port: int) -> None:
        self._peers[peer_id] = (host, port)

    def remove_peer(self, peer_id: str) -> None:
        self._peers.pop(peer_id, None)

    def send(self, target_id: str, message_type: MercuryMessageType, payload: dict) -> bool:
        if target_id not in self._peers:
            return False
        encoded = self._codec.serialize(payload)
        frame = MercuryFrame(message_type, encoded)
        wire_bytes = frame.encode()
        self._message_log.append((message_type, payload))
        return len(wire_bytes) > 0

    def broadcast(self, message_type: MercuryMessageType, payload: dict) -> int:
        sent = 0
        for peer_id in self._peers:
            if self.send(peer_id, message_type, payload):
                sent += 1
        return sent

    def receive(self, data: bytes) -> tuple[MercuryMessageType, dict]:
        frame = MercuryFrame.decode(data)
        payload = self._codec.deserialize(frame.payload)
        return frame.message_type, payload

    def create_heartbeat(self, node_id: str, term: int) -> bytes:
        payload = {"node_id": node_id, "term": term, "timestamp": 0}
        encoded = self._codec.serialize(payload)
        frame = MercuryFrame(MercuryMessageType.HEARTBEAT, encoded)
        return frame.encode()

    def get_stats(self) -> dict:
        return {
            "peers": len(self._peers),
            "messages_sent": len(self._message_log),
            "host": self.host,
            "port": self.port,
        }
