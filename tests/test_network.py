"""Tests for MercuryProtocol wire format."""
from src.network.protocol import (
    MercuryFrame, MercuryMessageType, MercuryCodec, MercuryProtocol
)


def test_frame_encode_decode_roundtrip():
    original = MercuryFrame(MercuryMessageType.HEARTBEAT, b'{"node":"a","term":1}')
    encoded = original.encode()
    decoded = MercuryFrame.decode(encoded)
    assert decoded.message_type == MercuryMessageType.HEARTBEAT
    assert decoded.payload == original.payload


def test_codec_serialize_deserialize():
    codec = MercuryCodec()
    msg = {"action": "vote", "term": 5, "candidate": "node-1"}
    data = codec.serialize(msg)
    result = codec.deserialize(data)
    assert result == msg


def test_protocol_register_peer_and_send():
    proto = MercuryProtocol(host="127.0.0.1", port=7300)
    proto.register_peer("node-2", "127.0.0.2", 7300)
    ok = proto.send("node-2", MercuryMessageType.HEARTBEAT, {"term": 1})
    assert ok is True


def test_protocol_broadcast():
    proto = MercuryProtocol()
    proto.register_peer("n1", "127.0.0.1", 7301)
    proto.register_peer("n2", "127.0.0.2", 7302)
    sent = proto.broadcast(MercuryMessageType.HEARTBEAT, {"term": 3})
    assert sent == 2
