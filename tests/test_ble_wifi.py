"""Wi-Fi-over-BLE codec and client tests, with a stubbed robot (no bleak, no robot)."""

from __future__ import annotations

import asyncio

import pytest

from r1ai import ble_wifi as bw

KEY = bytes(range(16))  # deterministic 16-byte AES-128 key


# --------------------------------------------------------------------------- codec

def test_checksum_sums_to_zero_mod_256():
    for blob in (b"", b"\x01", bytes(range(50)), b"\xff" * 10):
        assert (sum(blob) + bw.checksum(blob)) % 256 == 0


def test_parse_hex_key_roundtrip_and_errors():
    assert bw.parse_hex_key("000102030405060708090a0b0c0d0e0f") == KEY
    with pytest.raises(bw.BleWifiError):
        bw.parse_hex_key("abcd")  # too short
    with pytest.raises(bw.BleWifiError):
        bw.parse_hex_key("zz" * 16)  # not hex


def test_inner_frame_roundtrip():
    frame = bw.build_inner(bw.INSTR_WIFI_MODE, bytes([bw.MODE_STA]))
    assert frame[0] == bw.MARKER_CMD
    assert frame[1] == len(frame)  # inner_len counts the whole frame
    assert frame[2] == bw.INSTR_WIFI_MODE
    instr, data = bw.parse_inner(frame)
    assert instr == bw.INSTR_WIFI_MODE and data == bytes([bw.MODE_STA])


def test_inner_frame_rejects_bad_checksum_and_marker():
    frame = bytearray(bw.build_inner(bw.INSTR_TIMESTAMP))
    frame[-1] ^= 0xFF
    with pytest.raises(bw.BleWifiError):
        bw.parse_inner(bytes(frame))
    frame = bytearray(bw.build_inner(bw.INSTR_TIMESTAMP))
    frame[0] = 0x00  # bad marker
    frame[-1] = bw.checksum(frame[:-1])  # fix checksum so marker is what fails
    with pytest.raises(bw.BleWifiError):
        bw.parse_inner(bytes(frame))


def test_outer_frame_roundtrip_and_layout():
    data = b"hello"
    frame = bw.build_frame(KEY, bw.INSTR_WIFI_SSID, data, nonce=bytes(range(12)))
    # layout: [12][nonce:12][16][tag:16][ct_len][ct][cksum]
    assert frame[0] == bw.NONCE_LEN
    assert frame[1 + bw.NONCE_LEN] == bw.TAG_LEN
    ct_len_off = 1 + bw.NONCE_LEN + 1 + bw.TAG_LEN
    ct_len = frame[ct_len_off]
    assert len(frame) == ct_len + 32 == bw.frame_total_len(frame[:ct_len_off + 1])
    assert (sum(frame)) % 256 == 0  # outer checksum
    instr, got = bw.parse_frame(KEY, frame)
    assert instr == bw.INSTR_WIFI_SSID and got == data


def test_parse_frame_detects_corruption_and_wrong_key():
    frame = bytearray(bw.build_frame(KEY, bw.INSTR_TIMESTAMP, b"\x01\x02"))
    frame[-1] ^= 0x01
    with pytest.raises(bw.BleWifiError):  # outer checksum
        bw.parse_frame(KEY, bytes(frame))
    good = bw.build_frame(KEY, bw.INSTR_TIMESTAMP, b"\x01\x02")
    with pytest.raises(bw.BleWifiError):  # wrong key -> InvalidTag
        bw.parse_frame(bytes([0xFF] * 16), good)


def test_frame_total_len_needs_enough_header():
    assert bw.frame_total_len(b"\x0c\x00") is None


def test_handshake_value_is_time_plus_one_big_endian():
    assert bw.handshake_value(0x01020304) == (0x01020305).to_bytes(8, "big")


def test_chunk_payloads_sequence_and_total():
    chunks = bw.chunk_payloads(bw.INSTR_WIFI_SSID, b"Framdrift", chunk_size=4)
    assert [c[0] for c in chunks] == [1, 2, 3]  # seq, 1-based
    assert all(c[1] == 3 for c in chunks)  # total
    assert b"".join(c[2:] for c in chunks) == b"Framdrift"
    empty = bw.chunk_payloads(bw.INSTR_WIFI_PASS, b"")
    assert empty == [bytes([1, 1])]  # one empty chunk for an open network


# ------------------------------------------------------------------- stub robot + client


class StubRobot(bw.Transport):
    """A fake robot: decrypts commands with the key and answers like btgatt-server.

    Enforces the real handshake gate (0x02/0x03/.../0x07 refused until 0x0C succeeds).
    Records the provisioning it was given so tests can assert on it.
    """

    def __init__(self, key=KEY, now=1_000_000):
        self.key = key
        self.now = now
        self.handshake_ok = False
        self._reply = None
        self.mode = None
        self.ssid = bytearray()
        self.pass_ = bytearray()
        self.applied = False

    async def write_command(self, frame: bytes) -> None:
        instr, data = bw.parse_frame(self.key, frame)
        self._reply = self._handle(instr, data)

    async def read_reply(self, timeout: float = 5.0) -> bytes:
        if self._reply is None:
            raise bw.BleWifiError("stub: no reply queued")
        instr, data = self._reply
        self._reply = None
        return bw.build_frame(self.key, instr, data, marker=bw.MARKER_REPLY)

    def _gate(self):
        if not self.handshake_ok:
            raise bw.BleWifiError("stub: command refused before handshake")

    def _handle(self, instr, data):
        if instr == bw.INSTR_TIMESTAMP:
            return (instr, self.now.to_bytes(8, "big"))
        if instr == bw.INSTR_HANDSHAKE:
            if int.from_bytes(data, "big") == self.now + 1:
                self.handshake_ok = True
                return (instr, b"\x01")
            self.handshake_ok = False
            raise bw.BleWifiError("stub: handshake value wrong")
        if instr == bw.INSTR_SERIAL:
            self._gate()
            return (instr, b"E39N1000Q5UB1F0D")
        if instr == bw.INSTR_AP_MAC:
            self._gate()
            return (instr, bytes([0xAA, 0xBB, 0xCC, 0x00, 0x11, 0x22]))
        if instr == bw.INSTR_WIFI_MODE:
            self._gate()
            self.mode = data[0]
            self.ssid, self.pass_ = bytearray(), bytearray()
            return (instr, b"\x01")
        if instr == bw.INSTR_WIFI_SSID:
            self._gate()
            self.ssid += data[2:]
            return (instr, b"\x01")
        if instr == bw.INSTR_WIFI_PASS:
            self._gate()
            self.pass_ += data[2:]
            return (instr, b"\x01")
        if instr == bw.INSTR_COUNTRY:
            self._gate()
            self.applied = True
            return (instr, b"\x01")
        raise bw.BleWifiError(f"stub: unknown instruction 0x{instr:02x}")


def test_client_handshake_and_status():
    robot = StubRobot()
    client = bw.BleWifiClient(KEY, robot)
    st = asyncio.run(client.status())
    assert st.handshake_ok is True
    assert st.robot_unix_time == robot.now
    assert st.serial == "E39N1000Q5UB1F0D"
    assert st.ap_mac == "AA:BB:CC:00:11:22"
    assert st.notes == []


def test_client_provision_sta_sets_ssid_and_password():
    robot = StubRobot()
    client = bw.BleWifiClient(KEY, robot)
    status = asyncio.run(client.provision("Framdrift", "s3cr3t-pw", mode=bw.MODE_STA, country="NO"))
    assert status == 1
    assert robot.handshake_ok and robot.applied
    assert robot.mode == bw.MODE_STA
    assert bytes(robot.ssid) == b"Framdrift"
    assert bytes(robot.pass_) == b"s3cr3t-pw"


def test_provision_requires_handshake_first():
    # If the handshake is rejected (e.g. wrong key, clock skew), provision must fail
    # rather than send Wi-Fi settings the robot would refuse.
    class NoHandshake(StubRobot):
        def _handle(self, instr, data):
            if instr == bw.INSTR_HANDSHAKE:
                raise bw.BleWifiError("stub: refuse handshake")
            return super()._handle(instr, data)

    robot = NoHandshake()
    with pytest.raises(bw.BleWifiError):
        asyncio.run(bw.BleWifiClient(KEY, robot).provision("x", "y"))
    assert not robot.applied and robot.mode is None


def test_long_ssid_is_chunked_and_reassembled():
    robot = StubRobot()
    client = bw.BleWifiClient(KEY, robot)
    long_ssid = "N" * 250
    asyncio.run(client.provision(long_ssid, "pw"))
    assert bytes(robot.ssid).decode() == long_ssid
