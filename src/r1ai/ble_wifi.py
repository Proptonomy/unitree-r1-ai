"""Provision the R1's Wi-Fi over Bluetooth LE, the way the Unitree app does it.

The robot runs ``btgatt-server`` (``/unitree/module/network_manager/upper_bluetooth``)
which advertises a GATT service and lets a central set the Wi-Fi network. We talk the
same wire protocol from the laptop, so ``r1ai wifi connect <ssid> <password>`` does what
the phone app's Wi-Fi screen does, without the app.

Protocol (reverse-engineered from the robot's own ``btgatt-server``, firmware 1.4.2;
see docs/robot.md "Wi-Fi over BLE" for the full write-up):

  Service        0000ffe0-0000-1000-8000-00805f9b34fb
  Write  (cmd)   0000ffe2-...  (write-with-response; central -> robot)
  Notify (reply) 0000ffe1-...  (notify, enable the 0x2902 CCC; robot -> central)

  Every message is one framed, AES-128-GCM encrypted packet. The key is the robot's
  /unitree/etc/key/aes_key.bin -- the SAME 16-byte key the WebRTC backend already uses
  (stored in the macOS Keychain, service ``unitree-r1-aes-key``). No per-session key
  exchange is needed to encrypt; the 0x0C handshake below is a freshness check, not a
  key agreement.

  Outer frame (both directions), checksummed, no length prefix::

      [nonce_len=12][nonce:12][tag_len=16][tag:16][ct_len:1][ciphertext][checksum:1]

  ``checksum`` is the two's complement of the sum of every preceding byte
  (``(-sum(frame[:-1])) & 0xff``), so ``sum(whole_frame) % 256 == 0``.

  The ciphertext decrypts (AES-128-GCM, 12-byte nonce, 16-byte tag, no AAD) to an inner
  frame, also checksummed::

      [marker][inner_len:1][instruction:1][data...][checksum:1]

  ``marker`` is 0x52 ('R') for central->robot commands and 0x51 for robot->central
  replies. ``inner_len`` counts the whole inner frame (``len(data) + 4``). The robot
  echoes each command's ``instruction`` in its reply.

  Instructions::

      0x0B  ASK FOR TIMESTAMP      cmd data: none; reply data: robot unix time, 8 bytes big-endian
      0x0C  HANDSHAKE VALIDATION   cmd data: (robot_time + 1) as 8 bytes big-endian
      0x02  ASK FOR SERIAL NUMBER  reply data: ascii serial (needs handshake)
      0x07  ASK FOR AP MAC         reply data: 6 raw MAC bytes (needs handshake)
      0x03  SET WIFI MODE          cmd data: [mode]  (1 = AP, 2 = STA); resets ssid/pass buffers
      0x04  SET WIFI SSID          cmd data: [seq][total][ssid chunk bytes]   (seq 1..total)
      0x05  SET WIFI PASSWORD      cmd data: [seq][total][password chunk bytes]
      0x06  SET COUNTRY + APPLY    cmd data: [country[0]][country[1]][flag]; spawns the connect thread

  0x02/0x03/0x04/0x05/0x06/0x07 are refused until a 0x0C handshake has succeeded (the
  robot gates them on an in-memory "handshake ok" flag). 0x06 is what actually applies
  the settings: the robot runs wpa_connect.sh (STA) or ap_connect.sh (AP) and replies
  0x06 with a status byte.

Safety: this module only ever touches the FFE0 GATT service. It never opens a WebRTC
connection and never sends a motion or mode command. ``scan`` and ``status`` are
read-only (``status`` does the handshake and reads back time/serial/mac; it changes no
Wi-Fi setting). Only ``connect`` provisions a network.
"""

from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

# GATT UUIDs (16-bit 0xFFE0/1/2 expanded against the Bluetooth base UUID).
SERVICE_UUID = "0000ffe0-0000-1000-8000-00805f9b34fb"
WRITE_UUID = "0000ffe2-0000-1000-8000-00805f9b34fb"  # central -> robot (write)
NOTIFY_UUID = "0000ffe1-0000-1000-8000-00805f9b34fb"  # robot -> central (notify)

MARKER_CMD = 0x52  # 'R'; central -> robot
MARKER_REPLY = 0x51  # robot -> central
NONCE_LEN = 12
TAG_LEN = 16

# Instructions.
INSTR_TIMESTAMP = 0x0B
INSTR_HANDSHAKE = 0x0C
INSTR_SERIAL = 0x02
INSTR_AP_MAC = 0x07
INSTR_WIFI_MODE = 0x03
INSTR_WIFI_SSID = 0x04
INSTR_WIFI_PASS = 0x05
INSTR_COUNTRY = 0x06

MODE_AP = 1
MODE_STA = 2

# The robot advertises its model prefix as the device name ("R1_") and its serial as
# 16 bytes of manufacturer data. A central matches on the service UUID and name prefix.
ADVERTISED_NAME_PREFIX = "R1_"


class BleWifiError(Exception):
    """A Wi-Fi-over-BLE protocol or transport failure."""


# --------------------------------------------------------------------------- codec
# Pure functions; no Bluetooth, no I/O. Everything here is unit-tested with a stub
# transport, so the framing can be checked without a robot.


def checksum(data: bytes) -> int:
    """Two's complement of the byte sum, so ``sum(data) + checksum(data) == 0 (mod 256)``."""
    return (-sum(data)) & 0xFF


def _require_key(key: bytes) -> bytes:
    if len(key) != 16:
        raise BleWifiError(f"AES-128 key must be 16 bytes, got {len(key)}")
    return key


def parse_hex_key(text: str) -> bytes:
    """A 32-hex-character key (as stored in the Keychain) to 16 raw bytes."""
    text = text.strip()
    try:
        key = bytes.fromhex(text)
    except ValueError as exc:
        raise BleWifiError("AES key must be 32 hex characters") from exc
    return _require_key(key)


def build_inner(instruction: int, data: bytes = b"", marker: int = MARKER_CMD) -> bytes:
    """``[marker][inner_len][instruction][data][checksum]``."""
    if not 0 <= instruction <= 0xFF:
        raise BleWifiError("instruction out of range")
    inner_len = len(data) + 4
    if inner_len > 0xFF:
        raise BleWifiError("inner frame too long for a one-byte length")
    body = bytes([marker & 0xFF, inner_len, instruction]) + data
    return body + bytes([checksum(body)])


def parse_inner(plain: bytes) -> Tuple[int, bytes]:
    """Inverse of :func:`build_inner`; returns ``(instruction, data)``."""
    if len(plain) < 4:
        raise BleWifiError("inner frame too short")
    marker, inner_len, instruction = plain[0], plain[1], plain[2]
    if marker not in (MARKER_CMD, MARKER_REPLY):
        raise BleWifiError(f"bad inner marker 0x{marker:02x}")
    if inner_len != len(plain):
        raise BleWifiError(f"inner length {inner_len} != actual {len(plain)}")
    if (sum(plain)) & 0xFF != 0:
        raise BleWifiError("inner checksum mismatch")
    return instruction, plain[3:-1]


def build_frame(key: bytes, instruction: int, data: bytes = b"", *, nonce: Optional[bytes] = None,
                marker: int = MARKER_CMD) -> bytes:
    """Encrypt and frame one command. ``nonce`` is for tests; real calls use a random one."""
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    _require_key(key)
    inner = build_inner(instruction, data, marker=marker)
    if nonce is None:
        nonce = os.urandom(NONCE_LEN)
    if len(nonce) != NONCE_LEN:
        raise BleWifiError("nonce must be 12 bytes")
    ct_and_tag = AESGCM(key).encrypt(nonce, inner, None)
    ciphertext, tag = ct_and_tag[:-TAG_LEN], ct_and_tag[-TAG_LEN:]
    if len(ciphertext) > 0xFF:
        raise BleWifiError("ciphertext too long for a one-byte length")
    frame = bytes([NONCE_LEN]) + nonce + bytes([TAG_LEN]) + tag + bytes([len(ciphertext)]) + ciphertext
    return frame + bytes([checksum(frame)])


def frame_total_len(header: bytes) -> Optional[int]:
    """Total length of a frame from its first bytes, or ``None`` if ``header`` is too short.

    Layout is fixed up to the ciphertext-length byte at offset ``1+12+1+16 = 30``; the
    whole frame is ``ct_len + 32`` bytes. Used to reassemble notifications that arrive in
    several BLE packets.
    """
    ct_len_off = 1 + NONCE_LEN + 1 + TAG_LEN
    if len(header) <= ct_len_off:
        return None
    if header[0] != NONCE_LEN or header[1 + NONCE_LEN] != TAG_LEN:
        raise BleWifiError("unexpected frame header (nonce/tag length)")
    return header[ct_len_off] + ct_len_off + 2  # + ct_len byte + checksum byte


def parse_frame(key: bytes, frame: bytes) -> Tuple[int, bytes]:
    """Verify, decrypt and unwrap a frame; returns ``(instruction, data)``."""
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    _require_key(key)
    if len(frame) < NONCE_LEN + TAG_LEN + 3:
        raise BleWifiError("frame too short")
    if (sum(frame)) & 0xFF != 0:
        raise BleWifiError("outer checksum mismatch")
    i = 0
    if frame[i] != NONCE_LEN:
        raise BleWifiError("bad nonce length")
    i += 1
    nonce = frame[i:i + NONCE_LEN]; i += NONCE_LEN
    if frame[i] != TAG_LEN:
        raise BleWifiError("bad tag length")
    i += 1
    tag = frame[i:i + TAG_LEN]; i += TAG_LEN
    ct_len = frame[i]; i += 1
    ciphertext = frame[i:i + ct_len]; i += ct_len
    if i != len(frame) - 1:
        raise BleWifiError("frame length does not match its fields")
    try:
        plain = AESGCM(key).decrypt(nonce, ciphertext + tag, None)
    except Exception as exc:  # cryptography.exceptions.InvalidTag and friends
        raise BleWifiError("decrypt failed (wrong key or corrupt frame)") from exc
    return parse_inner(plain)


def handshake_value(robot_unix_time: int) -> bytes:
    """The 0x0C payload: ``robot_time + 1`` as 8 bytes big-endian."""
    return int(robot_unix_time + 1).to_bytes(8, "big")


def chunk_payloads(instruction: int, value: bytes, chunk_size: int = 100) -> List[bytes]:
    """Split ssid/password into ``[seq][total][chunk]`` data blocks (seq is 1-based)."""
    if not value:
        chunks: List[bytes] = [b""]
    else:
        chunks = [value[i:i + chunk_size] for i in range(0, len(value), chunk_size)]
    total = len(chunks)
    return [bytes([n + 1, total]) + chunk for n, chunk in enumerate(chunks)]


# --------------------------------------------------------------------------- client


@dataclass
class WifiStatus:
    """What the read-only ``status`` path can learn over BLE."""

    robot_unix_time: Optional[int] = None
    serial: Optional[str] = None
    ap_mac: Optional[str] = None
    handshake_ok: bool = False
    notes: List[str] = field(default_factory=list)


class Transport:
    """Minimal async GATT transport the client drives. Real impl is bleak-backed;
    tests pass a stub. ``read_reply`` returns one fully reassembled notify frame."""

    async def write_command(self, frame: bytes) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    async def read_reply(self, timeout: float = 5.0) -> bytes:  # pragma: no cover
        raise NotImplementedError


class BleWifiClient:
    """Drives the FFE0 Wi-Fi provisioning protocol over an async :class:`Transport`."""

    def __init__(self, key: bytes, transport: Transport, *, timeout: float = 5.0):
        self.key = _require_key(key)
        self.t = transport
        self.timeout = timeout

    async def _exchange(self, instruction: int, data: bytes = b"") -> Tuple[int, bytes]:
        await self.t.write_command(build_frame(self.key, instruction, data))
        reply = await self.t.read_reply(self.timeout)
        instr, payload = parse_frame(self.key, reply)
        return instr, payload

    async def get_timestamp(self) -> int:
        instr, payload = await self._exchange(INSTR_TIMESTAMP)
        if instr != INSTR_TIMESTAMP or len(payload) != 8:
            raise BleWifiError(f"unexpected timestamp reply (instr=0x{instr:02x}, {len(payload)}B)")
        return int.from_bytes(payload, "big")

    async def handshake(self) -> int:
        """0x0B then 0x0C. Returns the robot's unix time. Raises on handshake rejection."""
        robot_time = await self.get_timestamp()
        instr, _ = await self._exchange(INSTR_HANDSHAKE, handshake_value(robot_time))
        if instr != INSTR_HANDSHAKE:
            raise BleWifiError(f"handshake not acknowledged (instr=0x{instr:02x})")
        return robot_time

    async def get_serial(self) -> str:
        instr, payload = await self._exchange(INSTR_SERIAL)
        if instr != INSTR_SERIAL:
            raise BleWifiError(f"unexpected serial reply (instr=0x{instr:02x})")
        return payload.split(b"\x00", 1)[0].decode("ascii", "replace")

    async def get_ap_mac(self) -> str:
        instr, payload = await self._exchange(INSTR_AP_MAC)
        if instr != INSTR_AP_MAC:
            raise BleWifiError(f"unexpected AP-MAC reply (instr=0x{instr:02x})")
        return ":".join(f"{b:02X}" for b in payload[:6])

    async def status(self) -> WifiStatus:
        """Read-only: handshake, then read the robot's time, serial and AP MAC. No Wi-Fi change."""
        st = WifiStatus()
        st.robot_unix_time = await self.handshake()
        st.handshake_ok = True
        try:
            st.serial = await self.get_serial()
        except BleWifiError as exc:
            st.notes.append(f"serial: {exc}")
        try:
            st.ap_mac = await self.get_ap_mac()
        except BleWifiError as exc:
            st.notes.append(f"ap mac: {exc}")
        return st

    async def provision(self, ssid: str, password: str, *, mode: int = MODE_STA,
                        country: str = "US") -> int:
        """Set a Wi-Fi network: handshake, mode, ssid, password, then country+apply.

        Returns the status byte from the robot's 0x06 reply (1 = applied). ``mode``
        MODE_STA keeps the robot a Wi-Fi client (joins ``ssid``); MODE_AP would turn it
        into an access point -- don't use that on a robot others reach over Wi-Fi.
        """
        await self.handshake()
        instr, _ = await self._exchange(INSTR_WIFI_MODE, bytes([mode]))
        if instr != INSTR_WIFI_MODE:
            raise BleWifiError(f"set-mode not acknowledged (instr=0x{instr:02x})")
        for data in chunk_payloads(INSTR_WIFI_SSID, ssid.encode("utf-8")):
            instr, _ = await self._exchange(INSTR_WIFI_SSID, data)
            if instr != INSTR_WIFI_SSID:
                raise BleWifiError(f"ssid chunk not acknowledged (instr=0x{instr:02x})")
        for data in chunk_payloads(INSTR_WIFI_PASS, password.encode("utf-8")):
            instr, _ = await self._exchange(INSTR_WIFI_PASS, data)
            if instr != INSTR_WIFI_PASS:
                raise BleWifiError(f"password chunk not acknowledged (instr=0x{instr:02x})")
        cc = (country.upper().encode("ascii", "replace") + b"\x00\x00")[:2]
        instr, payload = await self._exchange(INSTR_COUNTRY, cc + b"\x01")
        if instr != INSTR_COUNTRY:
            raise BleWifiError(f"apply (country) not acknowledged (instr=0x{instr:02x})")
        return payload[0] if payload else 0


# --------------------------------------------------------------------------- bleak transport
# Imported lazily so the module (and its unit tests) load without bleak installed.


class BleakTransport(Transport):
    """A :class:`Transport` backed by a connected bleak client."""

    def __init__(self, client, service_uuid: str = SERVICE_UUID):
        self._client = client
        self._service_uuid = service_uuid
        self._buf = bytearray()
        self._frames: "asyncio.Queue[bytes]" = asyncio.Queue()
        self._write_char = None

    async def start(self) -> None:
        # Resolve the write characteristic and subscribe to notifications; reassemble
        # frames as bytes arrive.
        self._write_char = WRITE_UUID
        await self._client.start_notify(NOTIFY_UUID, self._on_notify)

    def _on_notify(self, _sender, data: bytearray) -> None:
        self._buf.extend(data)
        while True:
            try:
                total = frame_total_len(bytes(self._buf))
            except BleWifiError:
                self._buf.clear()
                return
            if total is None or len(self._buf) < total:
                return
            frame = bytes(self._buf[:total])
            del self._buf[:total]
            self._frames.put_nowait(frame)

    async def write_command(self, frame: bytes) -> None:
        await self._client.write_gatt_char(self._write_char, frame, response=True)

    async def read_reply(self, timeout: float = 5.0) -> bytes:
        try:
            return await asyncio.wait_for(self._frames.get(), timeout)
        except asyncio.TimeoutError as exc:
            raise BleWifiError("no reply from the robot within the timeout") from exc

    async def stop(self) -> None:
        try:
            await self._client.stop_notify(NOTIFY_UUID)
        except Exception:
            pass


async def scan(timeout: float = 8.0):
    """Find R1 robots advertising the Wi-Fi service. Returns ``[(name, address, rssi), ...]``."""
    from bleak import BleakScanner

    found = {}

    def _detect(device, adv):
        uuids = [u.lower() for u in (adv.service_uuids or [])]
        name = adv.local_name or device.name or ""
        if SERVICE_UUID in uuids or name.startswith(ADVERTISED_NAME_PREFIX):
            found[device.address] = (name or "?", device.address, adv.rssi)

    scanner = BleakScanner(detection_callback=_detect)
    await scanner.start()
    try:
        await asyncio.sleep(timeout)
    finally:
        await scanner.stop()
    return sorted(found.values(), key=lambda r: (r[2] is None, -(r[2] or 0)))


async def _connect(address: Optional[str], timeout: float):
    """Connect to a robot by address (or the first one found). Returns (BleakClient, transport)."""
    from bleak import BleakClient, BleakScanner

    if not address:
        results = await scan(timeout=timeout)
        if not results:
            raise BleWifiError("no R1 found over BLE (is the robot powered on and nearby?)")
        address = results[0][1]
    device = await BleakScanner.find_device_by_address(address, timeout=timeout)
    if device is None:
        raise BleWifiError(f"BLE device {address} not found")
    client = BleakClient(device)
    await client.connect()
    transport = BleakTransport(client)
    await transport.start()
    return client, transport


async def run_scan(timeout: float = 8.0) -> List[Tuple[str, str, Optional[int]]]:
    return await scan(timeout)


async def run_status(key: bytes, address: Optional[str], timeout: float = 8.0) -> WifiStatus:
    client, transport = await _connect(address, timeout)
    try:
        return await BleWifiClient(key, transport).status()
    finally:
        await transport.stop()
        await client.disconnect()


async def run_connect(key: bytes, address: Optional[str], ssid: str, password: str, *,
                      mode: int = MODE_STA, country: str = "US", timeout: float = 8.0) -> int:
    client, transport = await _connect(address, timeout)
    try:
        return await BleWifiClient(key, transport, timeout=timeout).provision(
            ssid, password, mode=mode, country=country)
    finally:
        await transport.stop()
        await client.disconnect()
