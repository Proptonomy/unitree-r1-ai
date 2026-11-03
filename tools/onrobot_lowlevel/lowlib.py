"""Shared helpers for the on-robot low-level tests (Python 3.8, Unitree's own DDS wrapper + IDL)."""
import struct, sys, time, json
sys.path.insert(0, "/unitree/module/r1_arm_example/lib/python3.8/site-packages")
from cyclonedds.domain import DomainParticipant
from cyclonedds.topic import Topic
from cyclonedds.sub import DataReader
from cyclonedds.pub import DataWriter
from cyclonedds.qos import Qos, Policy
from cyclonedds.util import duration
from unitree_dds_wrapper.idl import unitree_hg
from unitree_dds_wrapper.idl.unitree_api.msg import dds_ as api

LowCmd = unitree_hg.msg.dds_.LowCmd_
LowState = unitree_hg.msg.dds_.LowState_
DP = DomainParticipant(0)
BE = Qos(Policy.History.KeepLast(1), Policy.Reliability.BestEffort)

# CRC-32/MPEG-2 (Unitree's crc32 over little-endian uint32 words, MSB first), table driven
_T = []
for i in range(256):
    c = i << 24
    for _ in range(8):
        c = ((c << 1) ^ 0x04C11DB7) if c & 0x80000000 else (c << 1)
    _T.append(c & 0xFFFFFFFF)

def crc_words(words):
    crc = 0xFFFFFFFF
    for w in words:
        for sh in (24, 16, 8, 0):
            crc = ((crc << 8) & 0xFFFFFFFF) ^ _T[((crc >> 24) ^ (w >> sh)) & 0xFF]
    return crc

def lowcmd_crc(m):
    n = len(m.motor_cmd)
    raw = [m.mode_pr, m.mode_machine]
    for c in m.motor_cmd:
        raw += [c.mode, c.q, c.dq, c.tau, c.kp, c.kd, c.reserve]
    raw += list(m.reserve)
    fmt = "<2B2x" + "B3x5fI" * n + "%dI" % len(m.reserve)
    b = struct.pack(fmt, *raw)
    return crc_words(struct.unpack("<%dI" % (len(b) // 4), b))

def reader(topic, typ, depth=1):
    return DataReader(DP, Topic(DP, topic, typ), qos=Qos(Policy.History.KeepLast(depth), Policy.Reliability.BestEffort))

def writer(topic, typ):
    return DataWriter(DP, Topic(DP, topic, typ))

def latest(r):
    s = r.take(N=200)
    return s[-1] if s else None

class Api:
    """Raw request/response on rt/api/<name> (the wrapper's Client hangs; docs/robot.md)."""
    def __init__(self, name):
        self.w = DataWriter(DP, Topic(DP, "rt/api/%s/request" % name, api.Request_),
                            qos=Qos(Policy.Reliability.Reliable(max_blocking_time=duration(seconds=1)), Policy.Durability.TransientLocal))
        self.r = DataReader(DP, Topic(DP, "rt/api/%s/response" % name, api.Response_),
                            qos=Qos(Policy.History.KeepLast(20), Policy.Reliability.Reliable(max_blocking_time=duration(seconds=1))))
        time.sleep(2.5)
    def call(self, api_id, param="", timeout=3.0, tries=2):
        for _ in range(tries):
            rid = int(time.time() * 1e6) & 0x7FFFFFFFFFFF
            req = api.Request_(header=api.RequestHeader_(identity=api.RequestIdentity_(id=rid, api_id=api_id),
                                                        lease=api.RequestLease_(id=0), policy=api.RequestPolicy_(priority=0, noreply=False)),
                               parameter=param, binary=[])
            self.w.write(req)
            t0 = time.time()
            while time.time() - t0 < timeout:
                for s in self.r.take(N=20):
                    try:
                        if s.header.identity.id == rid:
                            return s.header.status.code, s.data
                    except AttributeError:
                        pass
                time.sleep(0.02)
        return None, "timeout"
