import sys
import time

from r1ai.backends.base import odom_reading
from r1ai.ssh_odom import READER, SshOdom, parse_line

LINE = '{"position": [0.31, -3.5, 0.74], "velocity": [0.53, -0.13, 0.02], "yaw_speed": 0.1, "imu_state": {"rpy": [0.0, 0.05, -2.82]}, "t": 1.0}'


def test_parse_line_gives_an_odom_reading():
    d = parse_line(LINE + "\n")
    r = odom_reading(d)
    assert r is not None and abs(r["x"] - 0.31) < 1e-9 and abs(r["yaw"] + 2.82) < 1e-9 and abs(r["vx"] - 0.53) < 1e-9


def test_parse_line_skips_dds_logs_and_garbage():
    assert parse_line("1793709398.30 [0] dq.builtin: Remote secure participant not allowed") is None
    assert parse_line("{not json") is None
    assert parse_line('{"other": 1}') is None


def test_reader_script_compiles():
    compile(READER, "reader", "exec")


def test_relay_feeds_messages_and_reconnects():
    got = []
    # a fake "ssh": prints one log line and two odometry lines, then ends (the relay must reconnect)
    fake = lambda host: [sys.executable, "-c", "print('log line'); print(%r); print(%r)" % (LINE, LINE)]
    o = SshOdom(lambda: "robot", got.append, command=fake)
    import r1ai.ssh_odom as so
    so.BACKOFF_S = (0.05,)
    o.start()
    t0 = time.time()
    while len(got) < 4 and time.time() - t0 < 5:
        time.sleep(0.02)
    o.shutdown()
    assert len(got) >= 4 and o.messages >= 4 and o.status()["age_s"] is not None
