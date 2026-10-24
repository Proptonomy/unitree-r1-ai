"""Checked turns: a pure turn is measured with the IMU yaw and corrected once."""

import math

from fastapi.testclient import TestClient

from r1ai.backends.sim import SimRobot
from r1ai.bridge.app import create_app
from r1ai.safety import Limits


class UnderTurning(SimRobot):
    """Turns only 70 % of what it is told, like the real robot on a bad day."""

    def walk(self, vx, vy, wz, duration):
        return super().walk(vx, vy, wz * 0.7, duration)


def client(robot):
    return TestClient(create_app(robot, None, Limits(), analyzer=False))


def test_a_short_turn_is_corrected_to_what_was_asked():
    robot = UnderTurning()
    try:
        h0 = robot.heading
        r = client(robot).post("/api/move", json={"turn_deg": 40, "check": True}).json()
        assert r["done"] and r["check"] == "corrected" and abs(r["corrected_deg"] - 12) < 3
        assert abs(math.degrees(robot.heading - h0) - 40) < 6  # 28 deg open loop
    finally:
        robot.close()


def test_an_accurate_turn_is_left_alone_and_the_default_is_open_loop():
    robot = SimRobot()
    try:
        c = client(robot)
        r = c.post("/api/move", json={"turn_deg": -30, "check": True}).json()
        assert r["check"] == "ok" and "corrected_deg" not in r and abs(r["achieved_deg"] + 30) < 2
        r = c.post("/api/move", json={"turn_deg": 30}).json()
        assert "check" not in r and not r.get("done")
        r = c.post("/api/move", json={"turn_deg": 5, "check": True}).json()  # below TURN_CHECK_MIN_DEG: open loop
        assert "check" not in r
    finally:
        robot.close()


def test_a_huge_miss_is_reported_not_chased():
    class Stuck(SimRobot):
        def walk(self, vx, vy, wz, duration):
            return super().walk(vx, vy, 0.0, duration)  # accepts the command, doesn't turn (wrong mode)

    robot = Stuck()
    try:
        r = client(robot).post("/api/move", json={"turn_deg": 60, "check": True}).json()
        assert "not corrected" in r["check"] and "corrected_deg" not in r
    finally:
        robot.close()
