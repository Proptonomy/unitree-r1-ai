"""tools/demo_recorder with and without a Vision Pro: a take without a headset has no headset files."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("demo_recorder_server", ROOT / "tools/demo_recorder/server.py")
srv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(srv)


class FakeAvp:
    def __init__(self, connected):
        self.is_connected, self.started, self.taking = connected, [], False
        self.stop_summary = {}

    def connected(self):
        return self.is_connected

    def start_take(self, directory, name=None):
        self.started.append(name)
        self.taking = True

    def stop_take(self):
        if not self.taking:
            return None
        self.taking = False
        return {"source": "arkit", "seconds": 1.0, "rates_hz": {}, "lost_packets": 0, **self.stop_summary}


def run_take(tmp_path, avp):
    hub = srv.Hub(tmp_path, 5443)
    hub.avp = avp
    start = hub.start("case_on", "")
    hub.stop()
    return json.loads(next(tmp_path.glob(f"*/{start['take']}/meta.json")).read_text())


def test_no_headset_means_no_headset_take(tmp_path):
    avp = FakeAvp(connected=False)
    meta = run_take(tmp_path, avp)
    assert avp.started == [] and "avp" not in meta


def test_connected_headset_takes_part(tmp_path):
    avp = FakeAvp(connected=True)
    assert run_take(tmp_path, avp)["avp"]["source"] == "arkit" and len(avp.started) == 1


def test_a_take_says_when_the_headset_never_confirmed_and_how_good_it_was(tmp_path):
    avp = FakeAvp(connected=True)
    avp.stop_summary = {"headset_recording_confirmed": False}
    hub = srv.Hub(tmp_path, 5443)
    hub.avp = avp
    start = hub.start("case_on", "")
    folder = next(tmp_path.glob(f"*/{start['take']}"))
    (folder / "avp.tracks.avp").write_bytes(b"")
    hub.stop()
    meta = json.loads((folder / "meta.json").read_text())
    assert meta["avp"]["headset_recording_confirmed"] is False
    assert meta["avp"]["report"]["verdict"] == "fail"


def test_headset_lost_mid_take_still_closes_its_file(tmp_path):
    avp = FakeAvp(connected=True)
    hub = srv.Hub(tmp_path, 5443)
    hub.avp = avp
    hub.start("case_on", "")
    avp.is_connected = False
    hub.stop()
    assert avp.taking is False
