"""The spoken link (tools/onrobot_audio/talk.py) without a robot, a voice service or a model."""
import asyncio, importlib.util
from pathlib import Path
import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("talk", Path(__file__).resolve().parents[1] / "tools/onrobot_audio/talk.py")
talk = importlib.util.module_from_spec(spec); spec.loader.exec_module(talk)
TONE = (8000 * np.sin(np.arange(1600) / 3)).astype(np.int16)              # 0.2 s at 8 kHz


def decode(b):
    u = ~np.frombuffer(b, np.uint8).astype(np.int32) & 0xFF; x = (((u & 0x0F) << 3) + 132 << ((u >> 4) & 7)) - 132
    return np.where(u & 0x80, -x, x)


def test_mulaw_round_trip():
    x = np.array([0, 5, -5, 100, -100, 1000, -1000, 12345, -12345, 32000, -32000], np.int16)
    assert (np.abs(decode(talk.mulaw(x)) - x) <= np.abs(x) * 0.04 + 8).all() and talk.SILENCE == b"\xff" * 160


def test_microphones_are_open_again_after_a_reply():
    """The voice stream carries silence between replies: counting that as speech left the robot deaf (2026-12-31)."""
    out = []; s = talk.Speaker(out.append); s.add(TONE)
    for i in range(10): assert s.talking(i * 0.02); s.tick(i * 0.02)
    assert s.talking(0.5)                                                  # still in the room
    for i in range(10, 200): s.add(np.zeros(160, np.int16)); s.tick(i * 0.02)
    assert not s.talking(4.0) and len(s.queue) < 20 and all(len(f) == 640 for f in out)


def test_rumble_is_removed_and_speech_kept():
    n = np.arange(16000); wave = lambda hz: np.repeat((1000 * np.sin(2 * np.pi * hz * n / 16000))[:, None], 6, 1).astype("<i2")
    level = lambda hz: (lambda st, w: np.sqrt(np.mean(np.concatenate([talk.mono(w[i:i + 320].tobytes(), st, 1.0) for i in range(0, 16000, 320)])[2000:].astype(float) ** 2)))(dict(low=0.0), wave(hz))
    assert level(500) > 600 and level(15) < 120


@pytest.mark.parametrize("answer, spoken, over", [("Sure, five.", ["Sure, five."], False), ("<wait/>", [], False), ("Bye! <end/>", ["Bye!"], True)])
def test_a_turn(answer, spoken, over):
    async def go():
        sent, asked = [], []
        async def send(m): sent.append(m)
        async def think(msgs): asked.append(msgs); return answer
        t = talk.Talk(send, think, talk.Speaker(lambda f: None), "rules", log=lambda s: None)
        await t.speak("Hi."); await t.on(dict(type="reply.done", reply_id="r1", heard_text="Hi.")); sent.clear()
        await t.on(dict(type="turn.eager", text="two plus three")); await t.on(dict(type="turn.committed", text="two plus three"))
        if spoken: await t.on(dict(type="reply.done", reply_id=t.current, heard_text=spoken[0]))
        roles = [m["role"] for m in asked[0]]
        assert len(asked) == 1 and roles == ["system", "user", "assistant", "user"]       # thought once, turns alternate
        assert [m["text"] for m in sent] == spoken and t.over.is_set() == over
    asyncio.run(go())
