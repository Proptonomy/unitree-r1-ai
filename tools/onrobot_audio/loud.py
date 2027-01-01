"""On the robot: is there sound in the music, or only silence? Prints the loudness of what goes to the speaker, 14 times in two seconds. 0 = silence.

A muted Mac sends silence over AirPlay at full speed, so "playing" and the number of bytes say nothing. This copies data out of the pipe in front of aplay (tee), the music goes on."""
import ctypes, os, struct, subprocess, time

player = [p for p in subprocess.run(["pgrep", "-x", "aplay"], stdout=subprocess.PIPE, universal_newlines=True).stdout.split() if "44100" in open("/proc/%s/cmdline" % p).read()]
if not player: raise SystemExit("no music player is running (aplay at 44100)")
libc = ctypes.CDLL(None, use_errno=True); r, w = os.pipe(); music = os.open("/proc/%s/fd/0" % player[0], os.O_RDONLY | os.O_NONBLOCK); loud = []
for _ in range(14):
    n = libc.tee(music, w, 65536, 2)
    if n > 0: b = os.read(r, n); b = b[:len(b) // 2 * 2]; v = struct.unpack("<%dh" % (len(b) // 2), b); loud.append(int((sum(x * x for x in v) / max(1, len(v))) ** .5))
    time.sleep(.15)
print("loudness:", loud or "nothing arrives"); raise SystemExit(0 if any(x > 50 for x in loud) else 1)
