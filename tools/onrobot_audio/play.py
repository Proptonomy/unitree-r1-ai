"""play.py [--volume 0..100] FILE.wav | stop : the robot's own speaker, through its voice service. Moves nothing."""
import sys, json
sys.path.insert(0, "/root/r1exp")
from lowlib import Api
a = sys.argv[1:]; v = Api("voice")
if "--volume" in a:
    i = a.index("--volume"); print("set volume", v.call(1006, json.dumps({"volume": int(a[i + 1])}), timeout=2, tries=1)); del a[i:i + 2]
print("volume now", v.call(1005, "", timeout=2, tries=1))
if a == ["stop"]: print("stop", v.call(1004, "", tries=1))
elif a: print("play", v.call(1009, json.dumps({"path": a[0]}), timeout=4, tries=1))
