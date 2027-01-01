# Is the floor free?

> **`free.py` can fail completely.** It takes the largest flat plane near the feet for the floor. Once that was the back of a sofa 1 m ahead, and it said 3 m free.
> Use [`ground.py`](../autonomy/README.md) instead: it first asks a model which pixels are floor, and answers on the same socket with the same keys. `free.py` stays here because
> it is what walked on the real robot, and to compare with. `ground.py` had not walked on it when this was written.

`free.py` looks at one picture from the robot's head camera and says how many metres of floor are free straight ahead, and in seven directions from 30 degrees
left to 30 degrees right. About 0.1 to 0.3 s per picture on an Apple M5.

```bash
uv venv && uv pip install torch transformers opencv-python-headless pillow
python free.py picture.jpg                         # writes the result drawn into the picture to $OUT (default /tmp)
python free.py --serve /tmp/floor.sock newest.jpg  # keeps the models loaded; every line sent to the socket gets an answer
                                                   # a line with "map" also gets the room from above (things, bare)
```

The first run downloads the two models from Hugging Face (`HF_HUB_OFFLINE=0`). The lens, height and tilt at the top are those of our R1 AIR (docs/robot.md).

## What we learned on 2026-12-31

- **A table top looks further away than it is.** The floor goes on under it, so measuring where things meet the floor is not enough: our robot walked into a
  table. The script now works out the real height and distance of everything up to 1.30 m.
- **A table top right in front looks like a floor.** The sharper model can't tell them apart. The second model gives real depth: in 185 pictures the lowest
  "floors" were all that table. One threshold separates them, set on one home, so check it in yours.
- After both changes it explored a kitchen on its own for a minute: 7 walks, 5.1 m, no bumps, one stop in the middle of a step. That is one try.
- **It does not see glass, door sills or steps down.** We ask a vision model about glass before every walk, and count no answer as glass. Close doors to stairs.
- **Checked against the legs it is often wrong.** After a straight walk the free distance should have shrunk by the metres walked. On 41 recorded walks it was 0.25 m wrong in the
  middle, 1.09 m in the worst tenth, and more than half a metre in 9. `ground.py` got 0.26 m, 0.57 m and 4 of 23: better in the worst cases, not in the middle.
- **It always assumes a lean of 5 degrees.** In a pose log the robot leaned 1 to 9 degrees for nine tenths of the time. At 1 degree, "2 m" is really 2.4 m ([research, 0.2](../../docs/autonomy-research.md)). `ground.py` gets the real tilt.
