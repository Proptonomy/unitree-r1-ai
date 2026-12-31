# Is the floor free?

`free.py` looks at one picture from the robot's head camera and says how many metres of floor are free straight ahead, and in seven directions from 30 degrees
left to 30 degrees right. About 0.1 to 0.3 s per picture on an Apple M5.

```bash
uv venv && uv pip install torch transformers opencv-python-headless pillow
python free.py picture.jpg                         # writes the result drawn into the picture to $OUT (default /tmp)
python free.py --serve /tmp/floor.sock newest.jpg  # keeps the models loaded; every line sent to the socket gets an answer
```

The first run downloads the two models from Hugging Face (`HF_HUB_OFFLINE=0`). The lens, height and tilt at the top are those of our R1 AIR (docs/robot.md).

## What we learned on 2026-12-31

- **A table top looks further away than it is.** The floor goes on under it, so measuring where things meet the floor is not enough: our robot walked into a
  table. The script now works out the real height and distance of everything up to 1.30 m.
- **A table top right in front looks like a floor.** The sharper model can't tell them apart. The second model gives real depth: in 185 pictures the lowest
  "floors" were all that table. One threshold separates them, set on one home, so check it in yours.
- After both changes it explored a kitchen on its own for a minute: 7 walks, 5.1 m, no bumps, one stop in the middle of a step. That is one try.
- **It does not see glass, door sills or steps down.** We ask a vision model about glass before every walk, and count no answer as glass. Close doors to stairs.
