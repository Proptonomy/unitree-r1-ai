# The robot's speaker and microphones

None of these scripts move the robot. All need root SSH.

**`play.py [--volume 0..100] FILE.wav | stop`** plays a mono 16 kHz WAV through Unitree's voice service and sets the
speaker volume. It needs `tools/onrobot_lowlevel/lowlib.py` in `/root/r1exp` and the same environment as those scripts.

**`airplay.sh start|stop|status`** makes the robot an AirPlay speaker called "R1 robot", so a Mac or iPhone on the same Wi-Fi can
play Spotify or anything else through it. It runs until `stop` or a reboot. Anyone on that Wi-Fi can play to it.

Set it up once. This unpacks Ubuntu's own packages into `/opt/r1airplay` and installs nothing in the system:

```bash
ssh root@<robot> 'mkdir -p /opt/r1airplay/deb && cd /opt/r1airplay/deb &&
  apt-get download shairport-sync libconfig9 libmosquitto1 libdaemon0 libjack-jackd2-0 && for f in *.deb; do dpkg -x $f ../root; done'
scp tools/onrobot_audio/airplay.sh root@<robot>:/opt/r1airplay/
ssh root@<robot> '/opt/r1airplay/airplay.sh start'
```

Music drowns the robot's own voice, because both use one speaker. `duck.py` (copy it beside `airplay.sh`) sits between AirPlay and the speaker and plays the music as loud as the number in `/run/r1airplay/duck` says: our voice writes 0.15 before it speaks and 1 afterwards.
A Mac connects only while something is already playing: start the music first, then choose "R1 robot" in the sound menu. "Connected" does not mean that sound arrives, and neither does a growing number of bytes: a muted Mac sends silence at full speed. `loud.py`, run on the robot, measures how loud the music data is and ends with an error when it is silent.


Start the music first, then pick "R1 robot" in the Mac's Sound menu. If it is picked while nothing plays, the link goes idle, drops,
and the Mac says it could not connect. Tried from a Mac on 2026-12-31: a steady 176 kB/s reached the speaker, which is full rate.

Spotify's own "connect to a device" was tried with `spotifyd` 0.4.2 and removed. Spotify refused it the song's key, so it only played noise.

## Talk with it

**`talk.py <robot IP> --name Kim`** runs on the laptop and lets you hold a spoken conversation through the robot. The microphones go to
Fish Audio's Duplex API, a language model writes the answers, and the robot's speaker says them. What is said in the room is sent to
those two services while it runs.

```bash
export FISH_API_KEY=...  FISH_VOICE=<voice id>  LLM_API_KEY=...      # LLM_URL and LLM_MODEL choose another OpenAI-style endpoint
uv run --no-project --with websockets --with msgpack --with httpx --with numpy python tools/onrobot_audio/talk.py <robot IP> --name Kim
```

- Stand about a metre away and wait until it has finished speaking. The microphones are muted while it talks, because the speaker is right
  next to them.
- Say goodbye to end it. It also stops after 20 minutes, or `--minutes`.
- Pause any music first.
- It pauses Unitree's voice service and the robot starts that again afterwards, also if the laptop drops out.
- It cannot see, move the robot or stop it. Use the remote for that.

On 2026-12-31 an earlier version with the same microphone and speaker link understood every sentence on the robot. `talk.py` itself has been
tested with recorded speech against a stand-in for the robot.
