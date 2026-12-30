# The robot as a speaker

Neither script moves the robot. Both need root SSH.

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

Start the music first, then pick "R1 robot" in the Mac's Sound menu. If it is picked while nothing plays, the link goes idle, drops,
and the Mac says it could not connect. Tried from a Mac on 2026-12-31: a steady 176 kB/s reached the speaker, which is full rate.

Spotify's own "connect to a device" was tried with `spotifyd` 0.4.2 and removed. Spotify refused it the song's key, so it only played noise.
