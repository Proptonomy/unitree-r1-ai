#!/bin/bash
# airplay.sh start|stop|status : the robot as an AirPlay speaker ("R1 robot") on its own Wi-Fi. Runs until stop or reboot. Moves nothing.
# shairport-sync (Ubuntu 20.04's package, unpacked here, nothing installed) runs as nobody; root's aplay feeds the speaker
# mixer that Unitree's voice service also uses. Loudness on top of the slider: play.py --volume 0..100.
D=/opt/r1airplay; C=/run/r1airplay; U=r1airplay
case "$1" in
  start)
    mkdir -p $C && [ -p $C/pcm ] || mkfifo $C/pcm; chown -R nobody $C; chmod 700 $C
    cat > $D/shairport.conf <<CONF
general = { name = "R1 robot"; output_backend = "pipe"; interface = "wlan0"; port = 5100; volume_range_db = 40; };
pipe = { name = "$C/pcm"; };
sessioncontrol = { session_timeout = 20; };
CONF
    systemctl stop $U 2>/dev/null; systemctl reset-failed $U 2>/dev/null
    systemd-run --quiet --unit $U -p Restart=on-failure -p RestartSec=3 /bin/bash -c "while :; do python3 $D/duck.py $C/pcm | aplay -q -t raw -f S16_LE -r 44100 -c 2 --buffer-time=150000; sleep .5; done & exec setpriv --reuid=nobody --regid=nogroup --clear-groups --no-new-privs env LD_LIBRARY_PATH=$D/root/usr/lib/aarch64-linux-gnu $D/root/usr/bin/shairport-sync -u -c $D/shairport.conf" ;;
  stop) systemctl stop $U ;;
  *) systemctl is-active $U; journalctl -u $U -n 12 --no-pager -o cat ;;
esac
