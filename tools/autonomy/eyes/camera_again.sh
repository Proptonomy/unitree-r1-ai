#!/bin/bash
# On the robot, as root: the head camera gives no pictures although it is plugged in. Seen once (2027-01-01, outside on wet stone): it dropped off USB for a moment and came back
# as /dev/video1, while Unitree's videohub only opens /dev/video0. This links the old name to the camera and restarts videohub, which Unitree's own supervisor starts again.
# The link is gone after a reboot, and is not needed then. Nothing that moves the robot is touched.
by=$(ls /dev/v4l/by-id/*-video-index0 2>/dev/null | head -1); [ -n "$by" ] || { echo "no USB camera found: look at the plug in the head"; exit 1; }
[ -e /dev/video0 ] && { echo "/dev/video0 is there: this is not the problem"; exit 1; }
rm -f /dev/video0; ln -s "$(readlink -f "$by")" /dev/video0; old=$(pgrep -x videohub); [ -n "$old" ] && kill $old
for _ in 1 2 3 4 5 6 7 8 9 10; do sleep 1; new=$(pgrep -x videohub); [ -n "$new" ] && [ "$new" != "$old" ] && { echo "videohub runs again, camera is $(readlink -f "$by")"; exit 0; }; done
echo "videohub did not come back: restart the robot"; exit 1
