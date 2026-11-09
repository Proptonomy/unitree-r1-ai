# Demo: guests drive the G1 simulator from the Vision Pro

Safari on the headset, the simulator on the Mac. **No pairing, no Developer Mode, no App Store, nothing to install.** The robot is
simulated: nothing here can reach a real robot.

**This has never run on a real headset.** It has run in Chrome with an emulated headset. Rehearse it on the real one before any guest
does: part 1 takes 15 minutes and is the only way to know.

Leave AVP Capture out of the demo. It has never run on a headset either, and it needs pairing first.

## 1. Rehearse, the evening before

```bash
cd ~/Documents/GitHub/unitree-r1-ai
caffeinate -dims sim/household/.venv/bin/python avp/mac/xr_server.py
```

Keep the Mac's lid open and on power. Put the Mac and the headset on the same network, and open the printed `https://…:5450/` address
in Safari on the headset. Type it: it's short.

| Do this | Should see | If not |
|---|---|---|
| Open the address | A certificate warning. Accept it however Safari presents it (not yet seen on this headset) | |
| Wait 5 s | `Connected`, and Enter VR turns on | It never loads: the network keeps devices apart, go to part 3 |
| Read the end of the status line | `socket` or `requests`. **Tell me which**: either is fine, and it settles an open question | |
| Enter VR, allow hand tracking | The robot about 1.1 m ahead, its back to you, your hands as orange dots | Hands missing: Settings → Privacy & Security, or Safari's settings for the site |
| Move your arms slowly, then bend your knees | It copies your arms, and it crouches with you | Note what it does. Send me the Mac's output |
| Pinch | Its hand closes (shown with an emulated hand only) | Take "Pinch to close its hand" out of the script in part 2 |
| In the apartment (`avp/demo.sh`): take a step back, then a step to the side, then turn | It walks the same way and stays ahead of you. It stops short of the bed, counter and stairs, so walking forward from where it starts does little; a real step back shows it best | Note what it does. To turn it off: `avp/demo.sh --no-walk` |
| Press the Digital Crown, take the headset off for 5 s, put it on, Enter VR | The Mac prints `the robot starts over` | |
| **Do the Guest User steps in part 2 with someone else** | Safari, the permission prompt and hand tracking all work as a guest | Nobody has tested WebXR in Guest User. If it fails, guests use your own session: part 2's last line |

## 2. On the day

**Before the first guest:** Mac on power, server running, the page open in Safari on the headset with the warning accepted and Enter VR
lit. Clear about 2 m around the guest, away from tables: VR hides the room. Stay beside them.

**Each guest** ([Apple's guide](https://support.apple.com/en-gb/117742); visionOS 2.4+ and iOS 18.4+ for the iPhone route):

1. The guest puts on the headset and presses the Digital Crown when asked. You approve on your iPhone. **Your iPhone then shows what they
   see**, so the room can watch.
2. A first-time guest gets Apple's short intro and the eye and hand setup. Allow a couple of minutes each.
3. They look at Enter VR and pinch, then allow hand tracking.
4. Script: "Hold your hands out in front of you and move slowly. It's copying you. Bend your knees. Pinch to close its hand. Take a step back: it comes with you."
   Short steps, you beside them: the room is hidden, and Apple's reported limit is about 1.5 m from where they started.
5. Crown to leave, headset off. After 3 s without poses the robot resets for the next person: straight, back in place, their height
   forgotten. There's nothing to do on the Mac.

Without an iPhone: Control Centre → Guest User → Select Apps → Safari → Start, then hand it over. If Guest User doesn't work at all, hand
over your own session. Your data is then open to them, so close your other apps first.

**What to say about it:** a physics simulation with learned policies keeping the robot balanced and walking while it copies the person's arms. It walks on the flat only and stops short of the stairs: never say it climbs them. It's worth saying this is
the same retargeting that turns a person's motion into robot data, and that recording real tasks is a separate, unfinished part. Don't say
it has run on the real robot.

**Don't show EgoDex videos or data to investors.** The licence is CC-BY-NC-ND (non-commercial); check it first.

## 3. If something goes wrong

| What happens | What it means | Do |
|---|---|---|
| The address never loads | The Wi-Fi keeps devices apart, common on hotel and guest networks | Phone hotspot for both: uses almost no mobile data, as the traffic stays local. Restart the server to print the new address, accept the warning again |
| Hotspot not possible either | | **Plan B, needs internet on both:** `cloudflared tunnel --no-autoupdate --url https://localhost:5450 --no-tls-verify` in a second terminal. It prints a public `trycloudflare.com` address: a real certificate, no warning, and it works across any network. Expect the robot to lag visibly: a pose took about 75 ms from this Mac back to itself on the hotel's connection, and the headset's path is longer. Stop it afterwards: anyone with the address can see this page and move the simulated robot |
| Enter VR stays grey | The robot hasn't arrived, or Safari reports no WebXR. The status line says which | Reload. Check the server is still running. No WebXR: look in Safari's advanced settings on the headset for a WebXR switch (it should be on by default; I haven't seen this screen) |
| Robot stands still in VR | Hand tracking wasn't allowed, or the page lost the Mac | Crown out, read the status line, Enter VR again and allow |
| Robot falls | It stands itself up again, and the Mac prints it | Carry on |
| Robot stops following | It stops at anything it would walk into, and gives up for a moment if its hand is caught on something (most likely the kitchen counter) | Hands up and clear, take another step |
| Picture stutters or is heavy | Never measured on the headset | Close other apps and windows |
| All of it fails | | Run it on the Mac at `http://localhost:5451/`, and offer the headset's own demos for the feel of it |

## What was checked, and what wasn't

**Walking and the new robot mesh have not been tried on a real headset**, only headless and in Chrome with an emulated one. A real person's gait may trigger it differently.
Measured through the server's own session with scripted head paths: `avp/tests/test_walk.py --all`.

The robot's look was only ever judged in Chrome with a software renderer, never on the headset. It's 171k of the page's 387k triangles and the scene is 8.5 MB
(4.2 MB gzipped for a page on plain requests): about 9-17 s to load at 500 KB/s, so check Enter VR is lit before handing the headset over.

Run 2026-11-08 on the Mac: the server over TLS, an emulated headset in Chrome (socket, socket refused, socket hanging), three guests of different heights in a row,
junk on the network, Ctrl-C, a pinch with the emulated hand, a crouch from the head going down, and the tunnel from this Mac. Simulator tick 1 ms of its 20 ms. No falls with flailing arms or hands dropping out.

14 real people's takes (EgoDex) with the forearm removed, as Safari sees them:

| | Falls | Max tilt | Wrist median, worst take | Joints at their limits |
|---|---|---|---|---|
| Before this fix | 0 | 19.4° | 28 cm | 6 % |
| Now, relaxed elbow | 0 | 5.5° | 2.6 cm | 0.1 % |
| With a forearm, for comparison | 0 | 5.4° | 3.5 cm | 0.1 % |

Only a real headset can show: Safari's WebXR and hand tracking on it, how the certificate goes, the rendering rate, comfort and latency, a real person's pinch,
real WebXR hand data (the same joints as EgoDex's, from a different API), and whether any of it works in Guest User.

Sources: [Apple, Guest User](https://support.apple.com/en-gb/117742); [iOS Safari refusing wss:// to a self-signed certificate](https://hotelexistence.pages.dev/ios-safaris-websockets-implementation-doesnt-work-with-self-signed-certs) (2020, iOS, not visionOS).
