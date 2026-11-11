# Apple Vision Pro: real-life demonstrations and teleoperation

2026-11-11 follow-up: [stereo/hand capture audit, LeRobot v3 interoperability and interactive apartment reconstruction](avp-linen-data-plan.md).
It identifies remaining implementation and headset-validation gaps; the historical measurements below keep their original scope.

Goal: use the Vision Pro to record how people really do bed tasks (pillowcase swap first), get arm and hand motion out
of that, drive the G1 simulator with it, and later send control data to a real robot over Wi-Fi. Working code and the
quickstart live in [`avp/`](../avp/README.md). Researched 2026-11-08; items marked *unverified* have not been run on
the headset yet, because it was not paired when this was written.

## What the headset gives, and what it doesn't

| Signal | How | Gate |
|---|---|---|
| Head pose | ARKit `WorldTrackingProvider` | none (native app, immersive space) |
| 27 joints per hand including `forearmWrist` and `forearmArm` | ARKit `HandTrackingProvider` | none, one usage string (`NSHandsTrackingUsageDescription`) |
| Room mesh, planes, image and object tracking | ARKit | none |
| Main camera, stereo left and right, two resolutions, rectified or not, intrinsics, extrinsics, timestamps | ARKit `CameraFrameProvider` | **enterprise licence** (`com.apple.developer.arkit.main-camera-access.allow` + `.license` file) |
| Composite of what the wearer sees | `com.apple.developer.screen-capture.include-passthrough` | enterprise licence |
| USB camera (UVC) through the Developer Strap | `AVCaptureDevice.DiscoverySession(deviceTypes: [.external])` | **no licence**, a strap (about $300, Developer Program members) |
| Shoulders, elbows, torso | not provided | use the external cameras, or IK from head + wrist + forearm |

Three things follow:

1. **No ordinary app gets the headset's cameras.** Apple's engineer, May 2026: `CameraFrameProvider` "exposes the main
   passthrough stereo camera pair (left + right). No other sensors or cameras." Another answer: visionOS 27 "does not
   change this". "Pose tracking from the camera feed" on the headset itself therefore needs the licence or the strap.
2. **The headset's own hand tracking needs no camera feed.** It is better than anything we run on video (below), but
   it stops seeing a hand inside a pillowcase, as MediaPipe did at 12 of the 16 inside-the-case keyframes in
   [human-demos.md](human-demos.md). The side camera stays necessary.
3. **Elbow:** `forearmArm` gives the forearm's direction, the first direct arm signal we have had from a person
   without a camera looking at them. Shoulder position has to be estimated from the head.

## The two tracks

The two uses have different gates, because a person folding a pillowcase has to see it.

| Track | Needs | Path | Install |
|---|---|---|---|
| **Real-world capture** | passthrough | native app in a `.mixed` immersive space: our `avp/app` (AVPCapture), or Tracking Streamer | Xcode sign-in + Developer Mode (ours), or App Store region fix (Tracking Streamer) |
| **G1 sim from the headset** | no passthrough | WebXR `immersive-vr` in Safari, on-page physics view from the Mac | nothing |

**WebXR on this headset is VR only.** Hand input has been on by default since visionOS 2, but `immersive-ar` has been
unavailable from 2.x through 26.5: the flag exists, `isSessionSupported("immersive-ar")` returned false, and threads
asking Apple about it have no answer ([1](https://developer.apple.com/forums/thread/756850),
[2](https://developer.apple.com/forums/thread/743655), [tag](https://developer.apple.com/forums/tags/webxr)). So
[televuer](https://github.com/unitreerobotics/televuer)'s "pass-through" mode cannot be assumed to work here, and a
WebXR hand session is blind. First test when the headset is on: does any session show the room?

## The App Store message

"App Store not available in your region" means the **Apple Account's** region is not a Vision Pro country, not that
the app or your location is blocked. Norway is not on the list; the latest one found (Nov 2025) has 13: Australia,
Canada, China, France, Germany, Hong Kong, Japan, Korea, Singapore, Taiwan, UAE, UK, US
([9to5Mac](https://9to5mac.com/2025/11/20/m5-vision-pro-goes-on-sale-in-two-more-countries-as-gradual-global-rollout-continues/)).
Tracking Streamer itself is listed for Norway: `itunes.apple.com/lookup?id=6478969032&country=no` returns it (v2.5.1,
2026-01-02). What blocks it is the headset's store for this account.

Options, best first:

1. **Don't need it.** Development builds from Xcode are not affected: a person who developed from an unsupported
   region reports a regular iCloud account was fine for development, provisioning, deployment and internal testing,
   and only App Store access needed another account ([forum thread](https://developer.apple.com/forums/thread/826306),
   one community answer, no Apple statement). AVPCapture goes this way; Tracking Streamer can if `avp/tracking_streamer` builds.
2. **While in a supported country (we were in New York on 2026-11-08): a new Apple Account there, used for Media & Purchases
   only.** [Apple's page](https://support.apple.com/en-us/118283): "If you don't want to enter a payment method, wait until
   you're in your new country or region, then create a new Apple Account." Create it at account.apple.com or on the headset, set
   to the US. On the headset: Settings → your name → Media & Purchases → sign out, then sign in with the new account. iCloud
   stays on the Norwegian account. Reported by forum users, not documented by Apple for this headset. Subscriptions on the main
   account aren't usable while the other is signed in. Free apps stay installed after going home; updates ask for that account.
3. **From Norway, the same with a German or UK account.** The weak point is creating it: Apple says you "may be required" to enter
   a payment method for the region.
4. **Change the main account's region:** spend the balance, cancel subscriptions and wait out the period, finish pre-orders,
   possibly leave Family Sharing, add a payment method for the new region. Not recommended: it disrupts a personal account for
   one free app.

Apple's terms tie an account's region to where you are, so 2-4 are the account owner's decision. No account was created
or changed here.

## Headset main camera: applying

Only the **Account Holder of an organisation's** Apple Developer Program can request it; individual enrolments
cannot. Proptonomy ships `ai.proptonomy.app`, so an organisation account exists. Ask for
**Development Only**: "A Development Only license applies at the team level and works across your team's apps", and
it runs on registered test devices with development profiles, which is all we need. Request form:
<https://developer.apple.com/go/?id=69613ca716fe11ef8ec848df370857f4>. Stated rule: "Be for use in a business setting
only" and meet each API's criteria. Draft answer for the form: `avp/enterprise-request.md`.

After approval: download the `.license` from Certificates, Identifiers & Profiles → Services, add it to the app with
the entitlement, and check with `EnterpriseLicenseDetails.shared.isApproved(for: .mainCameraAccess)`. The camera
prompts for permission (`NSMainCameraUsageDescription`). Since visionOS 26 it no longer needs an immersive space.

## Open source and what others do

| Project | What | Use to us |
|---|---|---|
| [VisionProTeleop / avp_stream](https://github.com/Improbable-AI/VisionProTeleop) (MIT, last push 2025-12-28) | Tracking Streamer app + Python: 27 joints, head, ArUco markers, stylus, recording to iCloud/Drive/Dropbox, video and MuJoCo/Isaac scenes **to** the headset (RealityKit renders the scene, poses over WebRTC). Latency: under 100 ms wireless at 720p or less, about 50 ms wired at stereo 4K | fastest route to a G1 scene in the room (`configure_mujoco`) and to ArUco on the pillow; source is in the repo but signed for team ATTMC2WVK2 with iCloud entitlements: strip them to sideload |
| [xr_teleoperate](https://github.com/unitreerobotics/xr_teleoperate) + [televuer](https://github.com/unitreerobotics/televuer) (Unitree, v1.6 2026-07-29) | Official: WebXR in Safari with a root CA, Pinocchio IK, G1/H1/H2 and **R1 (`R1_A5`, `R1_A7`)**, Dex3/Inspire/BrainCo, `--sim` on Isaac Lab, `--record` | the reference for R1 arm IK and frames; needs Ubuntu + DDS + Isaac, so not run on the Mac |
| [EgoDex](https://arxiv.org/abs/2505.11709) (Apple) | 829 hours, 338k demos, 194 tabletop tasks recorded on Vision Pro: video + the same ARKit joints | proof that this data trains policies; format reference |
| [Humanoid Policy ~ Human Policy / PH2D](https://9to5mac.com/2025/05/21/new-apple-study-teaches-robots-how-to-act/) (Apple, MIT, CMU, UCSD) | 25k human + 1.5k robot demos; one transformer on a shared format; Vision Pro records the bottom-left camera + ARKit; human demos slowed 4x | the training recipe to copy: **a little robot data, a lot of human data** |
| [CLONE](https://arxiv.org/pdf/2506.08931) | G1 whole-body teleop with Vision Pro global pose closing the drift | whole-body later |
| [TWIST](https://arxiv.org/abs/2505.02833) / [TWIST2](https://arxiv.org/html/2511.02832v1), [GMR](https://arxiv.org/abs/2510.02252) | whole-body tracking policy on G1 + real-time retargeting on CPU | retargeting reference, policy route if arms alone are not enough |

### What the evidence says about cloth (surveyed 2026-11-08)

Nobody has shown a pillowcase, or a humanoid folding real cloth from human data alone. Numbers are the authors' own. The
first two were checked against the papers; the others come from a survey that read them, and three are from search snippets
or abstracts, marked.

| Work | Result | Read it as |
|---|---|---|
| [EgoScale](https://arxiv.org/html/2602.16710) | Fold Shirt 0.88 from **1 robot + 100 aligned human demos**, 10 trials per checkpoint. But on 20,854 h of human pretraining and about 50 h human + 4 h robot mid-training, 22-DoF hands, Vive trackers and Manus gloves. The paper contradicts itself on whether folding was in mid-training; no released code found | the recipe to copy at small scale: human and robot doing the same demos, aligned |
| [EgoHumanoid](https://arxiv.org/html/2602.10106v2) ([code](https://github.com/OpenDriveLab/EgoHumanoid), Apache 2.0) | Pillow Placement on a G1: human-only 100/95 %, robot-only 0/0 (locomotion, placement), 20 trials. The robot **starts holding the pillow and there's no cloth**; PICO, 5 trackers, ZED Mini | closest public humanoid pipeline to fork, weak evidence for our hard part |
| [TCAM](https://arxiv.org/html/2608.10718) | 22/25 T-shirts smoothed, dual-arm robot, ~400 robot + ~200 handheld-gripper episodes, custom gripper | **plan on robot demos for cloth** |
| [ContactBC](https://github.com/shiv207/ContactBC) | G1 sim from EgoDex: best 14 ± 4 %, and its cloth grasp is a weld | human-only on cloth is far off; the same trap as our assumed grasps |
| [HumanEgo](https://arxiv.org/html/2605.24934) | 92.5 % on parallel-jaw arms from 30 min of human video, no robot data, vs 51.2 % for ACT on 30 min of teleop; rigid objects | what good hand-pose capture buys |
| [Glove + head camera](https://arxiv.org/abs/2610.27622) (abstract only) | $22 passive gripper glove, 6.5 mm label error; co-training 20/25 from a head camera, 15/25 wrist, 12/25 fixed | **head camera wins**; a person using a robot-like gripper is a cheap add-on |
| Sunday, Tesla, 1X, Figure | moved to wearables, thin public evidence ([Sunday](https://www.sunday.ai/journal/no-robot-data), [1X](https://1x.tech/discover/world-model-self-learning), [Figure](https://www.figure.ai/news/project-go-big); Tesla from a search snippet) | direction only |
| [OSMO tactile glove](https://arxiv.org/html/2512.08920) | 71.7 ± 27 vs 55.8 ± 30 % over vision alone, 12 wiping rollouts, no cloth | defer tactile |

For a 5-DOF arm: Unitree's `R1_A5_ArmIK` weights translation 50 and rotation 0.5, so position first and orientation soft.
Filter demos the arm can't reach and train on achieved poses (inference, untested).

Platform risk: MacRumors reported in June 2026, from an analyst, that Apple cancelled the next Vision Pro. Unconfirmed, but keep
the data format independent of the headset: `wire.py` already takes other sources, and EgoHumanoid's PICO is the fallback.

### The plan these lead to

1. **Prove the headset:** install, measure hand rate and dropouts with a hand in a pillowcase, and test passthrough in WebXR.
2. **Small aligned set before scale:** 10-20 pillowcase swaps with the headset, chest or head camera and a side camera. A head
   camera comes up in every result above, so get a real one: Developer Strap + UVC camera now, licence if it comes.
3. **Retarget and replay:** each demo on the dynamic G1 in `sim/household`, with the bed and the pillow, not in empty space. That
   tells us which human motions a G1 can reproduce, and it's the first test with an object in the scene.
4. **Robot demos:** teleoperate the G1 sim from the headset (`xr_server.py`) doing the same task with the same pillow, as the
   robot half of the aligned pairs. Real R1 AIR arm demos only after the robot-side watchdog; note its 5-DOF arms.
5. **First policy:** fork EgoHumanoid's pipeline, human + sim robot, then measure what the human data adds against sim alone.

## Connecting to the Mac

Same Wi-Fi network, nothing else. A hotel or guest network may block device-to-device traffic, and the NYC hotel caps each
device at about 5 Mbps: if the app cannot find the Mac, use a phone hotspot for both. Xcode pairing: on the headset Settings → General → Remote Devices, then Xcode →
Devices and Simulators → Pair. Developer Mode: Settings → Privacy & Security → Developer Mode (appears after the first
build, or once paired).

Transport for live data: UDP, one packet per hand update (27 joints × 7 floats = 756 bytes plus a header, under the
MTU), so a lost packet is one late hand and never a stalled stream. The headset also keeps the full lossless copy on
disk, fetched afterwards with `xcrun devicectl device copy from`. Live data steers; the file is the dataset.

## Robot control

Sim first. Tracking data → `avp/mac/retarget.py` → G1 arm joints in MuJoCo by IK on the robot's actual pose (`avp/mac/g1_live.py`).

For the real R1 AIR, `rt/arm_sdk` at 100 Hz works from on-robot code only (docs/robot.md), reached today through the
modified `arm_server.py` UDP 8891, which has no watchdog. Before anything drives the real arms from a headset:

- it goes through the bridge and its limits (AGENTS.md invariants), with the self-collision filter: `avp/mac/r1_teleop.py`
  posts to `/api/arms`, sends nothing for a hand it can't see, and refuses a non-simulator bridge without `--robot`;
- a watchdog on the robot side: the bridge lets go when targets stop, but if the link between the bridge and the robot
  drops, `arm_server.py` on UDP 8891 holds the last packet up to its 20 s timeout. That has to be fixed on the robot first;
- a rate limit, a soft start from the current pose, a person with the remote, `L2 + B` in reach;
- the R1 AIR has 5-DOF arms, so a wrist pose is only partly reachable: `R1_A5_ArmIK` in xr_teleoperate is the reference.

Nothing in this project commands real hardware.

### Measured: from tracking to the G1 (2026-11-08)

No headset yet, so measured on [EgoDex](https://arxiv.org/abs/2505.11709)'s test set (real people, ARKit on Vision Pro,
cloth folding and wrapping; `avp/mac/from_egodex.py`; CC-BY-NC-ND, so kept in `~/.cache/r1ai/egodex_sample`, never the
repo, and not for training a product without checking the licence). The G1 is the dynamic one: GR00T balances, arms by
IK and motors with Unitree's effort limits.

| Check | Result |
|---|---|
| Shoulder centre from the head alone vs EgoDex's body estimate, 14 episodes | 4.6 cm median, 8.3 cm p95 (the fixed head-to-shoulder offsets came from 3 of them) |
| Body heading from the head vs the shoulder line | 8 deg median, 16 deg p95; smoothing barely matters |
| G1 wrist vs target, 14 episodes, 7 to 66 s, each arm's own median | 1.1 cm typical, 3.5 cm worst; p95 4.3 cm typical, 11 cm worst |
| The same without the forearm, as Safari sees a person (first 45 s of each) | no elbow signal: 28 cm worst take, 19° tilt, joints at limits 6 % of the time. With a relaxed elbow as a weak hint (`ArmIK.HINT_W` 0.1): 1.2 cm typical, 2.6 cm worst, 5.5° tilt, 0.1 %. Stronger hints gave about the same; 0.05 left 8° and p95 35 cm. No falls in any |
| Hand orientation achieved vs target, same episodes | 3.4-4.2 deg median, 22-24 deg p95 (the IK weights it at 0.3) |
| Hands mirrored? Person's palm vs the Dex3's finger curl | no: same side on both hands, every frame. The Dex3's thumb opposes from the palm side rather than beside the fingers, so a human grip maps to it only roughly |
| Balance on those, arm length 0.57 m | 0 falls of 14, 5.4 deg worst tilt, 5 cm worst drift |
| The same with the arm length fitted from each take (what `g1_live.py --tracks` does) | still 0 falls, but `basic_fold-0` stumbles: 21 deg tilt, 21 cm drift, left wrist 14 cm median, 46 cm p95. Only for arms of 0.53 to 0.55 m: 0.50, 0.52 and 0.56 and up stay under 5 deg. The other 13 are like the row above. Not understood, and the "typical" numbers above are for 0.57 m |
| A hand ARKit doesn't see (2 episodes, the whole time; others up to 21 %) | holds its last target, no fall. Excluded from the wrist numbers |
| R1 arm directions through the bridge, simulator, 14 s of folding | 3.5-5 deg median; 15-33 deg p95 where the speed limit or the self-collision filter steps in |
| Exported dataset: `action` joints vs the person's scaled wrist | 2 mm median, 3 cm p95 |
| Speed | 1.5x real time on the M5 Pro with an mp4 being written |

Three failures that shaped this, each of which looked like a working robot until measured:

- **Anchoring the targets to the room** (where the shoulders started): a person bending to a bed leaves a shorter
  robot's reach, wrist error 0.5 m. Anchored to the live shoulders a target is always reachable, and the bend becomes
  a crouch.
- **IK that assumes an upright torso:** GR00T bends the waist by up to 0.5 rad, which cost 30 cm. The IK now starts from
  the robot's actual base and waist.
- **MediaPipe's single-camera 3D ("world") pose as input, on our Nov 4 pillowcase take:** the framing cuts off the head
  and the shoulder centre jumps by 1 m between frames, so the robot copies noise. `from_video.py` exists but this input
  is not usable for arms. It's the plainest argument for the headset's own tracking. Next candidate for video:
  several synced cameras, or WiLoR + YOLO-pose from `tools/video_collect`.

A review of the code against Apple's SDK before the first run found ways a real run could have gone wrong without any of the tests above
noticing, all now fixed and tested on the fake headset where a Mac can test them:

- **The arms went on acting on poses that had stopped coming.** Hello and status keep the link looking alive after tracking stops (headset
  off, space closed), so the bridge's release on silence never fired. Each stream now has its own arrival time. Real arms also wait for
  the person's switch in the app.
- **One lost UDP packet could cost a take:** a lost start, no lossless copy; a lost stop, the next take in the old file. Commands now go
  again until the headset's status matches.
- **Reopening the capture space restarted nothing**, because a stopped data provider can't run again. Now new ones each time.
- **Elbows from forearm joints ARKit was only guessing**, and arms free to change configuration when a hand came back.
- **Bonjour could resolve to an IPv6 address** the receiver doesn't listen on, and UDP would never say so. The app now asks for IPv4.
- **The dataset exporter used the lossy live copy**: the lossless one never reached the take's folder.

What Apple doesn't document, and only a headset can answer: what closing the space, taking the headset off and backgrounding do to data
providers; whether anchor timestamps are CACurrentMediaTime's clock (headers and a forum report say so, and `hand_age_ms` now measures it);
how often printed markers update (reported about 1 Hz); and whether AVAssetWriter takes the camera's pixel formats. The checklist is in
`avp/README.md`.

Not shown by any of this: how far it holds with a pillow in hand (no object in the sim here), standing people (these are
mostly seated) and the headset's real rate and dropouts. Wrist error says the robot goes where it's told, not that the
result would fold anything.

## What the dataset is

| Part | Source | Rate |
|---|---|---|
| Hands (27 joints), head | headset, `avp.tracks.avp` (live) and `tracks.avp` (on the headset, lossless) | about 90 Hz *unverified* |
| Arm | `forearmArm` + IK, side camera through `tools/video_collect` (WiLoR + YOLO-pose) | 15-90 Hz |
| Video | `tools/demo_recorder` cameras: Mac and phones, a phone strapped to the chest as the robot's view | 30 Hz |
| What the hand holds, when hidden | model labels at 2 Hz, as in human-demos.md | 2 Hz |
| Pillow pose | ArUco on the pillow's corners *unverified*, ARKit object tracking is rigid only | to test |
| Egocentric video | enterprise licence, or strap + UVC, or the chest phone until then | 30 Hz |

All of it shares the demo recorder's server clock, one folder per take.

## A USB-C cable to the Mac (researched 2026-11-09, nothing here tried: no strap yet)

The headset has no data port. The USB-C on its battery is power only: on a Mac it shows up as "Apple Vision Pro Battery" and nothing more
(seen 2026-11-09). A cable needs the [Developer Strap](https://www.macrumors.com/2025/10/22/apple-releases-new-vision-pro-developer-strap/):
$299, Developer Program members only, sold in Vision Pro countries. Norway isn't one, so it needs an address elsewhere; not checked.

**The cable adds no sensors.** What an app can read is the same as over Wi-Fi: 27 hand joints, head pose, and with the enterprise licence the
stereo passthrough pair. Apple staff: [`CameraFrameProvider` gives](https://developer.apple.com/forums/thread/826508) the left and right pair,
"No other sensors or cameras". No LiDAR, no depth, no tracking cameras; the tracking-camera view in a WWDC26 video is an OS debug tool, not an API.

| What the strap gives | Evidence | How sure |
|---|---|---|
| USB (UVC) camera, no licence | [Apple's docs](https://developer.apple.com/documentation/realitykit/displaying-low-latency-connected-video); [VisionProTeleop's EgoRecord](https://github.com/Improbable-AI/VisionProTeleop) does it, in sync with tracking | Documented |
| Only one UVC camera at a time; no raw USB (no IOUSBHost, DriverKit; ExternalAccessory is MFi only) | [A developer reading the 26.4 SDK](https://developer.apple.com/forums/thread/823696); Apple staff only asked for a report. Stereo needs one camera delivering both eyes | One report |
| A wired network link: a new interface on the Mac, 100baseTX on the first strap, and the Mac can ping the headset | [Forum](https://developer.apple.com/forums/thread/746794), [forum](https://developer.apple.com/forums/thread/815539). Apple documents [its own video tool using it](https://support.apple.com/en-au/guide/immersive-video-utility/deve50e9014b/web) | Seen by developers |
| 0.3 ms against 3-4 ms on Wi-Fi, little packet loss | [One unsourced post](https://developer.apple.com/forums/thread/746794) | Weak |
| A third-party app's own sockets over that link | [ALVR users report it](https://github.com/alvr-org/alvr-visionos/issues/106), about 240 Mbps on the first strap; nobody shows a capture. With a hub, Xcode and Mac Virtual Display [stayed on Wi-Fi](https://developer.apple.com/forums/thread/815539) | **Open: the thing to test first** |
| 20 Gbps | [Seen on an M2 headset](https://justin.searls.co/shots/2025-10-25-12h35m39s/), [others stuck at USB 2](https://developer.apple.com/forums/thread/805197) with one report tying it to the OS version | Mixed, and we don't need it |
| Xcode installs and debugging over the cable, no pairing trouble on a blocked Wi-Fi | [Forum](https://developer.apple.com/forums/thread/746794); whether first pairing works cable-only not confirmed | Probably |
| USB Ethernet dongle on the headset, visionOS 26 | [One ALVR developer](https://github.com/alvr-org/alvr-visionos/issues/106); a 2024 test said no | One report |

VisionProTeleop, the closest project, uses the strap for the camera only: [its tracking still goes over the network](https://github.com/Improbable-AI/VisionProTeleop), and it lists wired stereo 4K video at about 50 ms against under 100 ms for wireless 720p.

**What we need from a link is small.** Our poses are about 6 KB at 45 Hz, near 2 Mbps; recording already happens on the headset, so a dropped packet costs the live view, not the take. Even the first strap's 100 Mb/s is ample.

**The catch for real tasks:** a person changing a bed on a cable to a Mac. A strap on the headset with the camera on it is fine; a cable to the Mac is for a seated or standing teleop station.

**The order to try:** a travel router (under $50) for a private Wi-Fi: it fixes the hotel's block, needs no cable and leaves the person free. If it isn't enough, the strap: test first whether AVP Capture reaches `receiver.py` over the wired interface, because `MacLink` asks for IPv4 and the link may need `requiredInterfaceType = .wiredEthernet`, and measure round trips against Wi-Fi with the app's ping. Buy the strap anyway for the UVC camera if the licence doesn't come.

Control of the robot is unchanged by any of this: headset to Mac by whichever link, Mac to the robot through the bridge over Wi-Fi.

## Sources

- Apple: [enterprise APIs](https://developer.apple.com/documentation/visionos/building-spatial-experiences-for-business-apps-with-enterprise-apis),
  [accessing the main camera](https://developer.apple.com/documentation/visionos/accessing-the-main-camera),
  [connected devices](https://developer.apple.com/documentation/visionos/displaying-video-from-connected-devices),
  forum threads [826508](https://developer.apple.com/forums/thread/826508), [831745](https://developer.apple.com/forums/thread/831745),
  [826306](https://developer.apple.com/forums/thread/826306), [Developer Strap](https://www.macrumors.com/2025/10/22/apple-releases-new-vision-pro-developer-strap/)
