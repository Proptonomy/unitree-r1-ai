# Draft: Vision Pro enterprise API request

For the **Account Holder** of Proptonomy's Apple Developer Program to submit. Form:
<https://developer.apple.com/go/?id=69613ca716fe11ef8ec848df370857f4>. Individual enrolments can't apply. Fields may differ
from these; check what's asked before pasting, and that the facts below still hold.

- **Licence type:** Development Only (runs on our registered test devices; applies to the team's apps).
- **Entitlements:** Main camera access (`com.apple.developer.arkit.main-camera-access.allow`).
- **Device count:** 1 Apple Vision Pro for now.

**Use case:** Internal robotics R&D at Proptonomy AS, Norway. We develop household humanoid robots for cleaning and
turnover work in rental properties. Staff wearing Vision Pro demonstrate tasks such as changing bed linen. An in-house app
records what the wearer sees together with ARKit hand and head tracking, on the headset, for later training of robot
manipulation policies.

**Why the main camera:** the task is judged by what happens between hand and cloth. Robot policies learn from the same
first-person view their head camera has, and the hand-to-camera alignment needs the frames, intrinsics and extrinsics that only
`CameraFrameProvider` provides. ARKit's own hand tracking alone has no image of the object.

**Who is recorded and privacy:** only consenting staff, in our own test rooms. No customer homes or guests. Recordings stay on
the headset and our machines. The app is not distributed outside the team.

**Business setting only:** yes. No App Store release.
