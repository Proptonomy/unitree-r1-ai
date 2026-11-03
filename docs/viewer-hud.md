# The viewer's HUD

The viewer (`web/`) uses the HUD design from the teleop game (`sim/teleop/app`). The live camera fills the window,
and the controls float over it in a few slim glass panels: a 1px hairline, 14px corners and a backdrop blur. Both apps
use the same tokens (`web/src/styles/tokens.css`) and fonts (Manrope, JetBrains Mono for numbers). Everything on the
HUD comes from the bridge (`/api/state`, `/api/pilot`, `/api/sequence`). Nothing on it is made up.

![The HUD on the simulator, a sequence running](img/viewer-hud-after-1440-sequence.png)

| Where | What | Source |
|---|---|---|
| Top bar, left | Brand chip, and what is moving the robot right now: the pilot's goal, a sequence step, a routine, the keys held, or "standing by". The alarm states (bridge not responding, tipped over, no robot state) show here in red. | `Task` in `TopBar.tsx` |
| Top bar, middle | Status pills: backend (a button: switches sim / robot), the sim's map, link with round trip (the dot breathes while it is live), battery, mode, plus pills that come and go (sequence, AI pilot, REC, AI busy). Pills wrap onto a second row on a narrow window instead of being cut off. | `Chips` in `TopBar.tsx` |
| Top bar, right | Tools: the overlay's own (Me, Wave back, Skeletons, Objects), POV / 3D, Physics, Sequence, settings. Below 1600 px they show only their icons; the names are in the tooltips. | `#overlayTools`, `TopBar.tsx` |
| Left card | Robot: the 3D or stick figure, the drive readout, the pad, and the **controls legend** for the active input (the keyboard, or a gamepad once one is connected). **L** or the × hides the legend. | `Deck.tsx` |
| Right, top | **Telemetry**: an attitude ball with roll and pitch meters against the bridge's `max_tilt` (amber from 60 %, red past it), speed and turn rate from the odometry against the walk limits (only when the bridge has odometry), CPU / RAM with a bar per core, and who holds the arms. | `Telemetry.tsx` |
| Right, middle | **Action points**: while the AI pilot or a sequence runs, a checklist that ticks itself: the pilot's last decisions, its current phase and its "until" condition, or the sequence's steps with a progress bar. It stays 20 s after a run ends so you can read how it went. | `Mission.tsx` |
| Right, bottom | The map. It gives up space first; if it still doesn't fit, the column scrolls. | `Maps.tsx` |
| Bottom | The AI chat (left), **STOP** (centre), gestures and routines (right). | `Deck.tsx`, `AiPanel.tsx`, `Acts.tsx` |

STOP never moves and nothing covers it. It is a red button with a red halo (`--stop`, outside the brand palette on
purpose). It is always on screen, on the phone too. **H** hides the cards. The top bar, the Telemetry card and STOP
stay. Errors show as a toast over STOP.

Motion is quiet: 150-200 ms eases (`--ease-hud`), and the breathing dots and the panel entrances turn off under
`prefers-reduced-motion`. The scrims keep the viewer's alphas (`--glass` 0.88, `--glass-chip` 0.72, and
`--chip-on-bar` for pills on the bar), not the teleop game's lighter 0.62, so text stays readable over bright frames.
`web/e2e/contrast.mjs` checks this.

Layout by width:

- 1600 px and wider: everything, with tool labels.
- 761-1599 px: tool icons only.
- 761-1100 px (tablets): the task line goes, the cards narrow to 200 px, and the pills may take two rows.
- Short screens (up to 620 px tall): no map, action points or legend.
- 760 px and narrower: the handheld controller from before (video and status on top, pad and STOP at the thumbs).
  Telemetry and action points stack in the page, and the legend is hidden.

Before and after, on the simulator: `img/viewer-hud-before-1440.png` / `img/viewer-hud-after-1440.png`, and
`img/viewer-hud-before-1024.png` / `img/viewer-hud-after-1024.png`.
