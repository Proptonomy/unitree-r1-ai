// The viewer. Video first: the head camera fills the window, the HUD floats over it, STOP is always on screen.
import { useEffect } from "react";
import { $, css, headers, post, q } from "./lib/api";
import { bridgeStore, startPolling } from "./lib/bridge";
import { held, setUiKeys, stopAll } from "./lib/drive";
import { startMaps } from "./lib/maps";
import { initAi, initPilot, initSequences, pilotStore } from "./lib/pilot";
import { useStore } from "./lib/store";
import { setClean, setDrawer, setLegend, setView, uiStore } from "./lib/ui";
import { Acts } from "./components/Acts";
import { Camera } from "./components/Camera";
import { Deck } from "./components/Deck";
import { Drawer } from "./components/Drawer";
import { BigMap, RightColumn, setBigMap } from "./components/Maps";
import { TopBar } from "./components/TopBar";

// Escape closes the large map, then the drawer; M toggles the large map; H hides or shows the HUD; L the controls
// legend; V switches between
// the camera (POV) and the 3rd-person 3D view (lib/drive.ts
// calls this after its typing check and before driving, as the earlier plain-HTML viewer's one keydown handler did).
setUiKeys((e) => {
  const ui = uiStore.get();
  if (e.key === "Escape" && ui.bigMap) { setBigMap(false, true); return true; }
  if (e.key === "Escape" && ui.drawer) { setDrawer(false); return true; }
  const plain = !e.metaKey && !e.ctrlKey && !e.altKey;
  if ((e.key === "m" || e.key === "M") && plain) { if (!e.repeat) setBigMap(!(ui.bigMap && !ui.clean), true); return true; }
  if ((e.key === "h" || e.key === "H") && plain) { if (!e.repeat) setClean(!ui.clean); return true; }
  if ((e.key === "l" || e.key === "L") && plain) { if (!e.repeat) setLegend(!ui.legend); return true; }
  if ((e.key === "v" || e.key === "V") && plain) { if (!e.repeat) setView(ui.view === "third" ? "pov" : "third"); return true; }
  return false;
});

/** The browser tab says what the robot is up to: alarm first, then the pilot's goal, else robot or sim and battery. */
function TabTitle() {
  const s = useStore(bridgeStore, (b) => b.state), lost = useStore(bridgeStore, (b) => b.lost);
  const goal = useStore(pilotStore, (p) => (p.st?.running ? String(p.st.goal || "") : ""));
  const r = s?.robot || {};
  const who = r.backend === "sim" ? "R1 sim" : "R1";
  const pct = r.battery?.percent;
  const title = lost ? `⚠ Bridge not responding · ${who}` : !s ? "R1 · connecting…" : s.fallen ? `⚠ Tipped over · ${who}`
    : !r.connected ? `⚠ No robot state · ${who}` : goal ? `▶ ${goal.slice(0, 40)} · ${who}`
    : `${who}${typeof pct === "number" ? ` · ${Math.round(pct)}%` : ""}`;
  useEffect(() => { document.title = title; }, [title]);
  return null;
}

function Alarm() {
  const s = useStore(bridgeStore, (b) => b.state), lost = useStore(bridgeStore, (b) => b.lost);
  const text = lost ? "Bridge not responding" : !s ? "" : s.fallen ? "Robot tipped over" : s.robot.connected ? "" : "No robot state";
  return (
    <>
      <div id="alarmFrame" hidden={!text} />
      <div id="alarm" role="alert" hidden={!text}>{text}</div>
    </>
  );
}

let overlayLoaded = false;
function loadOverlay() {
  if (overlayLoaded) return;
  overlayLoaded = true;
  // the helpers vision-overlay.js takes from the page; it must not copy or replace them
  (window as unknown as { r1: unknown }).r1 = { post, q, headers, css, $, held, stopAll };
  const url = "/static/vision-overlay.js";
  import(/* @vite-ignore */ url).catch((e) => console.error("vision overlay failed to load", e));
}

export function App() {
  const clean = useStore(uiStore, (u) => u.clean);
  useEffect(() => { document.body.classList.toggle("clean", clean); }, [clean]);
  useEffect(() => {
    startPolling(); startMaps(); initPilot(); initSequences(); initAi();
    // the drawer and the large map sit between the status bar and the deck; on a phone the video sits under the bar
    const ro = new ResizeObserver(() => {
      document.documentElement.style.setProperty("--hdr", ($("topbar")?.offsetHeight || 32) + "px");
      document.documentElement.style.setProperty("--deck", ($("deck")?.offsetHeight || 180) + "px");
    });
    ro.observe($("topbar")!); ro.observe($("deck")!);
    loadOverlay();
    return () => ro.disconnect();
  }, []);
  return (
    <>
      <TabTitle />
      <Camera />
      <Alarm />
      <div id="hud">
        <TopBar />
        <RightColumn />
        <Acts />
        <Deck />
        <Drawer />
        <BigMap />
        <div id="popupLayer" />
      </div>
    </>
  );
}
