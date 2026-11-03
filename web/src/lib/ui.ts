// HUD layout state: hidden HUD (H), the controls legend (L), folded cards, the drawer, the large map, pilot engine and mode, map framing,
// the 1 m / 2 m floor rings on the camera feed, and POV vs 3rd-person view (V; 3rd person until someone picks).
// Remembered per browser under the key and schema the earlier plain-HTML viewer used, so saved layouts carry over.
import { createStore } from "./store";

const UI_KEY = "r1ai.viewer.ui";
export type CardSize = { w?: number; h?: number };
export interface Ui {
  clean: boolean;
  drawer: boolean;
  folded: Record<string, boolean>;
  cardSizes: Record<string, CardSize>;
  engine: "" | "jev" | "gemini";
  mapMode: { memory?: "whole" | "follow"; sim?: "whole" | "follow" };
  bodyMode: "3d" | "stick";
  rooted: boolean;
  rings: boolean;
  view: "pov" | "third";
  viewChosen?: boolean;  // someone pressed POV/3rd person: the 3rd-person default no longer applies
  w3dColor: "distance" | "height" | "photo";
  w3dCam: "chase" | "top";
  w3dSize: number;  // 3rd-person point diameter, cm
  legend: boolean;  // the controls legend on the Robot card (L)
}
let saved: Partial<Ui> = {};
try { saved = JSON.parse(localStorage.getItem(UI_KEY) || "null") || {}; } catch { /* private window */ }
export const uiStore = createStore<Ui & { bigMap: boolean }>({
  clean: !!saved.clean,
  drawer: !!saved.drawer,
  folded: saved.folded && typeof saved.folded === "object" ? saved.folded : {},
  cardSizes: saved.cardSizes && typeof saved.cardSizes === "object" ? saved.cardSizes : {},
  engine: saved.engine === "jev" || saved.engine === "gemini" ? saved.engine : "",
  mapMode: saved.mapMode && typeof saved.mapMode === "object" ? saved.mapMode : {},
  bodyMode: saved.bodyMode === "stick" ? "stick" : "3d",
  rooted: !!saved.rooted,
  rings: saved.rings !== false,
  view: saved.view === "pov" && saved.viewChosen ? "pov" : "third",
  viewChosen: !!saved.viewChosen,
  w3dColor: saved.w3dColor === "height" || saved.w3dColor === "photo" ? saved.w3dColor : "distance",
  w3dCam: saved.w3dCam === "top" ? "top" : "chase",
  w3dSize: typeof saved.w3dSize === "number" && saved.w3dSize >= 1 && saved.w3dSize <= 8 ? saved.w3dSize : 3,
  legend: saved.legend !== false,
  bigMap: false,
});
uiStore.subscribe(() => {
  const { bigMap: _, ...rest } = uiStore.get();
  try { localStorage.setItem(UI_KEY, JSON.stringify(rest)); } catch { /* blocked storage */ }
});

export function setClean(clean: boolean) { uiStore.set({ clean }); }
// vision-overlay.js (plain JS, outside React) asks for the HUD back when Walk to needs the AI card
addEventListener("r1:showhud", () => setClean(false));
export function setDrawer(open: boolean) { uiStore.set(open ? { drawer: true, clean: false } : { drawer: false }); }
export function setFolded(name: string, folded: boolean) { uiStore.set((s) => ({ folded: { ...s.folded, [name]: folded } })); }
export function setCardSize(id: string, size: CardSize | null) {
  uiStore.set((s) => {
    const next = { ...s.cardSizes };
    if (!size) delete next[id];
    else next[id] = size;
    return { cardSizes: next };
  });
}
export function setBodyMode(bodyMode: "3d" | "stick") { uiStore.set({ bodyMode }); }
export function setRootedUi(rooted: boolean) { uiStore.set({ rooted }); }
export function setRings(rings: boolean) { uiStore.set({ rings }); }
export function setLegend(legend: boolean) { uiStore.set({ legend }); }
export function setView(view: "pov" | "third") { uiStore.set({ view, viewChosen: true }); }
export function setW3d(p: { w3dColor?: Ui["w3dColor"]; w3dCam?: Ui["w3dCam"]; w3dSize?: number }) { uiStore.set(p); }
