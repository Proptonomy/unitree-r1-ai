// Am I standing or lying, and how full is my battery? In words, for the quick mind. On 31.12.2026 it promised "I'm standing" while I lay on the floor, and did not know my battery. A day later it said "on the floor" for every flat body and argued with somebody who told me I was on a sofa.
import fs from 'node:fs';
export function posture(s) { // s: the answer of my body to "state": { upright: degrees, mode }
  if (!s || typeof s.upright !== 'number') return 'I cannot feel right now whether I stand or lie';
  if (s.upright > 65) return s.mode === 831 ? 'standing, my arms are busy' : 'standing still'; if (s.upright < 30) return 'LYING down or leaning far back, not standing; I see the ceiling and people look down at me. My body only feels the tilt, never what I lie on (floor, sofa, chair): my note says that, and whoever tells me where I am is right'; return `tilted, only ${Math.round(s.upright)} of 90 degrees upright`;
}
// the last line of battery.txt: "10:00:00 50 -1800" (percent, current; above zero = charging)
export function battery(file, now = new Date()) {
  let l; try { l = fs.readFileSync(file, 'utf8').trim().split('\n').at(-1).split(/\s+/); } catch { return ''; }
  const [h, m] = (l[0] || '').split(':').map(Number), p = Number(l[1]), c = Number(l[2]); if (!Number.isFinite(p) || l[1] === '?') return ''; const old = (now.getHours() * 60 + now.getMinutes() - h * 60 - m + 1440) % 1440; if (old > 15) return '';
  return `My battery is at ${p} percent${c > 200 ? ' and charging' : c < 0 ? ', not charging' : ''}.${p <= 20 && !(c > 200) ? ' I need my charger.' : ''}`;
}
