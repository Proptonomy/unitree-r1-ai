// My speech goes over Wi-Fi in 20 ms pieces. While I talk, up to LEAD pieces go ahead of time and wait beside the speaker, so a gap in the Wi-Fi is not heard (31.12.2026: full house, gaps up to 0.65 s, my words broke up).
// Silence never goes ahead, so an answer starts as fast as before; a cut-off reply runs on for at most the lead.
export const LEAD = 25;
export const allowed = (elapsedMs, talking, lead = LEAD) => Math.floor(elapsedMs / 20) + 1 + (talking ? lead : 0);   // how many pieces may have left by now
export const heardIn = (sent, elapsedMs) => Math.max(0, sent * 20 - elapsedMs);                                       // ms until the piece sent last is due
