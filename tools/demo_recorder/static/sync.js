// The connection to the recorder server and its clock. Every device converts its own performance.now() to the
// server's time (ms since 1970) with an offset measured by pings: the best (lowest round trip) of the last samples.
export class Link {
  constructor(onMessage) {
    this.onMessage = onMessage;
    this.samples = [];          // [rtt, offset]
    this.offset = null;         // server ms - performance.now()
    this.rtt = null;
    this.hello = null;
    this.open = false;
    this.connect();
    setInterval(() => this.ping(), 2000);
  }
  connect() {
    this.ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
    this.ws.onopen = () => {
      this.open = true; this.samples = [];
      for (let i = 0; i < 8; i++) setTimeout(() => this.ping(), i * 120);
      if (this.hello) this.send(this.hello);
      this.onMessage({ type: "_open" });
    };
    this.ws.onclose = () => { this.open = false; this.onMessage({ type: "_closed" }); setTimeout(() => this.connect(), 1500); };
    this.ws.onmessage = (e) => {
      const m = JSON.parse(e.data);
      if (m.type === "pong") {
        const t1 = performance.now(), rtt = t1 - m.t0;
        this.samples.push([rtt, m.ts - (m.t0 + t1) / 2]);
        if (this.samples.length > 20) this.samples.shift();
        const best = [...this.samples].sort((a, b) => a[0] - b[0]).slice(0, 4);
        this.rtt = best[0][0];
        this.offset = best.map((s) => s[1]).sort((a, b) => a - b)[Math.floor(best.length / 2)];
        return;
      }
      this.onMessage(m);
    };
  }
  ping() { this.send({ type: "ping", t0: performance.now() }); }
  send(m) { if (this.ws && this.ws.readyState === 1) this.ws.send(JSON.stringify(m)); }
  setHello(m) { this.hello = m; this.send(m); }
  /** server time (ms) of a performance.now() timestamp (default: now) */
  server(t = performance.now()) { return this.offset == null ? Date.now() : t + this.offset; }
  /** the performance.now() timestamp of a server time */
  local(serverMs) { return this.offset == null ? serverMs - Date.now() + performance.now() : serverMs - this.offset; }
}
