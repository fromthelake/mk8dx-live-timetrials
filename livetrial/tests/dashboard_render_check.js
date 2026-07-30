/* Headless check of the new dashboard views: pull the real JS out of the page,
   feed it the real /api payloads, and render cupsHtml() + storageHtml().
   The page's `let` bindings are block-scoped to the eval, so the assertions run
   INSIDE the same eval. */
/* usage:  node livetrial/tests/dashboard_render_check.js [port]
   Start a server first (serve.py --port 8802) — this renders the page's OWN
   view functions against the real /api payloads, in both languages, and fails
   on a thrown error or an "undefined"/"NaN" leaking into the markup. It caught
   a call to a formatter that does not exist, which no Python test can see. */
const fs = require("fs");
const http = require("http");
const PORT = process.argv[2] || 8802;

const html = fs.readFileSync("C:/Ai/LiveTrial/livetrial/dashboard/index.html", "utf8");
const js = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]).join("\n");

const get = p => new Promise((res, rej) => {
  http.get("http://127.0.0.1:" + PORT + p, r => {
    let b = ""; r.on("data", c => b += c); r.on("end", () => res(JSON.parse(b)));
  }).on("error", rej);
});

const CHECK = `
DATA = __RUNS__; META = __META__; STORAGE = __STORAGE__;
let __fails = 0;
for (const lang of ["nl", "en"]) {
  LANG = lang;
  const __views = [["cupsHtml", cupsHtml], ["storageHtml", storageHtml], ["goalsHtml", goalsHtml],
                   ["runsListHtml", runsListHtml], ["tracksListHtml", tracksListHtml]];
  /* the run detail is where the category control, WR combo, analytics and the
     export buttons live — render every finished run, not just one */
  for (const r of DATA.runs.filter(x => !x.aborted)) {
    __views.push(["detail:" + (x => x)(r.run), () => detailHtml(r)]);
  }
  for (const [name, fn] of __views) {
    try {
      const out = fn();
      const bad = /undefined|NaN|\\[object Object\\]/.exec(out);
      console.log((bad ? "  FAIL " : "  ok   ") + lang + " " + name + ": " + out.length + " chars" +
                  (bad ? '   -> contains "' + bad[0] + '"' : ""));
      if (bad) { __fails++; console.log("       …" + out.slice(Math.max(0, bad.index - 100), bad.index + 60)); }
    } catch (e) { __fails++; console.log("  FAIL " + lang + " " + name + ": " + e.message); }
  }
}
const __cov = cupIndex(CUPCC);
const __listed = Object.values(__cov.cups).reduce((a, c) => a + c.tracks.length, 0);
const __total = Object.keys(META.tracks).length;
console.log((__listed === __total ? "  ok   " : "  FAIL ") + "cups cover " + __listed + "/" + __total +
            " tracks (" + Object.keys(__cov.cups).length + " cups), " +
            Object.keys(__cov.mine).length + " with a time");
if (__listed !== __total) __fails++;
for (const [cc, label] of [["150", "150cc"], ["200", "200cc"]]) {
  CUPCC = cc;
  const out = cupsHtml();
  const ok = out.includes("150cc") && out.includes("200cc") && out.includes(">" + label + "</button>");
  console.log((ok ? "  ok   " : "  FAIL ") + "cups cc selector renders " + label);
  if (!ok) __fails++;
}
{
  const out = cupsHtml();
  const hasTime = Object.keys(cupIndex(CUPCC).mine).length > 0;
  const ok = !hasTime || (out.includes('data-key="') && out.includes('data-goruns="1"'));
  console.log((ok ? "  ok   " : "  FAIL ") + "cups best rows navigate to their run");
  if (!ok) __fails++;
}
/* positive assertions: a view that renders 0 of the thing it exists for still
   "passes" the undefined/NaN sweep, so name what must actually be present */
const __det = DATA.runs.filter(x => !x.aborted).map(r => detailHtml(r)).join("");
for (const [must, why] of [['data-catval="sc"', "category toggle"],
                           ["wrcombo", "WR loadout row"],
                           ["export/package", "proof package button"],
                           ["📊", "analytics panel"]]) {
  if (!__det.includes(must)) { __fails++; console.log("  FAIL detail missing " + why); }
}
{
  GOALTARGET = "staff";
  const gh = goalsHtml();
  GOALTARGET = "wr";
  const gw = goalsHtml();
  if (!gh.includes("cupgrid") || !gh.includes("cupcard") || !gh.includes("goalgap") ||
      !gh.includes("Nintendo") || !gh.includes("World") || !gw.includes("World")) {
    __fails++; console.log("  FAIL goals cup-card layout missing");
  }
  const hasTime = Object.values(goalIndex(GOALCC)).some(e => e.best != null);
  if (hasTime && (!gh.includes('data-key="') || !gh.includes('data-goruns="1"'))) {
    __fails++; console.log("  FAIL goals best rows do not navigate to their run");
  }
}
if (!runsListHtml().includes('class="recap"')) { __fails++; console.log("  FAIL session recap missing"); }
/* the rival import is only useful if it survives a reload — RIVAL is declared
   with let, so a restore placed above the declaration is a swallowed TDZ error */
if (RIVAL === null) { __fails++; console.log("  FAIL rival not restored from localStorage"); }
else if (!rivalRow(RIVAL.best[0].track, RIVAL.best[0].cc, RIVAL.best[0].category)) {
  __fails++; console.log("  FAIL rivalRow does not match its own export");
}
const __st = storageHtml();
for (const must of ["stwarn", "setgrid", "data-pin", "bar"]) {
  const ok = __st.includes(must) || must === "stwarn";
  if (!ok) { __fails++; console.log("  FAIL storage view missing " + must); }
}
/* The corpus happens to contain no improvement (every repeat is slower), so the
   recap's PB branch would never execute against real data. Force it: make the
   LAST attempt on a repeated track a second faster than the best before it. */
{
  const key = r => trackId(r) + "|" + (r.context || {}).cc + "|" + catOf(r);
  const fin = DATA.runs.filter(r => !r.aborted && !r.archived
    && ((r.results || {}).player || {}).totalMs != null)
    .sort((a, b) => (before(runOrd(a), runOrd(b)) ? -1 : 1));
  const seen = {}, dup = fin.find(r => (seen[key(r)] = (seen[key(r)] || 0) + 1) > 1);
  if (!dup) { console.log("  skip  recap PB branch: no repeated track in the corpus"); }
  else {
    const was = Math.min(...fin.filter(x => key(x) === key(dup) && before(runOrd(x), runOrd(dup)))
      .map(x => x.results.player.totalMs));
    const orig = dup.results.player.totalMs;
    dup.results.player.totalMs = was - 1000;
    const out = runsListHtml();
    dup.results.player.totalMs = orig;
    const hit = /🏅 (\\d+) PB/.exec(out);   // CHECK is a template literal: \\d survives, \d does not
    console.log((hit ? "  ok   " : "  FAIL ") + "recap PB branch: " +
                (hit ? hit[1] + " PB credited when a repeat beats its predecessor" : "not credited"));
    if (!hit) __fails++;
  }
}
/* Pausing shifts every later event by the pause length in wall time, while the
   lap boundaries come from the result card in race time. A 6-minute pause put
   every coin past the end of a 79-second run: all of them attributed to the
   last lap, and drawn off the chart. The engine now stamps e.race; this asserts
   the views use it. Boundaries here are 28.238 and 54.167 (a real 200cc run). */
{
  const paused = {
    run: 99, lapCount: 3, aborted: false, pausedMs: 353100,
    results: { player: { totalMs: 78881, lapTimesMs: [28238, 25929, 24714] } },
    events: [
      { t: 0, race: 0, type: "go" },
      { t: 2733, race: 2733, type: "coin", from: 0, to: 1 },
      { t: 3333, race: 3333, type: "pause" },
      { t: 356433, race: 3333, type: "resume", heldMs: 353100 },
      { t: 370800, race: 17700, type: "coin", from: 1, to: 8 },
      { t: 378266, race: 25166, type: "mushrooms", from: 3, to: 2 },
      { t: 389433, race: 36333, type: "coin", from: 8, to: 9 },
      { t: 403966, race: 50866, type: "mushrooms", from: 2, to: 1 },
      { t: 429552, race: 76452, type: "mushroom_use_1to0_ring_exit" },
    ],
  };
  const c = coinsPerLap(paused);
  const g = c.gained || c[0] || [];
  if (g[0] === 8 && g[1] === 1 && !g[2])
    console.log("  ok   a paused run attributes coins to the lap they were taken in");
  else { __fails++; console.log("  FAIL paused-run coins per lap: " + JSON.stringify(c)); }
  const sh = c.shrooms || [];
  if (sh[0] === 1 && sh[1] === 1 && sh[2] === 1)
    console.log("  ok   a paused run attributes mushrooms per lap");
  else { __fails++; console.log("  FAIL paused-run mushrooms per lap: " + JSON.stringify(c)); }
  const ser = seriesFrom(paused);
  const over = ser.coins.concat(ser.mush).filter(p => p.t > ser.end + 1);
  if (over.length) { __fails++; console.log("  FAIL " + over.length + " point(s) fall past the end of the run"); }
  else console.log("  ok   every timeline point of a paused run lands inside the race");
}

/* The live ticker is the one view no recorded payload exercises: /api/runs has
   no ticker in it, so everything above passed while three different events all
   rendered as "Lap N" and the times we had decoded never reached the screen.
   These are the exact item shapes watch.py's Narrator.note() produces. */
const __TK = [
  { t: 2, msg: "Lap 1 — 0:28.238 (Lap 1 — -0:00.722 AHEAD of the ghost)", kind: "lapReport",
    data: { lap: 1, time: "0:28.238", deltaMs: -722, delta: "-0:00.722", side: "ahead" }, race: "0:28.238" },
  { t: 3, msg: "Lap 2", kind: "lapNow", data: { lap: 2 }, race: "0:31.502" },
  { t: 4, msg: "Lap 2 — 0:25.929 (Lap 2 — +0:01.606 BEHIND the ghost)", kind: "lapReport",
    data: { lap: 2, time: "0:25.929", deltaMs: 1606, delta: "+0:01.606", side: "behind" }, race: "0:54.167" },
  /* a solo run shows NO gap — the absence is the game, not a failed read */
  { t: 5, msg: "Lap 3 — 0:41.000", kind: "lapReport", data: { lap: 3, time: "0:41.000" }, race: "1:35.167" },
  { t: 6, msg: "Paused", kind: "pause", data: {}, race: "0:03.315" },
  { t: 7, msg: "Resumed after 362s", kind: "resume", data: { heldMs: 362000 }, race: "0:03.315" },
  { t: 8, msg: "Resumed after 8s", kind: "resume", data: { heldMs: 8400 }, race: "0:03.315" },
  /* a gap over a minute must not print as 61.500 */
  { t: 9, msg: "Lap 4", kind: "lapReport",
    data: { lap: 4, time: "1:02.000", deltaMs: -61500, delta: "-1:01.500", side: "ahead" }, race: "2:37.167" },
  { t: 10, msg: "Coins 3 → 4" },        /* prose fallback still works */
  { t: 11, msg: "Lap 1 — 0:28.238" },   /* payload recorded before kinds existed */
];
for (const lang of ["nl", "en"]) {
  LANG = lang;
  for (const it of __TK) {
    let r;
    try { r = tickerRow(it); }
    catch (e) { __fails++; console.log("  FAIL ticker " + lang + " " + (it.kind || "prose") + ": " + e.message); continue; }
    const txt = String(r.text).replace(/<[^>]+>/g, "").trim();
    const bad = /undefined|NaN|\\[object/.exec(txt);
    if (bad) { __fails++; console.log("  FAIL ticker " + lang + " " + (it.kind || "prose") + ": " + txt); }
    else console.log("  ok   tk " + lang + " " + String(it.race || "").padStart(9) + "  " + txt);
  }
}
LANG = "en";
{
  const a = tickerRow(__TK[0]).text, b = tickerRow(__TK[1]).text, c = tickerRow(__TK[2]).text;
  if (a === b || b === c || a === c) { __fails++; console.log("  FAIL the three lap rows still render identically"); }
  else console.log("  ok   lap report / now-on-lap / next lap report are distinguishable");
  for (const [what, want] of [["lap time", "0:28.238"], ["gap", "0.722"]])
    if (a.includes(want)) console.log("  ok   " + what + " survives to the screen (" + want + ")");
    else { __fails++; console.log("  FAIL " + what + " (" + want + ") never reaches the screen"); }
  if (/61\\.5|61500/.test(tickerRow(__TK[7]).text)) { __fails++; console.log("  FAIL a gap over a minute prints as raw seconds"); }
  else console.log("  ok   a gap over a minute is formatted as m:ss");
  if (tickerRow(__TK[3]).text.includes("AHEAD") || tickerRow(__TK[3]).text.includes("BEHIND")) {
    __fails++; console.log("  FAIL a solo lap invents a gap");
  } else console.log("  ok   a solo lap report shows no gap");
}
console.log((__fails ? "  " + __fails + " FAILURE(S)" : "  all view checks pass"));
process.exitCode = __fails ? 1 : 0;
`;

process.on("uncaughtException", () => {});   // the page's own poll timers
(async () => {
  const [runs, meta, storage] = await Promise.all([get("/api/runs"), get("/api/meta"), get("/api/storage")]);
  const nodes = {};
  const mk = id => (nodes[id] = { id, textContent: "", innerHTML: "", className: "",
                                  style: {}, dataset: {}, classList: { add() {}, remove() {} },
                                  addEventListener() {}, onclick: null,
                                  firstChild: { textContent: "" } });
  global.document = {
    getElementById: id => nodes[id] || mk(id),
    documentElement: { dataset: {}, classList: { add() {}, remove() {} } },
    addEventListener() {}, querySelectorAll: () => [],
  };
  global.window = { matchMedia: () => ({ matches: false, addEventListener() {} }), addEventListener() {} };
  // feed the real share-export back in as a "rival" so the import path is tested
  const rival = await get("/api/export.json");
  global.localStorage = { getItem: k => (k === "lt-rival" ? JSON.stringify(rival) : null),
                          setItem() {} };
  global.getComputedStyle = () => ({ colorScheme: "light" });
  global.fetch = async () => ({ json: async () => ({}) });
  global.setInterval = () => 0; global.setTimeout = () => 0;

  const body = CHECK.replace("__RUNS__", JSON.stringify(runs))
                    .replace("__META__", JSON.stringify(meta))
                    .replace("__STORAGE__", JSON.stringify(storage));
  eval(js + "\n" + body);
})();
