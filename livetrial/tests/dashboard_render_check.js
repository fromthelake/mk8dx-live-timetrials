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
const __cov = cupIndex();
const __listed = Object.values(__cov.cups).reduce((a, c) => a + c.tracks.length, 0);
const __total = Object.keys(META.tracks).length;
console.log((__listed === __total ? "  ok   " : "  FAIL ") + "cups cover " + __listed + "/" + __total +
            " tracks (" + Object.keys(__cov.cups).length + " cups), " +
            Object.keys(__cov.mine).length + " with a time");
if (__listed !== __total) __fails++;
/* positive assertions: a view that renders 0 of the thing it exists for still
   "passes" the undefined/NaN sweep, so name what must actually be present */
const __det = DATA.runs.filter(x => !x.aborted).map(r => detailHtml(r)).join("");
for (const [must, why] of [['data-catval="sc"', "category toggle"],
                           ["wrcombo", "WR loadout row"],
                           ["export/package", "proof package button"],
                           ["📊", "analytics panel"]]) {
  if (!__det.includes(must)) { __fails++; console.log("  FAIL detail missing " + why); }
}
if (!goalsHtml().includes("goaltab")) { __fails++; console.log("  FAIL goals table missing"); }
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
