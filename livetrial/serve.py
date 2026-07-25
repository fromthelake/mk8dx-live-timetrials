"""LiveTrial dashboard server — stdlib only, read-only over run outputs.

Serves the dashboard and aggregates every `report.json` under --runs-dir into
one run list (newest first). In live mode (`watch.py`) the same server is fed
by the capture loop and the page auto-refreshes.

Usage:
    ..\\.venv\\Scripts\\python.exe livetrial\\serve.py [--runs-dir livetrial/runs] [--port 8777]
"""

from __future__ import annotations

import argparse
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
DASH = HERE / "dashboard"
DEFAULT_ASSETS = HERE.parent / "MK8DX Clean Assets"


def build_meta(root: Path) -> dict:
    """Compact catalog for the dashboard: names, icon paths and stats per
    part id, flags, track previews, item icons (incl. course currencies).
    Everything derives from database.json — the single asset baseline."""
    db = json.loads((root / "database.json").read_text(encoding="utf-8"))
    name = lambda rec: (rec.get("names") or {}).get("en-US") or next(iter((rec.get("names") or {"": "?"}).values()))
    parts: dict = {}
    chars = {}
    for c in db["collections"]["characters"]:
        chars[c["id"]] = c
        parts[c["id"]] = {"name": name(c), "icon": (c["assets"].get("menu") or {}).get("path"),
                          "stats": c.get("stats")}
    for v in db["relationships"]["characterVariants"]:
        base = parts.get(v["characterId"]) or {}
        parts[v["id"]] = {"name": name(v), "icon": (v["assets"].get("menu") or {}).get("path"),
                          "stats": base.get("stats")}
    for coll, vrel, vkey in (("vehicleBodies", "bodyVariants", "bodyId"),
                             ("vehicleGliders", "gliderVariants", "gliderId")):
        for b in db["collections"][coll]:
            parts[b["id"]] = {"name": name(b), "icon": (b["assets"].get("default") or {}).get("path"),
                              "stats": b.get("stats")}
        for bv in db["relationships"].get(vrel, []):
            base = parts.get(bv[vkey]) or {}
            slug = str(bv.get("variantSlug", "")).replace("_", " ")
            parts[bv["id"]] = {"name": f"{base.get('name', '?')} ({slug})",
                               "icon": (bv.get("asset") or {}).get("path"),
                               "stats": base.get("stats")}
    for t in db["collections"]["vehicleTires"]:
        parts[t["id"]] = {"name": name(t), "icon": (t["assets"].get("default") or {}).get("path"),
                          "stats": t.get("stats")}
    flags = {c["id"]: {"name": name(c), "icon": c["assets"]["mk8Flag"]["path"]}
             for c in db["collections"]["countries"] if (c.get("assets") or {}).get("mk8Flag")}
    # cup per track (icon + localized name) — lets the dashboard show the cup emblem
    cup_of: dict = {}
    for cup in db["collections"]["cups"]:
        info = {"name": name(cup), "nameNl": (cup.get("names") or {}).get("nl-NL"),
                "icon": ((cup.get("assets") or {}).get("icon") or {}).get("path")}
        for tid in cup.get("trackIds", []):
            cup_of[tid] = info
    tracks = {t["id"]: {"name": name(t), "nameNl": (t.get("names") or {}).get("nl-NL"),
                        "icon": (t.get("assets") or {}).get("preview", {}).get("path"),
                        "cup": cup_of.get(t["id"])}
              for t in db["collections"]["tracks"]}
    icons = {i["id"]: (i.get("assets") or {}).get("defaultIcon", {}).get("path")
             for i in db["collections"]["items"]}
    currency = {v["id"]: v["asset"]["path"] for v in db["relationships"]["itemIconVariants"]
                if v.get("variantRole") == "course_currency_replacement"}
    items = {
        "coin": icons.get("item.coin"),
        "mushroom": icons.get("item.mushroom"),
        "tripleMushrooms": icons.get("item.triple_mushrooms"),
        # Course-specific coin replacements (gameplay knowledge; the DB provides
        # the icons). The physical filenames/ids are historical and do NOT match
        # the real icon (001_shine.png is the Animal Crossing Bell, 003_bell.png is
        # the Yoshi coin) -- the DB metadata is now corrected but the ids are kept
        # as stable keys. MK8DX replaces coins on 3 RACE courses (Hyrule=Rupee,
        # Animal Crossing=Bell, Yoshi's Island=Yoshi coin); Urchin Underpass
        # (Splatoon cash) is a BATTLE course and is ignored.
        "coinByTrack": {
            "track.hyrule_circuit": currency.get("item_icon.002_rupee"),   # Rupee
            "track.animal_crossing": currency.get("item_icon.001_shine"),  # Bell (star-coin; DB id kept)
            "track.yoshis_island": currency.get("item_icon.003_bell"),     # Yoshi coin (DB id kept)
        },
    }
    # world records + Nintendo staff times per track+mode (splits included
    # when mkwrs exposes them) — powers the competitive comparison views
    records: dict = {}
    for rec in db["collections"]["worldRecords"]:
        slot = records.setdefault(rec["trackId"], {}).setdefault(str(rec["mode"]), {})
        slot["wr"] = {"timeMs": rec["timeMs"], "player": rec.get("playerName"),
                      "lapTimesMs": (rec.get("splits") or {}).get("lapTimesMs"),
                      "coinsPerLap": (rec.get("splits") or {}).get("coinCountsPerLap"),
                      "countryId": rec.get("countryId")}
    for rec in db["collections"]["nintendoStaffTimes"]:
        mode = rec.get("mode")
        if mode is None:
            continue
        slot = records.setdefault(rec["trackId"], {}).setdefault(str(mode), {})
        slot["staff"] = {"timeMs": rec["timeMs"], "player": rec.get("playerName")}
    return {"parts": parts, "flags": flags, "tracks": tracks, "items": items,
            "records": records}


class RunStore:
    """Aggregates run reports; live mode pushes runs in-memory as well."""

    def __init__(self, runs_dir: Path, assets_root: Path | None = None):
        self.runs_dir = runs_dir
        self.assets_root = Path(assets_root) if assets_root else DEFAULT_ASSETS
        self._meta: dict | None = None
        self.live = False
        self._lock = threading.Lock()
        self._live_runs: list[dict] = []
        self._live_state: dict = {}
        self._preview: bytes = b""
        self._preview_seq = 0
        self._preview_cv = threading.Condition(self._lock)
        self._rep_cache: dict = {}  # report path -> (rep_mtime, subs_mtime, rep, subs)
        # recording control/state, shared with the capture loop (watch.py):
        # manual = user REC button, auto = one clip per run; the loop fills
        # active/file/sinceMs/clips/dir
        self.record: dict = {"manual": False, "auto": True, "active": False,
                             "file": None, "sinceMs": 0, "clips": [], "dir": None}

    def set_preview(self, jpeg: bytes) -> None:
        with self._preview_cv:
            self._preview = jpeg
            self._preview_seq += 1
            self._preview_cv.notify_all()

    def preview(self) -> bytes:
        with self._lock:
            return self._preview

    def meta(self) -> dict:
        if self._meta is None:
            self._meta = build_meta(self.assets_root)
        return self._meta

    def wait_preview(self, last_seq: int, timeout: float = 2.0):
        """Block until a frame newer than last_seq arrives; None on timeout."""
        with self._preview_cv:
            if self._preview_seq <= last_seq:
                self._preview_cv.wait(timeout)
            if self._preview_seq <= last_seq:
                return None
            return self._preview_seq, self._preview

    def push_live_run(self, run: dict) -> None:
        with self._lock:
            self._live_runs.append(run)

    def set_live_state(self, state: dict) -> None:
        with self._lock:
            self._live_state = state

    def live_snapshot(self) -> dict:
        """Just the small, fast-changing live bits (ticker/phase/chips/record).
        The dashboard polls this ~4-5x/s so text tracks the preview image; it
        must stay a couple KB (no runs history). Same objects snapshot() builds."""
        with self._lock:
            state = dict(self._live_state)
        return {"live": self.live, "liveState": state,
                "record": dict(self.record) if self.live else None}

    def _archived(self) -> set:
        try:
            return set(json.loads((self.runs_dir / "archived.json").read_text(encoding="utf-8")))
        except Exception:
            return set()

    def toggle_archive(self, key: str) -> bool:
        arch = self._archived()
        if key in arch:
            arch.discard(key)
        else:
            arch.add(key)
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        (self.runs_dir / "archived.json").write_text(json.dumps(sorted(arch)), encoding="utf-8")
        return key in arch

    def snapshot(self) -> dict:
        runs = []
        for rp in sorted(self.runs_dir.glob("*/report.json")):
            # mtime-keyed cache: polling every 1.5s must not re-read and
            # re-parse every historical report from disk (GIL contention was
            # starving the live capture loop)
            try:
                rep_mt = rp.stat().st_mtime
            except OSError:
                continue
            sp = rp.parent / "submissions.json"
            try:
                subs_mt = sp.stat().st_mtime
            except OSError:
                subs_mt = 0.0
            key = str(rp)
            cached = self._rep_cache.get(key)
            if cached and cached[0] == rep_mt and cached[1] == subs_mt:
                rep, subs = cached[2], cached[3]
            else:
                try:
                    rep = json.loads(rp.read_text(encoding="utf-8"))
                except Exception:
                    continue
                subs = {}
                try:
                    for s in json.loads(sp.read_text(encoding="utf-8")):
                        subs[(s.get("source") or {}).get("runIndex")] = s
                except Exception:
                    pass
                self._rep_cache[key] = (rep_mt, subs_mt, rep, subs)
            captured = rep_mt
            for run in rep.get("runs", []):
                run = dict(run)
                run["source"] = Path(rep.get("video", "")).name or rp.parent.name
                run["sessionDir"] = rp.parent.name
                # prefer the run's own stable wall-clock (set at close) over the
                # report mtime, which is shared by every run in a session and so
                # sorted/displayed them all at the same (last-rewrite) time
                run["capturedAt"] = run.get("closedAt") or captured
                run["key"] = f"{run['source']}|{run['run']}|{run.get('goAtMs')}"
                if run["run"] in subs:
                    run["submission"] = subs[run["run"]]
                runs.append(run)
        with self._lock:
            runs.extend(self._live_runs)
            state = dict(self._live_state)
        # the same source analyzed more than once -> keep the newest analysis
        dedup: dict = {}
        for run in runs:
            key = (run.get("source"), run.get("run"), run.get("goAtMs"))
            if key not in dedup or (run.get("capturedAt") or 0) > (dedup[key].get("capturedAt") or 0):
                dedup[key] = run
        # attach per-run clips from disk (clip_HHMMSS_runNN.mp4 in the run's
        # session dir) — survives watch restarts, unlike the in-memory list
        clips: dict = {}
        for p in self.runs_dir.glob("*/clip_*_run*.mp4"):
            m = re.search(r"_run(\d+)\.mp4$", p.name)
            if m:
                clips.setdefault((p.parent.name, int(m.group(1))), []).append(p.name)
        arch = self._archived()
        out_runs = []
        for run in dedup.values():
            run["archived"] = run.get("key") in arch
            ck = (run.get("sessionDir"), run.get("run"))
            if ck in clips:
                run["clipFile"] = f"{ck[0]}/{sorted(clips[ck])[-1]}"
            out_runs.append(run)
        return {"runs": out_runs, "live": self.live, "liveState": state,
                "record": dict(self.record) if self.live else None,
                "lanUrl": getattr(self, "lan_url", None)}


def make_handler(store: RunStore):
    class Handler(BaseHTTPRequestHandler):
        # keep-alive: the dashboard polls /api/preview.jpg ~12x/s and /api/runs
        # every 1.5s. HTTP/1.0 (the default) opens a fresh TCP connection + a new
        # server thread per request; 1.1 reuses one connection. All responses
        # send Content-Length (see _send / the range branch), so framing is safe.
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):  # quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                self._send(200, (DASH / "index.html").read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/runs":
                self._send(200, json.dumps(store.snapshot()).encode("utf-8"), "application/json")
            elif path == "/api/live":
                # tiny, fast-polled companion to /api/runs (a couple KB): only
                # the live ticker/phase/chips/record so text tracks the preview.
                self._send(200, json.dumps(store.live_snapshot()).encode("utf-8"), "application/json")
            elif path == "/api/meta":
                self._send(200, json.dumps(store.meta()).encode("utf-8"), "application/json")
            elif path.startswith("/assets/") or path.startswith("/runs/") or path.startswith("/static/"):
                if path.startswith("/assets/"):
                    root, rel = store.assets_root, path[len("/assets/"):]
                elif path.startswith("/static/"):
                    root, rel = DASH, path[len("/static/"):]
                else:
                    root, rel = store.runs_dir, path[len("/runs/"):]
                target = (root / rel.replace("%20", " ")).resolve()
                if root.resolve() in target.parents and target.is_file() \
                        and target.suffix.lower() in (".png", ".jpg", ".jpeg", ".mp4"):
                    ctypes = {".png": "image/png", ".mp4": "video/mp4"}
                    ctype = ctypes.get(target.suffix.lower(), "image/jpeg")
                    size = target.stat().st_size
                    start, end, code = 0, size - 1, 200
                    rng = self.headers.get("Range", "")
                    if rng.startswith("bytes="):  # video seeking needs 206 partials
                        try:
                            s, e = rng[6:].split("-", 1)
                            start = int(s) if s else 0
                            end = min(int(e), size - 1) if e else size - 1
                            code = 206
                        except ValueError:
                            start, end = 0, size - 1
                    self.send_response(code)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Accept-Ranges", "bytes")
                    if code == 206:
                        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                    self.send_header("Content-Length", str(end - start + 1))
                    self.send_header("Cache-Control", "max-age=3600")
                    self.end_headers()
                    with open(target, "rb") as f:  # stream chunks: mp4s are large
                        f.seek(start)
                        remaining = end - start + 1
                        while remaining > 0:
                            chunk = f.read(min(1 << 20, remaining))
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            remaining -= len(chunk)
                else:
                    self._send(404, b"not found", "text/plain")
            elif path == "/api/record":
                from urllib.parse import parse_qs, urlparse
                q = parse_qs(urlparse(self.path).query)
                mode = (q.get("mode") or [""])[0]
                on = (q.get("on") or [""])[0]
                if mode in ("manual", "auto") and on in ("0", "1"):
                    store.record[mode] = on == "1"
                self._send(200, json.dumps(store.record).encode(), "application/json")
            elif path == "/api/archive":
                from urllib.parse import parse_qs, urlparse
                q = parse_qs(urlparse(self.path).query)
                key = (q.get("key") or [""])[0]
                if key:
                    self._send(200, json.dumps({"archived": store.toggle_archive(key)}).encode(), "application/json")
                else:
                    self._send(400, b"key required", "text/plain")
            elif path == "/api/preview.jpg":
                jpg = store.preview()
                if jpg:
                    self._send(200, jpg, "image/jpeg")
                else:
                    self._send(404, b"no preview", "text/plain")
            elif path == "/api/stream.mjpg":
                # live MJPEG stream: pushes every preview frame (~15fps).
                # A socket send-timeout is ESSENTIAL: when a browser hides the
                # tab, refreshes, or navigates away it stops reading, but on
                # Windows the dead/stalled connection isn't reported until a
                # write actually fails — which can hang forever behind TCP
                # buffering. Each stuck stream keeps its own `while True` thread
                # alive, so they pile up (100+ threads seen) and starve the
                # analysis loop of the GIL → the feed slows "more and more".
                # The timeout makes a stalled write raise within 5 s so the
                # thread exits and the connection is reaped.
                self.connection.settimeout(5.0)
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")  # streamed, no Content-Length -> don't keep-alive under HTTP/1.1
                self.close_connection = True
                self.end_headers()
                seq = 0
                try:
                    while True:
                        got = store.wait_preview(seq, timeout=2.0)
                        if got is None:
                            if not store.live:
                                break
                            continue
                        seq, jpg = got
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n"
                                         b"Content-Length: " + str(len(jpg)).encode() + b"\r\n\r\n")
                        self.wfile.write(jpg)
                        self.wfile.write(b"\r\n")
                except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError, TimeoutError, OSError):
                    pass
            else:
                self._send(404, b"not found", "text/plain")

    return Handler


def _lan_ip() -> str | None:
    import socket
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return None


class QuietServer(ThreadingHTTPServer):
    """Client disconnects (browser closing an MJPEG/preview request) are
    normal — don't spam tracebacks to stderr for them."""

    def handle_error(self, request, client_address):
        import sys as _sys
        if _sys.exc_info()[0] in (ConnectionAbortedError, ConnectionResetError,
                                  BrokenPipeError, TimeoutError):
            return
        super().handle_error(request, client_address)


def _bind(store: RunStore, port: int, lan: bool = False) -> ThreadingHTTPServer:
    host = "0.0.0.0" if lan else "127.0.0.1"
    try:
        httpd = QuietServer((host, port), make_handler(store))
    except OSError as e:
        raise SystemExit(
            f"Port {port} is already in use (another serve.py/watch.py?). "
            f"Close it or pass --port <other>.") from e
    print(f"LiveTrial dashboard: http://127.0.0.1:{port}/")
    if lan:
        ip = _lan_ip()
        if ip:
            store.lan_url = f"http://{ip}:{port}/"
            print(f"  LAN (phone/tablet): {store.lan_url}")
    return httpd


def serve(store: RunStore, port: int, lan: bool = False):
    _bind(store, port, lan).serve_forever()


def start_background(store: RunStore, port: int, lan: bool = False) -> threading.Thread:
    httpd = _bind(store, port, lan)  # bind in caller thread -> port errors are loud
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default=str(HERE / "runs"))
    ap.add_argument("--port", type=int, default=8777)
    ap.add_argument("--lan", action="store_true", help="also reachable on the local network (phone/tablet)")
    args = ap.parse_args()
    serve(RunStore(Path(args.runs_dir)), args.port, lan=args.lan)


if __name__ == "__main__":
    main()
