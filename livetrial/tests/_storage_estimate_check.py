"""Check the storage sizing model against the clips actually recorded.

A budget recommendation is only as good as the model behind it, so both halves
are checked against reality rather than trusted:

  DURATION  clip length = staff-ghost time x HUMAN_FACTOR + OVERHEAD_S
  BITRATE   bytes/s at the clip's resolution (pixel-count scaling from 1080p)

Last run over 14 real clips: bitrate median 4.60 MB/s on race footage (exactly
the anchor), whole library +22% conservative because aborted/menu clips
compress far better, duration within -4%. It also found the original 40 s
overhead constant was 12% too long — the pre-roll ring is cleared at every clip
start, so runs seldom get the full 15 s.

Needs ffprobe on PATH (resolution only). Run:
    python livetrial/tests/_storage_estimate_check.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from livetrial.storage import (BYTES_PER_SEC_1080P, HUMAN_FACTOR, OVERHEAD_S,  # noqa
                               bytes_per_second, mp4_duration, scan)

ROOT = HERE.parents[1]
db = json.loads((ROOT / "MK8DX Clean Assets" / "database.json").read_text(encoding="utf-8"))
staff = {r["trackId"]: r["timeMs"] / 1000.0
         for r in db["collections"]["nintendoStaffTimes"] if int(r.get("mode") or 0) == 150}
tracks = {t["id"]: (t.get("names") or {}).get("en-US", t["id"]) for t in db["collections"]["tracks"]}


def res_of(p: Path):
    """(w, h) via ffprobe — this is a verification script, not shipped code."""
    import subprocess
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                          "-show_entries", "stream=width,height", "-of", "csv=p=0", str(p)],
                         capture_output=True, text=True).stdout.strip()
    try:
        w, h = out.split(",")[:2]
        return int(w), int(h)
    except Exception:
        return None


clips = scan(ROOT / "livetrial" / "runs")
print(f"{'clip':30s} {'res':>10s} {'race':>7s} {'staff':>7s} {'x':>5s} "
      f"{'clip':>7s} {'model':>7s} {'diff':>7s} {'MB/s':>6s} {'model':>6s}")
dur_err, rate_err = [], []
for c in sorted(clips, key=lambda c: c.rel):
    r = res_of(c.path)
    if not r or not c.seconds:
        continue
    modelled_rate = bytes_per_second(r[1]) / 1e6
    actual_rate = c.bytes / 1e6 / c.seconds
    line = f"{c.path.name[:30]:30s} {f'{r[0]}x{r[1]}':>10s}"
    if c.track and c.timeMs and c.track in staff:
        race = c.timeMs / 1000.0
        st = staff[c.track]
        model_len = st * HUMAN_FACTOR + OVERHEAD_S
        dur_err.append((c.seconds - model_len) / model_len)
        line += (f" {race:6.1f}s {st:6.1f}s {race / st:5.2f} "
                 f"{c.seconds:6.1f}s {model_len:6.1f}s {c.seconds - model_len:+6.1f}s")
    else:
        line += f" {'—':>7s} {'—':>7s} {'—':>5s} {c.seconds:6.1f}s {'—':>7s} {'—':>7s}"
    rate_err.append((actual_rate - modelled_rate) / modelled_rate)
    line += f" {actual_rate:6.2f} {modelled_rate:6.2f}"
    print(line)

import statistics as st_
print()
if dur_err:
    print(f"DURATION model vs {len(dur_err)} complete runs: "
          f"median {st_.median(dur_err) * 100:+.0f}%  "
          f"range {min(dur_err) * 100:+.0f}%..{max(dur_err) * 100:+.0f}%")
if rate_err:
    print(f"BITRATE  model vs {len(rate_err)} clips:         "
          f"median {st_.median(rate_err) * 100:+.0f}%  "
          f"range {min(rate_err) * 100:+.0f}%..{max(rate_err) * 100:+.0f}%")
# what the model would predict for the library as a whole
tot_actual = sum(c.bytes for c in clips)
tot_model = sum(c.seconds * bytes_per_second((res_of(c.path) or (0, 1080))[1])
                for c in clips if c.seconds)
print(f"\nWHOLE LIBRARY: actual {tot_actual / 2**30:.2f} GB vs modelled "
      f"{tot_model / 2**30:.2f} GB  ({(tot_model / tot_actual - 1) * 100:+.0f}%)")
