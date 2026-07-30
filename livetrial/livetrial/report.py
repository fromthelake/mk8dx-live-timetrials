"""Report writing: report.json (machine) + report.txt (human)."""

from __future__ import annotations

import json
from pathlib import Path

from .engine import fmt_t


def _public(value):
    """Copy report data while dropping private runtime scratch fields."""
    if isinstance(value, dict):
        return {k: _public(v) for k, v in value.items() if not str(k).startswith("_")}
    if isinstance(value, list):
        return [_public(v) for v in value]
    return value


def write_reports(out: Path, source: str, fps: float, frames_analyzed: int, runs: list) -> None:
    out.mkdir(parents=True, exist_ok=True)
    public_runs = _public(runs)
    report = {"video": source, "fps": fps, "framesAnalyzed": frames_analyzed, "runs": public_runs}
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")

    from .export import run_to_submission
    subs = [s for s in (run_to_submission(r, source=source) for r in public_runs) if s]
    (out / "submissions.json").write_text(json.dumps(subs, indent=1), encoding="utf-8")

    lines = [f"Time-trial analysis: {source}", ""]
    for r in public_runs:
        ctx = r["context"]
        track = ctx.get("trackName", {}).get("trackId") if isinstance(ctx.get("trackName"), dict) else "(zie ocr crops)"
        when = f" [{r['closedAtStr']}]" if r.get("closedAtStr") else ""
        lines.append(f"RUN {r['run']}:{when} cc={ctx.get('cc')} mode={ctx.get('mode')} "
                     f"laps={r['lapCount']} track={track}")
        lines.append(f"  armed {fmt_t(r['armedAtMs'])}  GO {fmt_t(r['goAtMs']) if r['goAtMs'] else '-'}"
                     f"  end {fmt_t(r['endMs'])}  {'ABORTED: ' + r.get('abortReason', '') if r['aborted'] else 'FINISHED'}")
        res = r.get("results")
        if res:
            for owner in ("player", "ghost"):
                o = res.get(owner)
                if not o:
                    continue
                laps = " ".join(fmt_t(v) if v is not None else "?" for v in o["lapTimesMs"])
                total = fmt_t(o["totalMs"]) if o["totalMs"] is not None else "?"
                mark = "lap-som OK" if o["lapSumOk"] else "lap-som NIET sluitend"
                lines.append(f"  {owner}: total {total}  laps [{laps}]  ({mark})")
        for owner, ident in (r.get("identity") or {}).items():
            parts = "  ".join(f"{k}={ident[k]['id']}({ident[k]['score']:.2f})"
                              for k in ("character", "kart", "wheel", "glider", "flag") if ident.get(k))
            nm = f" \"{ident['name']}\"" if ident.get("name") else ""
            lines.append(f"  {owner} loadout{nm}: {parts}")
        for e in r["events"]:
            extra = {k: v for k, v in e.items() if k not in ("t", "type")}
            lines.append(f"    +{fmt_t(e['t'])}  {e['type']}  {extra if extra else ''}")
        lines.append("")
    (out / "report.txt").write_text("\n".join(lines), encoding="utf-8")
