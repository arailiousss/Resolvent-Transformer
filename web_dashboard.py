#!/usr/bin/env python3
"""
Resolvent Transformer — Clean Live ML Experiment Observatory (Port 8788).
Zero GPU / VRAM touch; incrementally tails checkpoints/*/eval_history.jsonl,
chronicle_log.jsonl, and service_stdout.log.
"""

import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
CKPT_ROOT = os.path.join(PROJECT_DIR, "checkpoints")
TOTAL_CORPUS_MB = 60827.37

RUN_META = {
    "hxh_muon_d1024_l8_chronicle": {
        "short": "1024×L8 H×H + Muon",
        "desc": "21.83M active · H×H Quat · Resolvent Muon · lr=2.5e-4 wd=0.05",
        "params": "21.83M",
        "opt": "Resolvent Muon",
        "color": "#38bdf8",
        "order": 0,
    },
    "altm64_d512_l4_radam_chronicle": {
        "short": "512×L4 R×R + RAdam (60.8GB)",
        "desc": "3.28M · Alt(M=1→64) R×R · Resolvent Adam · 100% Complete",
        "params": "3.28M",
        "opt": "Resolvent Adam",
        "color": "#a78bfa",
        "order": 1,
    },
    "v6_d512_l8_chronicle": {
        "short": "512×L8 (1D Legacy)",
        "desc": "6.43M · 1D 84-Chan Legacy",
        "params": "6.43M",
        "opt": "AdamW",
        "color": "#f472b6",
        "order": 2,
    },
    "v6_d512_l4_lr5e4_chronicle": {
        "short": "512×L4 (1D lr=5e-4)",
        "desc": "3.28M · 1D Resolvent",
        "params": "3.28M",
        "opt": "AdamW",
        "color": "#a3e635",
        "order": 3,
    },
    "v6_d512_l4_1state_chronicle": {
        "short": "512×L4 (1D lr=1e-3)",
        "desc": "3.28M · 1D Resolvent",
        "params": "3.28M",
        "opt": "AdamW",
        "color": "#fb7185",
        "order": 4,
    },
    "v6_d512_l2_lr5e4_chronicle": {
        "short": "512×L2 (1D lr=5e-4)",
        "desc": "1.70M · 1D Resolvent",
        "params": "1.70M",
        "opt": "AdamW",
        "color": "#facc15",
        "order": 5,
    },
    "v6_d256_l4_1state_chronicle": {
        "short": "256×L4 (1D)",
        "desc": "0.85M · 1D Resolvent",
        "params": "0.85M",
        "opt": "AdamW",
        "color": "#34d399",
        "order": 6,
    },
    "v6_d256_l2_1state_chronicle": {
        "short": "256×L2 (1D Floor)",
        "desc": "0.46M · 1D Resolvent",
        "params": "0.46M",
        "opt": "AdamW",
        "color": "#94a3b8",
        "order": 7,
    },
}

DEC_KEYS = ("dec_70s", "dec_80s", "dec_90s", "dec_00s", "dec_10s", "dec_20s")


class IncrementalJsonlCache:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._files: dict[str, dict] = {}

    def get_rows(self, path: str, is_eval: bool = False) -> list[dict]:
        if not os.path.exists(path):
            return []
        with self._lock:
            try:
                st = os.stat(path)
            except OSError:
                return []
            entry = self._files.get(path)
            if entry is None or entry["ino"] != st.st_ino or st.st_size < entry["off"]:
                entry = {"ino": st.st_ino, "off": 0, "rows": []}
                self._files[path] = entry
            if st.st_size > entry["off"]:
                try:
                    with open(path, "rb") as f:
                        f.seek(entry["off"])
                        chunk = f.read(st.st_size - entry["off"])
                    last_nl = chunk.rfind(b"\n")
                    if last_nl >= 0:
                        complete = chunk[: last_nl + 1]
                        entry["off"] += len(complete)
                        for raw_ln in complete.splitlines():
                            s = raw_ln.strip()
                            if not s:
                                continue
                            try:
                                r = json.loads(s.decode("utf-8", errors="replace"))
                            except json.JSONDecodeError:
                                continue
                            if is_eval:
                                for dk in DEC_KEYS:
                                    if r.get(dk, 0.0) == 0.0:
                                        r[dk] = None
                                if r.get("future_active", 0) == 0:
                                    r["future_ood_bpb"] = None
                                    r["future_code_bpb"] = None
                                    r["future_ml_bpb"] = None
                                    r["near_5yr_bpb"] = None
                                elif r.get("near_5yr_bpb", 0.0) == 0.0:
                                    r["near_5yr_bpb"] = None
                            entry["rows"].append(r)
                except OSError:
                    pass
            return list(entry["rows"])


CACHE = IncrementalJsonlCache()


def read_tail_lines(path: str, max_lines: int = 45, max_bytes: int = 32768) -> list[str]:
    if not os.path.exists(path):
        return []
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            sz = f.tell()
            f.seek(max(0, sz - max_bytes), os.SEEK_SET)
            raw = f.read().decode("utf-8", errors="replace")
    except OSError:
        return []
    lines = raw.splitlines()
    if sz > max_bytes and lines:
        lines = lines[1:]
    return lines[-max_lines:]


def discover_runs() -> list[dict]:
    if not os.path.isdir(CKPT_ROOT):
        return []
    now = time.time()
    out = []
    for name in os.listdir(CKPT_ROOT):
        dpath = os.path.join(CKPT_ROOT, name)
        if not os.path.isdir(dpath):
            continue
        ev_p = os.path.join(dpath, "eval_history.jsonl")
        ch_p = os.path.join(dpath, "chronicle_log.jsonl")
        if not (os.path.exists(ev_p) or os.path.exists(ch_p)):
            continue
        mtime = 0.0
        for p in (ch_p, ev_p):
            if os.path.exists(p):
                try:
                    mtime = max(mtime, os.path.getmtime(p))
                except OSError:
                    pass
        meta = RUN_META.get(
            name,
            {
                "short": name.replace("v6_", "").replace("_chronicle", ""),
                "desc": name,
                "params": "—",
                "opt": "—",
                "color": "#fb923c",
                "order": 20,
            },
        )
        out.append(
            {
                "id": name,
                "short": meta["short"],
                "desc": meta["desc"],
                "params": meta.get("params", "—"),
                "opt": meta.get("opt", "—"),
                "color": meta["color"],
                "order": meta["order"],
                "is_live": (now - mtime) < 45.0,
                "mtime": mtime,
            }
        )
    out.sort(key=lambda x: (0 if x["is_live"] else 1, x["order"], x["id"]))
    return out


def downsample_rows(rows: list[dict], max_pts: int = 800, key: str | None = None) -> list[dict]:
    n = len(rows)
    if n <= max_pts:
        return rows
    if key is not None and max_pts >= 4:
        n_buckets = max(1, max_pts // 2)
        picked: list[dict] = []
        for b in range(n_buckets):
            lo = (b * n) // n_buckets
            hi = ((b + 1) * n) // n_buckets
            if lo >= hi:
                continue
            chunk = rows[lo:hi]
            valid = [(i, r.get(key)) for i, r in enumerate(chunk) if isinstance(r.get(key), (int, float))]
            if not valid:
                picked.append(chunk[0])
                continue
            i_min = min(valid, key=lambda x: x[1])[0]
            i_max = max(valid, key=lambda x: x[1])[0]
            if i_min == i_max:
                picked.append(chunk[i_min])
            elif i_min < i_max:
                picked.append(chunk[i_min])
                picked.append(chunk[i_max])
            else:
                picked.append(chunk[i_max])
                picked.append(chunk[i_min])
        if picked[-1] is not rows[-1]:
            picked.append(rows[-1])
        return picked
    stride = (n - 1) / float(max_pts - 1)
    picked = [rows[int(round(i * stride))] for i in range(max_pts - 1)]
    picked.append(rows[-1])
    return picked


def best_of(evals: list[dict], key: str) -> dict | None:
    cand = [r for r in evals if r.get("step", 0) >= 1 and r.get(key) is not None and r.get(key, 0.0) > 0.0]
    if not cand:
        return None
    w = min(cand, key=lambda x: x[key])
    return {"val": w[key], "step": w["step"], "tot_mb": w.get("tot_mb", 0.0), "utc": w.get("utc", "")}


def build_api_state(selected_run: str | None) -> dict:
    runs = discover_runs()
    if not runs:
        return {"runs": [], "selected": None}

    valid_ids = {r["id"] for r in runs}
    if not selected_run or selected_run not in valid_ids:
        selected_run = runs[0]["id"]

    overlays = {}
    leaderboard = []
    all_evals_by_run = {}
    for rm in runs:
        rid = rm["id"]
        ev_rows = CACHE.get_rows(os.path.join(CKPT_ROOT, rid, "eval_history.jsonl"), is_eval=True)
        ch_rows = CACHE.get_rows(os.path.join(CKPT_ROOT, rid, "chronicle_log.jsonl"), is_eval=False)
        all_evals_by_run[rid] = ev_rows
        last_ev = ev_rows[-1] if ev_rows else {}
        last_ch = ch_rows[-1] if ch_rows else {}
        tot_mb = last_ch.get("tot_mb") or last_ev.get("tot_mb") or 0.0
        b_c4 = best_of(ev_rows, "core4_bpb")
        b_ood = best_of(ev_rows, "future_ood_bpb")
        b_mm = best_of(ev_rows, "val_mm")
        b_zig = best_of(ev_rows, "ood_zig")
        b_sql = best_of(ev_rows, "ood_sqlite")

        leaderboard.append(
            {
                "id": rid,
                "short": rm["short"],
                "desc": rm["desc"],
                "params": rm["params"],
                "opt": rm["opt"],
                "color": rm["color"],
                "is_live": rm["is_live"],
                "step": last_ch.get("step") or last_ev.get("step") or 0,
                "tot_mb": tot_mb,
                "pct": min(100.0, 100.0 * tot_mb / TOTAL_CORPUS_MB),
                "utc": last_ch.get("utc") or last_ev.get("utc") or "—",
                "kbs": last_ch.get("kbs", 0.0),
                "cur_core4": last_ev.get("core4_bpb"),
                "best_core4": b_c4["val"] if b_c4 else None,
                "best_core4_mb": b_c4["tot_mb"] if b_c4 else None,
                "best_ood": b_ood["val"] if b_ood else None,
                "best_mm": b_mm["val"] if b_mm else None,
                "best_zig": b_zig["val"] if b_zig else None,
                "best_sqlite": b_sql["val"] if b_sql else None,
            }
        )

        pts_src = downsample_rows([r for r in ev_rows if r.get("step", 0) >= 1], max_pts=600, key="core4_bpb")
        overlays[rid] = {
            "short": rm["short"],
            "color": rm["color"],
            "is_live": rm["is_live"],
            "points": [
                {
                    "step": r["step"],
                    "tot_mb": r.get("tot_mb", 0.0),
                    "utc": r.get("utc", ""),
                    "core4_bpb": r.get("core4_bpb"),
                    "future_ood_bpb": r.get("future_ood_bpb"),
                }
                for r in pts_src
            ],
        }

    sel_dir = os.path.join(CKPT_ROOT, selected_run)
    sel_evals = all_evals_by_run.get(selected_run, [])
    sel_train = CACHE.get_rows(os.path.join(sel_dir, "chronicle_log.jsonl"), is_eval=False)
    sel_meta = next(r for r in runs if r["id"] == selected_run)

    ev_nonzero = [r for r in sel_evals if r.get("step", 0) >= 1]
    ev_ds = downsample_rows(ev_nonzero, max_pts=700, key="core4_bpb")
    tr_ds = downsample_rows(sel_train, max_pts=700, key="ema_bpb")

    last_ev = sel_evals[-1] if sel_evals else {}
    last_tr = sel_train[-1] if sel_train else {}
    tot_mb = last_tr.get("tot_mb") or last_ev.get("tot_mb") or 0.0
    kbs = last_tr.get("kbs", 0.0)
    rem_mb = max(0.0, TOTAL_CORPUS_MB - tot_mb)
    eta_hours = (rem_mb * 1000.0 / kbs / 3600.0) if (kbs > 1.0 and sel_meta["is_live"]) else None

    return {
        "server_time": time.time(),
        "total_corpus_mb": TOTAL_CORPUS_MB,
        "selected": selected_run,
        "meta": sel_meta,
        "summary": {
            "step": last_tr.get("step") or last_ev.get("step") or 0,
            "tot_mb": tot_mb,
            "pct": min(100.0, 100.0 * tot_mb / TOTAL_CORPUS_MB),
            "utc": last_tr.get("utc") or last_ev.get("utc") or "birth",
            "train_bpb": last_tr.get("train_bpb"),
            "ema_bpb": last_tr.get("ema_bpb"),
            "gnorm": last_tr.get("gnorm"),
            "kbs": kbs,
            "eta_hours": eta_hours,
            "latest_eval": last_ev,
            "best": {
                "core4": best_of(sel_evals, "core4_bpb"),
                "future_ood": best_of(sel_evals, "future_ood_bpb"),
                "val_mm": best_of(sel_evals, "val_mm"),
                "ood_zig": best_of(sel_evals, "ood_zig"),
                "ood_sqlite": best_of(sel_evals, "ood_sqlite"),
                "val_classics": best_of(sel_evals, "val_classics"),
                "era_rust": best_of(sel_evals, "era_rust"),
            },
        },
        "evals": ev_ds,
        "train": tr_ds,
        "overlays": overlays,
        "leaderboard": leaderboard,
        "tail": read_tail_lines(os.path.join(sel_dir, "service_stdout.log"), max_lines=45),
    }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Resolvent Transformer — Training Observatory</title>
<style>
  :root {
    --bg: #0b0e14;
    --surface: #121722;
    --surface-2: #171d2b;
    --border: #222b3d;
    --border-hi: #313f59;
    --text: #e6edf7;
    --muted: #8b9bb4;
    --dim: #5d6c85;
    --accent: #38bdf8;
    --green: #34d399;
    --violet: #a78bfa;
    --amber: #f5b942;
    --rose: #fb7185;
    --mono: ui-monospace, "JetBrains Mono", "Fira Code", Menlo, Consolas, monospace;
    --sans: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg);
    color: var(--text);
    font-family: var(--sans);
    font-size: 13px;
    line-height: 1.45;
    -webkit-font-smoothing: antialiased;
  }
  .wrap { max-width: 1520px; margin: 0 auto; padding: 18px 22px 40px; }

  /* Header */
  .topbar {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 14px; padding-bottom: 14px; border-bottom: 1px solid var(--border);
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .brand h1 { font-size: 16px; font-weight: 600; letter-spacing: -0.01em; }
  .pill {
    display: inline-flex; align-items: center; gap: 6px; padding: 3px 9px;
    border-radius: 999px; font-size: 11px; font-weight: 600; letter-spacing: 0.03em;
    border: 1px solid var(--border-hi); background: var(--surface-2); color: var(--muted);
  }
  .pill.live { border-color: rgba(52,211,153,.4); background: rgba(52,211,153,.1); color: var(--green); }
  .dot { width: 7px; height: 7px; border-radius: 50%; background: var(--dim); }
  .pill.live .dot { background: var(--green); box-shadow: 0 0 8px var(--green); animation: pulse 1.8s infinite; }
  @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: 0.35; } }

  .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; }
  select, .seg-btn {
    background: var(--surface); color: var(--text); border: 1px solid var(--border-hi);
    border-radius: 7px; padding: 6px 10px; font-size: 12px; font-family: var(--sans);
    cursor: pointer; outline: none;
  }
  select:hover, .seg-btn:hover { border-color: var(--accent); }
  .seg { display: inline-flex; background: var(--surface); border: 1px solid var(--border-hi); border-radius: 7px; overflow: hidden; }
  .seg button {
    background: transparent; border: none; color: var(--muted); padding: 6px 10px;
    font-size: 11.5px; font-weight: 500; cursor: pointer;
  }
  .seg button.active { background: var(--surface-2); color: var(--accent); font-weight: 600; }
  .slider-box {
    display: inline-flex; align-items: center; gap: 8px; padding: 4px 10px;
    background: var(--surface); border: 1px solid var(--border-hi); border-radius: 7px;
    font-size: 11.5px; color: var(--muted);
  }
  .slider-box input { width: 78px; accent-color: var(--accent); cursor: pointer; }
  .mono { font-family: var(--mono); font-variant-numeric: tabular-nums; }

  /* Progress strip */
  .prog-bar-card {
    margin-top: 14px; background: var(--surface); border: 1px solid var(--border);
    border-radius: 10px; padding: 12px 16px;
  }
  .prog-top { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: 8px; margin-bottom: 8px; }
  .prog-title { font-size: 12px; color: var(--muted); }
  .prog-title strong { color: var(--text); font-weight: 600; }
  .prog-track { width: 100%; height: 7px; background: #0c1018; border-radius: 999px; overflow: hidden; border: 1px solid var(--border); }
  .prog-fill { height: 100%; background: linear-gradient(90deg, #38bdf8, #34d399); border-radius: 999px; transition: width 0.4s ease; }

  /* KPI Grid */
  .kpis {
    display: grid; grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 12px; margin-top: 14px;
  }
  @media (max-width: 1100px) { .kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  .kpi {
    background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
    padding: 13px 15px; display: flex; flex-direction: column; gap: 4px;
  }
  .kpi-label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); font-weight: 600; }
  .kpi-val { font-size: 23px; font-weight: 700; letter-spacing: -0.02em; font-family: var(--mono); font-variant-numeric: tabular-nums; }
  .kpi-sub { font-size: 11.5px; color: var(--muted); font-family: var(--mono); }
  .kpi-sub .good { color: var(--green); font-weight: 600; }
  .kpi-sub .hi { color: var(--accent); font-weight: 600; }

  /* Overlay chip bar */
  .overlay-bar {
    display: flex; flex-wrap: wrap; align-items: center; gap: 7px;
    margin-top: 16px; padding: 9px 12px; background: var(--surface);
    border: 1px solid var(--border); border-radius: 9px;
  }
  .overlay-bar .lbl { font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); margin-right: 4px; font-weight: 600; }
  .chip {
    display: inline-flex; align-items: center; gap: 6px; padding: 4px 9px; border-radius: 6px;
    border: 1px solid var(--border-hi); background: var(--bg); color: var(--muted);
    font-size: 11.5px; cursor: pointer; user-select: none; transition: all .15s;
  }
  .chip.on { background: var(--surface-2); color: var(--text); border-color: var(--chip-c, var(--accent)); }
  .chip .sw { width: 8px; height: 8px; border-radius: 2px; background: var(--chip-c, var(--accent)); }

  /* 2x2 Charts */
  .charts {
    display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 14px; margin-top: 14px;
  }
  @media (max-width: 1050px) { .charts { grid-template-columns: 1fr; } }
  .card {
    background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
    padding: 14px 16px; display: flex; flex-direction: column; gap: 10px;
  }
  .card-head { display: flex; justify-content: space-between; align-items: baseline; gap: 10px; flex-wrap: wrap; }
  .card-title { font-size: 13px; font-weight: 600; color: var(--text); }
  .card-note { font-size: 11px; color: var(--muted); font-family: var(--mono); }
  .legend { display: flex; flex-wrap: wrap; gap: 10px; font-size: 11px; color: var(--muted); }
  .legend-item { display: inline-flex; align-items: center; gap: 5px; }
  .legend-sw { width: 10px; height: 3px; border-radius: 2px; }
  .canvas-box { position: relative; width: 100%; height: 265px; }
  canvas { width: 100%; height: 100%; display: block; cursor: crosshair; }

  /* Decade pills */
  .decades { display: flex; flex-wrap: wrap; gap: 6px; }
  .dec-pill {
    padding: 3px 8px; border-radius: 5px; background: var(--bg); border: 1px solid var(--border);
    font-family: var(--mono); font-size: 11px; color: var(--muted);
  }
  .dec-pill strong { color: var(--text); }

  /* Bottom tabs (Leaderboard / Live Log) */
  .tabs-card { margin-top: 16px; background: var(--surface); border: 1px solid var(--border); border-radius: 10px; overflow: hidden; }
  .tab-bar { display: flex; border-bottom: 1px solid var(--border); background: var(--surface-2); padding: 0 12px; gap: 4px; }
  .tab-btn {
    background: transparent; border: none; border-bottom: 2px solid transparent;
    color: var(--muted); padding: 10px 14px; font-size: 12px; font-weight: 600; cursor: pointer;
  }
  .tab-btn.active { color: var(--accent); border-bottom-color: var(--accent); }
  .tab-pane { padding: 14px 16px; display: none; }
  .tab-pane.active { display: block; }

  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th {
    text-align: left; font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.05em;
    color: var(--muted); padding: 8px 10px; border-bottom: 1px solid var(--border); font-weight: 600;
  }
  td { padding: 8px 10px; border-bottom: 1px solid rgba(34,43,61,.55); font-family: var(--mono); font-variant-numeric: tabular-nums; }
  td.name-col { font-family: var(--sans); font-weight: 500; }
  tr.run-row { cursor: pointer; transition: background .12s; }
  tr.run-row:hover { background: var(--surface-2); }
  tr.run-row.selected { background: rgba(56,189,248,.08); }
  .log-box {
    background: #080a0f; border: 1px solid var(--border); border-radius: 7px;
    padding: 12px; font-family: var(--mono); font-size: 11.5px; line-height: 1.5;
    color: #b7c5dc; max-height: 340px; overflow-y: auto; white-space: pre;
  }
  .tooltip {
    position: fixed; pointer-events: none; z-index: 99; display: none;
    background: rgba(11,14,20,.95); border: 1px solid var(--border-hi);
    border-radius: 7px; padding: 8px 10px; font-family: var(--mono); font-size: 11px;
    color: var(--text); box-shadow: 0 10px 28px rgba(0,0,0,.55); min-width: 170px;
  }
  .tt-head { color: var(--muted); margin-bottom: 4px; border-bottom: 1px solid var(--border); padding-bottom: 3px; }
  .tt-row { display: flex; justify-content: space-between; gap: 14px; margin-top: 2px; }
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <div class="brand">
      <h1>Resolvent Transformer Observatory</h1>
      <span id="liveBadge" class="pill"><span class="dot"></span><span id="liveText">IDLE</span></span>
      <span id="runDesc" class="card-note"></span>
    </div>
    <div class="controls">
      <select id="runSelect"></select>
      <div class="seg" id="scaleSeg">
        <button data-scale="log" class="active">Log MB</button>
        <button data-scale="linear">Linear MB</button>
      </div>
      <div class="slider-box">
        <span>EMA</span>
        <input id="emaSlider" type="range" min="0" max="0.92" step="0.04" value="0.60" />
        <span id="emaVal" class="mono">0.60</span>
      </div>
    </div>
  </div>

  <div class="prog-bar-card">
    <div class="prog-top">
      <div class="prog-title">
        Chronicle Timeline (<span class="mono">1962 → 2026</span>) · Current Era: <strong id="utcNow" class="mono">—</strong>
      </div>
      <div class="prog-title mono" id="progNums">— / 60,827 MB (0.00%)</div>
    </div>
    <div class="prog-track"><div id="progFill" class="prog-fill" style="width:0%"></div></div>
  </div>

  <div class="kpis">
    <div class="kpi">
      <div class="kpi-label">Core4 BPB (Held-Out)</div>
      <div class="kpi-val" id="kCore4" style="color:var(--accent)">—</div>
      <div class="kpi-sub" id="kCore4Sub">best —</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Future-OOD BPB</div>
      <div class="kpi-val" id="kOod" style="color:var(--violet)">—</div>
      <div class="kpi-sub" id="kOodSub">best —</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Train EMA / Grad Norm</div>
      <div class="kpi-val" id="kTrain" style="color:var(--green)">—</div>
      <div class="kpi-sub" id="kTrainSub">gnorm —</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Throughput &amp; ETA</div>
      <div class="kpi-val" id="kSpeed">—</div>
      <div class="kpi-sub" id="kSpeedSub">ETA —</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Best Pillars (BPB)</div>
      <div class="kpi-val" id="kPillarTop" style="font-size:17px; padding-top:4px;">—</div>
      <div class="kpi-sub" id="kPillarSub">—</div>
    </div>
  </div>

  <div class="overlay-bar" id="overlayBar">
    <span class="lbl">Compare Runs:</span>
  </div>

  <div class="charts">
    <div class="card">
      <div class="card-head">
        <div class="card-title">Core4 BPB — Run Comparison</div>
        <div class="card-note" id="c1Note">Lower is better</div>
      </div>
      <div class="legend" id="c1Legend"></div>
      <div class="canvas-box"><canvas id="chartCore4"></canvas></div>
    </div>

    <div class="card">
      <div class="card-head">
        <div class="card-title">5-Pillar Held-Out Breakdown</div>
        <div class="card-note" id="c2Note">mm · zig · sqlite · classics · rust</div>
      </div>
      <div class="legend" id="c2Legend"></div>
      <div class="canvas-box"><canvas id="chartPillars"></canvas></div>
    </div>

    <div class="card">
      <div class="card-head">
        <div class="card-title">Receding-Horizon Future-OOD (Zero Leakage)</div>
        <div class="card-note" id="c3Note">AllFuture · Code · ML · Near5y</div>
      </div>
      <div class="legend" id="c3Legend"></div>
      <div class="canvas-box"><canvas id="chartOod"></canvas></div>
      <div class="decades" id="decadePills"></div>
    </div>

    <div class="card">
      <div class="card-head">
        <div class="card-title">Training Dynamics (EMA BPB &amp; Grad Norm)</div>
        <div class="card-note" id="c4Note">Streaming health</div>
      </div>
      <div class="legend" id="c4Legend"></div>
      <div class="canvas-box"><canvas id="chartTrain"></canvas></div>
    </div>
  </div>

  <div class="tabs-card">
    <div class="tab-bar">
      <button class="tab-btn active" data-tab="lb">Run Leaderboard</button>
      <button class="tab-btn" data-tab="log">Live Stdout Tail</button>
    </div>
    <div class="tab-pane active" id="pane-lb">
      <div style="overflow-x:auto">
        <table>
          <thead>
            <tr>
              <th>Run</th><th>Params</th><th>Optimizer</th><th>Progress</th><th>Era</th>
              <th>Cur Core4</th><th>Best Core4</th><th>Best OOD</th><th>Best mm</th><th>Best sqlite</th><th>Speed</th>
            </tr>
          </thead>
          <tbody id="lbBody"></tbody>
        </table>
      </div>
    </div>
    <div class="tab-pane" id="pane-log">
      <div class="log-box" id="logBox">Loading...</div>
    </div>
  </div>
</div>

<div id="tooltip" class="tooltip"></div>

<script>
let STATE = null;
let SELECTED_RUN = null;
let X_SCALE = "log";
let EMA_ALPHA = 0.60;
let VISIBLE_OVERLAYS = new Set();
let OVERLAY_INIT = false;

const fmt = (v, d=4) => (v == null || !isFinite(v)) ? "—" : Number(v).toFixed(d);
const fmtMB = (mb) => mb >= 1024 ? (mb/1024).toFixed(2) + " GB" : mb.toFixed(1) + " MB";

function smoothSeries(pts, alpha) {
  if (!alpha || alpha <= 0 || pts.length < 2) return pts;
  const out = [];
  let acc = null;
  for (const p of pts) {
    if (p.y == null || !isFinite(p.y)) continue;
    acc = (acc == null) ? p.y : (alpha * acc + (1 - alpha) * p.y);
    out.push({ x: p.x, y: acc, raw: p.y, meta: p.meta });
  }
  return out;
}

function drawChart(canvasId, seriesList, opts = {}) {
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;
  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const W = Math.max(300, Math.floor(rect.width));
  const H = Math.max(180, Math.floor(rect.height));
  if (canvas.width !== Math.floor(W * dpr) || canvas.height !== Math.floor(H * dpr)) {
    canvas.width = Math.floor(W * dpr);
    canvas.height = Math.floor(H * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);

  const pad = { l: 48, r: 16, t: 10, b: 26 };
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;

  const isLogX = (opts.xScale || X_SCALE) === "log";
  const tx = (x) => isLogX ? Math.log10(Math.max(1, x)) : x;

  let xMin = Infinity, xMax = -Infinity, yMin = Infinity, yMax = -Infinity;
  const prepared = seriesList.map(s => {
    const clean = (s.pts || []).filter(p => p.x != null && p.y != null && isFinite(p.x) && isFinite(p.y));
    const sm = s.noSmooth ? clean : smoothSeries(clean, EMA_ALPHA);
    for (const p of sm) {
      const xv = tx(p.x);
      if (xv < xMin) xMin = xv;
      if (xv > xMax) xMax = xv;
      if (p.y < yMin) yMin = p.y;
      if (p.y > yMax) yMax = p.y;
    }
    return { ...s, clean, sm };
  });

  if (!isFinite(xMin) || !isFinite(yMin)) {
    ctx.fillStyle = "#5d6c85";
    ctx.font = "12px Inter, sans-serif";
    ctx.fillText("Waiting for eval checkpoints...", pad.l + 12, pad.t + 28);
    return;
  }
  if (xMax <= xMin) xMax = xMin + 1;
  if (opts.yMin != null) yMin = Math.min(yMin, opts.yMin);
  if (opts.yCap != null) yMax = Math.min(yMax, opts.yCap);
  const ySpan = Math.max(0.05, yMax - yMin);
  yMin = Math.max(0, yMin - ySpan * 0.08);
  yMax = yMax + ySpan * 0.08;

  const px = (x) => pad.l + ((tx(x) - xMin) / (xMax - xMin)) * pw;
  const py = (y) => pad.t + (1 - (Math.min(yMax, Math.max(yMin, y)) - yMin) / (yMax - yMin)) * ph;

  // Grid Y
  ctx.strokeStyle = "#1d2536";
  ctx.lineWidth = 1;
  ctx.font = "10.5px ui-monospace, monospace";
  ctx.fillStyle = "#6e7f9c";
  const yTicks = 5;
  for (let i = 0; i <= yTicks; i++) {
    const yv = yMin + (i / yTicks) * (yMax - yMin);
    const yy = py(yv);
    ctx.beginPath(); ctx.moveTo(pad.l, yy); ctx.lineTo(W - pad.r, yy); ctx.stroke();
    ctx.fillText(yv.toFixed(yv >= 10 ? 1 : 2), 6, yy + 3.5);
  }

  // Grid X
  const xTicks = 5;
  for (let i = 0; i <= xTicks; i++) {
    const xv = xMin + (i / xTicks) * (xMax - xMin);
    const xx = pad.l + (i / xTicks) * pw;
    ctx.beginPath(); ctx.moveTo(xx, pad.t); ctx.lineTo(xx, H - pad.b); ctx.stroke();
    const mb = isLogX ? Math.pow(10, xv) : xv;
    const lbl = mb >= 1000 ? (mb/1024).toFixed(1) + "G" : Math.round(mb) + "M";
    ctx.fillText(lbl, xx - 12, H - 8);
  }

  // Draw faint raw curves when EMA > 0, then crisp smoothed curves
  for (const s of prepared) {
    if (s.sm.length < 2) continue;
    if (EMA_ALPHA > 0 && !s.noSmooth && s.clean.length >= 2) {
      ctx.save();
      ctx.strokeStyle = s.color;
      ctx.globalAlpha = 0.16;
      ctx.lineWidth = 1;
      ctx.beginPath();
      s.clean.forEach((p, idx) => {
        const x = px(p.x), y = py(p.y);
        if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.restore();
    }
    ctx.save();
    ctx.strokeStyle = s.color;
    ctx.lineWidth = s.width || 2;
    if (s.dashed) ctx.setLineDash([5, 4]);
    ctx.beginPath();
    s.sm.forEach((p, idx) => {
      const x = px(p.x), y = py(p.y);
      if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
    // End dot
    const last = s.sm[s.sm.length - 1];
    ctx.fillStyle = s.color;
    ctx.beginPath(); ctx.arc(px(last.x), py(last.y), 3, 0, Math.PI * 2); ctx.fill();
    ctx.restore();
  }

  // Hover handler
  canvas._chartMeta = { pad, pw, ph, xMin, xMax, yMin, yMax, isLogX, prepared, px, py };
  if (!canvas._bound) {
    canvas._bound = true;
    const tt = document.getElementById("tooltip");
    canvas.addEventListener("mousemove", (e) => {
      const m = canvas._chartMeta;
      if (!m) return;
      const r = canvas.getBoundingClientRect();
      const mx = e.clientX - r.left;
      if (mx < m.pad.l || mx > r.width - m.pad.r) { tt.style.display = "none"; return; }
      const frac = (mx - m.pad.l) / m.pw;
      const targetXv = m.xMin + frac * (m.xMax - m.xMin);
      const targetMB = m.isLogX ? Math.pow(10, targetXv) : targetXv;
      let rows = [];
      let refUtc = "";
      for (const s of m.prepared) {
        if (!s.sm.length) continue;
        let best = s.sm[0], bestD = Infinity;
        for (const p of s.sm) {
          const d = Math.abs((m.isLogX ? Math.log10(Math.max(1, p.x)) : p.x) - targetXv);
          if (d < bestD) { bestD = d; best = p; }
        }
        if (bestD < (m.xMax - m.xMin) * 0.12) {
          if (!refUtc && best.meta && best.meta.utc) refUtc = best.meta.utc;
          rows.push(`<div class="tt-row"><span style="color:${s.color}">■ ${s.label}</span><span>${best.y.toFixed(4)}</span></div>`);
        }
      }
      if (!rows.length) { tt.style.display = "none"; return; }
      tt.innerHTML = `<div class="tt-head">${fmtMB(targetMB)}${refUtc ? " · " + refUtc.slice(0,10) : ""}</div>` + rows.join("");
      tt.style.display = "block";
      tt.style.left = Math.min(window.innerWidth - 220, e.clientX + 14) + "px";
      tt.style.top = Math.max(10, e.clientY - 12) + "px";
    });
    canvas.addEventListener("mouseleave", () => { document.getElementById("tooltip").style.display = "none"; });
  }
}

function renderLegend(id, items) {
  document.getElementById(id).innerHTML = items.map(it =>
    `<span class="legend-item"><span class="legend-sw" style="background:${it.color}"></span>${it.label}</span>`
  ).join("");
}

function renderAll() {
  if (!STATE || !STATE.selected) return;
  const s = STATE.summary;
  const m = STATE.meta;
  const ev = s.latest_eval || {};

  // Header & live badge
  const badge = document.getElementById("liveBadge");
  badge.className = "pill" + (m.is_live ? " live" : "");
  document.getElementById("liveText").textContent = m.is_live ? "LIVE" : "SAVED";
  document.getElementById("runDesc").textContent = m.desc || "";

  // Selector
  const sel = document.getElementById("runSelect");
  if (sel.options.length !== STATE.leaderboard.length) {
    sel.innerHTML = STATE.leaderboard.map(r =>
      `<option value="${r.id}">${r.is_live ? "● " : ""}${r.short} (${fmtMB(r.tot_mb)})</option>`
    ).join("");
  }
  sel.value = STATE.selected;

  // Default overlays: Selected run + completed 60.8GB baseline
  if (!OVERLAY_INIT) {
    OVERLAY_INIT = true;
    VISIBLE_OVERLAYS.add(STATE.selected);
    if (STATE.overlays["altm64_d512_l4_radam_chronicle"]) {
      VISIBLE_OVERLAYS.add("altm64_d512_l4_radam_chronicle");
    }
  } else {
    VISIBLE_OVERLAYS.add(STATE.selected);
  }

  // Progress bar
  document.getElementById("utcNow").textContent = s.utc || "—";
  document.getElementById("progNums").textContent =
    `step ${Number(s.step||0).toLocaleString()} · ${fmtMB(s.tot_mb||0)} / 60.83 GB (${(s.pct||0).toFixed(2)}%)`;
  document.getElementById("progFill").style.width = `${(s.pct||0).toFixed(2)}%`;

  // KPIs
  document.getElementById("kCore4").textContent = fmt(ev.core4_bpb);
  const bc4 = s.best.core4;
  document.getElementById("kCore4Sub").innerHTML = bc4
    ? `best <span class="good">${fmt(bc4.val)}</span> @ ${fmtMB(bc4.tot_mb)}`
    : "best —";

  document.getElementById("kOod").textContent = fmt(ev.future_ood_bpb);
  const bood = s.best.future_ood;
  document.getElementById("kOodSub").innerHTML = bood
    ? `best <span class="hi">${fmt(bood.val)}</span> · Code ${fmt(ev.future_code_bpb,2)} / ML ${fmt(ev.future_ml_bpb,2)}`
    : "all probes retired";

  document.getElementById("kTrain").textContent = fmt(s.ema_bpb);
  document.getElementById("kTrainSub").textContent = `raw ${fmt(s.train_bpb)} · gnorm ${fmt(s.gnorm, 2)}`;

  document.getElementById("kSpeed").textContent = s.kbs ? `${s.kbs.toFixed(1)} KB/s` : "—";
  document.getElementById("kSpeedSub").textContent = s.eta_hours != null
    ? `~${s.eta_hours.toFixed(1)}h left (${(s.eta_hours/8).toFixed(1)} nights @ 8h)`
    : (s.pct >= 99.9 ? "100% Complete" : "Idle / Saved");

  document.getElementById("kPillarTop").textContent =
    `mm ${fmt(s.best.val_mm?.val,2)} · sql ${fmt(s.best.ood_sqlite?.val,2)}`;
  document.getElementById("kPillarSub").textContent =
    `zig ${fmt(s.best.ood_zig?.val,2)} · cls ${fmt(s.best.val_classics?.val,2)} · rs ${fmt(s.best.era_rust?.val,2)}`;

  // Overlay chips
  const bar = document.getElementById("overlayBar");
  bar.innerHTML = `<span class="lbl">Compare Runs:</span>` + STATE.leaderboard.map(r => {
    const on = VISIBLE_OVERLAYS.has(r.id);
    return `<span class="chip ${on ? "on" : ""}" style="--chip-c:${r.color}" data-rid="${r.id}">
      <span class="sw"></span>${r.short}
    </span>`;
  }).join("");
  bar.querySelectorAll(".chip").forEach(el => {
    el.onclick = () => {
      const rid = el.dataset.rid;
      if (VISIBLE_OVERLAYS.has(rid) && VISIBLE_OVERLAYS.size > 1) VISIBLE_OVERLAYS.delete(rid);
      else VISIBLE_OVERLAYS.add(rid);
      renderAll();
    };
  });

  // Chart 1: Core4 Comparison
  const c1Series = [];
  for (const r of STATE.leaderboard) {
    if (!VISIBLE_OVERLAYS.has(r.id)) continue;
    const ov = STATE.overlays[r.id];
    if (!ov || !ov.points.length) continue;
    c1Series.push({
      label: r.short,
      color: r.color,
      width: r.id === STATE.selected ? 2.5 : 1.7,
      dashed: r.id !== STATE.selected,
      pts: ov.points.map(p => ({ x: p.tot_mb, y: p.core4_bpb, meta: p })),
    });
  }
  renderLegend("c1Legend", c1Series);
  drawChart("chartCore4", c1Series);

  // Chart 2: 5-Pillar Breakdown
  const evs = STATE.evals || [];
  const c2Series = [
    { label: "mm (ML/Math)", color: "#38bdf8", pts: evs.map(r => ({ x: r.tot_mb, y: r.val_mm, meta: r })) },
    { label: "sqlite (C)",   color: "#34d399", pts: evs.map(r => ({ x: r.tot_mb, y: r.ood_sqlite, meta: r })) },
    { label: "zig",          color: "#f5b942", pts: evs.map(r => ({ x: r.tot_mb, y: r.ood_zig, meta: r })) },
    { label: "classics",     color: "#a78bfa", pts: evs.map(r => ({ x: r.tot_mb, y: r.val_classics, meta: r })) },
    { label: "rust",         color: "#fb7185", pts: evs.map(r => ({ x: r.tot_mb, y: r.era_rust, meta: r })) },
  ];
  renderLegend("c2Legend", c2Series);
  drawChart("chartPillars", c2Series);

  // Chart 3: Future-OOD
  const c3Series = [
    { label: "AllFuture", color: "#a78bfa", width: 2.3, pts: evs.map(r => ({ x: r.tot_mb, y: r.future_ood_bpb, meta: r })) },
    { label: "Code OOD",  color: "#38bdf8", pts: evs.map(r => ({ x: r.tot_mb, y: r.future_code_bpb, meta: r })) },
    { label: "ML OOD",    color: "#f5b942", pts: evs.map(r => ({ x: r.tot_mb, y: r.future_ml_bpb, meta: r })) },
    { label: "Near 5y",   color: "#34d399", dashed: true, pts: evs.map(r => ({ x: r.tot_mb, y: r.near_5yr_bpb, meta: r })) },
  ];
  renderLegend("c3Legend", c3Series);
  drawChart("chartOod", c3Series);

  const decNames = [["dec_70s","70s"],["dec_80s","80s"],["dec_90s","90s"],["dec_00s","00s"],["dec_10s","10s"],["dec_20s","20s"]];
  document.getElementById("decadePills").innerHTML = decNames.map(([k, lbl]) => {
    const v = ev[k];
    return `<span class="dec-pill">${lbl}: <strong>${v != null ? v.toFixed(2) : "done"}</strong></span>`;
  }).join("");

  // Chart 4: Train EMA & Grad Norm
  const trs = STATE.train || [];
  const c4Series = [
    { label: "Train EMA BPB", color: "#34d399", width: 2.2, pts: trs.map(r => ({ x: r.tot_mb, y: r.ema_bpb, meta: r })) },
    { label: "Grad Norm (clipped ≤12)", color: "#fb7185", width: 1.4, dashed: true, pts: trs.map(r => ({ x: r.tot_mb, y: r.gnorm != null ? Math.min(12, r.gnorm) : null, meta: r })) },
  ];
  renderLegend("c4Legend", c4Series);
  drawChart("chartTrain", c4Series);

  // Leaderboard table
  document.getElementById("lbBody").innerHTML = STATE.leaderboard.map(r => `
    <tr class="run-row ${r.id === STATE.selected ? "selected" : ""}" data-rid="${r.id}">
      <td class="name-col"><span style="color:${r.color};margin-right:6px;">●</span>${r.short}${r.is_live ? ' <span style="color:var(--green);font-size:10px;font-weight:700">LIVE</span>' : ''}</td>
      <td>${r.params}</td>
      <td class="name-col" style="color:var(--muted)">${r.opt}</td>
      <td>${fmtMB(r.tot_mb)} (${r.pct.toFixed(1)}%)</td>
      <td>${(r.utc||"—").slice(0,10)}</td>
      <td>${fmt(r.cur_core4)}</td>
      <td style="color:var(--green);font-weight:600">${fmt(r.best_core4)}</td>
      <td style="color:var(--violet)">${fmt(r.best_ood)}</td>
      <td>${fmt(r.best_mm,3)}</td>
      <td>${fmt(r.best_sqlite,3)}</td>
      <td>${r.kbs ? r.kbs.toFixed(0) + " KB/s" : "—"}</td>
    </tr>
  `).join("");
  document.querySelectorAll("tr.run-row").forEach(tr => {
    tr.onclick = () => { SELECTED_RUN = tr.dataset.rid; VISIBLE_OVERLAYS.add(SELECTED_RUN); poll(); };
  });

  // Live Log
  const lb = document.getElementById("logBox");
  const atBot = (lb.scrollTop + lb.clientHeight >= lb.scrollHeight - 24);
  lb.textContent = (STATE.tail || []).join("\n");
  if (atBot) lb.scrollTop = lb.scrollHeight;
}

async function poll() {
  try {
    const q = SELECTED_RUN ? `?run=${encodeURIComponent(SELECTED_RUN)}` : "";
    const resp = await fetch("/api/state" + q);
    if (!resp.ok) return;
    STATE = await resp.json();
    SELECTED_RUN = STATE.selected;
    renderAll();
  } catch (e) {}
}

document.getElementById("runSelect").onchange = (e) => {
  SELECTED_RUN = e.target.value;
  VISIBLE_OVERLAYS.add(SELECTED_RUN);
  poll();
};
document.getElementById("scaleSeg").querySelectorAll("button").forEach(b => {
  b.onclick = () => {
    document.getElementById("scaleSeg").querySelectorAll("button").forEach(x => x.classList.remove("active"));
    b.classList.add("active");
    X_SCALE = b.dataset.scale;
    renderAll();
  };
});
document.getElementById("emaSlider").oninput = (e) => {
  EMA_ALPHA = parseFloat(e.target.value);
  document.getElementById("emaVal").textContent = EMA_ALPHA.toFixed(2);
  renderAll();
};
document.querySelectorAll(".tab-btn").forEach(b => {
  b.onclick = () => {
    document.querySelectorAll(".tab-btn").forEach(x => x.classList.remove("active"));
    document.querySelectorAll(".tab-pane").forEach(x => x.classList.remove("active"));
    b.classList.add("active");
    document.getElementById("pane-" + b.dataset.tab).classList.add("active");
  };
});
window.addEventListener("resize", () => renderAll());
poll();
setInterval(poll, 3000);
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            self._send(200, HTML_PAGE.encode("utf-8"), "text/html; charset=utf-8")
            return
        if parsed.path == "/api/state":
            qs = parse_qs(parsed.query)
            run_id = qs.get("run", [None])[0]
            payload = json.dumps(build_api_state(run_id)).encode("utf-8")
            self._send(200, payload, "application/json; charset=utf-8")
            return
        self._send(404, b"Not Found", "text/plain")


def main():
    port = int(os.environ.get("PORT", "8788"))
    srv = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    print(f"[Observatory] Serving on http://0.0.0.0:{port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
