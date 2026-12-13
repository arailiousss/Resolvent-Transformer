#!/usr/bin/env python3
"""
Resolvent Transformer — Live Read-Only Chronological Training Web Observatory.
Zero GPU / VRAM touch; incrementally tails checkpoints/*/eval_history.jsonl,
chronicle_log.jsonl, and service_stdout.log on port 8788.
"""

import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
CKPT_ROOT = os.path.join(PROJECT_DIR, "checkpoints")
TOTAL_CORPUS_MB = 60827.36

RUN_META = {
    "v6_d256_l4_1state_chronicle": {
        "short": "D=256 L=4 (1-State)",
        "desc": "0.85M params · 1,024 neurons · 4 KiB L.h",
        "color": "#34d399",
        "order": 0,
    },
    "v6_d256_l2_1state_chronicle": {
        "short": "D=256 L=2 (1-State Floor)",
        "desc": "0.46M params · 512 neurons · 2 KiB L.h",
        "color": "#38bdf8",
        "order": 1,
    },
    "v6_d512_l2_1state_chronicle": {
        "short": "D=512 L=2 (1-State)",
        "desc": "1.70M params · 1,024 neurons · 4 KiB L.h",
        "color": "#f5b942",
        "order": 2,
    },
    "v6_d512_l4_1state_chronicle": {
        "short": "D=512 L=4 (lr=1e-3)",
        "desc": "3.28M params · 2,048 neurons · lr=1e-3",
        "color": "#fb7185",
        "order": 3,
    },
    "v6_d512_l2_lr5e4_chronicle": {
        "short": "D=512 L=2 (lr=5e-4)",
        "desc": "1.70M params · 1,024 neurons · lr=5e-4",
        "color": "#fde047",
        "order": 4,
    },
    "v6_d512_l4_lr5e4_chronicle": {
        "short": "D=512 L=4 (lr=5e-4)",
        "desc": "3.28M params · 2,048 neurons · lr=5e-4",
        "color": "#a3e635",
        "order": 5,
    },
    "v6_d512_l8_chronicle": {
        "short": "D=512 L=8 (84-Chan)",
        "desc": "6.43M params · 4,096 neurons · 84-Chan",
        "color": "#a78bfa",
        "order": 6,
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


def read_tail_lines(path: str, max_bytes: int = 49152) -> list[str]:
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
    return lines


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
                "color": "#fb7185",
                "order": 10,
            },
        )
        out.append(
            {
                "id": name,
                "short": meta["short"],
                "desc": meta["desc"],
                "color": meta["color"],
                "order": meta["order"],
                "is_live": (now - mtime) < 30.0,
                "mtime": mtime,
            }
        )
    out.sort(key=lambda x: (0 if x["is_live"] else 1, x["order"], x["id"]))
    return out


def downsample_rows(rows: list[dict], max_pts: int = 1200, key: str | None = None) -> list[dict]:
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

    # Gather lightweight overlay trajectories (`step`, `tot_mb`, `utc`, `core4_bpb`, `future_ood_bpb`) for ALL runs:
    overlays = {}
    all_evals_by_run = {}
    for rm in runs:
        rid = rm["id"]
        ev_rows = CACHE.get_rows(os.path.join(CKPT_ROOT, rid, "eval_history.jsonl"), is_eval=True)
        all_evals_by_run[rid] = ev_rows
        overlays[rid] = {
            "short": rm["short"],
            "desc": rm["desc"],
            "color": rm["color"],
            "is_live": rm["is_live"],
            "best_core4": best_of(ev_rows, "core4_bpb"),
            "points": [
                {
                    "step": r["step"],
                    "tot_mb": r.get("tot_mb", 0.0),
                    "utc": r.get("utc", ""),
                    "core4_bpb": r.get("core4_bpb"),
                    "future_ood_bpb": r.get("future_ood_bpb"),
                    "ood_zig": r.get("ood_zig"),
                    "ood_sqlite": r.get("ood_sqlite"),
                    "val_mm": r.get("val_mm"),
                    "val_classics": r.get("val_classics"),
                    "era_rust": r.get("era_rust"),
                }
                for r in downsample_rows(ev_rows, 4000, "core4_bpb")
            ],
        }

    sel_dir = os.path.join(CKPT_ROOT, selected_run)
    evals = all_evals_by_run.get(selected_run, [])
    train_rows = CACHE.get_rows(os.path.join(sel_dir, "chronicle_log.jsonl"), is_eval=False)
    log_tail = read_tail_lines(os.path.join(sel_dir, "service_stdout.log"), 32768)[-30:]

    last_train = train_rows[-1] if train_rows else {}
    last_eval = evals[-1] if evals else {}

    tot_mb = last_train.get("tot_mb", last_eval.get("tot_mb", 0.0))
    kbs = last_train.get("kbs", 0.0)
    rem_mb = max(0.0, TOTAL_CORPUS_MB - tot_mb)
    eta_sec = (rem_mb * 1000.0 / kbs) if kbs > 1.0 else None

    # Apples-to-apples comparison at the exact same step against `D=256 L=4` (or `D=256 L=2` when viewing `D=256 L=4`):
    ref_id = (
        "v6_d256_l2_1state_chronicle"
        if selected_run == "v6_d256_l4_1state_chronicle"
        else "v6_d256_l4_1state_chronicle"
    )
    if ref_id not in all_evals_by_run:
        ref_id = "v6_d256_l2_1state_chronicle"
    same_step_cmp = None
    if selected_run != ref_id and ref_id in all_evals_by_run and last_eval:
        target_step = last_eval.get("step", -1)
        ref_map = {r["step"]: r for r in all_evals_by_run[ref_id]}
        ref_row = ref_map.get(target_step)
        if ref_row:
            same_step_cmp = {
                "ref_short": RUN_META[ref_id]["short"],
                "step": target_step,
                "tot_mb": last_eval.get("tot_mb", 0.0),
                "utc": last_eval.get("utc", ""),
                "cur": {k: last_eval.get(k) for k in ("core4_bpb", "future_ood_bpb", "val_mm", "val_classics", "ood_zig", "ood_sqlite", "era_rust")},
                "ref": {k: ref_row.get(k) for k in ("core4_bpb", "future_ood_bpb", "val_mm", "val_classics", "ood_zig", "ood_sqlite", "era_rust")},
            }

    records = {
        k: best_of(evals, k)
        for k in (
            "core4_bpb",
            "future_ood_bpb",
            "near_5yr_bpb",
            "val_mm",
            "val_classics",
            "ood_zig",
            "ood_sqlite",
            "era_rust",
        )
    }

    sel_meta = next((r for r in runs if r["id"] == selected_run), runs[0])
    return {
        "runs": runs,
        "selected": selected_run,
        "selected_meta": sel_meta,
        "total_corpus_mb": TOTAL_CORPUS_MB,
        "live": {
            "step": last_train.get("step", last_eval.get("step", 0)),
            "utc": last_train.get("utc", last_eval.get("utc", "birth")),
            "tot_mb": tot_mb,
            "pct": round(100.0 * tot_mb / TOTAL_CORPUS_MB, 3),
            "train_bpb": last_train.get("train_bpb"),
            "ema_bpb": last_train.get("ema_bpb"),
            "gnorm": last_train.get("gnorm"),
            "kbs": kbs,
            "mbs": round(kbs / 1000.0, 2),
            "gb_hr": round((kbs / 1e6) * 3600.0, 2),
            "eta_sec": eta_sec,
            "eval_step": last_eval.get("step", 0),
            "core4_bpb": last_eval.get("core4_bpb"),
            "future_ood_bpb": last_eval.get("future_ood_bpb"),
            "future_active": last_eval.get("future_active", 0),
            "future_retired": last_eval.get("future_retired", 0),
            "near_5yr_bpb": last_eval.get("near_5yr_bpb"),
        },
        "same_step_cmp": same_step_cmp,
        "records": records,
        "overlays": overlays,
        "evals": downsample_rows(evals, 4000, "core4_bpb"),
        "train_curve": downsample_rows(train_rows, 1200, "ema_bpb"),
        "train_recent": train_rows[-240:],
        "log_tail": log_tail,
    }


INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Resolvent Transformer — Live Trajectory Observatory</title>
<style>
  :root {
    --bg: #070a10;
    --panel: #0d131f;
    --panel-2: #121a2a;
    --border: #1e2b45;
    --text: #e7eef8;
    --muted: #8a9bb8;
    --gold: #f5b942;
    --cyan: #38bdf8;
    --emerald: #34d399;
    --rose: #fb7185;
    --violet: #a78bfa;
    --amber: #fb923c;
    --lime: #a3e635;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    background: radial-gradient(circle at 15% 0%, #101a30 0%, var(--bg) 58%);
    color: var(--text);
    line-height: 1.4;
  }
  header {
    position: sticky; top: 0; z-index: 30;
    background: rgba(7, 10, 16, 0.92);
    backdrop-filter: blur(10px);
    border-bottom: 1px solid var(--border);
    padding: 11px 20px;
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
  }
  .brand { display: flex; align-items: center; gap: 10px; }
  .pulse-dot {
    width: 10px; height: 10px; border-radius: 50%;
    background: var(--emerald); box-shadow: 0 0 10px var(--emerald);
    animation: pulse 1.6s infinite;
  }
  .pulse-dot.idle { background: var(--cyan); box-shadow: none; animation: none; }
  @keyframes pulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.4; transform: scale(0.82); }
  }
  .brand h1 { font-size: 15px; font-weight: 700; margin: 0; }
  .brand .sub { font-size: 12px; color: var(--muted); }
  .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 7px; }
  .btn-group {
    display: inline-flex; background: var(--panel);
    border: 1px solid var(--border); border-radius: 7px; overflow: hidden;
  }
  button {
    background: transparent; color: var(--muted); border: none;
    padding: 5px 10px; font-size: 12px; font-weight: 600; cursor: pointer;
    transition: background 0.14s, color 0.14s;
  }
  button:hover { color: var(--text); background: rgba(255,255,255,0.05); }
  button.active { background: #1e3050; color: #fff; }
  .live-badge {
    display: inline-block; width: 6px; height: 6px; border-radius: 50%;
    background: var(--emerald); margin-right: 5px; vertical-align: middle;
  }
  main {
    max-width: 1660px; margin: 0 auto; padding: 15px 20px 36px;
    display: flex; flex-direction: column; gap: 14px;
  }
  .prog-bar-wrap {
    background: var(--panel); border: 1px solid var(--border); border-radius: 9px;
    padding: 8px 14px; display: flex; align-items: center; gap: 14px;
  }
  .prog-track {
    flex: 1; height: 8px; background: #090e17; border-radius: 99px; overflow: hidden;
    border: 1px solid rgba(255,255,255,0.06);
  }
  .prog-fill {
    height: 100%; width: 0%;
    background: linear-gradient(90deg, var(--cyan), var(--emerald));
    transition: width 0.35s ease;
  }
  .prog-txt { font-size: 12px; color: var(--muted); font-variant-numeric: tabular-nums; white-space: nowrap; }
  .kpi-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 10px;
  }
  .kpi {
    background: linear-gradient(180deg, var(--panel-2), var(--panel));
    border: 1px solid var(--border); border-radius: 10px; padding: 10px 13px;
  }
  .kpi .lbl { font-size: 11px; text-transform: uppercase; letter-spacing: 0.55px; color: var(--muted); }
  .kpi .val { font-size: 19px; font-weight: 700; margin-top: 2px; font-variant-numeric: tabular-nums; }
  .kpi .hint { font-size: 11px; color: var(--muted); margin-top: 2px; font-variant-numeric: tabular-nums; }
  .good { color: var(--emerald); }
  .bad { color: var(--rose); }
  .chart-grid {
    display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px;
  }
  @media (max-width: 1120px) { .chart-grid { grid-template-columns: 1fr; } }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 11px;
    padding: 13px 15px; display: flex; flex-direction: column; gap: 8px; position: relative;
  }
  .card-head { display: flex; flex-wrap: wrap; align-items: baseline; justify-content: space-between; gap: 8px; }
  .card-title { font-size: 13.5px; font-weight: 700; }
  .card-sub { font-size: 11.5px; color: var(--muted); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  .legend { display: flex; flex-wrap: wrap; gap: 6px; }
  .leg-pill {
    display: inline-flex; align-items: center; gap: 5px;
    font-size: 11px; padding: 2px 7px; border-radius: 99px;
    background: rgba(255,255,255,0.04); border: 1px solid rgba(255,255,255,0.08);
    cursor: pointer; user-select: none; font-variant-numeric: tabular-nums;
  }
  .leg-pill.off { opacity: 0.3; text-decoration: line-through; }
  .swatch { width: 8px; height: 8px; border-radius: 50%; }
  .canvas-wrap { position: relative; width: 100%; height: 295px; }
  canvas { width: 100%; height: 100%; display: block; cursor: crosshair; }
  .tooltip {
    position: absolute; pointer-events: none;
    background: rgba(8, 12, 20, 0.96); border: 1px solid #324870;
    border-radius: 8px; padding: 8px 10px; font-size: 11.5px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    color: var(--text); box-shadow: 0 8px 24px rgba(0,0,0,0.55);
    z-index: 20; display: none; white-space: nowrap;
  }
  .bottom-grid {
    display: grid; grid-template-columns: 1.05fr 1.25fr; gap: 14px;
  }
  @media (max-width: 1120px) { .bottom-grid { grid-template-columns: 1fr; } }
  table { width: 100%; border-collapse: collapse; font-size: 12px; font-variant-numeric: tabular-nums; }
  th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid rgba(255,255,255,0.06); }
  th { color: var(--muted); font-weight: 600; font-size: 11px; text-transform: uppercase; }
  pre.logbox {
    margin: 0; background: #06090f; border: 1px solid var(--border); border-radius: 8px;
    padding: 10px 12px; font-size: 11px; line-height: 1.45;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    color: #c8d6eb; max-height: 330px; overflow-y: auto; white-space: pre-wrap; word-break: break-all;
  }
</style>
</head>
<body>
<header>
  <div class="brand">
    <div id="pulseDot" class="pulse-dot"></div>
    <div>
      <h1>Resolvent Transformer — Live Trajectory Observatory</h1>
      <div id="brandSub" class="sub">1 Indivisible L.h · B=1 Unified Chronological Stream · Pure Zig sm_120a</div>
    </div>
  </div>
  <div class="controls">
    <div id="runTabs" class="btn-group"></div>
    <div class="btn-group">
      <button id="xGb" class="active" onclick="setXMode('gb')">X: Ingested GB</button>
      <button id="xStep" onclick="setXMode('step')">X: Step</button>
    </div>
    <div class="btn-group">
      <button id="smBoth" class="active" onclick="setSmooth('both')">Raw + Trend</button>
      <button id="smRaw" onclick="setSmooth('raw')">Raw Only</button>
      <button id="smMed" onclick="setSmooth('med')">Trend (Med-15)</button>
    </div>
    <div class="btn-group">
      <button id="zoomBtn" class="active" onclick="toggleSkipBirth()">Zoom (&lt; 5.5 BPB)</button>
      <button id="rangeAll" class="active" onclick="setRange(0)">Full</button>
      <button id="range200" onclick="setRange(200)">Last 200 Evals</button>
      <button id="range60" onclick="setRange(60)">Last 60 Evals</button>
    </div>
    <div class="btn-group">
      <button id="liveBtn" class="active" onclick="toggleLive()">Live (2s)</button>
    </div>
  </div>
</header>

<main>
  <div class="prog-bar-wrap">
    <div class="prog-txt" id="progLeft">0.000 / 60.827 GB (0.00%)</div>
    <div class="prog-track"><div class="prog-fill" id="progFill"></div></div>
    <div class="prog-txt" id="progRight">ETA: --</div>
  </div>

  <div class="kpi-grid" id="kpiGrid"></div>

  <div class="chart-grid">
    <div class="card">
      <div class="card-head">
        <div class="card-title">1. Scale &amp; Depth Head-to-Head Overlay (Core4 Held-Out BPB)</div>
        <div class="card-sub" id="subChart1">Lower is better · Exact same chronological byte</div>
      </div>
      <div class="legend" id="leg1"></div>
      <div class="canvas-wrap"><canvas id="cv1"></canvas><div class="tooltip" id="tt1"></div></div>
    </div>

    <div class="card">
      <div class="card-head">
        <div class="card-title">2. Held-Out 5-Pillar Trajectory (Zero-Leakage Forked L.h)</div>
        <div class="card-sub" id="subChart2">Core4 = mean(mm, classics, zig, sqlite)</div>
      </div>
      <div class="legend" id="leg2"></div>
      <div class="canvas-wrap"><canvas id="cv2"></canvas><div class="tooltip" id="tt2"></div></div>
    </div>

    <div class="card">
      <div class="card-head">
        <div class="card-title">3. Receding-Horizon Future-OOD &amp; Decades (1970s → 2020s)</div>
        <div class="card-sub" id="subChart3">60 strictly-future probes · Decades retire as u_cur passes</div>
      </div>
      <div class="legend" id="leg3"></div>
      <div class="canvas-wrap"><canvas id="cv3"></canvas><div class="tooltip" id="tt3"></div></div>
    </div>

    <div class="card">
      <div class="card-head">
        <div class="card-title">4. Live Stream Training BPB &amp; EMA (Chronological Pipe)</div>
        <div class="card-sub" id="subChart4">Per-step Softmax Cross-Entropy</div>
      </div>
      <div class="legend" id="leg4"></div>
      <div class="canvas-wrap"><canvas id="cv4"></canvas><div class="tooltip" id="tt4"></div></div>
    </div>
  </div>

  <div class="bottom-grid">
    <div class="card">
      <div class="card-head">
        <div class="card-title">Same-Byte Head-to-Head Delta &amp; All-Time Records</div>
        <div class="card-sub" id="cmpSub"></div>
      </div>
      <table id="recTable"></table>
    </div>
    <div class="card">
      <div class="card-head">
        <div class="card-title">Live Trainer Telemetry Tail (service_stdout.log)</div>
        <div class="card-sub" id="logSub"></div>
      </div>
      <pre class="logbox" id="logBox">Loading...</pre>
    </div>
  </div>
</main>

<script>
let STATE = null;
let selectedRun = null;
let xMode = "gb";
let smoothMode = "both";
let skipBirth = true;
let tailCount = 0;
let liveOn = true;
const hiddenSeries = {};

function setSmooth(m) {
  smoothMode = m;
  document.getElementById("smBoth").classList.toggle("active", m === "both");
  document.getElementById("smRaw").classList.toggle("active", m === "raw");
  document.getElementById("smMed").classList.toggle("active", m === "med");
  renderAll();
}

function rollingMedianPts(pts, win) {
  const half = Math.floor(win / 2);
  return pts.map((p, idx) => {
    if (p.y == null || !isFinite(p.y)) return p;
    const vals = [];
    const lo = Math.max(0, idx - half);
    const hi = Math.min(pts.length - 1, idx + half);
    for (let j = lo; j <= hi; j++) {
      const yj = pts[j].y;
      if (yj != null && isFinite(yj)) vals.push(yj);
    }
    if (!vals.length) return p;
    vals.sort((a, b) => a - b);
    const mid = Math.floor(vals.length / 2);
    const med = (vals.length % 2 === 1) ? vals[mid] : 0.5 * (vals[mid - 1] + vals[mid]);
    return { ...p, y: med, rawY: p.y };
  });
}

function fmtEta(sec) {
  if (sec == null || !isFinite(sec)) return "done / idle";
  if (sec <= 1) return "complete";
  const h = Math.floor(sec / 3600);
  const m = Math.floor((sec % 3600) / 60);
  const s = Math.floor(sec % 60);
  return h > 0 ? `${h}h ${m}m ${s}s` : `${m}m ${s}s`;
}

function fmtBpb(v) {
  return (v == null || !isFinite(v)) ? "—" : Number(v).toFixed(4);
}

function setXMode(m) {
  xMode = m;
  document.getElementById("xGb").classList.toggle("active", m === "gb");
  document.getElementById("xStep").classList.toggle("active", m === "step");
  renderAll();
}

function toggleSkipBirth() {
  skipBirth = !skipBirth;
  document.getElementById("zoomBtn").classList.toggle("active", skipBirth);
  renderAll();
}

function setRange(n) {
  tailCount = n;
  document.getElementById("rangeAll").classList.toggle("active", n === 0);
  document.getElementById("range200").classList.toggle("active", n === 200);
  document.getElementById("range60").classList.toggle("active", n === 60);
  renderAll();
}

function toggleLive() {
  liveOn = !liveOn;
  const b = document.getElementById("liveBtn");
  b.classList.toggle("active", liveOn);
  b.textContent = liveOn ? "Live (2s)" : "Paused";
}

function selectRun(rid) {
  selectedRun = rid;
  fetchState();
}

async function fetchState() {
  try {
    const q = selectedRun ? `?run=${encodeURIComponent(selectedRun)}` : "";
    const res = await fetch(`/api/state${q}`, { cache: "no-store" });
    if (!res.ok) return;
    STATE = await res.json();
    selectedRun = STATE.selected;
    renderAll();
  } catch (e) {}
}

function renderRunTabs() {
  const wrap = document.getElementById("runTabs");
  wrap.innerHTML = "";
  for (const r of (STATE.runs || [])) {
    const btn = document.createElement("button");
    btn.className = r.id === STATE.selected ? "active" : "";
    btn.innerHTML = (r.is_live ? `<span class="live-badge"></span>` : "") + r.short;
    btn.onclick = () => selectRun(r.id);
    wrap.appendChild(btn);
  }
}

function renderKpis() {
  const lv = STATE.live || {};
  const meta = STATE.selected_meta || {};
  const rec = STATE.records || {};
  const cmp = STATE.same_step_cmp;

  document.getElementById("pulseDot").className = "pulse-dot" + (meta.is_live ? "" : " idle");
  document.getElementById("brandSub").textContent = `${meta.short || ""} — ${meta.desc || ""} · 1 Indivisible L.h · B=1 Stream`;

  const totGb = (lv.tot_mb || 0) / 1000.0;
  const maxGb = (STATE.total_corpus_mb || 60827.36) / 1000.0;
  document.getElementById("progLeft").textContent = `${totGb.toFixed(3)} / ${maxGb.toFixed(3)} GB (${(lv.pct || 0).toFixed(2)}%)`;
  document.getElementById("progFill").style.width = `${Math.min(100, lv.pct || 0)}%`;
  document.getElementById("progRight").textContent = meta.is_live ? `ETA: ${fmtEta(lv.eta_sec)}` : `Status: Archived / Complete`;

  let deltaHtml = "";
  if (cmp && cmp.cur.core4_bpb != null && cmp.ref.core4_bpb != null) {
    const d = cmp.cur.core4_bpb - cmp.ref.core4_bpb;
    const cls = d <= 0 ? "good" : "bad";
    deltaHtml = `<span class="${cls}">${d <= 0 ? "" : "+"}${d.toFixed(4)} vs ${cmp.ref_short.split(" (")[0]} @ ${(cmp.tot_mb/1000).toFixed(2)}GB</span>`;
  } else if (rec.core4_bpb) {
    deltaHtml = `Best: ${rec.core4_bpb.val.toFixed(4)} @ ${(rec.core4_bpb.tot_mb/1000).toFixed(2)}GB`;
  }

  const bestC4 = rec.core4_bpb ? `${rec.core4_bpb.val.toFixed(4)}` : "—";
  const bestC4Hint = rec.core4_bpb ? `@ step ${rec.core4_bpb.step.toLocaleString()} (${rec.core4_bpb.utc})` : "—";

  const cards = [
    { lbl: "Chronicle Clock (UTC)", val: lv.utc || "birth", hint: `Step ${(lv.step || 0).toLocaleString()}` },
    { lbl: "Silicon Throughput", val: `${(lv.mbs || 0).toFixed(2)} MB/s`, hint: `${(lv.kbs || 0).toFixed(1)} KB/s · ${(lv.gb_hr || 0).toFixed(2)} GB/hr` },
    { lbl: "Live Core4 Held-Out", val: `${fmtBpb(lv.core4_bpb)} BPB`, hint: deltaHtml || `Eval step ${(lv.eval_step || 0).toLocaleString()}` },
    { lbl: "Best Core4 Held-Out", val: `${bestC4} BPB`, hint: bestC4Hint },
    { lbl: "Future-OOD (60-Probe)", val: lv.future_ood_bpb != null ? `${fmtBpb(lv.future_ood_bpb)} BPB` : "All Retired", hint: `${lv.future_active || 0}/60 active · Near5y=${fmtBpb(lv.near_5yr_bpb)}` },
    { lbl: "Live Stream Train EMA", val: `${fmtBpb(lv.ema_bpb)} BPB`, hint: `Step=${fmtBpb(lv.train_bpb)} · gnorm=${lv.gnorm != null ? lv.gnorm.toFixed(3) : "—"}` },
  ];

  const grid = document.getElementById("kpiGrid");
  grid.innerHTML = cards.map(c => `
    <div class="kpi">
      <div class="lbl">${c.lbl}</div>
      <div class="val">${c.val}</div>
      <div class="hint">${c.hint}</div>
    </div>
  `).join("");
}

function renderTableAndLog() {
  const rec = STATE.records || {};
  const cmp = STATE.same_step_cmp;
  const tbl = document.getElementById("recTable");
  const metrics = [
    ["core4_bpb", "Core4 Mean (Primary)"],
    ["future_ood_bpb", "All-Future OOD (60p)"],
    ["ood_zig", "OOD Zig Source"],
    ["ood_sqlite", "OOD SQLite C"],
    ["val_mm", "Held-Out Metamath"],
    ["val_classics", "Held-Out Classics"],
    ["era_rust", "Era-Locked Rust"],
  ];

  if (cmp) {
    document.getElementById("cmpSub").textContent = `@ step ${cmp.step.toLocaleString()} (${(cmp.tot_mb/1000).toFixed(3)} GB · ${cmp.utc})`;
    let rowsHtml = `<thead><tr><th>Metric</th><th>Current</th><th>${cmp.ref_short}</th><th>Same-Byte Δ</th><th>Run Best</th></tr></thead><tbody>`;
    for (const [k, label] of metrics) {
      const cv = cmp.cur[k];
      const rv = cmp.ref[k];
      const bv = rec[k];
      let dStr = "—";
      if (cv != null && rv != null) {
        const d = cv - rv;
        const cls = d <= 0 ? "good" : "bad";
        dStr = `<span class="${cls}">${d <= 0 ? "" : "+"}${d.toFixed(4)}</span>`;
      }
      rowsHtml += `<tr>
        <td>${label}</td>
        <td><b>${fmtBpb(cv)}</b></td>
        <td>${fmtBpb(rv)}</td>
        <td>${dStr}</td>
        <td>${bv ? `${bv.val.toFixed(4)} <span style="color:var(--muted)">(${(bv.tot_mb/1000).toFixed(1)}G)</span>` : "—"}</td>
      </tr>`;
    }
    rowsHtml += `</tbody>`;
    tbl.innerHTML = rowsHtml;
  } else {
    document.getElementById("cmpSub").textContent = "All-time lows across this run";
    let rowsHtml = `<thead><tr><th>Metric</th><th>Best BPB</th><th>Step</th><th>Ingested GB</th><th>UTC Era</th></tr></thead><tbody>`;
    for (const [k, label] of metrics) {
      const bv = rec[k];
      rowsHtml += `<tr>
        <td>${label}</td>
        <td><b>${bv ? bv.val.toFixed(4) : "—"}</b></td>
        <td>${bv ? bv.step.toLocaleString() : "—"}</td>
        <td>${bv ? (bv.tot_mb / 1000).toFixed(3) + " GB" : "—"}</td>
        <td>${bv ? bv.utc : "—"}</td>
      </tr>`;
    }
    rowsHtml += `</tbody>`;
    tbl.innerHTML = rowsHtml;
  }

  const lb = document.getElementById("logBox");
  const atBottom = (lb.scrollHeight - lb.scrollTop - lb.clientHeight) < 40;
  lb.textContent = (STATE.log_tail || []).join("\n");
  if (atBottom) lb.scrollTop = lb.scrollHeight;
  document.getElementById("logSub").textContent = `${STATE.selected}/service_stdout.log`;
}

const CHART_HIT = {};

function drawChart(canvasId, ttId, legId, seriesList, yMaxCap) {
  const cv = document.getElementById(canvasId);
  const leg = document.getElementById(legId);
  const dpr = window.devicePixelRatio || 1;
  const rect = cv.parentElement.getBoundingClientRect();
  cv.width = Math.max(300, Math.floor(rect.width * dpr));
  cv.height = Math.max(180, Math.floor(rect.height * dpr));
  const ctx = cv.getContext("2d");
  ctx.scale(dpr, dpr);
  const W = rect.width, H = rect.height;
  ctx.clearRect(0, 0, W, H);

  leg.innerHTML = "";
  seriesList.forEach(s => {
    const key = `${canvasId}:${s.id}`;
    const pill = document.createElement("div");
    pill.className = "leg-pill" + (hiddenSeries[key] ? " off" : "");
    const lastPt = [...s.pts].reverse().find(p => p.y != null && isFinite(p.y));
    const lastTxt = lastPt ? ` ${lastPt.y.toFixed(3)}` : "";
    pill.innerHTML = `<span class="swatch" style="background:${s.color}"></span><span>${s.label}${lastTxt}</span>`;
    pill.onclick = () => { hiddenSeries[key] = !hiddenSeries[key]; renderAll(); };
    leg.appendChild(pill);
  });

  const active = seriesList.filter(s => !hiddenSeries[`${canvasId}:${s.id}`]);
  let xMin = Infinity, xMax = -Infinity, yMin = Infinity, yMax = -Infinity;
  for (const s of active) {
    for (const p of s.pts) {
      if (p.y == null || !isFinite(p.y)) continue;
      if (skipBirth && yMaxCap && p.y > yMaxCap) continue;
      if (p.x < xMin) xMin = p.x;
      if (p.x > xMax) xMax = p.x;
      if (p.y < yMin) yMin = p.y;
      if (p.y > yMax) yMax = p.y;
    }
  }
  if (!isFinite(xMin) || !isFinite(yMin)) {
    ctx.fillStyle = "#8a9bb8";
    ctx.font = "12px sans-serif";
    ctx.fillText("Waiting for trajectory points...", 24, H / 2);
    return;
  }
  if (xMax <= xMin) xMax = xMin + 1;
  const yPad = Math.max(0.05, (yMax - yMin) * 0.08);
  yMin = Math.max(0, yMin - yPad);
  yMax = yMax + yPad;

  const padL = 46, padR = 14, padT = 10, padB = 24;
  const pw = W - padL - padR, ph = H - padT - padB;
  const xToPx = x => padL + ((x - xMin) / (xMax - xMin)) * pw;
  const yToPy = y => padT + (1 - (y - yMin) / (yMax - yMin)) * ph;

  ctx.strokeStyle = "rgba(255,255,255,0.06)";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#8a9bb8";
  ctx.font = "10.5px ui-monospace, monospace";
  for (let i = 0; i <= 4; i++) {
    const yv = yMin + (yMax - yMin) * (i / 4);
    const py = yToPy(yv);
    ctx.beginPath(); ctx.moveTo(padL, py); ctx.lineTo(W - padR, py); ctx.stroke();
    ctx.fillText(yv.toFixed(2), 4, py + 3);
  }
  for (let i = 0; i <= 5; i++) {
    const xv = xMin + (xMax - xMin) * (i / 5);
    const px = xToPx(xv);
    ctx.beginPath(); ctx.moveTo(px, padT); ctx.lineTo(px, H - padB); ctx.stroke();
    const lbl = xMode === "gb" ? `${xv.toFixed(1)}G` : `${Math.round(xv / 1000)}k`;
    ctx.fillText(lbl, px - 14, H - 7);
  }

  for (const s of active) {
    const drawPts = (pts, alpha, width, dashed) => {
      ctx.save();
      ctx.strokeStyle = s.color;
      ctx.globalAlpha = alpha;
      ctx.lineWidth = width;
      if (dashed) ctx.setLineDash([5, 4]);
      ctx.beginPath();
      let pen = false;
      for (const p of pts) {
        if (p.y == null || !isFinite(p.y) || (skipBirth && yMaxCap && p.y > yMaxCap)) {
          pen = false;
          continue;
        }
        const px = xToPx(p.x), py = yToPy(p.y);
        if (!pen) { ctx.moveTo(px, py); pen = true; }
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.restore();
    };
    if (s.noSmooth || smoothMode === "raw" || s.pts.length < 5) {
      drawPts(s.pts, 1.0, s.width || 1.8, s.dashed);
    } else if (smoothMode === "med") {
      drawPts(rollingMedianPts(s.pts, 15), 1.0, s.width || 2.0, s.dashed);
    } else {
      drawPts(s.pts, 0.24, 1.0, false);
      drawPts(rollingMedianPts(s.pts, 15), 1.0, s.width || 2.1, s.dashed);
    }
  }

  CHART_HIT[canvasId] = { active, xMin, xMax, yMin, yMax, padL, padR, padT, padB, W, H, ttId, yMaxCap };
}

function bindHover(canvasId) {
  const cv = document.getElementById(canvasId);
  cv.addEventListener("mousemove", e => {
    const h = CHART_HIT[canvasId];
    if (!h) return;
    const tt = document.getElementById(h.ttId);
    const rect = cv.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const pw = h.W - h.padL - h.padR;
    if (mx < h.padL || mx > h.W - h.padR) { tt.style.display = "none"; return; }
    const targetX = h.xMin + ((mx - h.padL) / pw) * (h.xMax - h.xMin);

    let refPt = null;
    const lines = [];
    for (const s of h.active) {
      let best = null, bestD = Infinity;
      for (const p of s.pts) {
        if (p.y == null || !isFinite(p.y)) continue;
        if (skipBirth && h.yMaxCap && p.y > h.yMaxCap) continue;
        const d = Math.abs(p.x - targetX);
        if (d < bestD) { bestD = d; best = p; }
      }
      if (best) {
        if (!refPt) refPt = best;
        lines.push(`<span style="color:${s.color}">●</span> ${s.label}: <b>${best.y.toFixed(4)}</b>`);
      }
    }
    if (!refPt) { tt.style.display = "none"; return; }
    const hdr = `Step ${(refPt.step || 0).toLocaleString()} · ${((refPt.mb || 0)/1000).toFixed(3)} GB · ${refPt.utc || ""}`;
    tt.innerHTML = `<div style="color:#8a9bb8;margin-bottom:4px">${hdr}</div>` + lines.join("<br/>");
    tt.style.display = "block";
    const tx = Math.min(h.W - tt.offsetWidth - 10, Math.max(8, mx + 14));
    tt.style.left = `${tx}px`;
    tt.style.top = `16px`;
  });
  cv.addEventListener("mouseleave", () => {
    const h = CHART_HIT[canvasId];
    if (h) document.getElementById(h.ttId).style.display = "none";
  });
}

function sliceTail(arr) {
  if (!tailCount || arr.length <= tailCount) return arr;
  return arr.slice(arr.length - tailCount);
}

function xVal(r) {
  return xMode === "gb" ? (r.tot_mb || 0) / 1000.0 : (r.step || 0);
}

function renderCharts() {
  const evals = sliceTail(STATE.evals || []);
  const maxXSelected = evals.length ? xVal(evals[evals.length - 1]) : Infinity;

  // Chart 1: Multi-Run Scale & Depth Overlay
  const ovSeries = [];
  const ov = STATE.overlays || {};
  for (const r of (STATE.runs || [])) {
    const o = ov[r.id];
    if (!o) continue;
    let pts = o.points.map(p => ({ x: xVal(p), y: p.core4_bpb, step: p.step, mb: p.tot_mb, utc: p.utc }));
    if (tailCount > 0 && r.id !== STATE.selected) {
      pts = pts.filter(p => p.x <= maxXSelected * 1.15);
    }
    ovSeries.push({
      id: r.id + "_c4",
      label: `${o.short} Core4`,
      color: o.color,
      dashed: r.id !== STATE.selected,
      width: r.id === STATE.selected ? 2.4 : 1.6,
      pts,
    });
  }
  drawChart("cv1", "tt1", "leg1", ovSeries, 5.6);

  // Chart 2: 5-Pillar Trajectory
  const p2Defs = [
    ["core4_bpb", "Core4 Mean", "#f5b942", 2.5],
    ["ood_zig", "OOD Zig", "#34d399", 1.5],
    ["ood_sqlite", "OOD SQLite", "#38bdf8", 1.5],
    ["val_mm", "Metamath", "#a78bfa", 1.5],
    ["val_classics", "Classics", "#fb923c", 1.5],
    ["era_rust", "Era Rust", "#fb7185", 1.5],
  ];
  const s2 = p2Defs.map(([k, lbl, col, w]) => ({
    id: k, label: lbl, color: col, width: w,
    pts: evals.map(r => ({ x: xVal(r), y: r[k], step: r.step, mb: r.tot_mb, utc: r.utc })),
  }));
  drawChart("cv2", "tt2", "leg2", s2, 5.6);

  // Chart 3: Receding-Horizon Future-OOD & Decades
  const p3Defs = [
    ["future_ood_bpb", "All-Future", "#f5b942", 2.4],
    ["near_5yr_bpb", "Near 5yr", "#34d399", 1.9],
    ["dec_70s", "70s", "#94a3b8", 1.3],
    ["dec_80s", "80s", "#38bdf8", 1.3],
    ["dec_90s", "90s", "#a78bfa", 1.3],
    ["dec_00s", "00s", "#fb923c", 1.3],
    ["dec_10s", "10s", "#fb7185", 1.3],
    ["dec_20s", "20s", "#a3e635", 1.5],
  ];
  const s3 = p3Defs.map(([k, lbl, col, w]) => ({
    id: k, label: lbl, color: col, width: w,
    pts: evals.map(r => ({ x: xVal(r), y: r[k], step: r.step, mb: r.tot_mb, utc: r.utc })),
  }));
  drawChart("cv3", "tt3", "leg3", s3, 6.2);

  // Chart 4: Live Training BPB & EMA
  const trSrc = tailCount > 0 ? (STATE.train_recent || []) : (STATE.train_curve || []);
  const s4 = [
    {
      id: "ema_bpb", label: "Train EMA BPB", color: "#34d399", width: 2.2,
      pts: trSrc.map(r => ({ x: xVal(r), y: r.ema_bpb, step: r.step, mb: r.tot_mb, utc: r.utc })),
    },
    {
      id: "train_bpb", label: "Step Train BPB", color: "rgba(56, 189, 248, 0.50)", width: 1.1,
      pts: trSrc.map(r => ({ x: xVal(r), y: r.train_bpb, step: r.step, mb: r.tot_mb, utc: r.utc })),
    },
  ];
  drawChart("cv4", "tt4", "leg4", s4, 5.6);
}

function renderAll() {
  if (!STATE || !STATE.runs || !STATE.runs.length) return;
  renderRunTabs();
  renderKpis();
  renderTableAndLog();
  renderCharts();
}

["cv1", "cv2", "cv3", "cv4"].forEach(bindHover);
window.addEventListener("resize", () => renderAll());
fetchState();
setInterval(() => { if (liveOn) fetchState(); }, 2000);
</script>
</body>
</html>
"""


class ObservatoryHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            body = INDEX_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        elif parsed.path == "/api/state":
            qs = parse_qs(parsed.query)
            rk = (qs.get("run") or [None])[0]
            payload = json.dumps(build_api_state(rk)).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)
        else:
            self.send_response(404)
            self.end_headers()


def main() -> None:
    host = os.environ.get("RT_WEB_HOST", "0.0.0.0")
    port = int(os.environ.get("RT_WEB_PORT", "8788"))
    srv = ThreadingHTTPServer((host, port), ObservatoryHandler)
    print(f"[Resolvent Observatory] Listening on http://{host}:{port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
