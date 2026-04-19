"""
report_generator.py — HTML Session Report

Reads the events CSV produced by EventLogger and generates a self-contained
HTML file with:
  • Session summary statistics
  • Per-lane traffic table
  • Per-class breakdown table
  • Charts: hourly flow, event-type distribution, speed histogram
  • Raw events table (last 200 rows, searchable)

The HTML file embeds Chart.js from CDN and requires no additional assets —
one file, open in any browser.
"""

from __future__ import annotations

import csv
import json
import os
from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Optional
import config


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────

def _load_events(csv_path: str) -> List[Dict]:
    if not os.path.exists(csv_path):
        return []
    with open(csv_path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def _compute_stats(events: List[Dict], lane_mgr, tracker) -> Dict:
    crossings    = [e for e in events if e['event_type'] == 'CROSSING']
    lane_changes = [e for e in events if e['event_type'] == 'LANE_CHANGE']
    wrong_ways   = [e for e in events if e['event_type'] == 'WRONG_WAY']
    speeders     = [e for e in events if e['event_type'] == 'SPEEDING']

    # Flow per direction
    up_count   = sum(1 for e in crossings if e['direction'] == 'up')
    down_count = sum(1 for e in crossings if e['direction'] == 'down')

    # Per class
    by_class: Dict[str, Dict] = defaultdict(lambda: {'up': 0, 'down': 0})
    for e in crossings:
        by_class[e['label']][e['direction']] += 1

    # Per lane
    by_lane: Dict[str, Dict] = defaultdict(lambda: {'up': 0, 'down': 0,
                                                      'changes': 0, 'wrong': 0,
                                                      'speeding': 0})
    for e in crossings:
        by_lane[e['lane_id']][e['direction']] += 1
    for e in lane_changes:
        by_lane[e['lane_id']]['changes'] += 1
    for e in wrong_ways:
        by_lane[e['lane_id']]['wrong'] += 1
    for e in speeders:
        by_lane[e['lane_id']]['speeding'] += 1

    # Timestamps
    times = [e['timestamp'] for e in events if e.get('timestamp')]
    start_time = times[0]  if times else 'n/a'
    end_time   = times[-1] if times else 'n/a'

    # Frame-bucketed flow for line chart
    bucket_size = 100
    flow_buckets: Dict[int, Dict] = defaultdict(lambda: {'up': 0, 'down': 0})
    for e in crossings:
        try:
            bucket = int(e['frame']) // bucket_size
            flow_buckets[bucket][e['direction']] += 1
        except (ValueError, KeyError):
            pass

    # Speed samples — prefer CSV data, fall back to live tracker state
    csv_speeds = []
    for e in speeders:
        try:
            s = float(e.get('speed_kmh', 0))
            if s > 0:
                csv_speeds.append(s)
        except (ValueError, TypeError):
            pass
    if not csv_speeds:
        csv_speeds = [t.speed_kmh for t in tracker.tracks if t.speed_kmh > 1.0]

    return {
        'total_crossings': len(crossings),
        'up_count':        up_count,
        'down_count':      down_count,
        'lane_changes':    len(lane_changes),
        'wrong_ways':      len(wrong_ways),
        'speeding_events': len(speeders),
        'by_class':        dict(by_class),
        'by_lane':         dict(by_lane),
        'start_time':      start_time,
        'end_time':        end_time,
        'flow_buckets':    dict(flow_buckets),
        'bucket_size':     bucket_size,
        'speed_samples':   csv_speeds,
        'lane_directions': {
            str(lane.id + 1): lane.direction or 'undecided'
            for lane in lane_mgr.lanes
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# HTML template
# ─────────────────────────────────────────────────────────────────────────────

_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Vehicle Detection — Session Report</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<style>
  :root {{
    --bg:     #0e1117;
    --panel:  #161b22;
    --border: #30363d;
    --text:   #e6edf3;
    --muted:  #8b949e;
    --up:     #e879f9;
    --down:   #22d3ee;
    --warn:   #f97316;
    --danger: #ef4444;
    --accent: #3b82f6;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ background: var(--bg); color: var(--text); font-family: 'Segoe UI', system-ui, sans-serif; padding: 24px; }}
  h1 {{ font-size: 1.6rem; margin-bottom: 4px; color: #fff; }}
  .subtitle {{ color: var(--muted); font-size: 0.85rem; margin-bottom: 24px; }}
  h2 {{ font-size: 1.05rem; color: var(--muted); text-transform: uppercase;
       letter-spacing: .08em; margin: 28px 0 12px; border-bottom: 1px solid var(--border); padding-bottom: 6px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; }}
  .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 8px;
           padding: 16px 20px; }}
  .card .val {{ font-size: 2rem; font-weight: 700; }}
  .card .lbl {{ font-size: 0.78rem; color: var(--muted); margin-top: 2px; }}
  .card.up   .val {{ color: var(--up);   }}
  .card.down .val {{ color: var(--down); }}
  .card.warn .val {{ color: var(--warn); }}
  .card.danger .val {{ color: var(--danger); }}
  .charts {{ display: grid; grid-template-columns: 2fr 1fr; gap: 16px; }}
  .chart-box {{ background: var(--panel); border: 1px solid var(--border);
                border-radius: 8px; padding: 16px; }}
  .chart-box.full {{ grid-column: 1 / -1; }}
  canvas {{ max-height: 240px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.82rem; }}
  th {{ background: #1c2330; color: var(--muted); text-align: left;
       padding: 8px 12px; font-weight: 600; border-bottom: 2px solid var(--border); }}
  td {{ padding: 7px 12px; border-bottom: 1px solid var(--border); }}
  tr:hover td {{ background: #1a2030; }}
  .tag {{ display: inline-block; padding: 1px 7px; border-radius: 12px;
          font-size: 0.73rem; font-weight: 600; }}
  .tag.up     {{ background:#4a004a; color: var(--up); }}
  .tag.down   {{ background:#003333; color: var(--down); }}
  .tag.lc     {{ background:#1a2f00; color:#86efac; }}
  .tag.ww     {{ background:#3b0000; color: var(--danger); }}
  .tag.ok     {{ background:#001a2f; color: var(--accent); }}
  input[type=search] {{ background: var(--panel); border:1px solid var(--border);
    color: var(--text); padding: 6px 10px; border-radius: 6px; font-size: 0.82rem;
    margin-bottom: 8px; width: 260px; }}
  @media(max-width:700px) {{ .charts{{ grid-template-columns:1fr; }} }}
</style>
</head>
<body>

<h1>&#128662; Vehicle Detection — Session Report</h1>
<p class="subtitle">Generated {generated} &nbsp;|&nbsp; Session: {start_time} → {end_time}</p>

<h2>Summary</h2>
<div class="grid">
  <div class="card"><div class="val">{total_crossings}</div><div class="lbl">Total Crossings</div></div>
  <div class="card up"><div class="val">{up_count}</div><div class="lbl">Going ↑ (Up)</div></div>
  <div class="card down"><div class="val">{down_count}</div><div class="lbl">Back ↓ (Down)</div></div>
  <div class="card warn"><div class="val">{lane_changes}</div><div class="lbl">Lane Changes</div></div>
  <div class="card danger"><div class="val">{wrong_ways}</div><div class="lbl">Wrong-Way Alerts</div></div>
  <div class="card danger"><div class="val">{speeding_events}</div><div class="lbl">Speeding Alerts</div></div>
</div>

<h2>Traffic Flow</h2>
<div class="charts">
  <div class="chart-box">
    <canvas id="flowChart"></canvas>
  </div>
  <div class="chart-box">
    <canvas id="classChart"></canvas>
  </div>
  <div class="chart-box full">
    <canvas id="speedChart"></canvas>
  </div>
</div>

<h2>By Lane</h2>
<table>
  <thead><tr><th>Lane</th><th>Direction</th><th>Going ↑</th><th>Back ↓</th><th>Lane Changes</th><th>Wrong-Way</th><th>Speeding</th></tr></thead>
  <tbody>{lane_rows}</tbody>
</table>

<h2>By Vehicle Class</h2>
<table>
  <thead><tr><th>Class</th><th>Going ↑</th><th>Back ↓</th><th>Total</th></tr></thead>
  <tbody>{class_rows}</tbody>
</table>

<h2>Event Log <small style="font-size:.75rem;color:var(--muted)">(last 200)</small></h2>
<input type="search" id="evSearch" placeholder="Search events…" oninput="filterEvents(this.value)">
<table id="evTable">
  <thead><tr><th>Time</th><th>Frame</th><th>Type</th><th>Track</th><th>Label</th><th>Lane</th><th>Dir</th><th>Detail</th></tr></thead>
  <tbody id="evBody">{event_rows}</tbody>
</table>

<script>
const flowLabels = {flow_labels};
const flowUp     = {flow_up};
const flowDown   = {flow_down};
new Chart(document.getElementById('flowChart'), {{
  type: 'line',
  data: {{
    labels: flowLabels,
    datasets: [
      {{ label: 'Going ↑', data: flowUp,   borderColor:'#e879f9', backgroundColor:'rgba(232,121,249,.15)', tension:.4, fill:true }},
      {{ label: 'Back ↓',  data: flowDown, borderColor:'#22d3ee', backgroundColor:'rgba(34,211,238,.12)',  tension:.4, fill:true }}
    ]
  }},
  options: {{
    responsive:true,
    plugins:{{ legend:{{ labels:{{ color:'#e6edf3' }} }}, title:{{ display:true, text:'Vehicle Flow per {bucket_size}-Frame Window', color:'#8b949e' }} }},
    scales:{{ x:{{ ticks:{{ color:'#8b949e' }}, grid:{{ color:'#21262d' }} }}, y:{{ ticks:{{ color:'#8b949e' }}, grid:{{ color:'#21262d' }} }} }}
  }}
}});

const classLabels = {class_labels};
const classUp     = {class_up};
const classDown   = {class_down};
new Chart(document.getElementById('classChart'), {{
  type: 'bar',
  data: {{
    labels: classLabels,
    datasets: [
      {{ label: '↑', data: classUp,   backgroundColor:'rgba(232,121,249,.75)' }},
      {{ label: '↓', data: classDown, backgroundColor:'rgba(34,211,238,.65)' }}
    ]
  }},
  options: {{
    responsive:true,
    plugins:{{ legend:{{ labels:{{ color:'#e6edf3' }} }}, title:{{ display:true, text:'Vehicles by Class', color:'#8b949e' }} }},
    scales:{{ x:{{ ticks:{{ color:'#8b949e' }}, grid:{{ color:'#21262d' }} }}, y:{{ ticks:{{ color:'#8b949e' }}, grid:{{ color:'#21262d' }} }} }}
  }}
}});

const speedData = {speed_data};
const speedBins = {speed_bins};
const speedCounts = {speed_counts};
new Chart(document.getElementById('speedChart'), {{
  type: 'bar',
  data: {{
    labels: speedBins,
    datasets: [{{ label: 'Vehicles', data: speedCounts, backgroundColor:'rgba(59,130,246,.7)', borderColor:'#3b82f6', borderWidth:1 }}]
  }},
  options: {{
    responsive:true,
    plugins:{{ legend:{{ labels:{{ color:'#e6edf3' }} }},
      title:{{ display:true, text:'Speed Distribution (km/h)', color:'#8b949e' }},
      annotation: speedData.limit ? {{
        annotations: {{ line1: {{ type:'line', xMin: speedData.limit, xMax: speedData.limit, borderColor:'#ef4444', borderWidth:2, label:{{ content:'Limit', enabled:true }} }} }}
      }} : {{}}
    }},
    scales:{{ x:{{ ticks:{{ color:'#8b949e' }}, grid:{{ color:'#21262d' }} }}, y:{{ ticks:{{ color:'#8b949e' }}, grid:{{ color:'#21262d' }} }} }}
  }}
}});

function filterEvents(q) {{
  const rows = document.querySelectorAll('#evBody tr');
  q = q.toLowerCase();
  rows.forEach(r => r.style.display = r.textContent.toLowerCase().includes(q) ? '' : 'none');
}}
</script>
</body>
</html>"""


# ─────────────────────────────────────────────────────────────────────────────
# Speed histogram helper
# ─────────────────────────────────────────────────────────────────────────────

def _speed_histogram(samples: List[float], bin_size: int = 10):
    if not samples:
        return [], []
    max_s  = max(samples)
    n_bins = int(max_s // bin_size) + 2
    bins   = [f"{i * bin_size}-{(i + 1) * bin_size}" for i in range(n_bins)]
    counts = [0] * n_bins
    for s in samples:
        idx = min(int(s // bin_size), n_bins - 1)
        counts[idx] += 1
    return bins, counts


# ─────────────────────────────────────────────────────────────────────────────
# Public entry point
# ─────────────────────────────────────────────────────────────────────────────

def generate(lane_mgr, tracker) -> Optional[str]:
    """
    Build and save the HTML report. Returns the output path, or None if
    REPORT_ENABLED is False or there are no events to report.
    """
    if not getattr(config, 'REPORT_ENABLED', True):
        return None

    csv_path  = getattr(config, 'LOG_FILE',      './output/events.csv')
    out_path  = getattr(config, 'REPORT_OUTPUT', './output/report.html')
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)

    events = _load_events(csv_path)
    stats  = _compute_stats(events, lane_mgr, tracker)

    # ── Lane rows ─────────────────────────────────────────────────────────────
    lane_rows = ""
    all_lanes = sorted(set(
        list(stats['by_lane'].keys()) +
        [str(lane.id + 1) for lane in lane_mgr.lanes]
    ))
    for lid in all_lanes:
        d  = stats['by_lane'].get(lid, {'up': 0, 'down': 0, 'changes': 0, 'wrong': 0})
        ld = stats['lane_directions'].get(lid, 'undecided')
        dir_tag = (f'<span class="tag up">GOING ↑</span>' if ld == 'up' else
                   f'<span class="tag down">BACK ↓</span>'  if ld == 'down' else
                   f'<span class="tag ok">{ld}</span>')
        ww_cell = (f'<span class="tag ww">{d["wrong"]}</span>'
                   if d["wrong"] > 0 else str(d["wrong"]))
        sp_cell = (f'<span class="tag ww">{d["speeding"]}</span>'
                   if d.get("speeding", 0) > 0 else str(d.get("speeding", 0)))
        lane_rows += (f'<tr><td>Lane {lid}</td><td>{dir_tag}</td>'
                      f'<td>{d["up"]}</td><td>{d["down"]}</td>'
                      f'<td>{d["changes"]}</td><td>{ww_cell}</td>'
                      f'<td>{sp_cell}</td></tr>\n')

    # ── Class rows ────────────────────────────────────────────────────────────
    class_rows = ""
    for label, dirs in sorted(stats['by_class'].items()):
        total = dirs['up'] + dirs['down']
        class_rows += (f'<tr><td>{label}</td><td>{dirs["up"]}</td>'
                       f'<td>{dirs["down"]}</td><td><strong>{total}</strong></td></tr>\n')

    # ── Event rows (last 200) ─────────────────────────────────────────────────
    type_tag = {
        'CROSSING':    '<span class="tag ok">CROSSING</span>',
        'LANE_CHANGE': '<span class="tag lc">LANE CHANGE</span>',
        'WRONG_WAY':   '<span class="tag ww">WRONG WAY</span>',
    }
    event_rows = ""
    for e in events[-200:]:
        tt = type_tag.get(e.get('event_type', ''),
                          f'<span class="tag ok">{e.get("event_type","")}</span>')
        event_rows += (
            f'<tr>'
            f'<td style="font-size:.75rem;color:var(--muted)">{e.get("timestamp","")}</td>'
            f'<td>{e.get("frame","")}</td>'
            f'<td>{tt}</td>'
            f'<td>#{e.get("track_id","")}</td>'
            f'<td>{e.get("label","")}</td>'
            f'<td>{e.get("lane_id","")}</td>'
            f'<td>{e.get("direction","")}</td>'
            f'<td style="color:var(--muted)">{e.get("detail","")}</td>'
            f'</tr>\n'
        )

    # ── Chart data ────────────────────────────────────────────────────────────
    buckets   = sorted(stats['flow_buckets'].keys())
    bsz       = stats['bucket_size']
    flow_labels = json.dumps([f"{b * bsz}" for b in buckets])
    flow_up     = json.dumps([stats['flow_buckets'][b]['up']   for b in buckets])
    flow_down   = json.dumps([stats['flow_buckets'][b]['down'] for b in buckets])

    class_keys = sorted(stats['by_class'].keys())
    class_labels = json.dumps(class_keys)
    class_up     = json.dumps([stats['by_class'][k]['up']   for k in class_keys])
    class_down   = json.dumps([stats['by_class'][k]['down'] for k in class_keys])

    speed_bins, speed_counts = _speed_histogram(stats['speed_samples'])
    speed_limit = getattr(config, 'SPEED_LIMIT_KMPH', 60)
    speed_data  = json.dumps({'limit': speed_limit,
                              'samples': len(stats['speed_samples'])})

    # ── Render ────────────────────────────────────────────────────────────────
    html = _HTML.format(
        generated        = datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        start_time       = stats['start_time'],
        end_time         = stats['end_time'],
        total_crossings  = stats['total_crossings'],
        up_count         = stats['up_count'],
        down_count       = stats['down_count'],
        lane_changes     = stats['lane_changes'],
        wrong_ways       = stats['wrong_ways'],
        speeding_events  = stats['speeding_events'],
        lane_rows        = lane_rows,
        class_rows       = class_rows,
        event_rows       = event_rows,
        flow_labels      = flow_labels,
        flow_up          = flow_up,
        flow_down        = flow_down,
        bucket_size      = bsz,
        class_labels     = class_labels,
        class_up         = class_up,
        class_down       = class_down,
        speed_data       = speed_data,
        speed_bins       = json.dumps(speed_bins),
        speed_counts     = json.dumps(speed_counts),
    )

    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(html)

    print(f"[Report] Saved to: {out_path}")
    return out_path
