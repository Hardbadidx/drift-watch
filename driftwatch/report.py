"""Self-contained HTML report for one checked batch (no external files)."""
from __future__ import annotations

import html
from datetime import datetime, timezone

REASON_TEXT = {
    "drift": "Distribution changed",
    "missing": "More missing values",
    "range": "Values out of range",
    "new_category": "New category values",
    "column_missing": "Column missing",
}

CSS = """
body{font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;margin:0;background:#f7f8fa;color:#1d2430}
main{max-width:1040px;margin:0 auto;padding:28px 20px 48px}
h1{font-size:24px;margin:0 0 4px} .sub{color:#5b6574;margin:0 0 20px;font-size:14px}
.status{display:flex;gap:14px;flex-wrap:wrap;margin:0 0 22px}
.card{background:#fff;border:1px solid #e3e6eb;border-radius:10px;padding:12px 16px;min-width:140px}
.card b{display:block;font-size:22px} .card span{font-size:12px;color:#5b6574;text-transform:uppercase;letter-spacing:.04em}
.ok b{color:#1f7a4d} .alert b{color:#b42318}
table{width:100%;border-collapse:collapse;background:#fff;border:1px solid #e3e6eb;border-radius:10px;overflow:hidden;font-size:14px}
th,td{padding:10px 12px;border-bottom:1px solid #eef0f3;text-align:left;vertical-align:top}
th{background:#f1f3f6;font-size:12px;text-transform:uppercase;letter-spacing:.04em;color:#47505e}
tr.bad td:first-child{border-left:4px solid #d92d20} tr.good td:first-child{border-left:4px solid #32a46b}
.badge{display:inline-block;padding:2px 8px;border-radius:999px;font-size:12px;margin:0 4px 4px 0;background:#fde8e7;color:#9a1c13}
.badge.okb{background:#e3f4ea;color:#1f6b44}
.num{font-variant-numeric:tabular-nums;white-space:nowrap}
.muted{color:#6b7482;font-size:12px}
.legend{font-size:12px;color:#5b6574;margin:10px 0 0}
.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin:0 4px 0 10px;vertical-align:middle}
footer{margin-top:22px;font-size:12px;color:#6b7482}
@media (max-width:700px){th:nth-child(4),td:nth-child(4){display:none}}
"""


def _bars(ref, cur, width=180, height=46) -> str:
    """Tiny paired bar chart: reference (grey) vs batch (blue) share per bin."""
    k = len(ref)
    if k == 0:
        return ""
    top = max(max(ref), max(cur), 1e-9)
    slot = width / k
    bw = max(1.5, slot / 2 - 1)
    parts = [f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="reference vs batch shares">']
    for i, (r, c) in enumerate(zip(ref, cur)):
        x = i * slot
        hr = r / top * (height - 2)
        hc = c / top * (height - 2)
        parts.append(f'<rect x="{x:.1f}" y="{height - hr:.1f}" width="{bw:.1f}" height="{hr:.1f}" fill="#b8c0cc"/>')
        parts.append(f'<rect x="{x + bw + 1:.1f}" y="{height - hc:.1f}" width="{bw:.1f}" height="{hc:.1f}" fill="#2f6fde"/>')
    parts.append("</svg>")
    return "".join(parts)


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def render_html(result: dict, title: str = "Drift Watch report", reference_name: str = "reference",
                batch_name: str = "batch") -> str:
    stats = result["stats"]
    alerts = result["alerts"]
    cols = stats["columns"]
    n_alert = len(alerts)
    rows = []
    for name, s in cols.items():
        reasons = alerts.get(name, [])
        badges = "".join(f'<span class="badge">{html.escape(REASON_TEXT.get(r, r))}</span>' for r in reasons) \
            or '<span class="badge okb">OK</span>'
        if s.get("column_missing"):
            rows.append(f'<tr class="bad"><td><b>{html.escape(name)}</b><div class="muted">{s["type"]}</div></td>'
                        f'<td>{badges}</td><td>Column not found in the batch</td><td></td></tr>')
            continue
        detail = [f'PSI <span class="num">{s["psi"]:.3f}</span>']
        if s["type"] == "numeric":
            p = s["ks_p"]
            detail.append(f'KS D <span class="num">{s["ks_d"]:.3f}</span>, p <span class="num">{"&lt;0.0001" if p < 1e-4 else f"{p:.4f}"}</span>')
            detail.append(f'mean <span class="num">{s["ref_mean"]:.2f} &rarr; {s["mean"]:.2f}</span>')
            detail.append(f'out of range / unreadable <span class="num">{_pct(s["invalid_share"])}</span>')
        else:
            detail.append(f'new values <span class="num">{_pct(s["new_share"])}</span>'
                          + (f' ({html.escape(", ".join(s["new_values"]))})' if s["new_values"] else ""))
        detail.append(f'missing <span class="num">{_pct(s["ref_missing_rate"])} &rarr; {_pct(s["missing_rate"])}</span>')
        rows.append(
            f'<tr class="{"bad" if reasons else "good"}"><td><b>{html.escape(name)}</b><div class="muted">{s["type"]}</div></td>'
            f'<td>{badges}</td><td>{"<br>".join(detail)}</td><td>{_bars(s["ref_shares"], s["cur_shares"])}</td></tr>')
    extra = stats.get("extra_columns") or []
    status_cls = "alert" if result["status"] == "ALERT" else "ok"
    when = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title><style>{CSS}</style></head>
<body><main>
<h1>{html.escape(title)}</h1>
<p class="sub">{html.escape(batch_name)} checked against {html.escape(reference_name)} &middot; {when}</p>
<div class="status">
 <div class="card {status_cls}"><span>Status</span><b>{result["status"]}</b></div>
 <div class="card"><span>Columns with alerts</span><b>{n_alert} / {len(cols)}</b></div>
 <div class="card"><span>Rows in batch</span><b>{stats["n_rows"]:,}</b></div>
 <div class="card"><span>Extra columns</span><b>{len(extra)}</b></div>
</div>
<table><thead><tr><th>Column</th><th>Verdict</th><th>Evidence</th><th>Reference vs batch</th></tr></thead>
<tbody>{"".join(rows)}</tbody></table>
<p class="legend">Bars: share of rows per bin (numeric, 10 reference quantile bins) or per category. <i style="background:#b8c0cc"></i>reference <i style="background:#2f6fde"></i>this batch</p>
<footer>Drift Watch &middot; PSI = Population Stability Index, KS = two-sample Kolmogorov-Smirnov test. Thresholds were tuned on synthetic dev batches; check them against your own data.</footer>
</main></body></html>
"""
