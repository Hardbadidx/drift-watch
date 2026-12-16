"""Render a check report as one self-contained HTML page (no internet needed)."""

from __future__ import annotations

import html
from datetime import datetime, timezone

STATUS_COLOURS = {"alert": ("#b42318", "#fef3f2"), "warn": ("#b54708", "#fffaeb"),
                  "ok": ("#067647", "#ecfdf3")}


def _bin_labels(spec):
    if spec["type"] == "categorical":
        return list(spec["categories"]) + ["(new)"]
    e = spec["edges"]
    labels = [f"≤{e[0]:g}"]
    labels += [f"{e[i]:g}–{e[i + 1]:g}" for i in range(len(e) - 1)]
    labels.append(f">{e[-1]:g}")
    return labels


def _bars_svg(ref, bat, labels, width=420, height=150):
    """Side-by-side bars: reference share (grey) vs batch share (blue)."""
    k = len(ref)
    if k == 0 or not bat:
        return ""
    top = max(max(ref), max(bat), 1e-9)
    pad_l, pad_b, pad_t = 6, 34, 8
    slot = (width - pad_l * 2) / k
    bw = max(2.0, slot * 0.36)
    plot_h = height - pad_b - pad_t
    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" '
             f'aria-label="reference vs batch shares">']
    for i in range(k):
        x0 = pad_l + i * slot + slot * 0.12
        for j, (val, col) in enumerate(((ref[i], "#98a2b3"), (bat[i], "#2e6bd8"))):
            h = plot_h * val / top
            parts.append(f'<rect x="{x0 + j * bw:.1f}" y="{pad_t + plot_h - h:.1f}" width="{bw - 1:.1f}" '
                         f'height="{h:.1f}" fill="{col}" rx="1.5"><title>{html.escape(labels[i])}: '
                         f'{"reference" if j == 0 else "batch"} {val:.1%}</title></rect>')
        if k <= 6 or i % 2 == 0:
            lab = labels[i] if len(labels[i]) <= 11 else labels[i][:10] + "…"
            parts.append(f'<text x="{x0 + bw:.1f}" y="{height - pad_b + 14}" font-size="9.5" '
                         f'text-anchor="middle" fill="#475467">{html.escape(lab)}</text>')
    parts.append(f'<line x1="{pad_l}" x2="{width - pad_l}" y1="{pad_t + plot_h}" y2="{pad_t + plot_h}" stroke="#d0d5dd"/>')
    parts.append("</svg>")
    return "".join(parts)


def _fmt_pct(v):
    return "–" if v is None else f"{v:.1%}"


def _fmt(v, nd=3):
    return "–" if v is None else f"{v:.{nd}f}"


def render_html(report, profile, title="Drift Watch report", batch_name="batch"):
    cols = report["columns"]
    n_alert = sum(1 for c in cols.values() if c["status"] == "alert")
    n_warn = sum(1 for c in cols.values() if c["status"] == "warn")
    fg, bg = STATUS_COLOURS["alert" if n_alert else "ok"]
    headline = (f"{n_alert} column(s) need attention" if n_alert else "No drift or data-quality alerts")
    rows, cards = [], []
    order = sorted(cols.items(), key=lambda kv: {"alert": 0, "warn": 1, "ok": 2}[kv[1]["status"]])
    for name, c in order:
        s = c["stats"]
        f, b = STATUS_COLOURS[c["status"]]
        badge = f'<span class="badge" style="color:{f};background:{b}">{c["status"].upper()}</span>'
        if c["type"] == "numeric":
            detail = (f'PSI {_fmt(s.get("psi"))} · KS D {_fmt(s.get("ks_d"))} · '
                      f'out of usual range {_fmt_pct(s.get("out_of_range_share"))}')
        else:
            detail = f'PSI {_fmt(s.get("psi"))} · unseen values {_fmt_pct(s.get("new_share"))}'
        reasons = "<br>".join(html.escape(r) for r in c["reasons"]) or '<span class="muted">–</span>'
        rows.append(f"<tr><td><b>{html.escape(name)}</b><div class='muted'>{c['type']}</div></td>"
                    f"<td>{badge}</td><td>{_fmt_pct(s.get('missing_rate'))}"
                    f"<div class='muted'>ref {_fmt_pct(s.get('missing_ref'))}</div></td>"
                    f"<td>{detail}</td><td>{reasons}</td></tr>")
        spec = profile["columns"].get(name)
        if spec and s.get("batch_shares"):
            svg = _bars_svg(spec["ref_shares"] + ([0.0] if spec["type"] == "categorical" else []),
                            s["batch_shares"], _bin_labels(spec))
            cards.append(f'<div class="card"><div class="cardhead"><b>{html.escape(name)}</b>{badge}</div>{svg}</div>')
    extra = ""
    if report.get("extra_columns"):
        extra = (f'<p class="muted">Columns in the batch but not in the reference (not checked): '
                 f'{html.escape(", ".join(report["extra_columns"]))}</p>')
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
body{{font-family:system-ui,-apple-system,"Segoe UI",Roboto,Arial,sans-serif;margin:0;background:#f8fafc;color:#101828;line-height:1.45}}
main{{max-width:1080px;margin:0 auto;padding:28px 20px 48px}}
h1{{font-size:24px;margin:0 0 4px}} .muted{{color:#667085;font-size:12.5px}}
.banner{{border-radius:12px;padding:14px 18px;margin:18px 0;font-weight:600;color:{fg};background:{bg};border:1px solid {fg}33}}
table{{width:100%;border-collapse:collapse;background:#fff;border:1px solid #eaecf0;border-radius:12px;overflow:hidden;font-size:14px}}
th,td{{text-align:left;padding:10px 12px;border-bottom:1px solid #eaecf0;vertical-align:top}} th{{background:#f2f4f7;font-size:12.5px;color:#475467}}
.badge{{font-size:11.5px;font-weight:700;padding:2px 8px;border-radius:999px;white-space:nowrap}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:14px;margin-top:22px}}
.card{{background:#fff;border:1px solid #eaecf0;border-radius:12px;padding:12px}}
.cardhead{{display:flex;justify-content:space-between;align-items:center;margin-bottom:6px}}
.legend span{{display:inline-block;width:10px;height:10px;border-radius:2px;margin:0 5px 0 12px;vertical-align:middle}}
.wrap{{overflow-x:auto}}
</style></head><body><main>
<h1>{html.escape(title)}</h1>
<div class="muted">{html.escape(batch_name)} · {report['n_rows']:,} rows checked against a reference of {profile['n_rows']:,} rows · {stamp}</div>
<div class="banner">{headline}{f' · {n_warn} warning(s)' if n_warn else ''}</div>
{extra}
<div class="wrap"><table><thead><tr><th>Column</th><th>Status</th><th>Missing</th><th>Drift statistics</th><th>Why</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></div>
<p class="legend muted">Shares per bin:<span style="background:#98a2b3"></span>reference<span style="background:#2e6bd8"></span>this batch</p>
<div class="grid">{''.join(cards)}</div>
<p class="muted" style="margin-top:28px">PSI = Population Stability Index (0 means identical shares). KS D = largest gap between the two cumulative distributions. Generated by Drift Watch.</p>
</main></body></html>
"""
