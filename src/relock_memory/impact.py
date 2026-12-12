"""Read-only outcome comparisons for currently deployed rewrites."""

from __future__ import annotations

from html import escape
from typing import Any

from ._util import now, ts

LABELS = {"worse": "Higher", "better": "Lower", "unchanged": "Unchanged", "insufficient": "Insufficient data"}


def _counts(ok: int, failed: int) -> dict[str, Any]:
    n = ok + failed
    return {"confirmations": ok, "failures": failed, "samples": n, "failure_rate": failed / n if n else None}


def summarize(rows: list[dict[str, Any]], min_samples: int) -> dict[str, Any]:
    counts = dict.fromkeys(LABELS, 0)
    comparisons = []
    for r in rows:
        before = _counts(r["before_ok"], r["before_fail"])
        after = _counts(r["after_ok"], r["after_fail"])
        status = "insufficient"
        if min(before["samples"], after["samples"]) >= min_samples:
            change = after["failure_rate"] - before["failure_rate"]
            status = "worse" if change > 0 else "better" if change < 0 else "unchanged"
        counts[status] += 1
        comparisons.append({"item": r["key"] or r["item_id"], "item_id": r["item_id"],
                            "version": r["version"], "parent_version": r["parent_version"],
                            "rewritten_at": ts(r["created_at"]), "before": before, "after": after, "status": status})
    comparisons.sort(key=lambda row: row["status"] != "worse")
    return {"generated_at": now(), "min_samples": min_samples, "counts": counts, "items": comparisons}


def _rate(side: dict[str, Any]) -> str:
    if not side["samples"]:
        return "No outcomes"
    return f"{side['failures']}/{side['samples']} ({side['failure_rate']:.1%})"


def render_text(report: dict[str, Any]) -> str:
    if not report["items"]:
        return "No active rewrites to compare."
    lines = [f"Failure rate by version (minimum {report['min_samples']} counted outcomes per version)"]
    for row in report["items"]:
        lines.append(f"{row['item']}  v{row['parent_version']} {_rate(row['before'])} -> "
                     f"v{row['version']} {_rate(row['after'])}  {LABELS[row['status']]}")
    return "\n".join(lines)


def render_html(report: dict[str, Any]) -> str:
    """Offline, script-free report. Only item refs, versions and aggregates are displayed."""
    cards = "".join(f'<div class="{status}"><strong>{report["counts"][status]}</strong>{label}</div>'
                    for status, label in LABELS.items())
    rows = []
    for row in report["items"]:
        cells = []
        for side in (row["before"], row["after"]):
            bar = "" if not side["samples"] else (
                f'<span><i style="width:{side["failure_rate"]:.4%}"></i></span>')
            cells.append(f"<td>{_rate(side)}{bar}</td>")
        status = row["status"]
        rows.append(f'<tr><th scope="row">{escape(row["item"])}<small>v{row["parent_version"]} &rarr; '
                    f'v{row["version"]}</small></th>{"".join(cells)}<td class="{status}">{LABELS[status]}</td></tr>')
    return _HEADER + f"""
<main>
<header>relock &nbsp; / &nbsp; {escape(report['generated_at'][:19].replace("T", " "))} UTC</header>
<h1>Failure rates after rewrites</h1>
<p>Comparing {len(rows)} active {'rewrite' if len(rows) == 1 else 'rewrites'}.
Minimum outcomes per version for comparison &nbsp; <b>{report['min_samples']}</b></p>
<section>{cards}</section>
<article><table><thead><tr><th>Procedure</th><th>Before</th><th>After</th><th>Failure rate</th></tr></thead>
<tbody>{''.join(rows) or '<tr><td colspan="4">No active rewrites to compare.</td></tr>'}</tbody></table></article>
<p>Each bar shows admitted failures as a share of failures and trusted confirmations.
Blocked and ignored reports are excluded. Different tasks and policies can change these rates.
This comparison alone cannot show that a rewrite caused a change.</p>
</main></html>"""


_HEADER = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>Rewrite outcomes | relock</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#1a2936;background:#f3f6f8;font:16px/1.5 system-ui,sans-serif}
main{max-width:1024px;margin:auto;padding:5vw 4vw}header,small{font:14px monospace;color:#526578}
h1{line-height:1.15;letter-spacing:-.035em;margin:24px 0 10px}p{color:#47596b;max-width:80ch}
section{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:32px 0 20px}
article,section div{background:white;border:1px solid #dce3e9;border-radius:12px;overflow:auto}
section div{padding:16px}strong,small{display:block}strong{font-size:2rem}small{margin-top:6px}
.worse{color:#ab3630}.better{color:#00765f}.insufficient{color:#586677}
table{border-collapse:collapse;text-align:left;width:100%;font-variant-numeric:tabular-nums}
td,th{padding:16px;border-bottom:1px solid #e8edf1;min-width:148px}th{overflow-wrap:anywhere}
thead{background:#eaf0f4;font-size:.9rem}span,i{display:block;height:6px;border-radius:4px}
span{background:#e7edf2;margin-top:6px}i{background:#426688}td:last-child{font-weight:600}
@media(max-width:700px){section{grid-template-columns:repeat(2,1fr)}}
</style>"""
