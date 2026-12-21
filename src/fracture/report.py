"""A self-contained HTML report that can be mailed or archived with the results."""

from __future__ import annotations

import base64
import html
from pathlib import Path
from typing import TYPE_CHECKING

from .findings import breaking_rule, findings

if TYPE_CHECKING:  # pragma: no cover
    from .results import Results

_STYLE = """
:root{color-scheme:dark}
body{margin:0;background:#0e0f13;color:#faf7f3;font:16px/1.55 system-ui,sans-serif}
main{max-width:940px;margin:0 auto;padding:56px 24px 96px}
h1{font-size:34px;line-height:1.15;letter-spacing:-.02em;margin:0 0 8px}
h2{font-size:21px;margin:56px 0 12px}
p{max-width:68ch;margin:0 0 12px}.quiet{color:#a2a4ab}
dl{display:grid;grid-template-columns:max-content 1fr;gap:6px 24px;margin:24px 0;font-size:15px}
dt{color:#a2a4ab}dd{margin:0}
ol{padding-left:22px}li{margin:0 0 14px}li b{display:block}
table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:7px 10px;border-bottom:1px solid #2b2e36}
th{font-weight:600;color:#a2a4ab}th:nth-child(-n+2),td:nth-child(-n+2){text-align:left;padding-left:0}
img{display:block;width:100%;height:auto;margin:16px 0}
code{font:13px/1.5 ui-monospace,monospace;background:#1b1d23;padding:2px 6px}
.scroll{overflow-x:auto}
.brand{display:flex;align-items:center;gap:10px;font-weight:700;margin:0 0 40px}
"""

_BRAND = (
    '<p class=brand><svg width="24" height="25" viewBox="0 0 198 204" aria-hidden="true"><path fill="#F66832" '
    'd="M99 0 156 55 38 138 0 100ZM163 73 198 108 98 204 46 154Z"/></svg>FRACTURE</p>'
)


def _picture(path: Path, alt: str) -> str:
    kind = {"svg": "svg+xml", "png": "png", "gif": "gif"}[path.suffix[1:]]
    data = base64.b64encode(path.read_bytes()).decode()
    return f'<img alt="{html.escape(alt)}" src="data:image/{kind};base64,{data}">'


def write_report(results: Results, folder: str | Path) -> Path:
    folder = Path(folder)
    meta, e = results.meta, html.escape
    limit = meta["criterion"]
    title = {a["name"]: a["title"] for a in meta["artifacts"]}
    usable = results.baselines[results.baselines["usable"]]
    parts = [
        _BRAND,
        f"<h1>{e(meta['name'])}</h1>",
        f"<p class=quiet>{len(results.evaluations):,} perturbed inferences, "
        f"{len(results.breakpoints):,} breaking-point searches, {len(results.failures):,} failures.</p>",
        "<dl>",
        f"<dt>Models</dt><dd>{e(', '.join(m['id'] for m in meta['models']))}</dd>",
        f"<dt>Failure</dt><dd>{e(breaking_rule(limit))} Measured against {e(limit['against'])}.</dd>",
        f"<dt>Cases</dt><dd>{len(meta['samples'])} samples; a model is tested on those where its clean score is at least {meta['min_baseline']:g}</dd>",
        f"<dt>Seed</dt><dd>{meta['seed']}</dd></dl>",
    ]  # fmt: skip
    if not meta["labeled"]:
        parts.append(
            "<p><b>This dataset has no ground truth.</b> Numbers below measure how far predictions "
            "moved from the clean prediction. They do not show whether accuracy fell.</p>"
        )
    found = findings(results)
    if found:
        parts.append("<h2>Findings</h2><ol>")
        parts += [f"<li><b>{e(f['claim'])}</b>{e(f['evidence'])}</li>" for f in found]
        parts.append("</ol>")
    figures = folder / "figures"
    for name, alt in (
        ("model_comparison.svg", "Share of cases intact by severity"),
        ("robustness_fingerprint.svg", "Robustness fingerprint"),
        ("failure_anatomy.png", "Anatomy of one failure"),
        ("degradation.gif", "Prediction degrading as severity rises"),
        ("fracture_3d.png", "3D reconstruction of one failure"),
        ("silent_failures.svg", "Confidence against damage"),
        ("search_trace.svg", "Adaptive search on one case"),
    ):
        if (figures / name).exists():
            parts.append(_picture(figures / name, alt))
    parts.append("<h2>Breaking points</h2><div class=scroll><table><tr><th>Model<th>Artifact<th>Cases<th>Broke<th>Median breaking point<th>Tolerance<th>95% interval</tr>")  # fmt: skip
    for row in results.summary().itertuples():
        median = row.median_breaking_point
        shown = "over half never broke" if median is None or median != median else f"{median:.0%}"
        parts.append(
            f"<tr><td>{e(row.model)}<td>{e(title[row.artifact])}<td>{row.cases}<td>{row.broke_share:.0%}"
            f"<td>{shown}<td>{row.tolerance:.2f}<td>{row.tolerance_low:.2f}–{row.tolerance_high:.2f}</tr>"
        )
    parts.append("</table></div><p class=quiet>Tolerance is the area under the fragility curve: the mean severity a case survives, counting cases that never broke as 1.</p>")  # fmt: skip
    if len(results.skipped):
        parts.append("<h2>Left out</h2><p>")
        counts = results.skipped.drop_duplicates(["model", "sample", "reason"]).groupby(["model", "reason"]).size()  # fmt: skip
        parts.append("<br>".join(f"{e(m)}: {n} samples, {e(reason)}" for (m, reason), n in counts.items()))  # fmt: skip
        parts.append("</p>")
    scores = usable.groupby("model").size()
    parts.append("<h2>Reproducing this</h2>")
    parts.append(f"<p>Samples used per model: {', '.join(f'{e(str(m))} {n}' for m, n in scores.items())}.</p>")  # fmt: skip
    if results.failures:
        parts.append(f"<p><code>fracture replay --case {results.failures[0]['id']} --results {e(folder.name)}</code></p>")  # fmt: skip
    versions = ", ".join(f"{k} {v}" for k, v in meta["environment"]["packages"].items())
    parts.append(f"<p class=quiet>Python {meta['environment']['python']}, {meta['environment']['system']}. {e(versions)}.</p>")  # fmt: skip
    page = f"<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content='width=device-width'><title>{e(meta['name'])}: Fracture report</title><style>{_STYLE}</style><main>{''.join(parts)}</main></html>"  # fmt: skip
    path = folder / "report.html"
    path.write_text(page)
    return path
