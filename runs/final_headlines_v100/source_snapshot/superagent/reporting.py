"""Standalone reviewable reports generated from recorded evidence, not invented prose."""
import html
import json
from decimal import Decimal
from pathlib import Path


def render_report(run):
    run = Path(run)
    summary = json.loads((run / "summary.json").read_text())
    experiments = json.loads((run / "experiments.json").read_text())
    checkpoint = json.loads((run / "checkpoint.json").read_text())
    events = [json.loads(l) for l in (run / "events.jsonl").read_text().splitlines()]
    usage = [e for e in events if e["event"] == "llm_usage"]
    cost = sum((Decimal(e["cost_rmb"]) for e in usage), Decimal(0))
    total_input = sum(e["usage"]["prompt_tokens"] for e in usage)
    total_output = sum(e["usage"]["completion_tokens"] for e in usage)
    evaluation = "Designated test set not evaluated."
    if summary["test_evaluated"]:
        evaluation = f"Final designated-test accuracy: {summary['test_accuracy']:.4%}. See test_metrics.json and test_predictions.csv."
    lines = ["# Autonomous research run", "", evaluation, "",
             f"- Engine: {summary['engine']}; planner: {summary['planner']}",
             f"- Selected validation accuracy: {summary['validation_accuracy']:.6f}",
             f"- Training-fold confirmation mean: {summary['confirmation_cv_mean']}",
             f"- Selection rule: {summary['selection_rule']}",
             f"- Final train+val refit: {summary['refit_train_plus_val']}",
             f"- Confirmed cost for THIS run: RMB {cost}; input/output tokens: {total_input}/{total_output}",
             f"- Task cumulative budget occupancy: RMB {summary['llm_cost_rmb_cumulative']}",
             f"- Unconfirmed historical reservation: RMB {summary['llm_unconfirmed_reserve_rmb']}", "",
             "## Experiments", "", "| Trial | Family | Status | Train accuracy | Validation accuracy | Seconds |",
             "| --- | --- | --- | ---: | ---: | ---: |"]
    rows = []
    for i, e in enumerate(experiments):
        train = f"{e['train_accuracy']:.4f}" if "train_accuracy" in e else "—"
        val = f"{e['validation_accuracy']:.4f}" if "validation_accuracy" in e else "—"
        cells = [str(i), e["candidate"]["family"], e["status"], train, val, f"{e.get('seconds',0):.1f}"]
        lines.append("| " + " | ".join(cells) + " |")
        rows.append("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in cells) + "</tr>")
    lines += ["", "## Hypotheses and decisions", ""]
    decisions = []
    for i, e in enumerate(experiments):
        hypothesis = e.get("hypothesis", "")
        reason = e.get("reason", "")
        lines += [f"### Trial {i}: {e['candidate']['family']}", "", hypothesis, "", reason, ""]
        details = json.dumps({k: e[k] for k in ["candidate", "diagnostics", "comparison", "error"] if k in e}, indent=2, ensure_ascii=False)
        decisions.append(f"<details><summary>Trial {i} · {html.escape(e['candidate']['family'])}</summary><p>{html.escape(hypothesis)}</p><p>{html.escape(reason)}</p><pre>{html.escape(details)}</pre></details>")
    lines += ["## Training-only confirmation", "", "```json", json.dumps(checkpoint["confirmations"], indent=2), "```", "",
              "## Limitations", "", "Validation is reused during adaptive search; intervals and comparisons are descriptive, not adjusted for selection. Training-fold confirmation is an additional robustness check, not a new held-out test. This is a compositional experiment-language agent, not an unrestricted code-generation system. Historical unresolved usage remains explicitly reserved. Search and confirmation scores describe development performance."]
    (run / "research_report.md").write_text("\n".join(lines) + "\n")
    successful = [(i, e["validation_accuracy"]) for i, e in enumerate(experiments) if e["status"] == "ok"]
    points = " ".join(f"{50+i*680/max(len(experiments)-1,1):.1f},{240-190*a:.1f}" for i, a in successful)
    chart = f'<svg role="img" aria-label="Validation accuracy by experiment, scale zero to one" viewBox="0 0 780 280"><path d="M50 45V240H740" stroke="#98a2b3" fill="none"/><text x="10" y="55">1.0</text><text x="10" y="242">0.0</text><text x="330" y="270">Experiment index</text><polyline points="{points}" fill="none" stroke="#176b5b" stroke-width="3"/></svg>'
    header = f"<p class=eyebrow>GENERAL ALGORITHM SUPERAGENT · RESEARCH RUN</p><h1>Experiments, decisions, evidence.</h1><p>Validation experiments · {html.escape(summary['planner'])} planner · {len(experiments)} experiments</p>"
    facts = f"<div class=metrics><div><strong>{summary['validation_accuracy']:.2%}</strong><span>Selected validation accuracy</span></div><div><strong>¥{cost}</strong><span>This run, confirmed standard cost</span></div><div><strong>{len(usage)}</strong><span>Audited model calls</span></div></div>"
    caution = f"<p class=notice>{html.escape(evaluation)} Historical unconfirmed budget reservation: ¥{summary['llm_unconfirmed_reserve_rmb']}. Selection used training-fold confirmation where successful; adaptive validation can still overfit.</p>"
    document = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SuperAgent research evidence</title><style>
body{{margin:0;background:#f5f5f0;color:#202b2a;font:16px/1.6 system-ui,sans-serif}}main{{max-width:1050px;margin:50px auto;padding:0 28px}}h1{{font-size:42px;line-height:1.1;max-width:700px}}.eyebrow{{font-size:12px;letter-spacing:.1em;color:#176b5b}}.metrics{{display:flex;gap:40px;flex-wrap:wrap;margin:32px 0}}.metrics strong{{display:block;font-size:30px}}.metrics span{{color:#5c6765;font-size:13px}}svg{{max-width:780px;width:100%;background:white;border:1px solid #deded7}}table{{width:100%;border-collapse:collapse;background:#fff;font-size:14px}}th,td{{padding:10px;text-align:left;border-bottom:1px solid #ddd}}details{{margin:12px 0;padding:16px;background:white;border:1px solid #ddd}}summary{{cursor:pointer;font-weight:600}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}}.notice{{padding:18px;border-left:3px solid #ad8437;background:#fff8e9}}a{{color:#176b5b}}
</style><main>{header}{facts}{caution}<h2>Validation trajectory</h2>{chart}<h2>Experiment ledger</h2><table><thead><tr><th>Trial</th><th>Family</th><th>Status</th><th>Train</th><th>Validation</th><th>Seconds</th></tr></thead><tbody>{''.join(rows)}</tbody></table><h2>Hypotheses and diagnostics</h2>{''.join(decisions)}<h2>Confirmation and selection</h2><pre>{html.escape(json.dumps(checkpoint['confirmations'], indent=2))}</pre><p>Full evidence: events.jsonl, checkpoint.json, source_snapshot/, trial_*/ and solution/model.joblib. Generated from stored records; no external scripts or network resources.</p></main></html>'''
    (run / "research_report.html").write_text(document)
