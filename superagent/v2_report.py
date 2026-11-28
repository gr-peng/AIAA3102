"""Evidence reports and independent integrity/cost audit for SuperAgent v2.0."""
import html
import json
from decimal import Decimal
from pathlib import Path

from .audit import digest, write_json
from .planner import token_cost


def seal_v2_run(run_dir: Path) -> None:
    run = Path(run_dir)
    manifest = {}
    skip_dirs = {"solution_smoke_verify", "_test_feature_staging", "_test_pred_out"}
    for p in sorted(run.rglob("*")):
        if not p.is_file():
            continue
        if p.name == "artifact_manifest.json" or "__pycache__" in p.parts:
            continue
        rel_parts = p.relative_to(run).parts
        if rel_parts[0] in skip_dirs:
            continue
        if len(rel_parts) >= 2 and rel_parts[0].startswith("node_") and (
            rel_parts[1].startswith("smoke_out_") or rel_parts[1] == "model_artifacts"
        ):
            continue
        manifest[str(p.relative_to(run))] = digest(p)
    write_json(run / "artifact_manifest.json", manifest)


def audit_v2(run_dir) -> dict:
    run = Path(run_dir)
    summary = json.loads((run / "summary.json").read_text())
    source = json.loads((run / "source_manifest.json").read_text())
    failures = []

    for rel, expected in source.items():
        snap = run / "source_snapshot" / rel
        if not snap.exists() or digest(snap) != expected:
            failures.append(f"source:{rel}")

    sol_py = run / "solution" / "solution.py"
    sol_art = run / "solution" / "model_artifacts"
    if not sol_py.is_file():
        failures.append("missing:solution/solution.py")
    elif summary.get("solution_sha256") and digest(sol_py) != summary["solution_sha256"]:
        failures.append("solution/solution.py")
    if not sol_art.is_dir():
        failures.append("missing:solution/model_artifacts")

    manifest_path = run / "artifact_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        required = {"summary.json", "events.jsonl", "experiments.json", "tree.json", "solution/solution.py"}
        if summary.get("test_evaluated"):
            required.update({
                "test_predictions.csv",
                "test_predictions.npy",
                "FINAL_EVALUATION_STARTED",
                "development_manifest.json",
            })
        failures.extend("unsealed:" + name for name in sorted(required - manifest.keys()))
        for rel, expected in manifest.items():
            path = run / rel
            if not path.exists() or digest(path) != expected:
                failures.append(f"artifact:{rel}")
    else:
        failures.append("missing:artifact_manifest.json")

    if (run / "FINAL_EVALUATION_STARTED").exists() and not summary.get("test_evaluated"):
        failures.append("incomplete:final_evaluation")

    events = [json.loads(line) for line in (run / "events.jsonl").read_text().splitlines() if line.strip()]
    usage_events = [e for e in events if e["event"] == "llm_usage"]
    resp_models = {
        e["call_id"]: e["response"].get("model")
        for e in events
        if e["event"] == "llm_response" and isinstance(e.get("response"), dict)
    }
    cost = Decimal(0)
    if usage_events:
        provider = json.loads((run / "provider.json").read_text())
        allowed_models = set(provider.get("allowed_response_models", []))
        for r in usage_events:
            cid = r["call_id"]
            if cid in resp_models and allowed_models and resp_models[cid] not in allowed_models:
                failures.append(f"model:{cid}")
            expected = token_cost(r["usage"], provider)
            if expected != Decimal(r["cost_rmb"]):
                failures.append(f"cost:{cid}")
            cost += expected

    if cost > Decimal("20"):
        failures.append("budget:run_cost_exceeds_20")
    if Decimal(str(summary.get("llm_cost_rmb_cumulative", "0"))) > Decimal("20"):
        failures.append("budget:cumulative_exceeds_20")

    return {
        "artifacts_valid": not failures,
        "failures": failures,
        "engine": summary.get("engine", "v2"),
        "confirmed_this_run_rmb": str(cost),
        "model_calls": len(usage_events),
        "test_evaluated": bool(summary.get("test_evaluated")),
        "selected_node_id": summary.get("selected_node_id"),
        "primary_metric": summary.get("metric"),
        "cv_score": summary.get("cv_score"),
    }


def audit_v2_command(args) -> None:
    result = audit_v2(args.run)
    print(json.dumps(result, indent=2))
    if not result["artifacts_valid"]:
        raise SystemExit(1)


def render_v2_report(run_dir) -> None:
    run = Path(run_dir)
    summary = json.loads((run / "summary.json").read_text())
    experiments = json.loads((run / "experiments.json").read_text())
    events = [json.loads(line) for line in (run / "events.jsonl").read_text().splitlines() if line.strip()]
    usage_events = [e for e in events if e["event"] == "llm_usage"]
    cost = sum((Decimal(e["cost_rmb"]) for e in usage_events), Decimal(0))
    total_in = sum(e["usage"]["prompt_tokens"] for e in usage_events)
    total_out = sum(e["usage"]["completion_tokens"] for e in usage_events)

    eval_line = "Designated test set not evaluated."
    if summary.get("test_evaluated"):
        score = summary.get("test_score")
        score_str = f"{score:.6f}" if score is not None else "predicted (unlabeled)"
        eval_line = f"Final designated-test {summary.get('metric')}: {score_str}."

    lines = [
        "# SuperAgent v2.0 Autonomous Research Report",
        "",
        eval_line,
        "",
        f"- Engine: `{summary.get('engine')}` | Planner: `{summary.get('planner')}`",
        f"- Modality: `{summary.get('modality')}` | Format: `{summary.get('format')}` | Primary metric: `{summary.get('metric')}`",
        f"- Selected node: `{summary.get('selected_node_id')}` ({summary.get('selected_family')})",
        f"- Selected CV ({summary.get('metric')}): `{summary.get('cv_score'):.6f}` (orig_val OOF: `{summary.get('orig_val_score')}`)",
        f"- This run LLM cost: RMB {cost} ({len(usage_events)} calls, {total_in} in / {total_out} out tokens)",
        f"- Task cumulative budget: RMB {summary.get('llm_cost_rmb_cumulative')} / 20.0",
        "",
        "## Search Tree & Experiment Leaderboard",
        "",
        "| Node | Phase | Parent | Family | Status | CV Score | Orig Val | LogLoss | Seconds |",
        "| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]

    html_rows = []
    for n in experiments:
        cv = f"{n['cv_score']:.6f}" if n.get("cv_score") is not None else "—"
        ov = f"{n['orig_val_score']:.6f}" if n.get("orig_val_score") is not None else "—"
        ll = f"{n['log_loss']:.4f}" if n.get("log_loss") is not None else "—"
        cells = [
            str(n.get("node_id")),
            str(n.get("phase")),
            str(n.get("parent_id") or "root"),
            str(n.get("family")),
            str(n.get("status")),
            cv,
            ov,
            ll,
            f"{n.get('seconds', 0):.1f}",
        ]
        lines.append("| " + " | ".join(cells) + " |")
        html_rows.append("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in cells) + "</tr>")

    lines += ["", "## Trial Hypotheses & Diagnostics", ""]
    detail_blocks = []
    for n in experiments:
        lines.append(f"### {n.get('node_id')} ({n.get('family')} · {n.get('status')})")
        lines.append(f"- **Reason:** {n.get('reason', '')}")
        lines.append(f"- **Hypothesis:** {n.get('hypothesis', '')}")
        if n.get("debug_attempts"):
            lines.append(f"- **Debug attempts:** {n['debug_attempts']}")
        if n.get("error"):
            lines.append(f"- **Error:** `{str(n['error'])[:300]}`")
        lines.append("")
        meta = {k: n[k] for k in ("diagnostics", "comparison", "debug_history", "error") if k in n}
        detail_blocks.append(
            f"<details><summary>{html.escape(str(n.get('node_id')))} · "
            f"{html.escape(str(n.get('family')))} · {html.escape(str(n.get('status')))}</summary>"
            f"<p><strong>Reason:</strong> {html.escape(str(n.get('reason', '')))}</p>"
            f"<p><strong>Hypothesis:</strong> {html.escape(str(n.get('hypothesis', '')))}</p>"
            f"<pre>{html.escape(json.dumps(meta, indent=2, ensure_ascii=False))}</pre></details>"
        )

    lines += ["", "## LLM Call Ledger", "", "| Call | Role | Input | Output | RMB |", "| --- | --- | ---: | ---: | ---: |"]
    for u in usage_events:
        lines.append(
            f"| `{u['call_id'][:8]}` | {u.get('role_tag', 'planner')} | "
            f"{u['usage']['prompt_tokens']} | {u['usage']['completion_tokens']} | {u['cost_rmb']} |"
        )

    (run / "research_report.md").write_text("\n".join(lines) + "\n")

    html_doc = (
        "<!doctype html><html lang='en'><meta charset='utf-8'>"
        "<title>SuperAgent v2.0 Research Report</title>"
        "<style>body{font:15px/1.5 system-ui,sans-serif;max-width:1100px;margin:40px auto;padding:0 24px;background:#f7f7f2;color:#1f2928}"
        "table{width:100%;border-collapse:collapse;background:#fff;margin:20px 0}th,td{padding:8px 10px;border-bottom:1px solid #ddd;text-align:left}"
        "details{background:#fff;border:1px solid #ddd;padding:12px 16px;margin:10px 0}summary{cursor:pointer;font-weight:600}"
        "pre{white-space:pre-wrap;font-size:12px;background:#f3f4f6;padding:10px}</style>"
        f"<h1>SuperAgent v2.0 Research Report</h1>"
        f"<p><strong>{html.escape(eval_line)}</strong></p>"
        f"<p>Selected: <code>{html.escape(str(summary.get('selected_node_id')))}</code> "
        f"({html.escape(str(summary.get('selected_family')))}) · "
        f"{html.escape(str(summary.get('metric')))} = <strong>{summary.get('cv_score'):.6f}</strong> · "
        f"Run cost = <strong>RMB {cost}</strong> ({len(usage_events)} calls)</p>"
        f"<h2>Leaderboard</h2><table><thead><tr><th>Node</th><th>Phase</th><th>Parent</th><th>Family</th>"
        f"<th>Status</th><th>CV</th><th>Orig Val</th><th>LogLoss</th><th>Sec</th></tr></thead>"
        f"<tbody>{''.join(html_rows)}</tbody></table>"
        f"<h2>Node Details</h2>{''.join(detail_blocks)}</html>"
    )
    (run / "research_report.html").write_text(html_doc)
