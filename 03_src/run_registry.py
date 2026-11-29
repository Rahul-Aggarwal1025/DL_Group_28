"""Run registry: one row per run (experiment, test, failed attempt) in 00_context/run_registry.csv.

Usage at the end of any run block:
    from run_registry import log_run
    log_run("run003_x", purpose="...", model="Ouro-1.4B", settings={...}, metrics={...},
            status="done", result_path="06_runs/results/run003_x", notes="...")
Calling again with the same run_id updates that row instead of adding a duplicate.
"""
import csv, json, datetime
from pathlib import Path

IST = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
PROJECT = Path(__file__).resolve().parents[1]
REGISTRY = PROJECT / "00_context" / "run_registry.csv"
FIELDS = ["run_id", "date", "run_by", "where", "purpose", "model", "settings", "metrics",
          "status", "result_path", "notes"]


def log_run(run_id, purpose="", model="", settings=None, metrics=None, status="done",
            result_path="", notes="", run_by="", where="laptop"):
    rows = []
    if REGISTRY.exists():
        with open(REGISTRY, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["run_id"] != run_id]
    rows.append({
        "run_id": run_id, "date": datetime.datetime.now(IST).strftime("%Y-%m-%d %H:%M IST"),
        "run_by": run_by, "where": where, "purpose": purpose, "model": model,
        "settings": json.dumps(settings or {}, default=str),
        "metrics": json.dumps(metrics or {}, default=str),
        "status": status, "result_path": result_path, "notes": notes,
    })
    with open(REGISTRY, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
    print(f"[registry] {run_id} -> {status}")
