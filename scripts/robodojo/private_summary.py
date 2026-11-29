#!/usr/bin/env python3
"""Summarize the evaluator-only RoboDojo records written under ``CAP_HARNESS_PRIVATE_DIR``.

For the experimenters, not the agents: run it outside the agents' workspace.

    python scripts/robodojo/private_summary.py --private-dir /path/private \
        --manifest <task>/validation/runs/<id>/manifest.json [--csv out.csv] [--json out.json]
    python scripts/robodojo/private_summary.py --private-dir /path/private --run-root <dir>

With ``--manifest`` every scored seed is matched to the record of the run directory the
manifest scored (an infrastructure rerun's second attempt); with ``--run-root`` every record
whose run directory lies under that root is used, the newest per seed. Records are matched by
absolute run directory, falling back to the run directory's name (unique per run) so that
archived or moved runs still match.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

COLUMNS = (
    "seed",
    "eval_seed",
    "layout_id",
    "task_success",
    "score",
    "process_score",
    "tubes_inserted",
    "termination_reason",
    "program_ok",
    "steps",
    "infra_rerun",
    "run_id",
)


def parse_seed_range(text: str) -> list[int]:
    seeds: list[int] = []
    for raw in text.split(","):
        part = raw.strip()
        if not part:
            continue
        low, separator, high = part.partition("-")
        seeds.extend(range(int(low), int(high) + 1) if separator else [int(low)])
    return seeds


def load_records(private_dir: Path) -> list[dict[str, Any]]:
    records = []
    for path in sorted(private_dir.glob("*.json")):
        try:
            record = json.loads(path.read_text())
        except (OSError, ValueError):
            print(f"skipping unreadable record {path}", file=sys.stderr)
            continue
        if isinstance(record, dict):
            record["_path"] = str(path)
            records.append(record)
    return records


def _resolved(path: str | None) -> str | None:
    if not path:
        return None
    try:
        return str(Path(path).resolve())
    except OSError:
        return str(path)


def index_records(records: list[dict[str, Any]]) -> tuple[dict[str, dict], dict[str, dict]]:
    by_dir: dict[str, dict] = {}
    by_name: dict[str, dict] = {}
    for record in records:
        key = _resolved(record.get("run_dir"))
        if key:
            by_dir[key] = record
        if record.get("run_id"):
            by_name[str(record["run_id"])] = record
    return by_dir, by_name


def lookup(run_dir: str | None, by_dir: dict, by_name: dict) -> dict | None:
    if not run_dir:
        return None
    return by_dir.get(_resolved(run_dir) or "") or by_name.get(Path(run_dir).name)


def row_for(seed: int, record: dict | None, manifest_row: dict | None = None) -> dict[str, Any]:
    record = record or {}
    manifest_row = manifest_row or {}
    task_success = record.get("task_success")
    if task_success is None:
        task_success = manifest_row.get("task_success")
    rerun = manifest_row.get("infra_rerun")
    return {
        "seed": seed,
        "eval_seed": record.get("eval_seed", seed // 100),
        "layout_id": record.get("layout_id", seed % 100),
        "task_success": task_success,
        "score": record.get("score"),
        "process_score": record.get("process_score"),
        "tubes_inserted": record.get("tubes_inserted"),
        "termination_reason": record.get(
            "termination_reason", manifest_row.get("termination_reason")
        ),
        "program_ok": record.get("program_ok", manifest_row.get("program_ok")),
        "steps": record.get("steps"),
        "infra_rerun": (rerun or {}).get("reason") if isinstance(rerun, dict) else None,
        "run_id": record.get("run_id")
        or (Path(manifest_row["run_dir"]).name if manifest_row.get("run_dir") else None),
        "has_private_record": bool(record),
        "tubes": record.get("tubes"),
    }


def rows_from_manifest(manifest_path: Path, records: list[dict]) -> list[dict[str, Any]]:
    manifest = json.loads(manifest_path.read_text())
    by_dir, by_name = index_records(records)
    rows = []
    for key, manifest_row in sorted(manifest.get("results", {}).items(), key=lambda kv: int(kv[0])):
        record = lookup(manifest_row.get("run_dir"), by_dir, by_name)
        rows.append(row_for(int(key), record, manifest_row))
    return rows


def rows_from_run_root(run_root: Path, records: list[dict]) -> list[dict[str, Any]]:
    root = str(run_root.resolve())
    latest: dict[int, dict] = {}
    for record in records:
        run_dir = _resolved(record.get("run_dir"))
        seed = record.get("seed")
        if run_dir is None or seed is None:
            continue
        if not (run_dir == root or run_dir.startswith(root.rstrip("/") + "/")):
            continue
        current = latest.get(int(seed))
        if current is None or str(record.get("written_at")) > str(current.get("written_at")):
            latest[int(seed)] = record
    return [row_for(seed, latest[seed]) for seed in sorted(latest)]


def stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scores = [float(row["score"]) for row in rows if row.get("score") is not None]
    tubes = [int(row["tubes_inserted"]) for row in rows if row.get("tubes_inserted") is not None]
    return {
        "episodes": len(rows),
        "with_private_record": sum(1 for row in rows if row.get("has_private_record")),
        "successes": sum(1 for row in rows if row.get("task_success")),
        "mean_score": round(sum(scores) / len(scores), 3) if scores else None,
        "scored_episodes": len(scores),
        "mean_tubes_inserted": round(sum(tubes) / len(tubes), 3) if tubes else None,
        "infra_reruns": sum(1 for row in rows if row.get("infra_rerun")),
    }


def _cell(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.1f}"
    return str(value)


def format_table(rows: list[dict[str, Any]]) -> str:
    header = list(COLUMNS)
    body = [[_cell(row.get(column)) for column in header] for row in rows]
    widths = [max(len(h), *(len(line[i]) for line in body)) if body else len(h)
              for i, h in enumerate(header)]
    lines = ["  ".join(h.ljust(w) for h, w in zip(header, widths, strict=True))]
    lines.append("  ".join("-" * w for w in widths))
    lines.extend("  ".join(c.ljust(w) for c, w in zip(line, widths, strict=True)) for line in body)
    return "\n".join(lines)


def format_stats(label: str, summary: dict[str, Any]) -> str:
    return (
        f"{label}: episodes={summary['episodes']} successes={summary['successes']} "
        f"mean_score={_cell(summary['mean_score'])} (over {summary['scored_episodes']}) "
        f"mean_tubes_inserted={_cell(summary['mean_tubes_inserted'])} "
        f"private_records={summary['with_private_record']} infra_reruns={summary['infra_reruns']}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--private-dir", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", type=Path, help="validation manifest.json")
    source.add_argument("--run-root", type=Path, help="directory containing the run dirs")
    parser.add_argument("--paired-seeds", default="5-24", help="paired sub-table (default 5-24)")
    parser.add_argument("--csv", type=Path, help="write the per-seed table as CSV")
    parser.add_argument("--json", type=Path, help="write rows and summaries as JSON")
    args = parser.parse_args(argv)

    records = load_records(args.private_dir)
    if args.manifest is not None:
        rows = rows_from_manifest(args.manifest, records)
    else:
        rows = rows_from_run_root(args.run_root, records)
    paired_seeds = set(parse_seed_range(args.paired_seeds)) if args.paired_seeds else set()
    paired = [row for row in rows if row["seed"] in paired_seeds]
    overall, paired_summary = stats(rows), stats(paired)

    print(format_table(rows))
    print()
    print(format_stats("all", overall))
    if paired_seeds:
        print()
        print(f"paired seeds {args.paired_seeds}:")
        print(format_table(paired))
        print(format_stats(f"paired {args.paired_seeds}", paired_summary))
    missing = [row["seed"] for row in rows if not row["has_private_record"]]
    if missing:
        print(f"\nno private record for seed(s): {missing}")

    if args.csv is not None:
        with args.csv.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=[*COLUMNS, "has_private_record", "paired"])
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {
                        **{column: row.get(column) for column in COLUMNS},
                        "has_private_record": row["has_private_record"],
                        "paired": row["seed"] in paired_seeds,
                    }
                )
    if args.json is not None:
        args.json.write_text(
            json.dumps(
                {
                    "rows": rows,
                    "summary": overall,
                    "paired_seeds": sorted(paired_seeds),
                    "paired_summary": paired_summary,
                },
                indent=2,
                default=str,
            )
            + "\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
