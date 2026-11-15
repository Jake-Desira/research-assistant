"""Count submission/announcement-month differences without changing the data."""

import argparse
import hashlib
import json
import re
import subprocess
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path


MODERN_ID = re.compile(r"([0-9]{2})(0[1-9]|1[0-2])\.[0-9]{5}")
SOURCE = "https://info.arxiv.org/help/availability.html"


def calendar_date(value):
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


def audit_dates(rows, boundaries, gold_month):
    """Audit the modern-ID team cache; report month differences, not errors."""
    cuts = {name: calendar_date(value) for name, value in boundaries.items()}
    counts = Counter()
    offsets = Counter()
    crossings = {name: 0 for name in cuts}
    gold = Counter()
    examples = []

    for row in rows:
        counts["rows_checked"] += 1
        identifier = str(row["id"])
        match = MODERN_ID.fullmatch(identifier)
        if match is None or int(match[1]) < 15:
            counts["unsupported_or_invalid_id"] += 1
            continue
        try:
            submitted = calendar_date(row["v1"])
        except (ValueError, TypeError):
            counts["invalid_v1_date"] += 1
            continue

        announcement_month = date(2000 + int(match[1]), int(match[2]), 1)
        gap = (
            (announcement_month.year - submitted.year) * 12
            + announcement_month.month - submitted.month
        )
        relation = "same_month" if gap == 0 else (
            "announcement_month_later" if gap > 0
            else "announcement_month_earlier"
        )
        counts["comparable_rows"] += 1
        counts[relation] += 1
        offsets[gap] += 1

        for name, cutoff in cuts.items():
            if submitted < cutoff <= announcement_month:
                crossings[name] += 1

        if submitted.strftime("%Y-%m") == gold_month:
            gold["team_papers_submitted_in_gold_month"] += 1
            gold[relation] += 1

        if gap > 0 and len(examples) < 5:
            examples.append({
                "id": identifier,
                "v1_submission_date": submitted.isoformat(),
                "first_announcement_month": announcement_month.strftime("%Y-%m"),
            })

    fields = (
        "rows_checked", "comparable_rows", "unsupported_or_invalid_id",
        "invalid_v1_date", "same_month", "announcement_month_later",
        "announcement_month_earlier",
    )
    return {
        "counts": {field: counts[field] for field in fields},
        "announcement_minus_submission_months": {
            str(gap): offsets[gap] for gap in sorted(offsets)
        },
        "submitted_before_cutoff_but_announced_in_cutoff_month_or_later": {
            name: {"cutoff": cuts[name].isoformat(), "papers": crossings[name]}
            for name in cuts
        },
        "gold_month": {
            "month": gold_month,
            "scope": "all cached team papers submitted in this month, not the sampled golden questions",
            **{field: gold[field] for field in (
                "team_papers_submitted_in_gold_month", "same_month",
                "announcement_month_later", "announcement_month_earlier",
            )},
        },
        "examples_of_later_announcement_month": examples,
        "interpretation": (
            "Different submission and announcement months can be legitimate. "
            "An earlier announcement month needs source verification; it is not automatically a proven error. "
            "Month resolution cannot establish exact public-availability days. "
            "This audit does not change the baseline data, splits or metrics."
        ),
        "arxiv_documentation": SOURCE,
    }


def main():
    import pyarrow.parquet as pq

    from research_assistant.config import load_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--output", default="docs/results/announcement-date-audit.json")
    args = parser.parse_args()
    config = load_config(args.config)
    cache = config["PROCESSED"] / "27_arxiv_team.parquet"

    def rows():
        for batch in pq.ParquetFile(cache).iter_batches(
            batch_size=50_000, columns=["id", "v1"]
        ):
            yield from batch.to_pylist()

    report = audit_dates(
        rows(),
        {name: config[name] for name in ("TRAIN_END", "VALID_END", "TEST_END")},
        str(config["GOLD_MONTH"]),
    )
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        tracked_changes = bool(subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"], text=True
        ).strip())
    except (FileNotFoundError, subprocess.CalledProcessError):
        revision, tracked_changes = None, None

    report["provenance"] = {
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_revision": revision,
        "tracked_changes_present": tracked_changes,
        "audit_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "configured_kaggle_version": config["KAGGLE_VERSION"],
        "configured_snapshot_md5": config["SNAPSHOT_MD5"],
        "cache_file": str(cache),
        "cache_pin": json.loads(
            (config["PROCESSED"] / "27_snapshot.json").read_text()
        ),
        "raw_snapshot_rehashed": False,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(f"Saved report: {output.resolve()}")


if __name__ == "__main__":
    main()
