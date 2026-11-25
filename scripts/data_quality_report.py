"""
Print the data-quality report of the loaded data. Owner: Knowledge.

    uv run python scripts/data_quality_report.py            # counts per issue type
    uv run python scripts/data_quality_report.py --details  # every issue

Needs the tables in PostgreSQL (uv run python scripts/seed.py --only tables). Read-only.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv: list[str] | None = None) -> int:
    from app.config import get_pg_connection
    from app.knowledge.data_quality import scan

    parser = argparse.ArgumentParser(description="Data-quality report of support-data.")
    parser.add_argument("--details", action="store_true", help="list every issue")
    args = parser.parse_args(argv)

    with get_pg_connection() as conn:
        issues = scan(conn)
    counts = Counter((i.issue_type, i.file) for i in issues)
    for (issue_type, file), n in sorted(counts.items()):
        print(f"  {issue_type:<24} {n:>4}  {file}")
        if args.details:
            for i in issues:
                if (i.issue_type, i.file) == (issue_type, file):
                    print(f"      {i.record_ref}: {i.note}")
    print(f"data quality: {len(issues)} issues")
    return 0


if __name__ == "__main__":
    sys.exit(main())
