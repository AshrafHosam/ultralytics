# Lab 9 PR-mining helper, taken from Appendix A of the Lab 9 handout.
# The file rules below were checked against the upstream repository (ultralytics/ultralytics):
# production code lives under ultralytics/, tests live under tests/ (test_*.py, conftest.py),
# both on 2025-07-01 (commit b9f7f30) and today, so the handout's example rules are kept unchanged.
import csv
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path, PurePosixPath

# Adapt these rules to your repository before collecting the main sample.
PRODUCTION_ROOTS = ("ultralytics/",)
SOURCE_SUFFIXES = {".py", ".pyx", ".go"}


def classify(path):
    p = PurePosixPath(path.lower())
    if p.suffix not in SOURCE_SUFFIXES:
        return "other"
    if set(p.parts[:-1]) & {"test", "tests"} or p.name.startswith("test_") or p.name.endswith(("_test.py", "_test.go")):
        return "test"
    if path.lower().startswith(PRODUCTION_ROOTS):
        return "production"
    return "other"


repo, start, end = sys.argv[1:4]
limit = int(sys.argv[4]) if len(sys.argv) > 4 else 50
out = Path(__file__).resolve().parent
fields = "number,title,url,createdAt,mergedAt,additions,deletions,changedFiles,files"
cmd = [
    "gh",
    "pr",
    "list",
    "--repo",
    repo,
    "--state",
    "merged",
    "--search",
    f"merged:{start}..{end}",
    "--limit",
    str(limit),
    "--json",
    fields,
]
raw = subprocess.check_output(cmd)
(out / "prs.json").write_bytes(raw)
prs = json.loads(raw)
rows = []
for pr in prs:
    paths = [f["path"] for f in (pr.get("files") or [])]
    complete = len(paths) == pr["changedFiles"]
    production = [p for p in paths if classify(p) == "production"]
    tests = [p for p in paths if classify(p) == "test"]
    hours = datetime.fromisoformat(pr["mergedAt"].replace("Z", "+00:00")) - datetime.fromisoformat(
        pr["createdAt"].replace("Z", "+00:00")
    )
    rows.append(
        {
            "pr": pr["number"],
            "url": pr["url"],
            "integration_hours": hours.total_seconds() / 3600,
            "changed_lines": pr["additions"] + pr["deletions"],
            "complete_files": int(complete),
            "production_files": len(production) if complete else "",
            "test_files": len(tests) if complete else "",
            "production_paths": "; ".join(production),
            "test_paths": "; ".join(tests),
        }
    )

if not rows:
    raise SystemExit("No merged PRs returned; check the repository and period.")
with (out / "prs.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
print(f"Retrieved {len(rows)} PRs; saved prs.json and prs.csv.")
print("Incomplete file lists:", sum(not r["complete_files"] for r in rows))
