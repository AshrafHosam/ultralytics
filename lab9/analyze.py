# Lab 9 analysis (R2): co-change candidates among eligible production-changing PRs,
# and the fixed rule that picks the candidates for manual inspection.
# Rule (set before seeing any result): if there are 10 candidates or fewer, inspect all of them;
# otherwise inspect 10 drawn at random with seed 2025 from the candidates sorted by PR number.
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
pr = pd.read_csv(HERE / "prs.csv")

complete = pr[pr.complete_files == 1]
eligible = complete[complete.production_files > 0]
candidates = eligible[eligible.test_files > 0].sort_values("pr")

summary = {
    "retrieved_prs": int(len(pr)),
    "incomplete_file_lists_excluded": int((pr.complete_files == 0).sum()),
    "complete_prs": int(len(complete)),
    "no_production_change": int((complete.production_files == 0).sum()),
    "eligible_production_changing": int(len(eligible)),
    "cochange_candidates": int(len(candidates)),
    "production_only": int(len(eligible) - len(candidates)),
    "candidate_share": round(len(candidates) / len(eligible), 3) if len(eligible) else None,
}
numbers = candidates.pr.tolist()
selected = numbers if len(numbers) <= 10 else sorted(random.Random(2025).sample(numbers, 10))
summary["candidate_prs"] = numbers
summary["selected_for_inspection"] = selected
(HERE / "summary.json").write_text(json.dumps(summary, indent=2))
(HERE / "selected.txt").write_text("\n".join(map(str, selected)) + "\n")
print(json.dumps(summary, indent=2))

counts = pd.Series({"Production + tests": summary["cochange_candidates"],
                    "Production only": summary["production_only"]})
ax = counts.plot.bar(rot=0, color=["#1f4e79", "#9db3c8"], figsize=(5, 3.2))
ax.set_ylabel("Number of PRs")
ax.set_title(f"Eligible production-changing PRs (n = {len(eligible)})", fontsize=10)
for i, v in enumerate(counts):
    ax.text(i, v, str(v), ha="center", va="bottom")
plt.tight_layout()
plt.savefig(HERE / "cochange.png", dpi=200)
