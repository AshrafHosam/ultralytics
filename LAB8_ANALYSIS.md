# Lab #8 — AI Output Quality Investigation

**In short:** I tested how well YOLO's small pretrained detector finds objects in real photos that people had labelled: first on 50 fixed photos, then on 3 random sets of 50. At the normal image size (640) it scored mAP50 0.62 to 0.76 and found 55% to 69% of the objects, depending on the photos. The smaller size (320) was about 4 times faster but worse in every set, so I keep 640.

## 1. Team and evaluation goal

| Field | Details |
|---|---|
| Team / student(s) and GitHub handle(s) | individual: Ashraf Hossam — [@AshrafHosam](https://github.com/AshrafHosam/ultralytics) |
| Fork / `semester-investigation` branch | https://github.com/AshrafHosam/ultralytics/tree/semester-investigation (work done on `lab8-ashraf`) |
| Evaluated system, source component link | YOLO's object detector with the pretrained model `yolo26n.pt`, scored by the fork's validator [`detect/val.py`](https://github.com/AshrafHosam/ultralytics/blob/9b33ec365ee8b50aa68857789eac171475480bb6/ultralytics/models/yolo/detect/val.py). Detecting objects is YOLO's core task. |
| Source revision (commit SHA) | [`9b33ec365ee8b50aa68857789eac171475480bb6`](https://github.com/AshrafHosam/ultralytics/commit/9b33ec365ee8b50aa68857789eac171475480bb6) |
| Stakeholder concern | Maya (AI Quality Lead): passing tests don't show whether the detector really finds the objects in real photos. She wants to know how good it is compared to human labels, and whether a faster setting is good enough. |
| GQM goal | Analyze **the YOLO26n detector in my fork** for the purpose of **evaluating it**, with respect to **finding objects and placing their boxes correctly**, from the viewpoint of **Maya, the AI Quality Lead**, in the context of **labelled COCO photos on a GitHub Ubuntu CPU machine**. |

| ID | Focused question | Metric(s) and why appropriate |
|---|---|---|
| **Q1** | How well does the detector find objects at the normal size (640)? | **mAP50** (main metric, 0 to 1, higher is better): how well its boxes match the human boxes. **Recall** (higher is better): the share of labelled objects it finds, which is Maya's worry about missed objects. |
| **Q2** | With the smaller size (320), how much quality do I lose and how much time do I save? | The same two metrics at 320, plus the time per photo (lower is better). |

## 2. Evaluation data and procedure

| Item | Your investigation |
|---|---|
| Dataset and official source link | COCO 2017 validation set, https://cocodataset.org (Lin et al., "Microsoft COCO: Common Objects in Context", 2014), with its official label file `instances_val2017.json`. |
| Reference outcome / ground truth and its limitations | Boxes and class names drawn by people. Limit: boxes marked "crowd" are left out by the converter, so a detection inside a crowd counts as a mistake. |
| Size evaluated (users/items, ratings, queries or images) | Main set: 50 photos, 362 objects, 59 of the 80 classes. Plus 3 random sets of 50 photos (267 to 331 objects each). |
| Train/validation/test split or held-out selection; leakage safeguards | The model was trained on COCO's training photos, and I only use validation photos, so it has not seen them. The main set is the 50 photos with the lowest IDs; the random sets use seeds 1, 2 and 3, chosen before seeing any result. No photos are picked by hand. |
| Model/weights, software version, metric settings (e.g., K, thresholds, label mapping) | `yolo26n.pt` from Ultralytics' release v8.4.0 (sha256 `9b09cc8b…a8ad4fef`), on my fork (Ultralytics 8.4.211). The labels are converted by the fork's own converter (COCO's 91 IDs → 80 classes). Before scoring, the run checks that all photos are there, that the box count matches the official file, and that the class names match. The fork's default settings are used (confidence 0.001, duplicate-removal overlap 0.7, batch 16). **How the score works:** a box counts as correct when it covers a human box of the same class by at least 50%; mAP50 and recall are averaged over the classes that appear in the photos. Precision is the share of the detector's boxes that are correct. Recall and precision are read at the confidence level that balances them best (the fork's default). |
| Baseline and comparison configuration (or justified alternative analysis) | Same photos, labels, model and settings; only the image size changes: **640** (the size the model was trained at) vs **320**. The random sets repeat this comparison on other photos, to see if the result depends on which photos are used. |

## 3. GitHub execution and measured results

**Evaluation script/source URL:** [`lab8/evaluate.py`](https://github.com/AshrafHosam/ultralytics/blob/9b33ec365ee8b50aa68857789eac171475480bb6/lab8/evaluate.py) and the workflow [`lab8-eval.yml`](https://github.com/AshrafHosam/ultralytics/blob/9b33ec365ee8b50aa68857789eac171475480bb6/.github/workflows/lab8-eval.yml)  
**GitHub Actions run URL(s):** [Run #1](https://github.com/AshrafHosam/ultralytics/actions/runs/47108668129/job/144282108739) on `2253d3a`, [Run #2](https://github.com/AshrafHosam/ultralytics/actions/runs/47115536585/job/144285394377) on `f25e20c` (an empty commit, only to run it again), [Run #3](https://github.com/AshrafHosam/ultralytics/actions/runs/47117741499/job/144293196972) on `9b33ec3` (adds the random sets). All runs: [Lab 8 run list](https://github.com/AshrafHosam/ultralytics/actions/workflows/lab8-eval.yml)  
**Runner / runtime / relevant versions:** Ubuntu 24.04, Python 3.12.16, torch 2.15.0 (CPU), Ultralytics 8.4.211 installed from the checked-out fork (`pip install -e .`)  
**Result artifact or report URL (if available):** `lab8-report` in each run (kept for 30 days, so the numbers are copied below)

| Evaluation | Cases evaluated | Primary metric (name, value, units) | Complementary metric / observation |
|---|---:|---|---|
| Size 640, main set | 50 photos, 362 objects | mAP50 **0.624** | recall **0.598**, precision 0.660, 39 to 71 ms per photo |
| Size 320, main set | 50 photos, 362 objects | mAP50 **0.501** | recall **0.426**, precision 0.665, 10 to 18 ms per photo |

All 3 runs passed their checks, and the quality numbers were exactly the same in all of them. The times changed from run to run (each run gets a different shared machine), but 320 was about 4× faster every time.

**Random sets (Run #3):**

| Photos (50 each) | Objects | Classes | mAP50 640 → 320 | Recall 640 → 320 | Precision 640 → 320 |
|---|---:|---:|---|---|---|
| Main set (lowest IDs) | 362 | 59 | 0.624 → 0.501 | 0.598 → 0.426 | 0.660 → 0.665 |
| Random, seed 1 | 331 | 61 | 0.625 → 0.535 | 0.573 → 0.508 | 0.617 → 0.541 |
| Random, seed 2 | 323 | 57 | 0.764 → 0.681 | 0.691 → 0.634 | 0.700 → 0.539 |
| Random, seed 3 | 267 | 53 | 0.679 → 0.532 | 0.550 → 0.439 | 0.763 → 0.726 |

**One meaningful difference or observed failure:** 320 was worse than 640 on mAP50 and recall in every set, so it misses more objects. On the main set its precision stayed about the same (0.660 → 0.665), which made it look like 320 only misses objects. But on the 3 random sets precision dropped too (by 0.04 to 0.16), so it also makes more wrong guesses. I would have missed this with one set of photos. In the main set, small objects suffer most at 320, like ties (0.373 → 0.135) and wine glasses (0.574 → 0.408), and some objects are hard even at 640, like books (0.068), bottles (0.042) and backpacks (0.007).

## 4. Interpretation and engineering decision

**Answer to Q1 (supported by your numbers):** At 640 the detector scored mAP50 0.624 on the main set and 0.624 to 0.764 over all 4 sets, and found 55% to 69% of the labelled objects. It was almost perfect on large, clear objects (bus, airplane, cat: 0.995) and poor on small or crowded ones (books, bottles, backpacks).

**Answer to Q2 (supported by your comparison or alternative evidence):** 320 was about 4 times faster in every run, but worse in all 4 sets: mAP50 dropped by 0.08 to 0.15 and recall by 0.06 to 0.17. It finds fewer objects and, on the random sets, also makes more wrong guesses.

**What I learned from each result:**

- **Same photos, 3 runs:** same scores every time, so the test is repeatable. Only the times changed with the machine, but 320 stayed about 4× faster.
- **Random photos:** the scores changed from set to set, which is normal. But 640 beat 320 in every set, so my decision doesn't rest on one lucky set.
- **The precision surprise:** the first set alone made it look like 320 only misses objects (precision 0.660 → 0.665). The random sets showed it also makes more wrong guesses (precision down by 0.04 to 0.16). Good thing I didn't stop at one set.

**Main limitation / validity concern:** Each set is only 50 photos, and many classes have just 1 or 2 objects, so the scores move a lot between sets (mAP50 at 640 from 0.624 to 0.764) and single-class numbers are unreliable (a few even look better at 320). 4 sets show how much it varies, but they are too few for exact statistics, and these are not official benchmark results. The times are only reliable as a ratio, because the machine changes between runs.

**Engineering decision and next useful investigation:** Keep 640, because Maya is worried about missed objects and 320 missed more in every set. Use 320 only where speed matters more than finding everything, and only after a bigger test. I would recommend YOLO26n at 640 for common, clearly visible objects on a normal CPU, but not on its own where missing small objects is costly (like books, bottles or small items in busy scenes). Next, I would test on more photos (for example 500) and compare a bigger YOLO26 model on the same photos.

## 5. Final GitHub evidence and contributions

| Item | Link / contribution |
|---|---|
| Final `LAB8_ANALYSIS.md` URL | https://github.com/AshrafHosam/ultralytics/blob/semester-investigation/LAB8_ANALYSIS.md |
| Pull request URL | https://github.com/AshrafHosam/ultralytics/pull/2 |
| Merged-commit URL | https://github.com/AshrafHosam/ultralytics/commit/05cbf67d15e03a1bb454505534d7a1cec7fb9e13 |
| Student 1 — meaningful contribution and commit link(s) | Ashraf Hossam: evaluation script and workflow [`2253d3a`](https://github.com/AshrafHosam/ultralytics/commit/2253d3a9239dc4bf5dfdcf818d83f372d324da7a), random sets [`9b33ec3`](https://github.com/AshrafHosam/ultralytics/commit/9b33ec365ee8b50aa68857789eac171475480bb6), and this analysis |
| Student 2 — meaningful contribution and commit link(s), if applicable | individual |
| LLM assistance used (if any), and how its output was checked | Claude helped me plan the test and write the script and workflow. I checked where the data and model come from, how the metrics are calculated in the fork's code, and that the run's checks passed before I used the numbers. |
