# Lab #8 — AI Output Quality Investigation

**In short:** I tested how well YOLO's small pretrained detector finds objects in 50 real photos that people had labelled. At the normal image size (640) it finds about 60% of the objects. At a smaller size (320) it runs 4 times faster but misses many more objects, so I keep 640.

## 1. Team and evaluation goal

| Field | Details |
|---|---|
| Team / student(s) and GitHub handle(s) | individual: Ashraf Hossam — [@AshrafHosam](https://github.com/AshrafHosam) |
| Fork / `semester-investigation` branch | https://github.com/AshrafHosam/ultralytics/tree/semester-investigation (work done on `lab8-ashraf`) |
| Evaluated system, source component link | YOLO's object detector, model `yolo26n.pt`, measured with the fork's validator [`detect/val.py`](https://github.com/AshrafHosam/ultralytics/blob/2253d3a9239dc4bf5dfdcf818d83f372d324da7a/ultralytics/models/yolo/detect/val.py). Finding objects in images is the main thing people use YOLO for. |
| Source revision (commit SHA) | [`2253d3a9239dc4bf5dfdcf818d83f372d324da7a`](https://github.com/AshrafHosam/ultralytics/commit/2253d3a9239dc4bf5dfdcf818d83f372d324da7a) |
| Stakeholder concern | Maya (AI Quality Lead): passing tests don't tell her if the detector really finds the objects in real photos. She wants to see how good it is compared to human labels, and if a faster setting is good enough. |
| GQM goal | Analyze **the YOLO26n detector in my fork** for the purpose of **evaluating it**, with respect to **finding objects and placing boxes correctly**, from the viewpoint of **Maya, the AI Quality Lead**, in the context of **50 labelled COCO photos on a GitHub Ubuntu CPU machine**. |

| ID | Focused question | Metric(s) and why appropriate |
|---|---|---|
| **Q1** | How well does the detector find objects at the normal size (640)? | **mAP50** (main metric, 0 to 1, higher is better): how well its boxes match the human boxes. **Recall** (higher is better): how many of the labelled objects it finds, which is Maya's worry about missed objects. |
| **Q2** | If I use a smaller size (320), how much quality do I lose and how much time do I save? | The same two metrics at 320, plus the time per image. |

## 2. Evaluation data and procedure

| Item | Your investigation |
|---|---|
| Dataset and official source link | COCO 2017 validation set, https://cocodataset.org (Lin et al., "Microsoft COCO: Common Objects in Context", 2014), with its official label file `instances_val2017.json`. |
| Reference outcome / ground truth and its limitations | Boxes and class names drawn by people. Limits: boxes marked "crowd" are left out, so finding something inside a crowd counts as a mistake; a few objects may not be labelled at all. |
| Size evaluated (users/items, ratings, queries or images) | 50 photos, 362 labelled objects, 59 of the 80 classes. |
| Train/validation/test split or held-out selection; leakage safeguards | The model was trained on COCO's training photos; I only use validation photos, so it has not seen them. I take the 50 photos with the lowest IDs, so I don't pick them by hand. |
| Model/weights, software version, metric settings (e.g., K, thresholds, label mapping) | `yolo26n.pt` from Ultralytics' release v8.4.0 (sha256 `9b09cc8b…a8ad4fef`), on my fork (Ultralytics 8.4.211). The labels are converted by the fork's own converter (COCO's 91 IDs → 80 classes). Before scoring, the run checks that all 50 photos are there, that the 362 boxes match the label file, and that the class names match. Settings are the fork's defaults (confidence 0.001, overlap 0.7, batch 16). How the score works: a box counts as correct when it covers a human box of the same class by at least 50%; mAP50 and recall are averaged over the 59 classes that appear in the photos. |
| Baseline and comparison configuration (or justified alternative analysis) | Same photos, labels, model and settings. Only the image size changes: **640** (the size the model was trained at) vs **320**. |

## 3. GitHub execution and measured results

**Evaluation script/source URL:** [`lab8/evaluate.py`](https://github.com/AshrafHosam/ultralytics/blob/2253d3a9239dc4bf5dfdcf818d83f372d324da7a/lab8/evaluate.py) and the workflow [`lab8-eval.yml`](https://github.com/AshrafHosam/ultralytics/blob/2253d3a9239dc4bf5dfdcf818d83f372d324da7a/.github/workflows/lab8-eval.yml)  
**GitHub Actions run URL(s):** two runs with no code change in between: Run #1 on commit [`2253d3a`](https://github.com/AshrafHosam/ultralytics/commit/2253d3a9239dc4bf5dfdcf818d83f372d324da7a) and Run #2 on commit [`f25e20c`](https://github.com/AshrafHosam/ultralytics/commit/f25e20c4a4116a23dbc9f813503fe73e343ea920) (an empty commit, only to run it again). Both are in the [Lab 8 run list](https://github.com/AshrafHosam/ultralytics/actions/workflows/lab8-eval.yml).  
**Runner / runtime / relevant versions:** Ubuntu 24.04, Python 3.12.16, torch 2.15.0 (CPU), Ultralytics 8.4.211 from my fork's code  
**Result artifact or report URL (if available):** `lab8-report` in the run (kept for 30 days, so the numbers are copied below)

| Evaluation | Cases evaluated | Primary metric (name, value, units) | Complementary metric / observation |
|---|---:|---|---|
| Size 640 | 50 photos, 362 objects | mAP50 **0.624** | recall **0.598**, precision 0.660; time per photo **70.6 ms** (run #1), **39.3 ms** (run #2) |
| Size 320 | 50 photos, 362 objects | mAP50 **0.501** | recall **0.426**, precision 0.665; time per photo **18.2 ms** (run #1), **10.2 ms** (run #2) |

**Same result twice:** every quality number was exactly the same in both runs. Only the times changed (each run gets a different shared machine), but 320 was 3.9× faster than 640 both times.

**One meaningful difference or observed failure:** At 320 the detector mostly **misses** objects instead of making wrong guesses: recall drops from 0.598 to 0.426, but precision stays the same. Small objects suffer most, like ties (0.373 → 0.135) and wine glasses (0.574 → 0.408). Some objects are hard even at 640, like books (0.068), bottles (0.042) and backpacks (0.007).

## 4. Interpretation and engineering decision

**Answer to Q1 (supported by your numbers):** At 640 the detector scores mAP50 0.624 and finds about 60% of the labelled objects. It does very well on big, clear objects (bus, airplane, cat: 0.995) and badly on small or crowded ones (books, bottles, backpacks).

**Answer to Q2 (supported by your comparison or alternative evidence):** 320 is about 4 times faster (3.9× in both runs), but it is worse: mAP50 drops to 0.501 and recall to 0.426. It finds clearly fewer objects, but the ones it finds are just as reliable.

**Main limitation / validity concern:** 50 photos is a small test, and many classes have only 1 or 2 objects, so the per-class numbers jump around (a few classes even look better at 320). These are not official benchmark results. The times depend on the machine (39 to 71 ms per photo at 640 across the two runs), so only the ratio between the sizes is reliable.

**Engineering decision and next useful investigation:** Keep 640, because Maya is worried about missed objects and 320 misses many more. Use 320 only when speed matters more than finding everything, and only after a bigger test. Next, I would test on more photos (for example 500) and look closer at small objects like books, bottles and ties.

## 5. Final GitHub evidence and contributions

| Item | Link / contribution |
|---|---|
| Final `LAB8_ANALYSIS.md` URL | https://github.com/AshrafHosam/ultralytics/blob/semester-investigation/LAB8_ANALYSIS.md |
| Pull request URL | [TO FILL after opening the PR] |
| Merged-commit URL | [TO FILL after merging] |
| Student 1 — meaningful contribution and commit link(s) | Ashraf Hossam: the evaluation script and workflow [`2253d3a`](https://github.com/AshrafHosam/ultralytics/commit/2253d3a9239dc4bf5dfdcf818d83f372d324da7a), and this analysis |
| Student 2 — meaningful contribution and commit link(s), if applicable | individual |
| LLM assistance used (if any), and how its output was checked | Claude helped me plan the test and write the script and workflow. I checked where the data and model come from, how the metrics are calculated in the fork's code, and that the run's checks passed before I used the numbers. |
