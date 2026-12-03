# Lab 8: evaluate the pretrained YOLO26n detector on the 50 lowest-ID COCO val2017 images, at two input sizes.
# Ground truth: the official COCO val2017 annotations (cocodataset.org), converted to YOLO labels by this fork.
# Usage: python lab8/evaluate.py path/to/instances_val2017.json [seed]
#   no seed: the 50 lowest image IDs; with a seed: 50 random images drawn with that seed
import hashlib
import json
import os
import random
import shutil
import sys
import urllib.request
from pathlib import Path

import ultralytics
from ultralytics import YOLO
from ultralytics.data.converter import convert_coco
from ultralytics.utils import ROOT, YAML

N_IMAGES = 50
SIZES = (640, 320)  # 640 is the size the model was trained at
ANN = Path(sys.argv[1]).resolve()
DATA = Path("lab8_data").resolve()
CONVERTED = Path("coco_converted")
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else None
SAMPLE = "lowest IDs" if SEED is None else f"random sample, seed {SEED}"
REPORT = Path("lab8_report") / ("lowest_ids" if SEED is None else f"seed_{SEED}")


def sha256(path):
    """Return the SHA-256 hash of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# 1. Pick the images by a fixed rule (no hand-picking): the 50 lowest IDs, or 50 random ones from a seed
coco = json.loads(ANN.read_text())
all_images = sorted(coco["images"], key=lambda im: im["id"])
if SEED is None:
    images = all_images[:N_IMAGES]
else:
    images = sorted(random.Random(SEED).sample(all_images, N_IMAGES), key=lambda im: im["id"])
expected = {im["id"]: 0 for im in images}  # boxes the converter should keep: not crowd, positive size
for a in coco["annotations"]:
    if a["image_id"] in expected and not a.get("iscrowd") and a["bbox"][2] > 0 and a["bbox"][3] > 0:
        expected[a["image_id"]] += 1

# 2. Convert the official annotations with this fork's converter (91 COCO category IDs -> 80 classes)
assert not CONVERTED.exists(), "start from a clean folder"
convert_coco(labels_dir=str(ANN.parent), save_dir=str(CONVERTED), cls91to80=True)

# 3. Download the 50 images and copy their labels into a small YOLO dataset
img_dir, lbl_dir = DATA / "images" / "val2017", DATA / "labels" / "val2017"
img_dir.mkdir(parents=True, exist_ok=True)
lbl_dir.mkdir(parents=True, exist_ok=True)
problems = []
for im in images:
    urllib.request.urlretrieve(im["coco_url"], img_dir / im["file_name"])
    src = CONVERTED / "labels" / "val2017" / Path(im["file_name"]).with_suffix(".txt").name
    lines = src.read_text().splitlines() if src.exists() else []
    if lines:
        shutil.copy(src, lbl_dir / src.name)
    if len(lines) != expected[im["id"]]:
        problems.append(f"image {im['id']}: {len(lines)} label boxes, but {expected[im['id']]} in the JSON")

# 4. Checks before scoring: all images present, labels match the JSON, class names match everywhere
model = YOLO("yolo26n.pt")
json_names = [c["name"] for c in sorted(coco["categories"], key=lambda c: c["id"])]
yaml_names = list(YAML.load(ROOT / "cfg/datasets/coco.yaml")["names"].values())
model_names = list(model.names.values())
if not json_names == yaml_names == model_names:
    problems.append("class names differ between the COCO JSON, the fork's coco.yaml and the model")
n_found = len(list(img_dir.glob("*.jpg")))
if n_found != N_IMAGES:
    problems.append(f"{n_found} images downloaded, expected {N_IMAGES}")
names_match = json_names == yaml_names == model_names
print(
    f"Checks: {n_found} images, {sum(expected.values())} labeled boxes, "
    f"{sum(v > 0 for v in expected.values())} images with objects, class names match: {names_match}"
)
if problems:
    print("Checks FAILED:", *problems, sep="\n  ")
    sys.exit(1)

# 'train' is required by the YOLO data format; nothing is trained here, the images are only evaluated
YAML.save(
    DATA / "data.yaml",
    {"path": str(DATA), "train": "images/val2017", "val": "images/val2017", "names": dict(enumerate(yaml_names))},
)

# 5. Evaluate the same images at both sizes; every other setting stays at the fork's default
results = {
    size: model.val(data=str(DATA / "data.yaml"), imgsz=size, device="cpu", batch=16, plots=False) for size in SIZES
}

# 6. Report
info = {
    "commit": os.environ.get("GITHUB_SHA", "local"),
    "ultralytics": f"{ultralytics.__version__} from {ultralytics.__file__}",
    "weights": f"yolo26n.pt sha256 {sha256(model.ckpt_path)}",
    "annotations": f"{ANN.name} sha256 {sha256(ANN)}",
    "images": f"{N_IMAGES} images of COCO val2017, {SAMPLE} (IDs {images[0]['id']} to {images[-1]['id']})",
}
rows = [
    "| Setting | Images | Labeled boxes | Classes | mAP50 | Recall | Precision | mAP50-95 | ms per image |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
]
summary = {}
for size, m in results.items():
    ms = m.speed["preprocess"] + m.speed["inference"] + m.speed["postprocess"]
    summary[size] = {
        "images": N_IMAGES,
        "boxes": int(m.nt_per_class.sum()),
        "classes": len(m.ap_class_index),
        "mAP50": float(m.box.map50),
        "recall": float(m.box.mr),
        "precision": float(m.box.mp),
        "mAP50-95": float(m.box.map),
        "ms_per_image": ms,
        "speed": m.speed,
    }
    s = summary[size]
    rows.append(
        f"| imgsz={size} | {s['images']} | {s['boxes']} | {s['classes']} | {s['mAP50']:.3f} | "
        f"{s['recall']:.3f} | {s['precision']:.3f} | {s['mAP50-95']:.3f} | {ms:.1f} |"
    )
big, small = results[SIZES[0]], results[SIZES[1]]
per_class = ["| Class | Labeled boxes | AP50 at 640 | AP50 at 320 | Change |", "|---|---:|---:|---:|---:|"]
changes = [
    (big.names[c], int(big.nt_per_class[c]), float(big.box.ap50[i]), float(small.box.ap50[i]))
    for i, c in enumerate(big.ap_class_index)
]
for name, n, a, b in sorted(changes, key=lambda r: r[3] - r[2]):
    per_class.append(f"| {name} | {n} | {a:.3f} | {b:.3f} | {b - a:+.3f} |")

report = "\n".join([*(f"- {k}: {v}" for k, v in info.items()), "", *rows, "", *per_class])
print("\n" + report)
REPORT.mkdir(parents=True, exist_ok=True)
(REPORT / "lab8_results.md").write_text(report + "\n")
(REPORT / "lab8_results.json").write_text(json.dumps({"info": info, "results": summary}, indent=2))

# One summary line per sample, collected over all runs of this script
line = (
    f"| {SAMPLE} | "
    + " | ".join(
        f"{summary[size]['boxes']} | {summary[size]['mAP50']:.3f} | {summary[size]['recall']:.3f}" for size in SIZES
    )
    + " |"
)
with open(REPORT.parent / "summary.md", "a", encoding="utf-8") as f:
    f.write(line + "\n")
print("SUMMARY", line)
