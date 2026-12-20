"""Shared constants/helpers for the VisDrone + YOLOv8 small-object assignment."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "datasets" / "visdrone"
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
RUNS_DIR = ROOT / "runs"
WEIGHTS_DIR = ROOT / "weights"

SEED = 0

# VisDrone2019-DET categories 1..10 -> YOLO ids 0..9 (0 = ignored region, 11 = others are dropped)
CLASSES = ["pedestrian", "people", "bicycle", "car", "van",
           "truck", "tricycle", "awning-tricycle", "bus", "motor"]

# COCO id -> VisDrone id. Used ONLY to score the COCO-pretrained baseline on VisDrone.
# COCO has no equivalent for people (standing group), van, tricycle, awning-tricycle.
COCO_TO_VISDRONE = {0: 0,   # person     -> pedestrian
                    1: 2,   # bicycle    -> bicycle
                    2: 3,   # car        -> car
                    3: 9,   # motorcycle -> motor
                    5: 8,   # bus        -> bus
                    7: 5}   # truck      -> truck
SHARED_CLASSES = sorted(COCO_TO_VISDRONE.values())  # classes both models can in principle predict

for d in (RESULTS_DIR, FIG_DIR, RUNS_DIR, WEIGHTS_DIR):
    d.mkdir(parents=True, exist_ok=True)
