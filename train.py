"""Fine-tune YOLOv8 (COCO-pretrained) on VisDrone. Validation split is used for monitoring and best.pt selection."""
import argparse, json, shutil, platform
import torch, ultralytics
from ultralytics import YOLO
from common import DATA_DIR, RUNS_DIR, WEIGHTS_DIR, SEED

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="yolov8s.pt")
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--lr0", type=float, default=0.01)
ap.add_argument("--lrf", type=float, default=0.01, help="final LR = lr0 * lrf")
ap.add_argument("--optimizer", default="SGD")
ap.add_argument("--momentum", type=float, default=0.937)
ap.add_argument("--weight-decay", type=float, default=0.0005)
ap.add_argument("--patience", type=int, default=100)
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--device", default="")
ap.add_argument("--seed", type=int, default=SEED)
ap.add_argument("--name", default="finetune")
a = ap.parse_args()

model = YOLO(a.model)
model.train(data=str(DATA_DIR / "data.yaml"), epochs=a.epochs, batch=a.batch, imgsz=a.imgsz,
            lr0=a.lr0, lrf=a.lrf, optimizer=a.optimizer, momentum=a.momentum,
            weight_decay=a.weight_decay, patience=a.patience, workers=a.workers,
            device=a.device or None, seed=a.seed, deterministic=True,
            project=str(RUNS_DIR), name=a.name, exist_ok=True, plots=True, val=True)

save_dir = model.trainer.save_dir
cfg = {k: (str(v) if not isinstance(v, (int, float, str, bool, type(None))) else v)
       for k, v in vars(model.trainer.args).items()}
cfg["_environment"] = {"python": platform.python_version(), "torch": torch.__version__,
                       "ultralytics": ultralytics.__version__,
                       "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
(save_dir / "training_config.json").write_text(json.dumps(cfg, indent=2))
shutil.copy(save_dir / "weights" / "best.pt", WEIGHTS_DIR / "best.pt")
print("best.pt ->", WEIGHTS_DIR / "best.pt")
