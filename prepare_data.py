"""Download VisDrone2019-DET and convert it to YOLO format.

Splits (official VisDrone2019-DET): train=6471, val=548, test-dev=1610 images.
The test split used here is `test-dev` (the only test split that ships ground truth).
Use --train-n/--val-n/--test-n to take a seeded random subset (e.g. for a smoke test).
"""
import argparse, json, random, shutil, urllib.request, zipfile
from collections import Counter
from pathlib import Path
from PIL import Image
from common import CLASSES, DATA_DIR, ROOT, SEED

URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-{}.zip"
SPLITS = {"train": "train", "val": "val", "test": "test-dev"}  # our name -> VisDrone zip name


def fetch(zip_name: str, raw: Path) -> Path:
    raw.mkdir(parents=True, exist_ok=True)
    folder = raw / f"VisDrone2019-DET-{zip_name}"
    if folder.exists():
        return folder
    z = raw / f"{folder.name}.zip"
    if not z.exists():
        print(f"downloading {URL.format(zip_name)}")
        urllib.request.urlretrieve(URL.format(zip_name), z)
    print(f"extracting {z.name}")
    with zipfile.ZipFile(z) as f:
        f.extractall(raw)
    return folder


def convert(split: str, zip_name: str, raw: Path, n, seed: int):
    src = fetch(zip_name, raw)
    imgs = sorted((src / "images").glob("*.jpg"))
    total = len(imgs)
    if n and n < total:
        imgs = sorted(random.Random(seed).sample(imgs, n))
    out_i, out_l = DATA_DIR / "images" / split, DATA_DIR / "labels" / split
    for d in (out_i, out_l):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
    cls_count, n_boxes = Counter(), 0
    for img in imgs:
        w, h = Image.open(img).size
        shutil.copy(img, out_i / img.name)
        lines = []
        ann = src / "annotations" / f"{img.stem}.txt"
        if ann.exists():
            for row in ann.read_text().strip().splitlines():
                r = row.strip().split(",")
                if len(r) < 6 or r[4] == "0":      # score 0 => "ignored region" in VisDrone-DET
                    continue
                c = int(r[5]) - 1                   # category 0 (ignored) -> -1, 11 (others) -> 10
                x, y, bw, bh = map(float, r[:4])
                if not 0 <= c < len(CLASSES) or bw <= 0 or bh <= 0:
                    continue
                x1, y1, x2, y2 = max(0, x), max(0, y), min(w, x + bw), min(h, y + bh)
                if x2 <= x1 or y2 <= y1:
                    continue
                lines.append(f"{c} {(x1+x2)/2/w:.6f} {(y1+y2)/2/h:.6f} {(x2-x1)/w:.6f} {(y2-y1)/h:.6f}")
                cls_count[CLASSES[c]] += 1
        (out_l / f"{img.stem}.txt").write_text("\n".join(lines))
        n_boxes += len(lines)
    print(f"{split}: {len(imgs)}/{total} images, {n_boxes} boxes")
    return {"images_used": len(imgs), "images_available": total, "boxes": n_boxes,
            "boxes_per_class": dict(cls_count), "source_zip": f"VisDrone2019-DET-{zip_name}.zip"}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=str(ROOT / "raw"))
    ap.add_argument("--train-n", type=int, default=0, help="0 = all 6471")
    ap.add_argument("--val-n", type=int, default=0, help="0 = all 548")
    ap.add_argument("--test-n", type=int, default=0, help="0 = all 1610")
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()
    raw = Path(a.raw_dir)
    sizes = {s: convert(s, z, raw, n, a.seed)
             for (s, z), n in zip(SPLITS.items(), (a.train_n, a.val_n, a.test_n))}
    sizes["seed"] = a.seed
    (DATA_DIR / "split_sizes.json").write_text(json.dumps(sizes, indent=2))
    yaml = (f"path: {DATA_DIR}\ntrain: images/train\nval: images/val\ntest: images/test\n"
            f"nc: {len(CLASSES)}\nnames:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)))
    (DATA_DIR / "data.yaml").write_text(yaml)
    print("wrote", DATA_DIR / "data.yaml")
