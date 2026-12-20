AI 375 Computer Vision - Assignment 2
Small Object Detection Using YOLOv8: Baseline vs Fine-Tuned Model (VisDrone)
=============================================================================

1. WHAT THIS PROJECT DOES
-------------------------
Compares a COCO-pretrained YOLOv8 (baseline) with the same architecture fine-tuned on VisDrone2019-DET, on the
same test images, same image size and same metric code. Reports Precision, Recall, mAP@0.5, mAP@0.5:0.95,
inference time and FPS, plus recall by object size, false positives and crowded-scene performance.

2. DATASET
----------
VisDrone2019-DET (https://github.com/VisDrone/VisDrone-Dataset ; Kaggle mirror: banuprasadb/visdrone-dataset).
prepare_data.py downloads the official archives (via the Ultralytics release mirror of the same files) and converts them.
  train    = VisDrone2019-DET-train     6471 images
  val      = VisDrone2019-DET-val        548 images   (monitoring + best.pt selection)
  test     = VisDrone2019-DET-test-dev  1610 images   (final evaluation only; never trained on)
The exact counts actually used are written to datasets/visdrone/split_sizes.json (and appear in the report).
10 classes: pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, motor.
No subset used - full official splits: train 6471 images / 343,204 boxes, val 548 / 38,759, test-dev 1610 / 75,102 (see datasets/visdrone/split_sizes.json).

3. PREPROCESSING
----------------
- VisDrone annotation rows (x, y, w, h, score, category, truncation, occlusion) -> YOLO txt (class cx cy w h, normalised).
- Rows with score = 0 ("ignored regions") and category 0/11 ("ignored"/"others") are dropped.
- Boxes clipped to the image; zero-area boxes removed.
- No manual resizing: Ultralytics letterboxes every image to imgsz (640) for training and evaluation.
- Training augmentation = Ultralytics defaults (mosaic, HSV, flip, scale/translate).

4. HOW THE BASELINE IS SCORED ON VISDRONE
-----------------------------------------
The baseline has 80 COCO classes. Its outputs are mapped person->pedestrian, bicycle->bicycle, car->car,
motorcycle->motor, bus->bus, truck->truck; all other COCO classes are discarded. COCO has no people/van/tricycle/
awning-tricycle, so the baseline cannot get those right. Therefore results are reported in 3 modes:
  all (10 classes, primary) | shared (6 classes both models can predict) | agnostic (class ignored).

5. ENVIRONMENT
--------------
Python 3.10+ ; ultralytics >= 8.4 (training run used 8.4.250) ; PyTorch >= 2.0 ; see requirements.txt.
Reference run: Google Colab. Ultralytics 8.4.250. Model yolov8s.pt, 40 epochs, batch 16, imgsz 640, SGD (lr0 0.01, lrf 0.01,
momentum 0.937, weight decay 0.0005), seed 0, deterministic, workers 2, fraction 1.0 (no extra subsampling at training time).
GPU: NVIDIA Tesla T4 (Colab), Python 3.13.18, PyTorch 2.14.1+cu130, CUDA available.
Random seed: 0 (python/numpy/torch via Ultralytics seed=0, deterministic=True; subset sampling uses the same seed).
GPU training is not bit-for-bit repeatable across different hardware/driver versions; expect small differences.

6. REPRODUCE EVERYTHING
-----------------------
  pip install -r requirements.txt
  python prepare_data.py                                  # download + convert (full dataset)
  python train.py --model yolov8s.pt --epochs 40 --batch 16 --imgsz 640 --optimizer SGD --lr0 0.01 --seed 0
  python evaluate.py --weights yolov8s.pt     --name baseline  --coco-map --imgsz 640
  python evaluate.py --weights weights/best.pt --name finetuned --imgsz 640 --native-val
  python compare.py                                       # tables -> results/, graphs -> figures/
  python visualize.py --baseline yolov8s.pt --finetuned weights/best.pt   # sample detections, confidence table, loss curves
  python make_report.py --student "NAME" --roll "ID" --semester "..." --github "URL"
  python demo.py --source 0 --seconds 20                  # webcam; or --source some_video.mp4 ; add --no-show if headless
Or just run run_all.ipynb top to bottom (set SMOKE = False). Keep the notebook outputs when you save/commit it.

Training (40 epochs, yolov8s, T4 GPU) takes roughly 1-2 hours; evaluation takes a few minutes per model.
Use the same --model for training and the baseline (yolov8n.pt or yolov8s.pt) and the same --imgsz everywhere.

7. FILES
--------
common.py          constants, class names, COCO->VisDrone map
prepare_data.py    download + convert + split-size report
train.py           fine-tuning; writes runs/finetune/training_config.json and weights/best.pt
evalutils.py       matching / AP / per-size / operating-point helpers
evaluate.py        evaluates ONE model on the test split -> results/<name>_metrics.json
compare.py         comparison tables (results/comparison_tables.md, *.csv) and graphs (figures/)
visualize.py       >=6 test images: GT vs baseline vs fine-tuned, confidence comparison, loss curves
demo.py            real-time demo with boxes, labels, confidences and FPS; records mp4
make_report.py     builds Technical_Report.docx from the measured results
weights/best.pt    best fine-tuned weights (selected on the validation split)
runs/finetune/     training logs, results.csv, curves, training_config.json
results/, figures/ all metrics, tables, graphs and sample detections
