## Main comparison (all 10 VisDrone classes, test split, 1610 images / 75102 boxes, imgsz 640)

| Metric                              |   Baseline (COCO-pretrained) |   Fine-tuned (VisDrone) |   Change |
|:------------------------------------|-----------------------------:|------------------------:|---------:|
| Precision                           |                       0.1484 |                  0.431  |   0.2826 |
| Recall                              |                       0.0783 |                  0.3404 |   0.262  |
| mAP@0.5                             |                       0.0567 |                  0.3067 |   0.25   |
| mAP@0.5:0.95                        |                       0.0327 |                  0.1774 |   0.1446 |
| Inference time (ms/img, model only) |                       8.9496 |                  9.1557 |   0.2061 |
| Total time (ms/img, pre+inf+post)   |                      12.6452 |                 12.7882 |   0.143  |
| FPS (batch 1)                       |                      79.0814 |                 78.1972 |  -0.8842 |

## 6 classes both models can predict

| Metric       |   Baseline |   Fine-tuned |   Change |
|:-------------|-----------:|-------------:|---------:|
| Precision    |     0.2474 |       0.5025 |   0.2551 |
| Recall       |     0.1306 |       0.3853 |   0.2547 |
| mAP@0.5      |     0.0946 |       0.3729 |   0.2783 |
| mAP@0.5:0.95 |     0.0546 |       0.2177 |   0.1631 |

## class-agnostic (localisation only)

| Metric       |   Baseline |   Fine-tuned |   Change |
|:-------------|-----------:|-------------:|---------:|
| Precision    |     0.2472 |       0.4231 |   0.1759 |
| Recall       |     0.1469 |       0.3125 |   0.1655 |
| mAP@0.5      |     0.1003 |       0.2772 |   0.1769 |
| mAP@0.5:0.95 |     0.0538 |       0.1577 |   0.1039 |

## Operating point conf >= 0.25, IoU 0.5

| mode     |   P base |   P ft |   R base |   R ft |   FP/img base |   FP/img ft |   conf(TP) base |   conf(TP) ft |   conf(FP) base |   conf(FP) ft |
|:---------|---------:|-------:|---------:|-------:|--------------:|------------:|----------------:|--------------:|----------------:|--------------:|
| all      |    0.632 |  0.649 |    0.102 |  0.434 |         2.771 |      10.925 |           0.535 |         0.635 |           0.407 |         0.424 |
| agnostic |    0.8   |  0.738 |    0.129 |  0.493 |         1.508 |       8.167 |           0.519 |         0.627 |           0.362 |         0.374 |

## Recall by object size

| mode     | object size (sqrt area, original px)   |   n GT |   recall base |   recall ft |
|:---------|:---------------------------------------|-------:|--------------:|------------:|
| all      | small (<32px)                          |  50837 |         0.027 |       0.294 |
| all      | medium (32-96px)                       |  21856 |         0.238 |       0.717 |
| all      | large (>96px)                          |   2409 |         0.443 |       0.816 |
| agnostic | small (<32px)                          |  50837 |         0.036 |       0.34  |
| agnostic | medium (32-96px)                       |  21856 |         0.298 |       0.804 |
| agnostic | large (>96px)                          |   2409 |         0.562 |       0.881 |

## Crowded scenes (>= 57 GT objects/image) vs the rest

| mode     | scenes   |   n images |   mAP50 base |   mAP50 ft |   R@conf base |   R@conf ft |   FP/img base |   FP/img ft |
|:---------|:---------|-----------:|-------------:|-----------:|--------------:|------------:|--------------:|------------:|
| all      | crowded  |        410 |        0.054 |      0.29  |         0.086 |       0.361 |         4.437 |      19.349 |
| all      | other    |       1200 |        0.057 |      0.32  |         0.121 |       0.52  |         2.202 |       8.047 |
| agnostic | crowded  |        410 |        0.106 |      0.298 |         0.109 |       0.409 |         2.151 |      14.561 |
| agnostic | other    |       1200 |        0.095 |      0.267 |         0.153 |       0.593 |         1.288 |       5.982 |