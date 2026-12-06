# Shrey Singh (84334531)

# Advanced Object Detection and Comparative Study using YOLOv11

**CMPE 401 – Instructor-defined Project 1**
*Design, Optimization, and Comparative Evaluation of Modern YOLO Models for Real-World Object Detection*

![Final model predictions on VisDrone validation images](results/run2_yolo11n_960/val_batch0_pred.jpg)

*Predictions from my final model (YOLO11n trained at 960 px) on VisDrone validation images.*

## Contents

1. [Background and objective](#1-background-and-objective)
2. [Dataset](#2-dataset)
3. [Models and setup](#3-models-and-setup)
4. [How to run](#4-how-to-run)
5. [Part I: Baseline](#part-i-baseline)
6. [Part II: Loss curve and fitting analysis](#part-ii-loss-curve-and-fitting-analysis)
7. [Part III: Controlled experiments](#part-iii-controlled-experiments)
8. [Part IV: Improvement cycle](#part-iv-improvement-cycle)
9. [Part V: YOLO11n vs YOLOv8n](#part-v-yolo11n-vs-yolov8n)
10. [Final results on test-dev](#final-results-on-test-dev)
11. [Key findings](#key-findings)
12. [Limitations and future work](#limitations-and-future-work)
13. [Project log](#project-log)

## 1. Background and objective

Real-time object detection is used in self-driving cars, robotics, surveillance, industrial inspection and smart cities. The YOLO family from Ultralytics is one of the most popular real-time detectors, and newer versions like YOLO11 aim to improve the speed–accuracy trade-off and small-object detection.

Drone images are a hard test for this, because the scenes are crowded and most objects are very small. In this project I fine-tuned YOLO11 on drone images and tried to understand what limits its performance. I did this in five steps:

1. Trained a YOLO11 baseline and recorded its losses and metrics (Part I).
2. Used the loss curves to check for overfitting or underfitting (Part II).
3. Ran controlled experiments, changing one setting at a time (Part III).
4. Did one improvement cycle based on a deep learning principle (Part IV).
5. Compared YOLO11 with YOLOv8 (Part V).

## 2. Dataset

I used [VisDrone-DET](https://github.com/VisDrone/VisDrone-Dataset), the image detection subset (Task 1). The images were taken by drones over 14 different cities in China.

| Split | Images | Labelled Objects | Used for |
|---|---|---|---|
| Train | 6,471 | – | Training |
| Validation | 548 | 38,759 | Comparing runs and making all decisions |
| Test-dev | 1,610 | 75,102 | Final score only, once, at the end |

There are 10 classes: pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus and motor. The classes are unbalanced: the validation set has 14,064 cars but only 251 buses. Ultralytics downloads and converts the dataset automatically with `VisDrone.yaml`.

The test-challenge split was optional, and its labels are not public, so I did not use it.

## 3. Models and setup

**How YOLO works.** YOLO is a one-stage detector: it finds all objects in one pass over the image. The image goes through a **backbone** (convolution layers that extract features), a **neck** (combines features from different layers) and a **head** (predicts boxes and class scores at three scales, for small, medium and large objects). Duplicate boxes are then removed with non-maximum suppression. Training minimises three losses together: **box loss** (how well the predicted box overlaps the real one), **cls loss** (whether the class is right) and **dfl loss** (distribution focal loss, which refines where each box edge is placed). The total loss in my plots is the sum of these three.

**Models used** (pretrained on COCO; parameters and GFLOPs at 640 px are from the notebook model summaries):

| Model | Parameters | GFLOPs | Used in |
|---|---|---|---|
| YOLO11n | 2.6M | 6.4 | Baseline, Part III Experiment A, Part IV |
| YOLO11s | 9.4M | 21.4 | Part III Experiment B |
| YOLOv8n | 3.1M | 8.6 | Part V |

**Settings shared by every run** (unless the experiment changes it):

| Setting | Value |
|---|---|
| Epochs | 25 (limited by free Colab GPU time) |
| Batch size | 16 |
| Image size | 640 |
| Seed | 0 |
| Optimizer | AdamW, lr 0.000714, momentum 0.9 (chosen automatically by Ultralytics) |
| LR schedule | Linear, final lr = 0.01 × starting lr |
| Augmentation | Ultralytics defaults; mosaic turned off for the last 5 epochs |
| Model kept | `best.pt`, the epoch with the best validation score (Ultralytics bases this mainly on mAP50-95) |

All results in the tables come from re-scoring `best.pt` on the validation set after training. These numbers are slightly lower than the ones Ultralytics prints at the end of training (for the baseline, mAP50 0.287 vs 0.296), so I used the re-scored ones everywhere to keep the comparisons consistent.

**Environment:** Google Colab, Tesla T4 GPU, Ultralytics 8.4.208, Python 3.13.

## 4. How to run

**Repository structure**

```
notebooks/
  01_baseline_yolo11n_640.ipynb    Part I and II
  02_yolo11n_960.ipynb             Part III, Experiment A
  03_yolo11s_640.ipynb             Part III, Experiment B
  04_yolo11n_960_coslr.ipynb       Part IV
  05_yolov8n_640.ipynb             Part V
  final_evaluation.ipynb           test-dev results for all models
results/                           plots and CSV results for every run
weights/                           trained baseline and final model
requirements.txt
```

**Steps**

1. Open a notebook from `notebooks/` in Google Colab and set the runtime to T4 GPU.
2. Run all cells. Results are saved to Google Drive. If Colab disconnects, run the cells again and training continues from the last saved epoch.
3. After all five runs, run `final_evaluation.ipynb` to score every model on test-dev.

The only cell that changes between runs is the settings cell at the top (`RUN_NAME`, `MODEL`, `IMGSZ`, `COS_LR`).

**Using the trained model** (in Colab, or locally after `pip install -r requirements.txt`):

```python
from ultralytics import YOLO

model = YOLO("weights/run2_yolo11n_960.pt")
results = model.predict("image.jpg", imgsz=960)
results[0].show()
```

The baseline and final model weights are in `weights/`. The other runs can be reproduced with their notebooks.

---

## Part I: Baseline

**Model:** YOLO11n, 640 px, 25 epochs. Training took 0.43 h.

| Precision | Recall | mAP50 | mAP50-95 | Train loss | Val loss | Best epoch |
|---|---|---|---|---|---|---|
| 0.416 | 0.314 | 0.287 | 0.160 | 3.41 | 3.51 | 25 |

### Training and validation loss

![Baseline training and validation loss](results/run1_baseline_yolo11n_640/loss_curves.png)

### Validation metrics per epoch

![Baseline precision, recall and mAP per epoch](results/run1_baseline_yolo11n_640/metric_curves.png)

### Per-class results

| Class | Objects | Precision | Recall | mAP50 |
|---|---|---|---|---|
| car | 14,064 | 0.575 | 0.741 | 0.708 |
| bus | 251 | 0.549 | 0.388 | 0.392 |
| van | 1,975 | 0.428 | 0.348 | 0.327 |
| motor | 4,886 | 0.425 | 0.366 | 0.312 |
| pedestrian | 8,844 | 0.414 | 0.349 | 0.299 |
| truck | 750 | 0.421 | 0.285 | 0.269 |
| people | 5,125 | 0.470 | 0.231 | 0.222 |
| tricycle | 1,045 | 0.379 | 0.220 | 0.191 |
| awning-tricycle | 532 | 0.262 | 0.120 | 0.087 |
| bicycle | 1,287 | 0.235 | 0.090 | 0.060 |

### Confusion matrix

![Baseline confusion matrix](results/run1_baseline_yolo11n_640/confusion_matrix_normalized.png)

Cars are detected well (0.82 on the diagonal), but small classes are often missed completely. The "background" row shows 0.42 of pedestrians, 0.42 of people and 0.44 of bicycles were not detected. Similar classes also get mixed up: 0.57 of vans are predicted as cars.

---

## Part II: Loss curve and fitting analysis

![Baseline training vs validation loss by component](results/run1_baseline_yolo11n_640/loss_curves_by_part.png)

**Convergence.** All three training and validation losses go down over the run, with only small bumps along the way. mAP rises quickly for the first 10 epochs and then slowly. The best epoch was the last one (25), so the model had not fully converged, but the curves were flattening out.

Two things in the curves come from the training setup, not the model:

- Validation loss is lower than training loss for most of training. Training images are augmented (mosaic, flips, colour changes), so they are harder than the plain validation images.
- Training loss drops suddenly around epoch 21. That is when mosaic augmentation is turned off.

**Overfitting.** No. Validation loss never shows a lasting rise, and the validation metrics were still improving at the end.

**Underfitting.** Yes. Both losses stay high and close together, and the scores are low (recall 0.314, mAP50-95 0.160). Because the training loss itself stays high, the model isn't fitting even the training data well. That is underfitting, not memorising.

**Causes:**

- **Model capacity.** YOLO11n is the smallest YOLO11 model (2.6M parameters). It does not have enough capacity to separate similar classes in crowded scenes, for example vans and cars.
- **Dataset size and class imbalance.** 6,471 training images is a fairly small dataset for 10 classes, and the classes are unbalanced (14,064 cars vs 251 buses in validation). Rare, small classes like awning-tricycle (532 objects) score very low. Bus is also rare but scores much better (0.392), because buses are large, which shows object size matters as much as the number of examples.
- **Small objects.** Every image is resized to 640 px, so small objects lose detail. This is why pedestrians, people and bicycles are missed most often.

Since the model is underfitting, the right fix is to give it **more information** (higher resolution) or **more capacity** (a larger model), not more regularization. These are the two experiments in Part III.

---

## Part III: Controlled experiments

One round of two experiments. Each changes **one setting** compared with the baseline; everything else is the same.

### Experiment A: Image size 640 → 960

| Setting | Baseline | Experiment A |
|---|---|---|
| Model | YOLO11n | YOLO11n |
| **Image size** | **640** | **960** |
| Epochs / batch / seed | 25 / 16 / 0 | 25 / 16 / 0 |
| Optimizer, LR schedule, augmentation | shared | shared |

| Run | Precision | Recall | mAP50 | mAP50-95 | Training time |
|---|---|---|---|---|---|
| Baseline (640) | 0.416 | 0.314 | 0.287 | 0.160 | 0.43 h |
| 960 px | 0.507 | 0.394 | **0.391** | **0.230** | 0.89 h |

![mAP per epoch, baseline vs 960 px](results/run2_yolo11n_960/comparison_curves.png)

| Class | Baseline mAP50 | 960 px mAP50 |
|---|---|---|
| pedestrian | 0.299 | 0.443 |
| people | 0.222 | 0.333 |
| bicycle | 0.060 | 0.151 |
| car | 0.708 | 0.794 |
| van | 0.327 | 0.432 |
| truck | 0.269 | 0.361 |
| tricycle | 0.191 | 0.255 |
| awning-tricycle | 0.087 | 0.140 |
| bus | 0.392 | 0.530 |
| motor | 0.312 | 0.466 |

![Confusion matrix, 960 px](results/run2_yolo11n_960/confusion_matrix_normalized.png)

**Analysis.** All metrics improved, and every class improved. Compared with where they started, the small classes improved the most: bicycle more than doubled (0.060 → 0.151) and pedestrian went from 0.299 to 0.443, while car, the easiest class, went from 0.708 to 0.794. The confusion matrix shows fewer missed objects: missed pedestrians dropped from 0.42 to 0.25, people from 0.42 to 0.27 and bicycles from 0.44 to 0.29. Class confusion is still there, though: 0.51 of vans are still predicted as cars. The cost is training time (0.89 h vs 0.43 h), and GPU memory reached 13.5 GB of the T4's 15 GB. There was still no overfitting.

### Experiment B: Model size YOLO11n → YOLO11s

| Setting | Baseline | Experiment B |
|---|---|---|
| **Model** | **YOLO11n (2.6M params)** | **YOLO11s (9.4M params)** |
| Image size | 640 | 640 |
| Epochs / batch / seed | 25 / 16 / 0 | 25 / 16 / 0 |
| Optimizer, LR schedule, augmentation | shared | shared |

| Run | Precision | Recall | mAP50 | mAP50-95 | Train loss | Val loss | Training time |
|---|---|---|---|---|---|---|---|
| Baseline (11n) | 0.416 | 0.314 | 0.287 | 0.160 | 3.41 | 3.51 | 0.43 h |
| YOLO11s | 0.510 | 0.376 | **0.373** | **0.215** | 3.04 | 3.17 | 0.66 h |

![mAP and validation loss per epoch, baseline vs YOLO11s](results/run3_yolo11s_640/comparison_curves.png)

![Confusion matrix, YOLO11s](results/run3_yolo11s_640/confusion_matrix_normalized.png)

**Analysis.** Both training and validation loss went down (3.41 → 3.04 training, 3.51 → 3.17 validation), which supports the diagnosis that the baseline was limited by capacity. All metrics and every class improved. Compared with Experiment A, the bigger model helped the vehicle classes slightly more (van 0.437 vs 0.432, truck 0.367 vs 0.361) but the small classes less (bicycle 0.120 vs 0.151, pedestrian 0.408 vs 0.443). Vans predicted as cars dropped from 0.57 to 0.48, so the bigger model separates similar vehicles a bit better. Small objects are still often missed (0.35 of pedestrians and bicycles, 0.37 of people), most likely because a bigger model cannot recover detail lost when the image is shrunk to 640 px. Validation loss kept falling, so there was no overfitting.

### Part III summary

Both changes reduced underfitting. **Higher resolution gave the bigger gain** (mAP50 0.391 vs 0.373) while keeping the small 2.6M-parameter model, and it helped small objects the most. The bigger model helped all classes more evenly. I used the 960 px model as the starting point for Part IV.

---

## Part IV: Improvement cycle

**1. Baseline.** The 960 px YOLO11n model from Experiment A (mAP50 0.391, mAP50-95 0.230). Its best epoch was the last one, so it was still improving and was undertrained.

**2. Experimental settings.** Same as the baseline: YOLO11n, 960 px, 25 epochs, batch 16, seed 0, AdamW, same starting and final learning rate.

**3. Controlled modification.** Changed the learning-rate schedule from **linear** to **cosine** (`cos_lr=True`). Nothing else changed.

**Justification:** The learning rate controls how big each weight update is. Compared with a linear schedule, a cosine schedule keeps the learning rate higher during the first half of training, so the model makes bigger steps while it is still far from a good solution. In the second half it is lower than linear, so the model spends more of the last epochs making small, careful updates. Since the baseline was still improving at epoch 25, I expected this to get more out of the same number of epochs.

**4. Evaluation.**

| Run | Precision | Recall | mAP50 | mAP50-95 | Train loss | Val loss | Training time |
|---|---|---|---|---|---|---|---|
| Linear LR (baseline) | 0.507 | 0.394 | 0.391 | 0.230 | 3.24 | 3.35 | 0.89 h |
| Cosine LR | 0.510 | 0.395 | 0.388 | 0.229 | 3.25 | 3.35 | 0.94 h |

![mAP and validation loss per epoch, linear vs cosine](results/run4_yolo11n_960_coslr/comparison_curves.png)

**5. Analysis.** There was no real difference. The metrics moved by less than 0.004 in both directions, and the curves almost lie on top of each other. Per class, the changes were also tiny and mixed (the largest was bus, −0.014). I think there are two reasons. First, both schedules start and end at the same learning rate, so over 25 epochs their shapes are not very different. Second, AdamW already adapts the step size for each weight on its own, so changing the overall schedule shape has less effect.

**6. Conclusion.** The cosine schedule did not improve the model. The learning-rate schedule is not what limits performance on this task; resolution and model capacity (Part III) matter much more. I kept the linear-schedule model as the final model, since it is simpler and scored slightly higher on validation.

---

## Part V: YOLO11n vs YOLOv8n

Both models were trained with exactly the same baseline settings (640 px, 25 epochs, batch 16, seed 0).

| Metric | YOLO11n | YOLOv8n |
|---|---|---|
| Parameters | 2.6M | 3.1M |
| GFLOPs | 6.4 | 8.6 |
| Weights file size | 5.5 MB | 6.5 MB |
| Precision (val) | 0.416 | 0.419 |
| Recall (val) | 0.314 | 0.314 |
| mAP50 (val) | 0.287 | 0.287 |
| mAP50-95 (val) | 0.160 | 0.159 |
| mAP50 (test-dev) | 0.251 | 0.243 |
| mAP50-95 (test-dev) | 0.137 | 0.133 |
| Training time | 0.43 h | 0.40 h |
| Inference time (same session) | 2.10 ms | 2.13 ms |

![mAP and validation loss per epoch, YOLO11n vs YOLOv8n](results/run5_yolov8n_640/comparison_curves.png)

<table>
<tr><th>YOLO11n confusion matrix</th><th>YOLOv8n confusion matrix</th></tr>
<tr><td><img src="results/run1_baseline_yolo11n_640/confusion_matrix_normalized.png" width="420"></td><td><img src="results/run5_yolov8n_640/confusion_matrix_normalized.png" width="420"></td></tr>
</table>

**Analysis.** On validation the two models are almost identical in accuracy and speed, and their training curves overlap. YOLO11n is slightly better on test-dev (mAP50 0.251 vs 0.243). The main advantage of YOLO11n is efficiency: it reaches the same accuracy with fewer parameters (2.6M vs 3.1M) and fewer GFLOPs (6.4 vs 8.6). On this dataset, changing the image size or model size (Part III) made a much bigger difference than changing the YOLO version.

---

## Final results on test-dev

All models were scored once on test-dev, after all training and decisions were done (`final_evaluation.ipynb`, all in the same session).

| Run | Model | Image size | Precision | Recall | mAP50 | mAP50-95 | Inference |
|---|---|---|---|---|---|---|---|
| **Part III Exp. A – 960 px (final)** | YOLO11n | 960 | 0.436 | 0.363 | **0.330** | **0.188** | 5.30 ms |
| Part IV – 960 px + cosine | YOLO11n | 960 | 0.442 | 0.364 | 0.331 | 0.188 | 5.26 ms |
| Part III Exp. B – YOLO11s | YOLO11s | 640 | 0.443 | 0.346 | 0.316 | 0.179 | 5.52 ms |
| Baseline | YOLO11n | 640 | 0.380 | 0.284 | 0.251 | 0.137 | 2.15 ms |
| Part V – YOLOv8n | YOLOv8n | 640 | 0.373 | 0.278 | 0.243 | 0.133 | 2.19 ms |

![Test-dev results for all runs](results/final/test_dev_comparison.png)

**Final model: YOLO11n at 960 px.** I chose it using the validation results. The cosine run is 0.001 higher on test-dev, which is too small to matter, and choosing a model based on test-dev would defeat the purpose of keeping it separate. Apart from the 960 px runs swapping places by 0.001, the ranking on test-dev is the same as on validation. Every model scores lower on test-dev than on validation.

![Test-dev confusion matrix, final model](results/final/test_dev_confusion_matrix_run2.png)

## Key findings

1. **The baseline underfits.** None of the runs showed overfitting; validation loss never showed a lasting rise in any run.
2. **Higher image resolution gave the biggest improvement.** 640 → 960 px raised test-dev mAP50 from 0.251 to 0.330, mainly by missing fewer small objects.
3. **A larger model also helped.** YOLO11s reached 0.316 test-dev mAP50 and improved classes more evenly, but it has 9.4M parameters instead of 2.6M.
4. **The cosine learning-rate schedule made no difference** compared with linear.
5. **YOLO11n matches YOLOv8n** in accuracy on validation (and is slightly ahead on test-dev) with fewer parameters and GFLOPs.

## Limitations and future work

- Each setting was trained once (seed 0), so very small differences may be noise. Repeating runs with different seeds would fix this.
- Only 25 epochs were used because of free Colab limits, and every model was still improving slightly at the end.
- YOLO11s at 960 px was not tested. YOLO11n at 960 px already used 13.5 GB of the T4's 15 GB, so the larger model would likely run out of memory.
- Small-object detection could be improved further with tiled inference (e.g. SAHI), which splits large images into smaller tiles.
- The VisDrone test-challenge set was not evaluated.

## Project log

| Notebook | Purpose | Training time |
|---|---|---|
| `01_baseline_yolo11n_640` | Baseline and fitting analysis | 0.43 h |
| `02_yolo11n_960` | Experiment A: image size | 0.89 h |
| `03_yolo11s_640` | Experiment B: model size | 0.66 h |
| `04_yolo11n_960_coslr` | Part IV: cosine LR schedule | 0.94 h |
| `05_yolov8n_640` | Part V: YOLOv8n comparison | 0.40 h |
| `final_evaluation` | Test-dev results for all models | – |

## References

- Ultralytics YOLO11: https://docs.ultralytics.com/models/yolo11/
- Ultralytics VisDrone dataset: https://docs.ultralytics.com/datasets/detect/visdrone/
- Ultralytics GitHub: https://github.com/ultralytics/ultralytics
- VisDrone dataset: https://github.com/VisDrone/VisDrone-Dataset
