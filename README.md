# Small-Object Detection from Drones with YOLO11

CMPE 401, Instructor-defined Project 1: *Design, Optimization, and Comparative Evaluation of Modern YOLO Models for Real-World Object Detection*

![Predictions of the final model (YOLO11n at 960 px) on VisDrone validation images](results/run2_yolo11n_960/val_batch0_pred.jpg)

*My final model (YOLO11n trained at 960 px) running on a batch of VisDrone validation images.*

## Summary

In this project I fine-tuned Ultralytics YOLO11 on VisDrone, a dataset of photos taken from drones where most of the objects are tiny. I didn't just want a final score. I wanted to understand why the model performs the way it does and what actually helps it. I trained five models on a free Colab T4, changed one thing at a time between them, and only touched the test-dev split once, at the very end.

The short version: the baseline underfits, and the two things that helped were giving the model more pixels (a bigger input image) and giving it more parameters (a bigger model). Of the two, the bigger input image helped more. Changing the learning-rate schedule did nothing, and YOLO11n turned out to be just as accurate as the older YOLOv8n while being smaller.

| Run | What it tests | Test-dev mAP50 | Test-dev mAP50-95 | Parameters |
|---|---|---|---|---|
| 1 | Baseline: YOLO11n, 640 px | 0.251 | 0.137 | 2.6M |
| 2 | Bigger input image: 960 px | **0.330** | **0.188** | 2.6M |
| 3 | Bigger model: YOLO11s | 0.316 | 0.179 | 9.4M |
| 4 | Run 2 with a cosine learning-rate schedule | 0.331 | 0.188 | 2.6M |
| 5 | Older version: YOLOv8n, 640 px | 0.243 | 0.133 | 3.1M |

Run 2 is my final model.

## Contents

- [Objective](#objective)
- [Dataset](#dataset)
- [Models and experiment setup](#models-and-experiment-setup)
- [How to use this repository](#how-to-use-this-repository)
- [Part I: Baseline](#part-i-baseline)
- [Part II: Loss and fitting analysis](#part-ii-loss-and-fitting-analysis)
- [Part III: Controlled experiments](#part-iii-controlled-experiments)
- [Part IV: Improvement cycle](#part-iv-improvement-cycle)
- [Part V: YOLO11n vs YOLOv8n](#part-v-yolo11n-vs-yolov8n)
- [Final results on test-dev](#final-results-on-test-dev)
- [Key findings](#key-findings)
- [Limitations and next steps](#limitations-and-next-steps)
- [What I learned](#what-i-learned)
- [Contributions](#contributions)
- [References](#references)

## Objective

Drone images are a tough case for object detectors. One photo can contain hundreds of objects, most of them only a few dozen pixels across, and a lot of the classes look alike from above. A van and a car, or a bicycle and a motorbike, can be hard to tell apart even for a person.

The goals of the project were to:

1. train a YOLO11 baseline on VisDrone and report its losses and metrics,
2. use the loss curves to work out whether it is overfitting or underfitting, and why,
3. test that diagnosis with controlled experiments,
4. run an improvement cycle based on a deep learning principle, and
5. compare YOLO11 with an older YOLO version under the same conditions.

## Dataset

I used [VisDrone-DET](https://github.com/VisDrone/VisDrone-Dataset), the image detection part of VisDrone. The photos come from drone cameras flying over 14 cities in China, and every object is labelled by hand.

| Split | Images | How I used it |
|---|---|---|
| Train | 6,471 | Training the weights |
| Validation | 548 (38,759 objects) | Scoring every run and making every decision |
| Test-dev | 1,610 (75,102 objects) | One final score per model at the end |

There are ten classes: pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus and motor. They're very unbalanced. The validation set has 14,064 cars but only 251 buses. Ultralytics downloads the dataset and converts the labels by itself through `VisDrone.yaml`, so I didn't have to do any preprocessing.

## Models and experiment setup

I used three pretrained Ultralytics models, all starting from COCO weights:

| Model | Parameters | GFLOPs (640 px) | Used in |
|---|---|---|---|
| YOLO11n | 2.6M | 6.4 | Runs 1, 2, 4 |
| YOLO11s | 9.4M | 21.4 | Run 3 |
| YOLOv8n | 3.1M | 8.6 | Run 5 |

The main rule I followed was that every comparison changes exactly one setting. If two runs differ in more than one way, there's no way to know which change caused the difference.

| Comparison | Runs | The one thing that changes |
|---|---|---|
| Part III, experiment A | 1 vs 2 | Image size, 640 → 960 px |
| Part III, experiment B | 1 vs 3 | Model size, YOLO11n → YOLO11s |
| Part IV | 2 vs 4 | Learning-rate schedule, linear → cosine |
| Part V | 1 vs 5 | Architecture, YOLO11n → YOLOv8n |

Everything else was the same in every run:

| Setting | Value |
|---|---|
| Epochs | 25 |
| Batch size | 16 |
| Seed | 0 |
| Optimizer | AdamW, lr 0.000714, momentum 0.9 (chosen automatically by Ultralytics) |
| Learning-rate schedule | Linear decay to 1% of the start (cosine in run 4 only) |
| Augmentation | Ultralytics defaults, with mosaic turned off for the last 5 epochs (`close_mosaic=5`) |
| Model kept | `best.pt`, the epoch with the best validation mAP50-95 |

A few notes on these choices:

- **Why 25 epochs?** Free Colab sessions don't last long, and the 960 px runs took almost an hour each. 25 epochs was what I could afford for all five runs while keeping them identical. The downside is that every model was still improving a little at the end.
- **Test-dev was only used once.** Every decision in this report was made on the validation set. I scored test-dev only after all five runs were done, so those numbers are an honest look at how the models do on images they've never seen.
- **One scoring method everywhere.** At the end of training Ultralytics prints its own scores, which come out a bit higher than when I re-score `best.pt` afterwards (0.296 vs 0.287 mAP50 for the baseline). The gap is about the same for every run, so I used my re-scored numbers in all the tables to keep things consistent. The precision-recall plots come from Ultralytics' own evaluation, so their numbers are slightly higher than the tables.
- **Inference times.** The times in Parts III and IV were measured in different Colab sessions, so treat them as rough. The final evaluation timed all five models in the same session, and those are the ones I trust.

## How to use this repository

**What I ran it on:** Google Colab with an NVIDIA Tesla T4 (15 GB), Ultralytics 8.4.208, PyTorch 2.14.1 and Python 3.13.

### Repository layout

```
notebooks/
  01_baseline_yolo11n_640.ipynb    Parts I and II
  02_yolo11n_960.ipynb             Part III, experiment A
  03_yolo11s_640.ipynb             Part III, experiment B
  04_yolo11n_960_coslr.ipynb       Part IV
  05_yolov8n_640.ipynb             Part V
  final_evaluation.ipynb           test-dev scores for every model
results/
  run1 ... run5/                   plots, confusion matrix, PR curve, sample predictions,
                                   summary.csv and per_class.csv for each run
  comparisons/                     side-by-side tables for Parts III, IV and V
  final/                           test-dev table and plots
weights/                           trained baseline and final models
requirements.txt
```

All the notebooks are saved with their outputs, so every number in this README can be traced back to the cell that produced it.

### Reproducing a run

1. Open one of the notebooks in `notebooks/` in Google Colab and switch the runtime to a T4 GPU.
2. Run all the cells. The notebook mounts Google Drive and saves everything to `MyDrive/cmpe401_yolo_visdrone_v2/<run name>/`.
3. If Colab disconnects partway through, just run all the cells again. Training picks up from the last finished epoch.
4. Once all five runs are done, run `final_evaluation.ipynb` to score every model on test-dev.

The only cell that changes between runs is the settings cell near the top:

```python
# ===== Change these for each run =====
RUN_NAME = "run2_yolo11n_960"
MODEL    = "yolo11n.pt"
IMGSZ    = 960
COS_LR   = False

# ===== Shared settings: identical in every run =====
DATA = "VisDrone.yaml"; EPOCHS = 25; BATCH = 16; SEED = 0; CLOSE_MOSAIC = 5
```

### Using the trained models

The trained baseline (run 1) and final model (run 2) are in `weights/` (see [`weights/README.md`](weights/README.md)). The other three runs aren't included to keep the repository small, but each one can be retrained with its notebook in `notebooks/` by following the steps above. To run the final model on your own image:

```python
from ultralytics import YOLO

model = YOLO("weights/run2_yolo11n_960.pt")
results = model.predict("drone_photo.jpg", imgsz=960)
results[0].show()
```

---

## Part I: Baseline

The baseline is YOLO11n (2.6M parameters) at 640 px, trained for 25 epochs with the shared settings above. Training took 0.43 hours on the T4.

### Results on the validation set

| Precision | Recall | mAP50 | mAP50-95 | Training loss | Validation loss | Inference |
|---|---|---|---|---|---|---|
| 0.416 | 0.314 | 0.287 | 0.160 | 3.41 | 3.51 | 2.2 ms/image |

The best epoch was the last one, epoch 25. The training and validation losses are the sum of YOLO's three loss terms: box loss (how well the box fits the object), classification loss (whether the class is right) and DFL loss (a second measure of how precisely the box edges are placed).

### Loss curves

![Training vs validation loss, baseline](results/run1_baseline_yolo11n_640/loss_curves.png)

![Loss by component, baseline](results/run1_baseline_yolo11n_640/loss_curves_by_part.png)

### Validation metrics over training

![Precision, recall, mAP50 and mAP50-95 per epoch, baseline](results/run1_baseline_yolo11n_640/metric_curves.png)

### Results per class

| Class | Objects in val | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| car | 14,064 | 0.575 | 0.741 | 0.708 | 0.463 |
| bus | 251 | 0.549 | 0.388 | 0.392 | 0.261 |
| van | 1,975 | 0.428 | 0.348 | 0.327 | 0.219 |
| motor | 4,886 | 0.425 | 0.366 | 0.312 | 0.119 |
| pedestrian | 8,844 | 0.414 | 0.349 | 0.299 | 0.122 |
| truck | 750 | 0.421 | 0.285 | 0.269 | 0.169 |
| people | 5,125 | 0.470 | 0.231 | 0.222 | 0.072 |
| tricycle | 1,045 | 0.379 | 0.220 | 0.191 | 0.102 |
| awning-tricycle | 532 | 0.262 | 0.120 | 0.087 | 0.053 |
| bicycle | 1,287 | 0.235 | 0.090 | 0.060 | 0.019 |

Cars are detected far better than anything else. Bicycles and awning-tricycles are barely detected at all.

![Normalized confusion matrix, baseline](results/run1_baseline_yolo11n_640/confusion_matrix_normalized.png)

Each column of the confusion matrix is a true class, and it shows where that class's objects ended up. The "background" row is the fraction of objects the model missed completely.

![Precision-recall curves per class, baseline](results/run1_baseline_yolo11n_640/BoxPR_curve.png)

The precision-recall plot shows how precision and recall trade off as the confidence threshold changes. The area under each class's curve is its AP, and the average across classes is mAP50.

### Sample predictions

<table>
<tr><th>Ground truth</th><th>Baseline predictions (640 px)</th></tr>
<tr><td><img src="results/run1_baseline_yolo11n_640/val_batch0_labels.jpg" width="420"></td><td><img src="results/run1_baseline_yolo11n_640/val_batch0_pred.jpg" width="420"></td></tr>
</table>

Ultralytics' full summary plot for this run is at [`results/run1_baseline_yolo11n_640/results.png`](results/run1_baseline_yolo11n_640/results.png).

---

## Part II: Loss and fitting analysis

### Convergence

Both losses go down for the whole run. Training loss falls from 4.81 to 3.41 and validation loss from 4.08 to 3.51. The validation metrics climb quickly for the first 10 epochs and then slow down: mAP50 was 0.252 at epoch 10, 0.291 at epoch 20 and 0.296 at epoch 25. Because the best epoch is the last one, the model hadn't fully converged by epoch 25. Still, the last five epochs only added 0.005 mAP50, so the curve is clearly levelling off.

Two things in the loss plot looked wrong to me at first, but they come from how training is set up rather than from the model itself:

- **Validation loss is lower than training loss for the first 20 epochs.** The training images are augmented (four images stitched into one mosaic, plus colour changes and flips), while the validation images are left as they are. So during training the model is being tested on harder images than the validation set.
- **Training loss suddenly drops at epoch 21.** That's where mosaic gets switched off for the last five epochs, so the training images become easier all at once. Validation loss went up slightly at that point (3.54 to 3.57) and then kept falling.

### Is it overfitting?

No. Validation loss never keeps rising, and every validation metric was still improving at the last epoch. A small gap does open up after epoch 21 (training 3.41, validation 3.51), mostly in the classification loss. But it shows up exactly when mosaic is turned off, and validation loss keeps going down during those same epochs. If the model were overfitting, validation loss would be turning upward while training loss kept falling, and that never happens.

### Is it underfitting?

Yes. Both losses stay high and close together, and the scores are low. The model only finds about 31% of the objects (recall 0.314), and mAP50-95 is just 0.160. The model does poorly even on the images it's trained on, so it isn't memorising anything. It just can't get enough out of what it's given.

### Why it underfits

**Model capacity.** YOLO11n is the smallest YOLO11, with about 2.6 million parameters. That isn't much for telling apart ten classes that look similar in busy scenes, and the confusion matrix shows the struggle: 57% of vans are labelled as cars and 22% of bicycles as motor.

**Object size and input resolution.** Most VisDrone objects are small, and every photo (most are well over 1,000 px wide) gets shrunk to 640 px before the network sees it. YOLO's finest detection layer works on 8×8 pixel cells, so a pedestrian that ends up 10 pixels tall barely covers one cell. The small classes get hit hardest. 42% of pedestrians, 42% of people and 44% of bicycles are missed completely. Pedestrian mAP drops from 0.299 at 50% box overlap to 0.076 at 75%, so even the pedestrians it does find are boxed loosely.

**Dataset size and class imbalance.** 6,471 training images isn't a lot for ten classes, and most of the objects are cars. Rare classes like awning-tricycle don't get many examples, and it ends up at 0.087 mAP50, often mixed up with car and tricycle. Object size seems to matter even more than the number of examples, though. Bus has only 251 validation objects but scores 0.392 mAP50, ahead of pedestrian with 8,844, because buses are big.

**Training length.** The metrics were still going up at epoch 25, so more epochs would help a little. The curves are flattening, though, so more epochs alone wouldn't fix the low scores.

### What this means for the next steps

Since the model is underfitting, adding regularisation (stronger augmentation, more weight decay, dropout) would be the wrong move, because those are fixes for overfitting. What should help is giving the model more information or more capacity. That led straight to the two experiments in Part III: a bigger input image so small objects keep more pixels, and a bigger model with more parameters.

---

## Part III: Controlled experiments

This part is one round of two experiments. Each one changes a single setting compared with the Part I baseline and keeps everything else the same.

### Experiment A: image size 640 → 960 px

**Hypothesis (written before training).** At 960 px every object is 1.5 times bigger in each direction inside the network, so more of the small objects should cover more than one 8×8 cell. I expected recall and mAP to go up, especially for the small classes the baseline was missing (pedestrian, people, bicycle).

**Settings**

| Setting | Baseline (run 1) | Experiment A (run 2) |
|---|---|---|
| Model | YOLO11n | YOLO11n |
| **Image size** | **640** | **960** |
| Epochs / batch / seed | 25 / 16 / 0 | 25 / 16 / 0 |
| Optimizer, schedule, augmentation | shared | shared |

**Results on the validation set**

| Run | Precision | Recall | mAP50 | mAP50-95 | Best epoch | Training time | Inference |
|---|---|---|---|---|---|---|---|
| Baseline, 640 px | 0.416 | 0.314 | 0.287 | 0.160 | 25 | 0.43 h | 2.2 ms |
| 960 px | 0.507 | 0.394 | 0.391 | 0.230 | 25 | 0.89 h | 4.9 ms |
| Change | +0.092 | +0.080 | **+0.104 (+36%)** | **+0.071 (+44%)** | | 2.1× | 2.2× |

![mAP per epoch, baseline vs 960 px](results/run2_yolo11n_960/comparison_curves.png)

**Per-class mAP50, sorted by relative gain**

| Class | Baseline | 960 px | Change | Relative |
|---|---|---|---|---|
| bicycle | 0.060 | 0.151 | +0.091 | +153% |
| awning-tricycle | 0.087 | 0.140 | +0.053 | +62% |
| people | 0.222 | 0.333 | +0.111 | +50% |
| motor | 0.312 | 0.466 | +0.154 | +49% |
| pedestrian | 0.299 | 0.443 | +0.144 | +48% |
| bus | 0.392 | 0.530 | +0.139 | +35% |
| truck | 0.269 | 0.361 | +0.092 | +34% |
| tricycle | 0.191 | 0.255 | +0.064 | +34% |
| van | 0.327 | 0.432 | +0.105 | +32% |
| car | 0.708 | 0.794 | +0.086 | +12% |

**Missed objects and class mix-ups** (read from the confusion matrices)

| | Baseline | 960 px |
|---|---|---|
| Pedestrians missed | 0.42 | 0.25 |
| People missed | 0.42 | 0.27 |
| Bicycles missed | 0.44 | 0.29 |
| Vans labelled as car | 0.57 | 0.51 |
| Bicycles labelled as motor | 0.22 | 0.28 |

![Normalized confusion matrix, 960 px](results/run2_yolo11n_960/confusion_matrix_normalized.png)

**Analysis**

The hypothesis held up. mAP50 went up by 0.104 (36%) and mAP50-95 by 0.071 (44%), and every single class improved. The small and thin classes gained the most in relative terms: bicycle more than doubled, and people, pedestrian and motor each went up by about 50%. Car, the largest common object, only gained 12%.

The model is finding more objects and boxing them more tightly too. Missed pedestrians, people and bicycles dropped from 42–44% to 25–29%, and pedestrian mAP75 doubled (0.076 to 0.151). That's why mAP50-95, which rewards tight boxes, went up proportionally more than mAP50.

What the bigger image didn't fix is class confusion. Vans are still mostly called cars (0.57 to 0.51), and some of the bicycles the model now finds get labelled as motor (0.22 to 0.28). More pixels help the model *find* things, but telling similar classes apart seems to be a separate problem.

The fit looks the same as the baseline, just at a higher level. Both losses fall the whole way, validation loss never rises, and the best epoch is again the last one. I didn't compare the raw loss values with the baseline, because at 960 px the loss is calculated over many more predictions per image, so the numbers aren't on the same scale.

The cost roughly matches the number of pixels. 960 px has 2.25 times as many pixels as 640 px, and training took 2.1 times as long while inference took about 2.2 times as long. GPU memory peaked at around 13.5 GB of the T4's 15 GB, so 960 px is close to the limit for this GPU at batch size 16.

<table>
<tr><th>Loss curves, 960 px</th><th>Validation metrics, 960 px</th></tr>
<tr><td><img src="results/run2_yolo11n_960/loss_curves.png" width="420"></td><td><img src="results/run2_yolo11n_960/metric_curves.png" width="420"></td></tr>
</table>

The loss-by-component plot, PR curve and Ultralytics summary for this run are in [`results/run2_yolo11n_960/`](results/run2_yolo11n_960/).

**Same images, baseline vs 960 px.** The crowded street scenes get noticeably more boxes at 960 px. The label text looks smaller on the right only because Ultralytics draws that plot at a higher resolution.

<table>
<tr><th>Baseline (640 px)</th><th>Experiment A (960 px)</th></tr>
<tr><td><img src="results/run1_baseline_yolo11n_640/val_batch0_pred.jpg" width="420"></td><td><img src="results/run2_yolo11n_960/val_batch0_pred.jpg" width="420"></td></tr>
</table>

### Experiment B: model size YOLO11n → YOLO11s

**Hypothesis (written before training).** Part II pointed to underfitting, and the standard fix for underfitting is more capacity. YOLO11s has about 3.6 times as many parameters as YOLO11n, so I expected both losses to go lower and mAP to go up across all classes. I thought the richer features might also help separate similar classes like car and van. With a much bigger model on the same 6,471 images, overfitting becomes a real possibility for the first time, so I watched the validation loss closely.

**Settings**

| Setting | Baseline (run 1) | Experiment B (run 3) |
|---|---|---|
| **Model** | **YOLO11n (2.6M params, 6.4 GFLOPs)** | **YOLO11s (9.4M params, 21.4 GFLOPs)** |
| Image size | 640 | 640 |
| Epochs / batch / seed | 25 / 16 / 0 | 25 / 16 / 0 |
| Optimizer, schedule, augmentation | shared | shared |

**Results on the validation set**

| Run | Precision | Recall | mAP50 | mAP50-95 | Training loss | Validation loss | Training time | Inference |
|---|---|---|---|---|---|---|---|---|
| Baseline, YOLO11n | 0.416 | 0.314 | 0.287 | 0.160 | 3.41 | 3.51 | 0.43 h | 2.2 ms |
| YOLO11s | 0.510 | 0.376 | 0.373 | 0.215 | 3.04 | 3.17 | 0.66 h | 5.1 ms |
| Change | +0.094 | +0.062 | **+0.086 (+30%)** | **+0.055 (+35%)** | −0.37 | −0.33 | 1.5× | 2.3× |

Both runs use 640 px images, so this time the loss values can be compared directly. Both are taken at the best epoch, which was epoch 25 for both runs.

![mAP and validation loss per epoch, baseline vs YOLO11s](results/run3_yolo11s_640/comparison_curves.png)

**Per-class mAP50, sorted by relative gain**

| Class | Baseline | YOLO11s | Change | Relative |
|---|---|---|---|---|
| bicycle | 0.060 | 0.120 | +0.060 | +100% |
| awning-tricycle | 0.087 | 0.133 | +0.046 | +53% |
| motor | 0.312 | 0.432 | +0.120 | +38% |
| pedestrian | 0.299 | 0.408 | +0.109 | +36% |
| truck | 0.269 | 0.367 | +0.098 | +36% |
| van | 0.327 | 0.437 | +0.110 | +34% |
| people | 0.222 | 0.296 | +0.074 | +33% |
| tricycle | 0.191 | 0.251 | +0.060 | +31% |
| bus | 0.392 | 0.510 | +0.118 | +30% |
| car | 0.708 | 0.776 | +0.067 | +9% |

**Missed objects and class mix-ups**

| | Baseline | YOLO11s |
|---|---|---|
| Pedestrians missed | 0.42 | 0.35 |
| People missed | 0.42 | 0.37 |
| Bicycles missed | 0.44 | 0.35 |
| Vans labelled as car | 0.57 | 0.48 |
| Trucks labelled as car | 0.32 | 0.26 |
| Bicycles labelled as motor | 0.22 | 0.26 |

![Normalized confusion matrix, YOLO11s](results/run3_yolo11s_640/confusion_matrix_normalized.png)

**Analysis**

This hypothesis held up as well. Training loss dropped from 3.41 to 3.04 and validation loss from 3.51 to 3.17, so the bigger model fits both sets better. That's pretty direct evidence that the baseline was limited by capacity. mAP50 went up by 0.086 (30%) and every class improved.

The gains were spread more evenly than in experiment A. Apart from bicycle and awning-tricycle, which started from very low scores, most classes went up by 30–38%. Vehicles like van, truck and bus gained about as much as pedestrians did. Vehicle confusion also eased a bit, with vans labelled as cars dropping from 0.57 to 0.48. Small objects were a different story. Misses only went down a little, and 35–37% of pedestrians, people and bicycles are still missed. A bigger network can't bring back detail that was lost when the image was shrunk to 640 px.

There's still no overfitting. Validation loss falls every epoch and the best epoch is the last one. The gap between training and validation loss grew slightly (0.10 to 0.13), so the bigger model fits the training data a little more closely, but it's still generalising well.

On cost, 3.6 times the parameters and 3.3 times the GFLOPs gave 1.5 times the training time and about 2.3 times the inference time.

<table>
<tr><th>Loss curves, YOLO11s</th><th>Validation metrics, YOLO11s</th></tr>
<tr><td><img src="results/run3_yolo11s_640/loss_curves.png" width="420"></td><td><img src="results/run3_yolo11s_640/metric_curves.png" width="420"></td></tr>
</table>

### Comparing the two experiments

| Run | What changed | Params | Precision | Recall | mAP50 | mAP50-95 | Training time |
|---|---|---|---|---|---|---|---|
| Baseline | nothing | 2.6M | 0.416 | 0.314 | 0.287 | 0.160 | 0.43 h |
| A: 960 px | image size | 2.6M | 0.507 | **0.394** | **0.391** | **0.230** | 0.89 h |
| B: YOLO11s | model size | 9.4M | **0.510** | 0.376 | 0.373 | 0.215 | 0.66 h |

Class by class, experiment A is ahead on the small classes (people, pedestrian, motor and bicycle, each by 0.031–0.037 mAP50), while experiment B is slightly ahead on van and truck (by about 0.005).

Putting it together:

1. Both changes reduced underfitting by a similar amount, which backs up the Part II diagnosis. The baseline was held back by both input detail and capacity, not by overfitting.
2. They fix different weaknesses. A bigger image helps small classes the most because it gives back pixels the model never saw at 640 px. A bigger model helps all classes fairly evenly and separates similar vehicles a little better, but it can't make up detail that isn't in the input.
3. On this dataset, image size is the stronger and cheaper change. Experiment A beats B on mAP50 (+0.018) and mAP50-95 (+0.015) with a model 3.6 times smaller. With only one run per setting, I'd call that "close, with A ahead" rather than a clear win.

I used experiment A as the starting point for Part IV, since it had the higher validation mAP50-95.

---

## Part IV: Improvement cycle

### 1. Baseline

The starting point is the best configuration from Part III: run 2, YOLO11n at 960 px, with validation mAP50 0.391 and mAP50-95 0.230. Like every run before it, its best epoch was the last one and mAP was still rising at the end (0.395 at epoch 20 and 0.403 at epoch 25 in Ultralytics' own evaluation). Within the 25-epoch budget, the model is undertrained.

### 2. Experimental settings

| Setting | Baseline (run 2) | This cycle
