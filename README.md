# ASL Hand Sign Recognition (A–E) with a CNN Built from Scratch

COS536 Machine Learning course project · Ngoc Nguyen · Fall 2026

A PyTorch convolutional neural network, trained **without pretrained weights**, that classifies
photos of the American Sign Language letters **A, B, C, D and E** from both left and right hands.
The model is tested on photos taken by a different group of students, so every test hand belongs
to someone the model never saw during training.

## Results

| Metric (test set, 148 images) | Value |
|---|---|
| Accuracy | **0.851** |
| ROC-AUC (macro, one-vs-rest) | **0.975** |
| ROC-AUC (micro) | **0.972** |
| Best validation accuracy | 0.916 (epoch 27 of 30) |

![Confusion matrix on the test set](images/confusion_matrix.png)

The most common error is over-predicting **C**: images of B and D in particular are often
classified as C (C precision 0.667, recall 0.917).

![Training curves](images/training_curves.png)

## Data

- Each student photographed every letter at least 24 times, with both hands, on a plain background.
  Photos were center-cropped to squares and resized to 500×500 JPG.
- **Train / validation:** our group's photos, split 80/20 and stratified by person and letter
  (955 / 239 images).
- **Test:** the 20% subset shared by the other group (148 images).
- The images are **not included** in this repository (they are photos of classmates).

## Model

An AlexNet-inspired CNN adapted to 128×128 inputs (≈3.04 M parameters):

| Block | Layers | Output shape |
|---|---|---|
| 1 | Conv 5×5, 3→64 · BatchNorm · ReLU · MaxPool 3/2 | 64 × 63 × 63 |
| 2 | Conv 5×5, 64→192 · BatchNorm · ReLU · MaxPool 3/2 | 192 × 31 × 31 |
| 3 | Conv 3×3, 192→384 · BatchNorm · ReLU · MaxPool 3/2 | 384 × 15 × 15 |
| 4 | Conv 3×3, 384→256 · BatchNorm · ReLU | 256 × 15 × 15 |
| 5 | Conv 3×3, 256→256 · BatchNorm · ReLU | 256 × 15 × 15 |
| Head | AdaptiveAvgPool 3×3 · Dropout · FC 2304→256 · ReLU · Dropout · FC 256→5 | 5 logits |

Changes from the original AlexNet: BatchNorm after every convolution, a 5×5 stride-1 first
convolution for small images, an early max-pool for speed, an adaptive average pool, and a much
smaller classifier (one 256-unit layer instead of two 4096-unit layers) to limit overfitting on
~1k images. Weights use Kaiming initialization.

## Training

- Input 128×128, normalized to [−1, 1]; augmentation: horizontal flip, rotation ±15°,
  brightness/contrast jitter.
- Cross-entropy loss, AdamW (weight decay 1e-4), OneCycleLR (max lr 1e-3), batch size 32,
  30 epochs; the checkpoint with the best validation accuracy is kept.
- Sanity checks before training: overfitting a single batch, and a learning-rate range test
  ([torch-lr-finder](https://github.com/davidtvs/pytorch-lr-finder)).

### Hyperparameter tuning (10 epochs per run, one change at a time)

| Experiment | max lr | Dropout | Optimizer | Best val acc |
|---|---|---|---|---|
| Dropout 0.3 | 1e-3 | 0.3 | AdamW | 0.837 |
| Baseline | 1e-3 | 0.5 | AdamW | 0.808 |
| lr 3e-4 | 3e-4 | 0.5 | AdamW | 0.770 |
| Adam | 1e-3 | 0.5 | Adam | 0.770 |
| lr 3e-3 | 3e-3 | 0.5 | AdamW | 0.736 |
| Dropout 0.7 | 1e-3 | 0.7 | AdamW | 0.665 |
| SGD (momentum 0.9) | 1e-2 | 0.5 | SGD | 0.607 |

## Repository structure

```
notebooks/
  01_cnn_training_tuning_evaluation.ipynb   data loading, model, training, tuning, test evaluation
  02_webcam_demo.ipynb                      webcam snapshot -> predicted letter (Google Colab)
docs/
  slides.pptx                               3–5 slide technical summary
  reflection.docx                           short reflection
images/                                     figures used in this README
```

## How to run

The notebooks were written for **Google Colab** with data on Google Drive.

1. Open a notebook in Colab and choose **Runtime → Change runtime type → T4 GPU**.
2. Put the data on your Drive as `split/train/<A..E>/`, `split/val/<A..E>/`, `split/test/<A..E>/`,
   or change the `/content/drive/MyDrive/...` paths in the notebook.
3. Run all cells. The trained weights are saved as `final_cnn.pth`; the webcam demo loads that file.

Install locally with `pip install -r requirements.txt` (the Drive and webcam cells need Colab).

## Credits

- The webcam capture function in `02_webcam_demo.ipynb` is based on Google Colab's
  "Camera Capture" code snippet.
- Learning-rate range test: [pytorch-lr-finder](https://github.com/davidtvs/pytorch-lr-finder).
- Architecture inspired by A. Krizhevsky, I. Sutskever, G. E. Hinton, "ImageNet Classification
  with Deep Convolutional Neural Networks," NeurIPS 2012.
