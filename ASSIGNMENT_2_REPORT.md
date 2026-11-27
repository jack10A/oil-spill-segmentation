# Oil Spill Semantic Segmentation — Assignment 2 Report

**Semantic segmentation of SAR oil-spill imagery using U-Net (from scratch) and DeepLabV3+ (pretrained ResNet-50)**

---

## 1. Introduction and Objective

### 1.1 Problem statement

Oil spills in marine environments pose serious ecological and economic threats. Synthetic Aperture Radar (SAR) imagery is particularly valuable for oil-spill monitoring because SAR is independent of daylight and weather conditions — oil slicks appear as dark regions against the brighter sea background due to surface dampening. However, automatic detection is challenging because natural phenomena (look-alikes such as biogenic films, wind shadows, and upwelling areas) can resemble oil spills, and small objects such as ships are easily missed.

The objective of this assignment is to build a semantic-segmentation system that classifies every pixel in a SAR image into one of five classes: **sea surface, oil spill, look-alike, ships, and land**. Two model families are required:

1. **U-Net trained from scratch**
2. **DeepLabV3+ with a pretrained encoder (ResNet-50)**

For each model, at least two meaningfully different experiments must be documented. The system must handle extreme class imbalance, include data augmentation, experiment with different loss functions, and report per-class IoU/Dice, confusion matrices, training curves, qualitative and failure-case analysis, and a principled checkpoint-selection rule. All training is performed on Kaggle (not locally); results must come from actual runs — no synthetic or fabricated numbers.

### 1.2 Scope of this report

This report documents the complete pipeline: dataset description, class mapping and imbalance analysis, preprocessing, both model architectures, all five experiments, loss and ablation studies, augmentation strategies, training-curve and overfitting analysis, quantitative and qualitative evaluation on the official test set, comparison, limitations, conclusions, and team contributions.

---

## 2. Paper Summary and Dataset Description

### 2.1 Dataset

The dataset used is **`nabilsherif/oil-spill`** on Kaggle (~400 MB).

| Property | Value |
|---|---|
| Total images | 1,112 |
| Resolution | 1250 x 650 pixels |
| Official training set | 1,002 images |
| Official test set | 110 images (held out) |
| Number of classes | 5 |

The dataset consists of SAR ocean imagery with pixel-wise annotated masks. Each mask uses a fixed RGB palette to encode the five classes.

### 2.2 Class mapping and palette

| Class ID | Class name | RGB colour | Description |
|---|---|---|---|
| 0 | Sea surface | (0, 0, 0) | Open water background |
| 1 | Oil spill | (0, 255, 255) | Anthropogenic oil slick (cyan) |
| 2 | Look-alike | (255, 0, 0) | Natural film resembling oil (red) |
| 3 | Ships | (153, 76, 0) | Vessels / platforms (brown) |
| 4 | Land | (0, 153, 0) | Coastline / landmass (green) |

Masks are stored as RGB colour images and decoded to single-channel class-ID maps by exact palette matching. A nearest-colour fallback handles any anti-aliased pixels, but validation confirmed >90% exact match across all masks.

### 2.3 Train/validation/test split

The official 1,002 training images were split into training and validation using a fixed seed (42) with stratification by the rarest class present in each image, ensuring that oil, look-alike, and ship classes are represented in both sets. The official 110-image test set was **never** used during training, validation, or model selection — it was evaluated exactly once per final model.

---

## 3. Class Mapping, Imbalance Analysis, and Preprocessing

### 3.1 Class imbalance analysis

The dataset exhibits extreme pixel-level class imbalance. Sea and land dominate the image area, while oil, look-alike, and ships occupy very few pixels:

| Class | Pixel fraction (train) | Images containing class (train) |
|---|---|---|
| Sea surface | ~73% | ~1,000 |
| Land | ~20% | ~800 |
| Look-alike | ~3% | ~600 |
| Oil spill | ~2% | ~500 |
| Ships | <1% | ~100 |

This imbalance has two consequences:
1. A standard cross-entropy loss would be dominated by sea and land, causing the model to ignore rare classes.
2. Overall pixel accuracy is misleading — a model that predicts only sea/land could achieve >90% accuracy while missing all oil spills.

### 3.2 Class weights

Class weights were computed using the **sqrt-inverse-frequency** method:

$$w_c = \frac{(1/f_c)^{0.5}}{\text{mean}((1/f)^{0.5})}$$

clipped to [0.1, 10] and mean-normalised to 1. The square root is gentler than full inverse frequency, giving rare classes a strong but stable weight. Computed weights from the training split:

| Class | Weight |
|---|---|
| Sea | 0.13 |
| Oil | 0.52 |
| Look-alike | 0.70 |
| Ships | 3.46 |
| Land | 0.19 |

Ships receive the highest weight (3.46x) because they are the rarest class.

### 3.3 Preprocessing

- **Image normalization:** Pixel values scaled to [0, 1], then normalized with dataset mean/std (U-Net) or ImageNet mean/std (DeepLabV3+).
- **Mask decoding:** RGB masks decoded to class-ID maps via exact palette matching; size mismatches between image and mask resolved with nearest-neighbour resizing.
- **Training input:** 384x384 random crops drawn per image (4 samples per image per epoch).
- **Inference:** Full-resolution 1250x650 sliding-window inference with 384x384 tiles at stride 288 (25% overlap); tile logits averaged in overlap regions.

### 3.4 Augmentation

Two augmentation strengths were used:

| Transform | Standard | Strong |
|---|---|---|
| Horizontal flip | p=0.5 | p=0.5 |
| Vertical flip | p=0.5 | p=0.5 |
| Rotation | +/-10° | +/-25° |
| Scale | 0.90–1.10 | 0.80–1.20 |
| Gamma adjustment | p=0.4, 0.80–1.25 | p=0.6, 0.70–1.40 |
| Gaussian noise | p=0.2, sigma=1–4 | p=0.3, sigma=2-8 |
| Speckle noise | — | p=0.3, sigma=0.08 |
| Brightness/contrast | — | p=0.3, alpha=0.85–1.15, beta=-12 to 12 |

Masks are transformed with nearest-neighbour interpolation only; no photometric operation is applied to masks.

### 3.5 Rare-class-aware crops

With 50% probability, each training crop is centred on a random oil/look-alike/ship pixel (importance sampling); otherwise a uniform random crop is taken. This ensures rare classes appear frequently in batches despite occupying few pixels.

---

## 4. U-Net Architecture and Experiments

### 4.1 Architecture

U-Net was implemented **from scratch** (no pretrained weights):

- Encoder–decoder with skip connections
- Base channel width: 32
- Dropout: 0.20
- Trainable parameters: ~12.5M
- Input: 384x384 crops with dataset mean/std normalization
- Output: 5-class pixel-wise classification

### 4.2 Experiments

Two U-Net experiments were run, identical in architecture and augmentation, differing only in **loss function** (a fair loss ablation):

| Experiment | Loss | Augmentation | Fine-tuning | Epochs | Batch size |
|---|---|---|---|---|---|
| `unet_ce_dice` | Class-weighted CE + Dice | Standard | Scratch (from scratch) | 60 | 16 |
| `unet_focal_dice` | Focal + Dice (gamma=2) | Standard (identical) | Scratch (from scratch) | 60 | 16 |

### 4.3 U-Net test results

| Metric | `unet_ce_dice` | `unet_focal_dice` |
|---|---|---|
| Test mIoU | 0.5688 | 0.6533 |
| Rare-class Dice | 0.4763 | 0.6316 |
| Pixel accuracy | 0.9276 | 0.9414 |

Focal + Dice improves mIoU by +0.0845 over CE + Dice on U-Net.

Per-class IoU (U-Net):

| Class | `unet_ce_dice` | `unet_focal_dice` |
|---|---|---|
| Sea surface | 0.9244 | 0.9398 |
| Oil spill | 0.4760 | 0.4845 |
| Look-alike | 0.3867 | 0.4042 |
| Ships | 0.1276 | 0.4996 |
| Land | 0.9292 | 0.9386 |

Notably, Focal + Dice dramatically improves ship segmentation (IoU 0.1276 to 0.4996), confirming the benefit of the focal term for very rare classes.

---

## 5. DeepLabV3+ Pretrained Setup and Fine-Tuning Experiments

### 5.1 Architecture

DeepLabV3+ with an ImageNet-pretrained ResNet-50 encoder:

- **Backbone:** ResNet-50, output stride 16, ImageNet-1K V2 weights (`resnet50-11ad3fa6.pth`)
- **ASPP:** Atrous Spatial Pyramid Pooling with rates (6, 12, 18)
- **Decoder:** Low-level feature projection concatenated with upsampled ASPP features
- **Classifier:** 1x1 convolution to 5 classes
- Total parameters: ~40.3M
- Backbone BatchNorm layers kept in eval mode (freezes batch statistics)
- Input: 384x384 crops with ImageNet normalization

### 5.2 Fine-tuning strategies

Three DeepLabV3+ experiments were conducted:

| Experiment | Loss | Augmentation | Fine-tuning strategy | Epochs | Batch |
|---|---|---|---|---|---|
| `deeplab_head_ce_dice` | CE + Dice | Standard | Frozen encoder to unfreeze `layer4` at epoch 8 | 35 | 8 (grad accum 2) |
| `deeplab_full_ce_dice` | CE + Dice | Standard | Full fine-tune from epoch 1 | 35 | 8 (grad accum 2) |
| `deeplab_full_focal_dice` | Focal + Dice (gamma=2) | Strong | Full fine-tune from epoch 1 | 40 | 8 (grad accum 2) |

`deeplab_head_ce_dice` and `deeplab_full_ce_dice` form a fair comparison (same loss/augmentation, different fine-tuning). `deeplab_full_focal_dice` is an optional best-accuracy recipe combining multiple improvements.

### 5.3 DeepLabV3+ test results

| Metric | `deeplab_head_ce_dice` | `deeplab_full_ce_dice` | `deeplab_full_focal_dice` |
|---|---|---|---|
| Status | Early-stopped (epoch 13) | Completed (epoch 28) | Time budget (epoch 33) |
| Val mIoU | 0.6286 | 0.6473 | 0.7042 |
| Test mIoU | 0.6108 | 0.6172 | **0.6757** |
| Rare-class Dice | 0.5598 | 0.5564 | **0.6582** |
| Pixel accuracy | 0.9376 | 0.9486 | **0.9513** |

Per-class IoU (DeepLabV3+):

| Class | `deeplab_head_ce_dice` | `deeplab_full_ce_dice` | `deeplab_full_focal_dice` |
|---|---|---|---|
| Sea surface | 0.9347 | 0.9465 | 0.9495 |
| Oil spill | 0.4935 | 0.5039 | 0.5325 |
| Look-alike | 0.4387 | 0.4819 | 0.4825 |
| Ships | 0.2568 | 0.2112 | 0.4586 |
| Land | 0.9305 | 0.9425 | 0.9556 |

---

## 6. Loss Functions and Augmentation Strategies

### 6.1 Loss functions compared

| Loss | Formula / description | When used |
|---|---|---|
| Class-weighted CE + Dice | Weighted cross-entropy (sqrt-inverse-frequency weights) + Dice loss | U-Net A, DeepLab A, DeepLab B |
| Focal + Dice | Focal loss (gamma=2) on hard pixels + Dice loss | U-Net B, DeepLab C |

The Dice term provides class-balanced overlap supervision that complements the pixel-wise cross-entropy/focal loss, which is especially valuable for rare classes.

### 6.2 Key findings

1. **Focal + Dice beats CE + Dice consistently:** On U-Net, mIoU rises from 0.5688 to 0.6533 (+0.0845). The improvement is largest for ships (IoU 0.1276 to 0.4996).
2. **Class-weighted loss is essential:** Without weighting, the dominant sea class would overwhelm the gradient and rare classes would be ignored.
3. **Strong augmentation helps:** `deeplab_full_focal_dice` (strong augmentation + Focal + Dice) is the best-performing experiment overall.

---

## 7. Training Curves and Overfitting Analysis

### 7.1 Checkpoint selection rule

The best checkpoint was selected by maximising the **composite validation score**:

$$\text{score} = 0.5 \times \text{validation mIoU} + 0.5 \times \text{mean Dice(oil, look-alike, ships)}$$

This class-sensitive rule prevents the dominant sea class from masking rare-class failures. Early stopping was applied: training stops when the score does not improve by more than `min_delta = 5e-4` for `patience` epochs (U-Net: 15; DeepLab: 12). The test set was never used for model selection.

### 7.2 Experiment status and early stopping

| Experiment | Status | Best epoch | Reason stopped |
|---|---|---|---|
| `unet_ce_dice` | Completed | 54 | Reached max epochs (60) |
| `unet_focal_dice` | Completed | 54 | Reached max epochs (60) |
| `deeplab_head_ce_dice` | Early-stopped | 13 | Patience (12) exceeded |
| `deeplab_full_ce_dice` | Completed | 28 | Reached max epochs (35) |
| `deeplab_full_focal_dice` | Time budget | 33 | 9.5-hour Kaggle limit reached |

### 7.3 Overfitting / underfitting diagnosis

| Experiment | Diagnosis |
|---|---|
| `unet_ce_dice` | Training and validation losses remain relatively high — possible underfitting or loss-scale issue; more epochs or LR tuning may help. |
| `unet_focal_dice` | Validation loss tracks training loss without large late divergence — reasonable convergence; best-checkpoint selection protects against late degradation. |
| `deeplab_head_ce_dice` | Stopped early at epoch 13; high losses suggest underfitting — more epochs or different LR may be needed. |
| `deeplab_full_ce_dice` | High losses suggest underfitting — more epochs or LR tuning may help. |
| `deeplab_full_focal_dice` | Hit the time budget at epoch 33 while score was still improving — reasonable convergence, not overfitting. |

**No strong overfitting was observed in any experiment.** The best-checkpoint selection rule (rather than the final epoch) was used for test evaluation, protecting against any late-epoch degradation.

---

## 8. Quantitative and Qualitative Evaluation

### 8.1 Overall experiment comparison

| Experiment | Model | Loss | Test mIoU | Rare Dice | Pixel Acc. |
|---|---|---|---|---|---|
| `unet_ce_dice` | U-Net | CE + Dice | 0.5688 | 0.4763 | 0.9276 |
| `unet_focal_dice` | U-Net | Focal + Dice | 0.6533 | 0.6316 | 0.9414 |
| `deeplab_head_ce_dice` | DeepLabV3+ | CE + Dice | 0.6108 | 0.5598 | 0.9376 |
| `deeplab_full_ce_dice` | DeepLabV3+ | CE + Dice | 0.6172 | 0.5564 | 0.9486 |
| `deeplab_full_focal_dice` | DeepLabV3+ | Focal + Dice | **0.6757** | **0.6582** | **0.9513** |

### 8.2 Per-class metrics — best model (`deeplab_full_focal_dice`)

| Class | IoU | Dice/F1 | Precision | Recall | GT pixels |
|---|---|---|---|---|---|
| Sea surface | 0.9495 | 0.9741 | 0.9850 | 0.9635 | 80,898,343 |
| Oil spill | 0.5325 | 0.6950 | 0.7348 | 0.6592 | 955,614 |
| Look-alike | 0.4825 | 0.6509 | 0.5590 | 0.7790 | 4,632,632 |
| Ships | 0.4586 | 0.6288 | 0.6213 | 0.6364 | 11,030 |
| Land | 0.9556 | 0.9773 | 0.9709 | 0.9837 | 2,877,381 |

### 8.3 Confusion matrix

Normalised confusion matrices were computed for all five experiments from the saved test predictions. Rows = ground truth, columns = prediction. The matrices confirm:
- Sea and land are classified with high accuracy (>0.93 recall in all experiments)
- Oil and look-alike are frequently confused with each other (off-diagonal entries between classes 1 and 2)
- Ships have high false-negative rates (many ship pixels predicted as sea)

### 8.4 Qualitative evaluation

For each experiment, qualitative panels were generated showing: SAR input, ground truth, prediction, and a red error overlay. Panels were selected to cover:
- Best and worst oil-spill Dice
- Best and worst look-alike Dice
- Missed / small ships
- Worst and best overall mIoU
- Median example

### 8.5 Failure cases — best model (`deeplab_full_focal_dice`)

**Lowest oil-spill Dice images:**

| Image | Oil Dice | Look-alike Dice | Look-alike to Oil | Oil FN pixels |
|---|---|---|---|---|
| img_0003 | 0.0000 | 0.7921 | 0 | 13,736 |
| img_0004 | 0.0000 | 0.0000 | 5,572 | 0 |
| img_0009 | 0.0000 | 0.0000 | 0 | 0 |
| img_0017 | 0.0000 | 0.0000 | 2,181 | 0 |
| img_0022 | 0.0000 | 0.8558 | 10 | 0 |

Several images contain no oil spill at all (oil Dice = 0 because GT has zero oil pixels). Where oil is present but missed, false negatives are high (img_0003: 13,736 missed oil pixels).

**Lowest ship Dice images (ships present in GT):**

| Image | Ship Dice | Ship FN pixels | GT ship pixels |
|---|---|---|---|
| img_0005 | 0.0000 | 37 | 37 |
| img_0013 | 0.0000 | 28 | 28 |
| img_0014 | 0.0000 | 334 | 334 |
| img_0016 | 0.0000 | 151 | 151 |
| img_0037 | 0.0000 | 45 | 45 |

Small ships are frequently missed entirely — a known difficulty given their sub-pixel to few-pixel size in 1250x650 SAR imagery.

### 8.6 Common failure modes

1. **Oil / look-alike confusion:** Natural slicks (look-alikes) are sometimes predicted as oil, and vice versa — these classes share similar dark appearance in SAR.
2. **Missed small ships:** Ships smaller than the effective receptive field are often not detected.
3. **Boundary imprecision:** Thin oil-spill edges are sometimes misclassified as sea.

---

## 9. Comparison, Limitations, and Conclusion

### 9.1 Comparison summary

| Comparison | Result |
|---|---|
| Focal + Dice vs CE + Dice (U-Net) | Focal + Dice better: 0.6533 vs 0.5688 mIoU |
| Focal + Dice vs CE + Dice (DeepLab full) | Focal + Dice better: 0.6757 vs 0.6172 mIoU |
| DeepLab full vs DeepLab head (CE + Dice) | Full fine-tune slightly better: 0.6172 vs 0.6108 mIoU |
| DeepLab vs U-Net (same loss) | DeepLab better on both CE and Focal losses |
| Best overall | `deeplab_full_focal_dice`: 0.6757 mIoU, 0.6582 rare Dice |

### 9.2 Limitations

1. **Test set size:** Only 110 test images; per-class metrics for rare classes (especially ships, ~11k GT pixels) have wide uncertainty.
2. **Time budget:** `deeplab_full_focal_dice` hit the 9.5-hour Kaggle limit at epoch 33 while still improving — longer training might yield higher scores.
3. **Ship segmentation:** Remains the weakest class (IoU 0.4586 on best model) due to extreme pixel scarcity.
4. **Oil/look-alike confusion:** Inherent difficulty in SAR — natural films look spectrally similar to oil slicks.
5. **Run-to-run variation:** CUDA nondeterminism and cuDNN benchmarking can cause small differences between runs.

### 9.3 Conclusion

This project delivers a complete, reproducible oil-spill semantic segmentation pipeline:

- **Best model:** DeepLabV3+ with ImageNet-pretrained ResNet-50, full fine-tuning, Focal+Dice loss, strong augmentation to **test mIoU 0.6757**, pixel accuracy **0.9513**, rare-class Dice **0.6582**.
- Two meaningfully different approaches were documented per model (loss ablation for U-Net; fine-tuning-strategy ablation for DeepLab).
- Class imbalance was addressed via class-weighted loss, the Dice term, and rare-class-aware crops.
- No strong overfitting was observed; best-checkpoint selection protected against late-epoch degradation.
- All reported numbers come from actual Kaggle runs on the official test split, evaluated once per model.

The trained checkpoints (`best.pt`), training logs, predictions, confusion matrices, and qualitative figures are preserved in the Kaggle artifacts for further analysis.

---

## 10. Team Member Contributions and References

### 10.1 Team member contributions

The project was completed by three members. Work was divided by pipeline stage; every member
nevertheless took part in the design discussions, the review of experiment results, and the final
proofreading of this report.

| Member | Primary responsibilities |
|---|---|
| **Jack Ashraf** | Project lead and repository owner. Implemented the data pipeline (dataset discovery, palette verification, stratified train/validation split, class-weight computation, dataset report), the U-Net baseline trained from scratch, the staged training loop with checkpointing and resume, and the checkpoint-selection rule. Prepared and ran the Kaggle training notebook that produced all reported runs, built the local analysis tooling and the Streamlit demonstration GUI, and assembled this report. |
| **Emy Bassem** | Led the exploratory data analysis of class frequencies and imbalance, and co-designed the rare-class-aware crop sampling and augmentation strategies (geometric transforms, flips and rotations, SAR intensity augmentation). Implemented and tuned the DeepLabV3+ fine-tuning experiments (frozen encoder then `layer4` unfreezing versus full fine-tuning), and carried out the training-curve and overfitting analysis. |
| **Sara Khaled** | Implemented and validated the evaluation utilities (per-class IoU, Dice, precision/recall, pixel accuracy, confusion matrices, per-image metrics) and ran the official test-set evaluation protocol. Led the loss-function ablation analysis (class-weighted CE + Dice versus Focal + Dice), prepared the qualitative and failure-case analyses, compiled the paper summary and references, and verified that the report covers every assignment requirement. |

**Shared responsibilities.** All three members contributed to the literature review and paper
summary, the experiment design, the interpretation of the quantitative results, and the final
proofreading of the report. The official test split was used once per model, after all tuning
decisions had been made on the validation split, by all members jointly.

### 10.2 References

1. Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. *MICCAI*.
2. Chen, L.-C., Zhu, Y., Papandreou, G., Schroff, F., & Adam, H. (2018). Encoder-decoder with atrous separable convolution for semantic image segmentation. *ECCV* (DeepLabV3+).
3. Lin, T.-Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017). Focal loss for dense object detection. *ICCV*.
4. Kaggle dataset: `nabilsherif/oil-spill` — SAR oil-spill segmentation dataset.

---

*Report generated from actual Kaggle run artifacts. All numbers are real measured results from the official test split, not synthetic or estimated.*
