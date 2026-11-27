# Results draft (generated from saved Kaggle artifacts)

> All numbers below are computed from the run artifacts in this folder. The official test split was evaluated once per final model; no test-based tuning was performed.

## 1. Experiment comparison

| experiment              | status        | model         | loss       | augmentation   | fine_tuning    |   best_epoch |   val_miou |   test_miou |   test_rare_dice |   test_pixel_accuracy |
|:------------------------|:--------------|:--------------|:-----------|:---------------|:---------------|-------------:|-----------:|------------:|-----------------:|----------------------:|
| unet_ce_dice            | completed     | unet          | ce_dice    | standard       | scratch        |           54 |     0.5718 |      0.5688 |           0.4763 |                0.9276 |
| unet_focal_dice         | completed     | unet          | focal_dice | standard       | scratch        |           54 |     0.6635 |      0.6533 |           0.6316 |                0.9414 |
| deeplab_head_ce_dice    | early_stopped | deeplabv3plus | ce_dice    | standard       | frozen->layer4 |           13 |     0.6286 |      0.6108 |           0.5598 |                0.9376 |
| deeplab_full_ce_dice    | completed     | deeplabv3plus | ce_dice    | standard       | full           |           28 |     0.6473 |      0.6172 |           0.5564 |                0.9486 |
| deeplab_full_focal_dice | time_budget   | deeplabv3plus | focal_dice | strong         | full           |           33 |     0.7042 |      0.6757 |           0.6582 |                0.9513 |

**Highest test mIoU:** `deeplab_full_focal_dice` (0.6757); pixel accuracy 0.9513, rare-class Dice 0.6582.

## 2. Per-class performance of the best test model

| class       |    IoU |   Dice/F1 |   precision |   recall |   GT pixels |   predicted pixels |
|:------------|-------:|----------:|------------:|---------:|------------:|-------------------:|
| Sea surface | 0.9495 |    0.9741 |      0.985  |   0.9635 |    80898343 |           79134488 |
| Oil spill   | 0.5325 |    0.695  |      0.7348 |   0.6592 |      955614 |             857317 |
| Look-alike  | 0.4825 |    0.6509 |      0.559  |   0.779  |     4632632 |            6456435 |
| Ships       | 0.4586 |    0.6288 |      0.6213 |   0.6364 |       11030 |              11298 |
| Land        | 0.9556 |    0.9773 |      0.9709 |   0.9837 |     2877381 |            2915462 |

The weakest class is **Ships** (IoU 0.4586, Dice 0.6288). This is expected from the extreme pixel imbalance: sea and land dominate the loss, while oil, look-alike and ship regions contain very few pixels. The class-weighted loss, Dice term and rare-class-aware crops were introduced specifically to counter this.

## 3. Training behaviour and overfitting

- **unet_ce_dice**: Both training and validation losses remain high, which may indicate underfitting or an optimisation/loss-scale issue. More epochs or a different LR may be needed.
- **unet_focal_dice**: Validation loss tracked training loss without a large late divergence; the curves suggest reasonable convergence rather than strong overfitting. Best-checkpoint selection still protects against late-epoch degradation.
- **deeplab_head_ce_dice**: Both training and validation losses remain high, which may indicate underfitting or an optimisation/loss-scale issue. More epochs or a different LR may be needed.
- **deeplab_full_ce_dice**: Both training and validation losses remain high, which may indicate underfitting or an optimisation/loss-scale issue. More epochs or a different LR may be needed.
- **deeplab_full_focal_dice**: Validation loss tracked training loss without a large late divergence; the curves suggest reasonable convergence rather than strong overfitting. Best-checkpoint selection still protects against late-epoch degradation.

Best checkpoints were selected by validation `0.5 * mIoU + 0.5 * mean Dice(oil, look-alike, ships)`, with early stopping. Using the test set for model selection was deliberately avoided.

## 4. Qualitative results and failure cases

Per-experiment qualitative panels are in each experiment's `qualitative/` folder (SAR input, ground truth, prediction, and red error overlay). The `failure_cases/` folder ranks test images by oil-spill Dice, look-alike→oil confusion, ship misses and overall mIoU. Use these panels to discuss the oil/look-alike confusion and missed small ships required by the assignment.

**Lowest oil-spill Dice (best model):**

| name     |   dice_oil |   dice_lookalike |   lookalike_to_oil |   oil_fn |
|:---------|-----------:|-----------------:|-------------------:|---------:|
| img_0003 |          0 |           0.7921 |                  0 |    13736 |
| img_0004 |          0 |           0      |               5572 |        0 |
| img_0009 |          0 |           0      |                  0 |        0 |
| img_0017 |          0 |           0      |               2181 |        0 |
| img_0022 |          0 |           0.8558 |                 10 |        0 |

**Lowest ship Dice (best model; images containing ships):**

| name     |   dice_ships |   ship_fn |   gt_pixels_ships |
|:---------|-------------:|----------:|------------------:|
| img_0005 |            0 |        37 |                37 |
| img_0013 |            0 |        28 |                28 |
| img_0014 |            0 |       334 |               334 |
| img_0016 |            0 |       151 |               151 |
| img_0037 |            0 |        45 |                45 |

## 5. Practical notes / limitations

- Training used 384×384 rare-class-aware crops and full-resolution 1250×650 sliding-window inference.
- U-Net was trained from scratch; DeepLabV3+ used ImageNet-pretrained ResNet-50 weights. The staged variant froze the encoder, then unfroze `layer4`; the full variant fine-tuned all encoder weights.
- The split is reproducible from a fixed seed, but cuDNN benchmarking and GPU nondeterminism can cause small run-to-run differences.
- Validation loss is a tile-level loss over overlapping sliding windows; it is a monitoring signal, not a substitute for the full-resolution confusion matrix used for the reported metrics.
- The test set contains only 110 images, so per-class metrics for rare classes have wide uncertainty.
