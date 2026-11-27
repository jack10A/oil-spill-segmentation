# Assignment 2 — Oil Spill Semantic Segmentation (Kaggle training files)

This folder contains everything you need to train on **Kaggle** and bring the
trained models/artifacts back here for analysis and report writing.

## What's inside

| File / folder | Purpose |
|---|---|
| `oil_spill_training.ipynb` | Self-contained Kaggle notebook. Upload this to Kaggle and run it. |
| `build_notebook.py` | Regenerates the notebook from the `oilspill` package (you normally don't need this). |
| `oilspill/` | Python package embedded in the notebook via `%%writefile` cells. |
| `oilspill/config.py` | Palette, experiment definitions, class weights, utilities. |
| `oilspill/data.py` | Dataset discovery, mask validation, split, augmentation, `DataBundle`. |
| `oilspill/models.py` | U-Net (from scratch) and DeepLabV3+ (pretrained ResNet-50). |
| `oilspill/train.py` | Training loop, staged fine-tuning, resume/checkpoints. |
| `oilspill/inference.py` | Full-resolution sliding-window inference, test evaluation, qualitative panels. |
| `oilspill/metrics.py` | IoU / Dice / precision / recall, per-image metrics, confusion matrices. |
| `oilspill/losses.py` | Class-weighted CE + Dice, Focal + Dice. |
| `oilspill/artifacts.py` | Training-curve plots and summary tables. |
| `oilspill/evaluation.py` | Checkpoint loading and official test evaluation. |
| `oilspill/cli.py` | CLI (`prepare`, `train`, `evaluate`, `all`, `summary`). |

## What you need to do on Kaggle

1. **Create a new notebook** on Kaggle.
2. **Add the dataset** `nabilsherif/oil-spill` (Add Data → search → attach).
   - Expected layout: `/kaggle/input/oil-spill/oil-spill/train/{images,labels}` and `/test/{images,labels}`.
   - The notebook auto-detects nested folders, so both the nested and flat layouts work.
3. **Enable Internet** in the notebook settings (Session options → Internet on).
   - Needed to download the ImageNet-pretrained ResNet-50 weights (`resnet50-11ad3fa6.pth`) for DeepLabV3+.
   - If Internet is unavailable, upload `resnet50-11ad3fa6.pth` as a Kaggle dataset and set `TORCH_HOME` to its folder before running (see Troubleshooting).
4. **Copy the contents of `oil_spill_training.ipynb`** into your Kaggle notebook, or use **File → Upload notebook**.
5. **Edit the config cell** (near the top) if needed:
   ```python
   DATA_ROOT = "/kaggle/input/oil-spill"
   OUTPUT_DIR = "/kaggle/working/oilspill_runs"
   MAX_TOTAL_HOURS = 9.5   # leave ~30 min for evaluation + zipping
   SMOKE_TEST = False      # set True for a quick 1-epoch pipeline check
   ```
6. **Run all cells** (or Save & Run All / Commit for a background run).
   - The notebook writes the `oilspill` package to `/kaggle/working/oilspill`, then trains.
   - Finished experiments are skipped on re-run; partial ones resume from `last.pt`.
7. **Download `oilspill_artifacts.zip`** from the notebook output panel when the run finishes.
   - It contains `best.pt` checkpoints, histories, metrics, predictions, qualitative figures, and the summary (but not `last.pt`).
8. **Bring the zip back here**, extract it, and run:
   ```
   python local/analyze_results.py --runs <extracted folder>
   ```
   to regenerate figures, tables, confusion matrices and the report draft.

## Experiments run (two per model, plus an optional fifth)

| Experiment | Model | Loss | Augmentation | Fine-tuning |
|---|---|---|---|---|
| `unet_ce_dice` | U-Net from scratch | class-weighted CE + Dice | standard | scratch |
| `unet_focal_dice` | U-Net from scratch | Focal + Dice | standard (same as above) | scratch |
| `deeplab_head_ce_dice` | DeepLabV3+ / ResNet-50 (ImageNet) | class-weighted CE + Dice | standard | frozen → unfreeze layer4 |
| `deeplab_full_ce_dice` | DeepLabV3+ / ResNet-50 (ImageNet) | class-weighted CE + Dice | standard | full fine-tune |
| `deeplab_full_focal_dice` | DeepLabV3+ / ResNet-50 (ImageNet) | Focal + Dice | strong | full fine-tune |

The first four are the **mandatory** experiments (two meaningfully different approaches per model). The fifth is an optional best-accuracy recipe.

## Key design decisions

- **Input:** 384×384 rare-class-aware crops during training (50% of crops centred on oil/look-alike/ship pixels).
- **Inference:** full-resolution 1250×650 sliding window (tile 384, stride 288), overlapping tiles averaged.
- **Losses:** class-weighted CE + Dice and Focal + Dice. Class weights = sqrt inverse frequency, clipped [0.1, 10], mean-normalised.
- **Checkpoint rule:** maximise `0.5 * validation mIoU + 0.5 * mean Dice(oil, look-alike, ships)`, with early stopping. The test set is never used for model selection.
- **Palette:** 0 sea (black), 1 oil (cyan), 2 look-alike (red), 3 ships (brown), 4 land (green).

## Troubleshooting

| Problem | Cause / fix |
|---|---|
| Dataset not found | Attach `nabilsherif/oil-spill`; verify `/kaggle/input/oil-spill` exists. The notebook auto-detects nested `oil-spill/oil-spill/` folders. |
| ResNet-50 download fails | Internet is off. Enable Internet in notebook settings, or upload `resnet50-11ad3fa6.pth` as a dataset and set `TORCH_HOME` before importing the package. |
| CUDA OOM | Reduce `batch_size` in the config cell (U-Net: 16→8, DeepLab: 8→4) and/or `val_batch_size`. The notebook prints GPU memory at startup. |
| Run stopped early (12 h limit) | Re-run the notebook. Finished experiments skip; partial ones resume from `last.pt`. Set `MAX_TOTAL_HOURS` lower (e.g. 9.0) to reserve time for evaluation + zipping. |
| `last.pt` missing from the zip | That's intentional — `last.pt` is a resumable checkpoint, not a final model. Use `best.pt` for evaluation. |
| Slow training on CPU | Kaggle provides GPUs; make sure the accelerator is set to GPU in notebook settings. Local runs here are CPU-only (no CUDA). |

## Time budget

- Kaggle standard runs are limited to ~12 hours. The notebook defaults to `MAX_TOTAL_HOURS = 9.5`, leaving ~30 minutes for test evaluation and zip creation.
- If you expect longer training, reduce `epochs` per experiment or run experiments one at a time and re-run to resume.

## After you download the artifacts

Extract `oilspill_artifacts.zip`, then:

```
python local/analyze_results.py --runs <extracted_folder>
```

This writes:
- `report_results_draft.md` — report-ready comparison, per-class tables, over/underfitting diagnosis
- `figures/` — training curves, test comparison bar chart, per-class Dice heatmap
- `tables/` — results summary, per-class CSV per experiment
- `confusion_matrices/` — normalised confusion matrices (from `metrics_test.json` and recomputed from saved predictions)
- `failure_cases/` — worst oil-spill Dice, look-alike→oil confusion, missed ships

To re-evaluate a downloaded `best.pt` locally (CPU or GPU) against a local copy of the dataset:

```
python local/evaluate_checkpoint.py ^
    --checkpoint path/to/best.pt ^
    --experiment unet_ce_dice ^
    --data-root path/to/oil-spill
```

## Report requirements coverage

| Assignment item | Where it's addressed |
|---|---|
| U-Net from scratch | `unet_ce_dice`, `unet_focal_dice` |
| Pretrained DeepLabV3+ | `deeplab_head_ce_dice`, `deeplab_full_ce_dice`, `deeplab_full_focal_dice` |
| Two documented approaches per model | CE vs Focal loss (U-Net); frozen→layer4 vs full fine-tune (DeepLab) |
| Class-imbalance handling | class-weighted loss, Dice term, rare-class-aware crops |
| Augmentation | standard / strong geometric + SAR intensity augmentations |
| Loss experiments | CE+Dice vs Focal+Dice |
| Per-class IoU / Dice | `metrics_test.json`, per-class tables, heatmap |
| Confusion matrix | `confusion_test.png`, recomputed confusion matrices |
| Qualitative / failure examples | `qualitative/` panels, `failure_cases/` rankings |
| Training history plots | `training_curves.png`, plus regenerated figures locally |
| Checkpoint selection rule | `0.5 * val mIoU + 0.5 * mean Dice(rare)` |
| Kaggle artifacts / weights / logs | `oilspill_artifacts.zip` with `best.pt`, histories, metrics |
| Report + contribution statement | `report_results_draft.md` plus your team's contribution statement |

**Important:** Do not tune anything on the official test set. All reported numbers must come from actual Kaggle runs; synthetic smoke-test numbers are not reportable results.
