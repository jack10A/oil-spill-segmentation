# Oil Spill Semantic Segmentation — Assignment 2

Pixel-wise segmentation of SAR ocean imagery into five classes (**sea surface, oil spill,
look-alike, ships, land**) with two model families:

- **U-Net** trained from scratch
- **DeepLabV3+** with an ImageNet-pretrained ResNet-50 encoder

The pipeline covers class-imbalance handling, augmentation, loss ablations, full-resolution
sliding-window inference, evaluation on the official test split, and a local GUI.

**Team:** Jack Ashraf · Emy Bassem · Sara Khaled

## Results (official test split)

| Experiment | Model | Loss | Fine-tuning | Test mIoU | Rare-class Dice | Pixel accuracy |
|---|---|---|---|---|---|---|
| `unet_ce_dice` | U-Net | CE + Dice | scratch | 0.5688 | 0.4763 | 0.9276 |
| `unet_focal_dice` | U-Net | Focal + Dice | scratch | 0.6533 | 0.6316 | 0.9414 |
| `deeplab_head_ce_dice` | DeepLabV3+ | CE + Dice | frozen → `layer4` | 0.6108 | 0.5598 | 0.9376 |
| `deeplab_full_ce_dice` | DeepLabV3+ | CE + Dice | full | 0.6172 | 0.5564 | 0.9486 |
| `deeplab_full_focal_dice` | DeepLabV3+ | Focal + Dice | full | **0.6757** | **0.6582** | **0.9513** |

Rare-class Dice is the mean Dice over oil spill, look-alike and ships. The best checkpoint is
selected by `0.5 × validation mIoU + 0.5 × mean Dice(rare)`, with early stopping. The official
test split was used once per model, after all tuning decisions had been made on the validation
split.

## Repository layout

| Path | Contents |
|---|---|
| `kaggle/oil_spill_training.ipynb` | Self-contained Kaggle notebook that trains all experiments and packages the artifacts |
| `kaggle/oilspill/` | Training package: data, models (U-Net, DeepLabV3+), losses, training loop, metrics, inference, evaluation, CLI |
| `kaggle/README.md` | Kaggle upload/run/download instructions |
| `local/streamlit_app.py` | Five-page Streamlit GUI (Overview, Analyze Image, Batch Evaluation, Model Comparison, About) |
| `local/analyze_results.py` | Rebuilds figures, tables, confusion matrices and failure cases from the artifacts |
| `local/evaluate_checkpoint.py` | Evaluates a `best.pt` checkpoint on a local copy of the dataset |
| `local/make_demo_samples.py` | Builds the built-in demo scenes from the qualitative panels |
| `local/make_report_pdf.py` | Renders the Markdown report to PDF |
| `demo_samples/` | Nine real test scenes with official ground-truth masks, used by the GUI |
| `oilspill_runs/` | Result tables, analysis outputs and test masks (checkpoints excluded, see below) |
| `ASSIGNMENT_2_REPORT.pdf` | Full report (10 sections incl. experiments, evaluation, contributions) |

## Run the GUI

```powershell
pip install streamlit streamlit-option-menu streamlit-image-comparison plotly
streamlit run local/streamlit_app.py
```

Open `http://localhost:8501`. The sidebar auto-detects checkpoints under
`oilspill_runs/experiments/*/best.pt`; the **Analyze Image** page can run inference on the
built-in samples without uploading anything.

## Public demo (Streamlit Community Cloud)

The app runs in "cloud mode" when no local checkpoints are present: it lists all five
experiments and downloads the selected `best.pt` from the GitHub Release `artifacts-v1` on
first use (cached afterwards). U-Net is the default because it is the fastest on CPU.

To deploy:

1. Sign in at <https://share.streamlit.io> with the GitHub account `jack10A`.
2. **Create app** → "Deploy a public app from GitHub".
3. Set repository `jack10A/oil-spill-segmentation`, branch `main`,
   main file path `local/streamlit_app.py`, and Python **3.12**.
4. Deploy. The first build installs `requirements.txt` (CPU wheels for torch).

The resulting URL is permanent (`https://<name>.streamlit.app`). Free apps sleep after
inactivity and wake on the next visit; the model cache is cleared when the container restarts,
so the first prediction after a wake re-downloads the selected checkpoint.

## Reproduce training

1. Upload `kaggle/oil_spill_training.ipynb` to Kaggle.
2. Attach the dataset `nabilsherif/oil-spill` and enable Internet (for the ResNet-50 weights).
3. Run all cells; the notebook writes `oilspill_artifacts.zip` to the working directory.
4. Extract it so checkpoints land in `oilspill_runs/experiments/<name>/best.pt`.

Details and troubleshooting are in `kaggle/README.md`.

## Artifacts note

The five `best.pt` checkpoints (~591 MB in total; each file exceeds GitHub's 100 MB limit) are
not committed. They are published as assets of the
[`artifacts-v1` release](https://github.com/jack10A/oil-spill-segmentation/releases/tag/artifacts-v1)
and downloaded on demand by the GUI. For local inference you can either use the hosted demo or
extract the Kaggle artifacts zip into `oilspill_runs/experiments/`.

## Citation / data

- Dataset: [`nabilsherif/oil-spill`](https://www.kaggle.com/datasets/nabilsherif/oil-spill) on Kaggle.
- Ronneberger et al., *U-Net*, MICCAI 2015.
- Chen et al., *Encoder-Decoder with Atrous Separable Convolution (DeepLabV3+)*, ECCV 2018.
- Lin et al., *Focal Loss for Dense Object Detection*, ICCV 2017.
