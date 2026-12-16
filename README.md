# SmartMiner: lightweight and explainable mineral identification from hand-specimen images

SmartMiner trains and compares six lightweight convolutional neural networks (MobileNetV3-Small,
MobileNetV3-Large, EfficientNet-B0, ShuffleNetV2, SqueezeNet 1.1, ResNet-18) for identifying seven
minerals from photographs of hand specimens, explains each prediction with Grad-CAM, and tests whether
those explanations are faithful to the model with a blur-based deletion test.

This repository contains the complete code and results for the article:

> Honnaraju B, Madhu S P. *SmartMiner: Lightweight and Explainable Deep Learning for Mineral Identification
> from Hand-Specimen Images with Expert-Validated Grad-CAM.* Submitted to Computers & Geosciences.

## What the code does
One script runs the whole study, step by step:
1. Loads the image folders (one sub-folder per mineral) and removes near-duplicate images with a perceptual hash.
2. Makes a fixed, stratified 70/15/15 train/validation/test split (saved as `split.csv`).
3. Fine-tunes the six ImageNet-pretrained CNNs, each with three random seeds, and saves checkpoints so an interrupted run continues where it stopped.
4. Reports accuracy, macro-F1, kappa, per-class results, model size, GFLOPs and CPU/GPU latency.
5. Computes Grad-CAM heatmaps and the deletion faithfulness test (most-relevant-first vs. random vs. least-relevant-first, Wilcoxon test).
6. Creates a blind expert-rating sheet for the heatmaps and, once filled, analyses it.

## Repository contents
| Path | Description |
|---|---|
| `smartminer_paper1.py` | Main program (command line) |
| `SmartMiner_Paper1.ipynb` | The same experiment as a Jupyter / Google Colab notebook |
| `examples/demo_dataset/` | **Quick-test example**: 70 small synthetic images in 7 mineral folders |
| `requirements.txt` | Python packages |
| `results/` | Results reported in the article: `main_results.csv`, `all_runs.csv`, `per_class_mobilenet_v3_large.csv`, `dataset_statistics.csv`, `split.csv`, `expert_ratings.csv`, `config.json` |
| `LICENSE` | MIT licence |

## Installation
Python 3.9 or later.
1. Install PyTorch and torchvision for your system from https://pytorch.org/get-started/locally/ (CPU-only is fine for the quick test).
2. Install the other packages:
   ```bash
   pip install -r requirements.txt
   ```

## Quick test (about 2–5 minutes on a normal CPU, no download needed)
```bash
python smartminer_paper1.py --quick-test
```
This runs every step of the pipeline on the small synthetic example in `examples/demo_dataset/`
with 2 epochs, one seed and no pretrained weights. The test passes when the last line reads
`All results are in: .../quick_test_outputs` and that folder contains `tables/`, `figures/`,
`gradcam/`, `models/` and `expert_rating/`.
The example images are random coloured textures, so the accuracies printed in the quick test are
meaningless; the test only checks that the software runs correctly from start to finish.

## Reproducing the article results
1. Download the public MiNet dataset (7 minerals: biotite, bornite, chrysocolla, malachite, muscovite, pyrite, quartz):
   https://www.kaggle.com/datasets/asiedubrempong/minerals-identification-dataset
   (or let the script download it automatically through `kagglehub` by omitting `--data`).
2. Run:
   ```bash
   python smartminer_paper1.py --data minerals-identification-dataset.zip --out outputs
   ```
   Options: `--seeds 42,123,2026`, `--epochs 30`, `--batch 16` (for small GPUs), `--workers 0`.
3. Tables, figures, Grad-CAM maps and the faithfulness test are written to `outputs/`.
   Compare `outputs/tables/main_results.csv` with `results/main_results.csv`.

The article results were produced on an NVIDIA Tesla V100 (32 GB) with Python 3.9 and PyTorch 2.8;
a full run (6 models × 3 seeds) takes about 1–2 hours on such a GPU.

## Data
The images are not redistributed here. The MiNet dataset is available on Kaggle (link above).

## Contact
Honnaraju B, Department of Computer Science and Engineering, Nitte Meenakshi Institute of Technology,
Bengaluru, India — honnaraju.gowda@gmail.com

## Licence
Code: MIT License. Result tables and expert ratings: CC BY 4.0.
