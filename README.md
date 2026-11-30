# SmartMiner: Lightweight and Explainable Mineral Identification

Code and data supporting the article *"SmartMiner: Lightweight and Explainable Deep Learning for Mineral
Identification from Hand-Specimen Images with Expert-Validated Grad-CAM"* (Madhu S P and Honnaraju B).

## Contents
| File | Description |
|---|---|
| `SmartMiner_Paper1.ipynb` | Full experiment as a Jupyter / Google Colab notebook |
| `smartminer_paper1.py` | Same experiment as a command-line script (`python smartminer_paper1.py --data <zip>`) |
| `requirements.txt` | Python packages (install PyTorch first from pytorch.org) |
| `config.json` | Settings used for the reported results |
| `split.csv` | Exact train / validation / test split after near-duplicate removal (image paths relative to the MiNet class folders) |
| `dataset_statistics.csv` | Images per class before and after de-duplication |
| `main_results.csv`, `all_runs.csv` | Test results of the six models (mean ± SD and every seed) |
| `per_class_mobilenet_v3_large.csv` | Per-class results of the best run |
| `expert_ratings.csv` | Blind expert rating of 30 Grad-CAM heatmaps |

## Data
The images are **not** included. Download the public MiNet dataset from Kaggle:
https://www.kaggle.com/datasets/asiedubrempong/minerals-identification-dataset

## Reproduce
1. Install PyTorch (with CUDA if available), then `pip install -r requirements.txt`
2. Notebook: open `SmartMiner_Paper1.ipynb` and run all cells, or
   script: `python smartminer_paper1.py --data minerals-identification-dataset.zip`
3. Results are written to `outputs/` (tables, figures, Grad-CAM, faithfulness test, rating sheet).

Results were produced on an NVIDIA Tesla V100 (32 GB) with PyTorch 2.8 and Python 3.9.

## License
Code: MIT License. Tables and expert ratings: CC BY 4.0.
