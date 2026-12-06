## Repo layout

```
mlproj_final/
├── README.md
├── requirements.txt
├── prep_data.py            # step 1: labels + frozen train/val/test split
├── lesion_dataset.py       # Dataset class shared by all scripts
├── train.ipynb             # step 2: training (run once per seed: 1, 2, 3)
├── test.ipynb              # step 3: test set vs. human readers
├── eval_utils.py           # shared helpers for steps 4-7
├── bootstrap_ci.py         # step 4: 95% confidence intervals
├── image_quality.py        # step 5: blur / darker / brighter test
├── fitzpatrick_download.py # step 6: download Fitzpatrick17k photos
├── fitzpatrick_eval.py     # step 7: skin tone test
├── fitzpatrick_failed.csv  # Fitzpatrick17k links that no longer work
├── splits/                 # train.csv, val.csv, test.csv, fitzpatrick.csv, summary.txt
└── runs/                   # saved scores and results
```

Run all scripts from the top folder of the repo.

## My environment

| | |
|---|---|
| Computer | M-series MacBook using Apple GPU (MPS) |
| OS | macOS 27.0 |
| Python | 3.12.1 |
| PyTorch | 2.14.1 |
| torchvision | 0.29.1 |
| scikit-learn | 1.9.1 |
| pandas | 3.1.0 |
| NumPy | 2.5.4 |
| Pillow | 13.0.0 |
| Matplotlib | 3.11.2 |


## Setup

```bash
git clone https://github.com/jinn2024S/mlproj_final.git
cd mlproj_final
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Getting the data

The images are not included in this repo.

1. **HAM10000 and the ISIC 2018 test set:** from the [HAM10000 page on Harvard Dataverse](https://doi.org/10.7910/DVN/DBW86T). Put these in the top folder of the repo:
   - `HAM10000_images_part_1/` and `HAM10000_images_part_2/`
   - `HAM10000_metadata`
   - `ISIC2018_Task3_Test_Images/`
   - `ISIC2018_Task3_Test_GroundTruth.csv`
2. **Fitzpatrick17k:** `fitzpatrick_download.py` downloads the label file from the [Fitzpatrick17k repo](https://github.com/mattgroh/fitzpatrick17k) and then the images from their original links, but some links no longer work. The list of photos I used is in `splits/fitzpatrick.csv`.

## Trained models

The three trained models are attached to the [v1.0 release](https://github.com/jinn2024S/mlproj_final/releases/tag/v1_final). Download each file and put it here:

```
runs/seed1/best_model.pt
runs/seed2/best_model.pt
runs/seed3/best_model.pt
```

You can skip step 2 below if these files are downloaded.

## Running the project

1. **Build the split**
   ```bash
   python prepare_data.py
   ```
2. **Train three models.** Ppen `train.ipynb`, set `SEED = 1`, and run all cells. Repeat with `SEED = 2` and `SEED = 3`, restarting the kernel each time.
4. **Evaluate on the test set.** Run all cells in `evaluate_test.ipynb`.
5. **Confidence intervals**
   ```bash
   python bootstrap_ci.py
   ```
6. **Image quality test**
   ```bash
   python image_quality.py --preview # to look at example images at each level
   python image_quality.py
   ```
7. **Skin tone test**
   ```bash
   python fitzpatrick_download.py
   python evaluate_fitzpatrick.py
   ```

## Results files

All results are saved in `runs/`. `seedN` means `seed1`, `seed2`, and `seed3`.

| File | Description |
|---|---|
| `seedN/history.csv` | loss and validation AUROC for each training epoch |
| `seedN/metrics.json` | the best epoch's validation results and its cutoff |
| `seedN/val_predictions.csv` | the model's score for each validation image |
| `seedN/test_predictions.csv` | the model's score for each test image |
| `seedN/fitzpatrick_predictions.csv` | the model's score for each Fitzpatrick17k photo |
| `test_results.csv` | test set results for each model and the comparison with readers |
| `bootstrap_ci.csv` | 95% confidence intervals for each model |
| `image_quality_results.csv` | results for each model at each blur and brightness level |
| `image_quality_summary.csv` | the same but averaged over the 3 models |
| `fitzpatrick_results.csv` | results for each model, photo set, and skin group |
| `fitzpatrick_summary.csv` | the same, averaged over the 3 models |
| `fitzpatrick_gap.csv` | the lighter-minus-darker sensitivity gap, with its 95% range |

# Declaration of LLM usage
Generative AI was used to explain, debug, draft, and edit the project code.
