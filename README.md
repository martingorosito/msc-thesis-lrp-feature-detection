# The relationship between the accuracy of a neural network and the importance of detected features

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25020330.svg)](https://doi.org/10.5281/zenodo.25020330) [![tests](https://github.com/martingorosito/msc-thesis-lrp-feature-detection/actions/workflows/tests.yml/badge.svg)](https://github.com/martingorosito/msc-thesis-lrp-feature-detection/actions/workflows/tests.yml)

Code, results and report of my M.Sc. Bionics thesis at Hochschule Rhein-Waal (supervisors: Prof. Dr.
Matthias Krauledat and Prof. Dr. Achim Kehrein; submitted April 2022).

**Does a more accurate network look at the right features?** To answer this, I built a test bed of
geometric shape images in which the relevant pixels are known in advance, measured which pixels a CNN
uses with layer-wise relevance propagation (LRP), and used evolutionary algorithms to prune the network
towards better accuracy, better feature detection, or both.

📄 **Thesis:** [`Gorosito_2022_MSc_Thesis.pdf`](Gorosito_2022_MSc_Thesis.pdf)

## Key findings

- **The share of the image the network uses is quadratically related to its accuracy.** Across the
  four noise levels, the percentage of pixels that LRP marks as relevant (positively or negatively)
  explains the test accuracy of the networks found with a quadratic R² of 0.97. Noisier images lead
  the network to use fewer pixels and to classify less accurately. The relationship is mostly between
  noise levels: within one dataset the coverage barely varies.
- **Optimising accuracy and feature detection together works best.** The dual search improves the
  feature score of almost every network while losing the least accuracy. Optimising accuracy alone
  gives small gains (1–6%) at the cost of feature detection, and optimising features alone at high
  noise produces networks close to random guessing.
- **Feature detection is much easier to improve without noise**: the feature score of the pruned
  networks reaches 18 on the noise-free images, but stays between about 0.9 and 1.3 with noise.
- **The results hold after correcting a labelling error** found after submission (see
  [Post-submission correction](#post-submission-correction)).

![Canvas covered by LRP relevance vs accuracy](figures/canvas_vs_accuracy.png)

## Test bed

Five classes (square, circle, triangle, trapezoid, empty), 1,000 images of 128×128 pixels per class,
with salt-and-pepper noise at 0, 25, 50 and 75% (split 80/10/10 into training, validation and test
sets). For every test image, an **edge mask** and a **vertex mask** mark where the relevant features
are:

![A test image and its edge and vertex masks](figures/test_bed_masks.png)

LRP relevance is split by these masks into six categories: positive or negative relevance on the
vertices, on the edges, or outside the shape. Positive relevance on the shape and negative relevance
outside it count as *correct*:

![LRP relevance and its split by the masks](figures/lrp_filtered.jpg)

With noise, the network has to find the shape among random pixels (25% noise):

![A noisy image and its LRP relevance](figures/noise_example.jpg)

## Method

- **Network:** a small CNN in PyTorch (three Conv2d–ReLU–MaxPool blocks with 16, 32 and 32 channels
  and one fully connected layer), trained with Adam for 40 epochs on each noise level.
- **Feature fitness:** for each validation image, LRP is computed for the true class and the pixels
  are counted and summed by category. The feature fitness combines the ratio of correct to incorrect
  pixel counts and the ratio of their summed relevance (weights 5/6 and 1/6).
- **Evolutionary algorithm:** each individual is a set of pruning masks, with a density between 90%
  and 100% for each layer. Three searches optimise the validation accuracy, the feature fitness, or
  both combined (relative to the unpruned benchmark network). Each search ran with five seeds and kept
  the five best networks of each.
- **Evaluation:** every network found is compared with the benchmark using the combined 5×2 cv F test
  (Alpaydin, 1999).

## Results

Share of networks that pass the F test (*Approved*) and, of those, the share with the same or better
fitness than the benchmark (*Improved*). The first two columns are Table 1 of the thesis, rebuilt from
the raw result files; the last column is the post-submission re-run.

| Dataset | Search | Approved [%] | Improved [%] | Improved [%], post-submission |
|---|---|---|---|---|
| 0% noise | Accuracy | 100 | 24.0 | 24.0 |
| | Feature | 100 | 100 | 100 |
| | Accuracy and Feature | 100 | 100 | 100 |
| 25% noise | Accuracy | 100 | 8.0 | 4.2 |
| | Feature | 100 | 100 | 100 |
| | Accuracy and Feature | 92 | 95.7 | 100 |
| 50% noise | Accuracy | 100 | 8.0 | 40.0 |
| | Feature | 100 | 100 | 100 |
| | Accuracy and Feature | 100 | 32.0 | 50.0 |
| 75% noise | Accuracy | 92 | 69.6 | 48.0 |
| | Feature | 96 | 100 | 100 |
| | Accuracy and Feature | 100 | 36.0 | 80.0 |

The full analysis, including the relationships between pixel counts and accuracy, is in
[`analysis/results_summary.ipynb`](analysis/results_summary.ipynb) and in the thesis.

## Post-submission correction

After submitting, I found an error in the test bed: the vertex mask of the *Empty* class covered the
whole canvas instead of nothing, so its background pixels were counted as vertices (discussed as the
'Empty' class mistake in the thesis). I fixed the mask, added a single *positive* mask (the whole
shape, edges and vertices together) for a simpler correct/incorrect split, and re-ran all twelve
searches with the same trained weights and seeds.

The conclusions hold:

| Relationship with accuracy (Accuracy and Feature search, quadratic R²) | Submitted | Post-submission |
|---|---|---|
| Canvas covered by LRP relevance | 0.970 | 0.977 |
| Correct pixels (thesis categories) | 0.935 | 0.870 |
| Correct pixels (corrected positive mask) | – | 0.950 |

The dual search improves on more networks at high noise (from 32% to 50% at 50% noise and from 36%
to 80% at 75% noise). The benchmark's accuracy on the 50% and 75% noise sets differs slightly between
the two runs (0.796 vs 0.778 and 0.492 vs 0.454) even though the weights are identical; this does not
change the conclusions.

## Repository structure

```
├── Gorosito_2022_MSc_Thesis.pdf    the thesis
├── submitted/                      code, weights and results as reported in the thesis
│   ├── dataset_creation.py         generates the shape images, masks and noise levels
│   ├── main_program.py             CNN, LRP, feature fitness, evolutionary search, F test
│   ├── Weights/                    trained CNN weights for each noise level
│   └── results/                    raw results: <dataset>_<accuracy search>_<feature search>.csv
├── post_submission/                the same, with the corrected masks (re-run April–May 2022)
├── analysis/
│   ├── results.py                  loads and summarises the raw results of both versions
│   ├── results_summary.ipynb       Table 1, figures and relationships for both versions
│   └── table_1.csv
├── figures/
├── requirements.txt
└── LICENSE
```

## How to run

Requires Python 3.10 or later.

```bash
python -m venv .venv
.venv\Scripts\activate             # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
jupyter notebook analysis/results_summary.ipynb
```

The analysis notebook only needs the result files in the repository and runs in seconds.

To re-run an experiment, work inside `submitted/` or `post_submission/`:

1. Create a `Data/` folder and run `dataset_creation.py` from inside it once per noise level (set
   `NOISE` at the top of the script). It writes the images, masks and the train/validation/test
   split.
2. Set `DATASET`, `SEED` and the search (`ACC_FIT`, `FEAT_FIT`) at the top of `main_program.py` and run
   it from the version's folder. It appends the benchmark and the best networks to
   `<dataset>_<ACC_FIT>_<FEAT_FIT>.csv`.

The scripts are kept exactly as they were run in 2022 (exported from Jupyter notebooks), so they
expect the library versions of that time. Each search trains and evaluates many pruned networks and is
slow on a CPU.

## Related repositories

- [lrp-brain-mri-vs-covid-ct](https://github.com/martingorosito/lrp-brain-mri-vs-covid-ct): the LRP
  comparison that motivated the thesis question.
- [evolutionary-pruning-after-prune-training](https://github.com/martingorosito/evolutionary-pruning-after-prune-training):
  the evolutionary pruning algorithm this work builds on.

## Citation

Gorosito, M. A. (2022). *The relationship between the accuracy of a neural network and the importance
of detected features: A case study based on the classification of geometric shape images* [Master's
thesis, Hochschule Rhein-Waal].

The code itself is archived on Zenodo: [10.5281/zenodo.25020330](https://doi.org/10.5281/zenodo.25020330) (all versions).

## License

Code: MIT (see `LICENSE`). The thesis document is included for reference.
