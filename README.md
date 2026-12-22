<a id="readme-top"></a>

# Credit-Card Fraud Detection with Unsupervised Clustering (DBSCAN)

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-clustering-F7931E?logo=scikitlearn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

Can fraud be found **without training on labels**? This project treats fraud as an **anomaly**. It compares
K-Means, hierarchical clustering and DBSCAN on real card transactions, then tunes DBSCAN so that its
**noise points** become the fraud alerts. Labels are used only to evaluate.

Machine Learning course project, Universidad Alfonso X el Sabio.

## The problem

Fraud is rare (492 frauds in the whole dataset; 1.61 % even in the enriched sample used here) and keeps changing, so labelled examples are scarce and
quickly outdated. Density-based clustering offers a label-free alternative: points that do not belong to any dense
region of normal behaviour are flagged as suspicious.

## Approach

1. **Data**: [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (European
   cardholders, PCA features `V1`–`V28` plus `Amount`). Working sample: **30,000 normal transactions + all 492 frauds**
   (30,492 rows, 1.61 % fraud), standardised.
2. **Method comparison** ([`exploratory_comparison.ipynb`](exploratory_comparison.ipynb)): K-Means (k, initialisation,
   Euclidean vs cosine distance, plus a SMOTE experiment), agglomerative clustering (4 linkages) and DBSCAN.
3. **DBSCAN deep dive** ([`fraud_dbscan.ipynb`](fraud_dbscan.ipynb)): k-distance plot to bound `eps`, grid search over
   `eps` ∈ [2.5, 6.5] × `min_samples` ∈ {3 … 40}, F1/recall/purity heatmaps, sensitivity analysis, and the features that
   best separate noise from the normal cluster.

## Results

### Method comparison (best configuration of each family)

| Method | F1 (fraud) | Recall (fraud) |
|---|---|---|
| K-Means, K=10 | **0.701** | 0.543 |
| K-Means, K=2 | 0.538 | 0.370 |
| K-Means + SMOTE | 0.536 | 0.368 |
| Hierarchical (Ward) | 0.372 | 0.230 |
| DBSCAN, first grid (`eps`=5.0, `min_samples`=20) | 0.450 | 0.740 |

For K-Means and hierarchical clustering, the "fraud" cluster is the one with the highest fraud rate, so the labels
are needed to pick it; K-Means also barely reacts to SMOTE.
DBSCAN flags anomalies directly as noise and reaches much higher recall, so it was chosen for the deep dive.

### Final DBSCAN model (`eps` = 6.25, `min_samples` = 25)

| Metric | Value |
|---|---|
| Recall (fraud) | **0.608**: 299 of 492 frauds detected |
| Precision (fraud) | 0.460 |
| F1 (fraud) | 0.524 |
| Accuracy | 0.982 |
| Alerts flagged as noise | 2.1 % of transactions |

Confusion matrix: 29,649 true negatives, 351 false alarms, 193 missed frauds, 299 detected frauds.

**Limitations.** Hyperparameters were selected with the labels of the same sample they are evaluated on, so the
numbers are optimistic. A proper setup would select on a validation split. Accuracy is not informative at this
class imbalance; recall and precision on the fraud class are what matter.

## Getting started

```bash
pip install -r requirements.txt
```

1. Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (not included,
   about 150 MB) and place it in the repository root.
2. Open the notebooks in this order: `exploratory_comparison.ipynb`, then `fraud_dbscan.ipynb`.

The DBSCAN grid search takes several minutes; each configuration takes 30–70 s on a laptop.

## Project structure

```
├── exploratory_comparison.ipynb   # K-Means vs hierarchical vs DBSCAN (method selection)
├── fraud_dbscan.ipynb             # DBSCAN tuning, evaluation and interpretation
└── requirements.txt
```

The notebooks are written in Spanish (the course language); code and figures are self-explanatory.

## Tech stack

Python · pandas · NumPy · scikit-learn (DBSCAN, K-Means, AgglomerativeClustering) · imbalanced-learn (SMOTE) ·
SciPy · matplotlib · seaborn

## What I learned

- In unsupervised anomaly detection, how you **map clusters to labels** changes the conclusions. DBSCAN's noise label avoids that step.
- The k-distance plot is a practical, data-driven starting point for `eps`.
- Oversampling (SMOTE) does not help a distance-based clusterer separate a minority that is not geometrically separable.
- With 1.6 % positives, accuracy above 98 % says almost nothing.

## License

Code under the [MIT License](LICENSE). The dataset belongs to its authors (ULB Machine Learning Group) and is
distributed on Kaggle under its own license.

<p align="right">(<a href="#readme-top">back to top</a>)</p>
