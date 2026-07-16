[README  Solar .md](https://github.com/user-attachments/files/30081378/README.Solar.md)
# Solar PV Power Prediction in Aswan Using Machine Learning

An end-to-end machine learning pipeline that predicts solar photovoltaic (PV) power output in **Aswan, Egypt** from historical weather data. The project covers the full data science workflow — preprocessing, exploratory data analysis, statistical hypothesis testing, feature selection, dimensionality reduction, and comparison of classical ML, regression, and neural network models.

> 📄 Full write-up: [`Datascience Documentation.pdf`](./Datascience%20Documentation.pdf)
> 📓 Notebooks: [`SolarPV_Notebook (1).ipynb`](./SolarPV_Notebook%20%281%29.ipynb) · [`SolarPV_Notebook (2).ipynb`](./SolarPV_Notebook%20%282%29.ipynb)

---

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Pipeline](#pipeline)
- [Exploratory Data Analysis & Statistical Testing](#exploratory-data-analysis--statistical-testing)
- [Feature Selection & Dimensionality Reduction](#feature-selection--dimensionality-reduction)
- [Models](#models)
- [Results](#results)
- [Notebook Versions](#notebook-versions)
- [Getting Started](#getting-started)
- [Conclusions](#conclusions)
- [Future Work](#future-work)
- [References](#references)
- [Team](#team)

---

## Overview

Solar PV output is highly dependent on meteorological conditions — temperature, humidity, wind, and pressure — making it a strong candidate for data-driven forecasting. This project builds a classical ML pipeline (rather than large deep-learning models) to model the relationship between Aswan weather conditions and solar PV output, emphasizing **interpretability and computational efficiency** over raw model complexity. The target variable is thresholded at its median to frame the problem as **binary classification** (low vs. high PV output), with an additional linear-regression track for continuous-value prediction.

## Dataset

- **File:** `AswanData_weatherdata.csv` (not included in this repo — must be supplied locally; see [Getting Started](#getting-started))
- **Shape:** 398 rows × 7 columns
- **Columns:**

| Column | Description |
|---|---|
| `Date` | Observation date |
| `AvgTemperture` | Average temperature |
| `AverageDew(point via humidity)` | Average dew point (derived from humidity) |
| `Humidity` | Relative humidity |
| `Wind` | Wind speed |
| `Pressure` | Atmospheric pressure |
| `Solar(PV)` | Solar PV output — the target variable |

The target is binarized around its median (`median = 23.476`) into low/high PV output classes for classification, and used directly as a continuous value for the regression track.

## Pipeline

The notebooks implement the following stages, in order:

1. **Load & inspect** the dataset (shape, dtypes, missing values).
2. **Missing value imputation** — numeric columns via median, categorical via mode (in practice, the dataset had 0 missing values).
3. **Descriptive statistics** — min, max, mean, variance, std, skewness, kurtosis for every numeric feature.
4. **Correlation & covariance analysis** with heatmaps.
5. **Visualization** — histograms and boxplots per feature to inspect distributions and outliers.
6. **Statistical hypothesis testing** — Chi-square (on quartile-binned features), independent t-tests, and one-way ANOVA (on tercile-binned features), all evaluated against the binary target.
7. **Feature selection** — `SelectKBest` with the ANOVA F-test.
8. **Dimensionality reduction** — PCA, LDA, and Truncated SVD.
9. **Feature scaling** — `StandardScaler` standardization.
10. **Model training & evaluation** — 80/20 train-test split, 5-fold and 10-fold cross-validation, confusion matrices.

## Exploratory Data Analysis & Statistical Testing

Key findings from the actual notebook run:

- **Correlation:** `AvgTemperture` and `Pressure` are strongly negatively correlated (**r ≈ −0.79**); `Solar(PV)` shows only weak linear correlation with the raw weather features individually (strongest is `AverageDew` at **r ≈ −0.08**), suggesting non-linear or combined effects.
- **Chi-square test** (binned features vs. binary target): `AvgTemperture` (χ² ≈ 21.6, p ≈ 0.00008) and `AverageDew` (χ² ≈ 21.2, p ≈ 0.0001) show statistically significant associations with PV output class.
- **Independent t-test:** `Wind` shows a statistically significant mean difference between low/high PV classes (t ≈ −3.36, p ≈ 0.0008); `Pressure`, `Humidity`, `AvgTemperture`, and `AverageDew` do not reach significance at α = 0.05.
- **ANOVA (tercile bins):** every feature shows a highly significant F-statistic (p ≈ 0.0 across the board), confirming meaningful variation in weather conditions across PV output groups.

## Feature Selection & Dimensionality Reduction

- **SelectKBest (ANOVA F-test):** all 5 non-target weather features were retained (`k=5`), ranked **Wind > Pressure > Humidity > AvgTemperture > AverageDew** by F-score — `Wind` is by far the most informative single feature (score ≈ 11.3 vs. ≤ 1.0 for the rest).
- **PCA:** the first 2 components explain **~80%** of total variance (PC1 ≈ 50.4%, PC2 ≈ 29.4%).
- **LDA:** used as a supervised 1-D projection; shows better class separation than PCA due to its supervised objective.
- **Truncated SVD:** matches PCA's explained variance ratio on this standardized dataset (~79.7% combined for 2 components).

## Models

**Classification models** (both notebooks):
- Gaussian Naive Bayes
- Decision Tree (entropy criterion)
- Linear Discriminant Analysis (as a classifier)
- K-Nearest Neighbors — Euclidean, Manhattan, and Minkowski (p=3) distance variants

**Extended in Notebook 2:**
- Logistic Regression
- Linear Regression (continuous-target track, with MAE/MSE/R² evaluation)
- Feedforward Neural Network (Keras `Sequential`: Dense(64, relu) → Dense(32, relu) → Dense(1, sigmoid))
- Simple RNN (Keras `Sequential`: SimpleRNN(64, relu) → Dense(32, relu) → Dense(1, sigmoid), single timestep)

All classifiers are evaluated with an 80/20 train-test split plus 5-fold and 10-fold cross-validation, using accuracy, precision, recall, F1-score, and confusion matrices. The same suite is also re-run on SVD-transformed features for comparison.

## Results

### Classification — standardized features, 80/20 split (Notebook 2, most complete run)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Gaussian Naive Bayes | 0.538 | 0.533 | 0.600 | 0.565 |
| Decision Tree (entropy) | 0.675 | 0.659 | 0.725 | 0.690 |
| LDA classifier | 0.638 | 0.617 | 0.725 | 0.667 |
| KNN (Euclidean) | 0.675 | 0.675 | 0.675 | 0.675 |
| KNN (Manhattan) | 0.663 | 0.659 | 0.675 | 0.667 |
| **KNN (Minkowski, p=3)** | **0.713** | **0.707** | 0.725 | **0.716** |
| Logistic Regression | 0.675 | 0.652 | 0.750 | 0.698 |
| Feedforward Neural Network | 0.688 | 0.660 | 0.775 | 0.713 |
| Recurrent Neural Network (SimpleRNN) | 0.688 | 0.660 | 0.775 | 0.713 |

**Best performer on the held-out test set:** KNN with Minkowski distance (p=3), at **71.3% accuracy** / **0.716 F1**. The FNN and RNN achieve the highest recall (0.775) but similar overall accuracy to the classical models — showing that, on this small tabular dataset (398 rows), classical ML is competitive with neural approaches, consistent with the project's stated goal of favoring interpretable, low-resource models.

### 10-fold cross-validation accuracy (mean ± std)

| Model | CV Accuracy |
|---|---|
| KNN (Euclidean) | 0.686 ± 0.051 |
| KNN (Minkowski, p=3) | 0.684 ± 0.056 |
| Decision Tree (entropy) | 0.681 ± 0.051 |
| KNN (Manhattan) | 0.671 ± 0.040 |
| Logistic Regression | 0.583 ± 0.070 |
| LDA classifier | 0.581 ± 0.068 |
| Gaussian Naive Bayes | 0.541 ± 0.076 |

Note the gap between single-split accuracy and CV accuracy for some models (e.g., Decision Tree drops from a strong single test split to a more modest CV average) — a useful signal of variance/overfitting risk on this small dataset.

### With SVD-reduced features (2 components)

Most models see a **drop** in accuracy versus the full 5-feature standardized set (e.g., KNN Manhattan holds steady at 0.675, but LDA and Logistic Regression fall to ~0.51), indicating that reducing to 2 SVD components discards predictive information — the full feature set (only 5 features to begin with) is preferable here.

### Regression track (Linear Regression on continuous `Solar(PV)`)

| Metric | Test Set | 5-Fold CV |
|---|---|---|
| MAE | 6.346 | 6.389 ± 0.278 |
| MSE | 54.189 | 53.309 ± 3.695 |
| R² | 0.011 | 0.048 ± 0.048 |

The near-zero R² shows that a simple linear model captures almost none of the variance in continuous PV output — the relationship is non-linear, reinforcing the choice to frame this as classification and motivating the future-work suggestion of more expressive regression/time-series models.

## Notebook Versions

| | Notebook 1 | Notebook 2 |
|---|---|---|
| Cells | 20 | 29 |
| Classifiers | GaussianNB, Decision Tree, LDA, 3× KNN | + Logistic Regression |
| Regression | — | Linear Regression (MAE/MSE/R²) |
| Neural networks | — | Feedforward NN, Simple RNN (Keras/TensorFlow) |
| Extra visualization | — | Grouped bar charts comparing all models across 5 metrics |

Notebook 2 is the more complete, extended version of the analysis; Notebook 1 is the earlier classical-ML-only baseline.

## Getting Started

Both notebooks expect the dataset at a fixed path and were originally run in a hosted notebook environment (e.g., Google Colab):

```python
data_path = Path("/content/AswanData_weatherdata.csv")
```

To run locally:

1. Place `AswanData_weatherdata.csv` at the path referenced above, or edit `data_path` to point to your local copy.
2. Install dependencies:
   ```bash
   pip install pandas numpy matplotlib seaborn scipy scikit-learn tensorflow
   ```
3. Run `SolarPV_Notebook (2).ipynb` top-to-bottom for the full pipeline (classical ML + regression + neural nets), or `SolarPV_Notebook (1).ipynb` for the classical-ML-only baseline.

> Note: the notebooks reference an optional `caas_jupyter_tools` module (used for rich dataframe display in the original hosted environment). The code gracefully falls back to `print()` if it isn't available, so it runs fine in a standard Jupyter/Colab setup.

## Conclusions

- Weather-driven, classical ML classifiers can meaningfully predict solar PV output categories from a small set of standard meteorological features (temperature, dew point, humidity, wind, pressure) — even with only 398 samples.
- **Wind** is the single most informative feature per ANOVA F-test; **AvgTemperture** and **AverageDew** are the features most significantly associated with PV class via Chi-square testing.
- Simpler models (KNN, Decision Tree, Logistic Regression) were competitive with — or matched by — the Feedforward/Recurrent neural networks on this dataset size, supporting the project's argument that complex deep learning isn't strictly necessary for good performance on constrained tabular data.
- Framing PV output as continuous regression with a plain linear model performed poorly (R² ≈ 0.01–0.05), indicating non-linear structure that a threshold-based classification approach handles more gracefully at this scale.
- LDA gave the strongest supervised class separation among the three dimensionality-reduction techniques tested; PCA and SVD captured ~80% of variance in 2 components but reducing to that dimensionality slightly hurt most classifiers' downstream accuracy.

## Future Work

- Reformulate as a **regression** task to predict continuous PV output values directly (with a more expressive model than plain Linear Regression).
- Incorporate **time-series** modeling (LSTM or other RNN variants) to capture temporal dependencies in the weather data — the current RNN only uses a single timestep per sample.
- Expand the dataset: longer historical records, satellite-based solar irradiance data, or multiple geographic locations.
- Explore ensemble methods and hyperparameter optimization (e.g., Bayesian optimization, as used in related work).
- Deploy the model for real-time inference in an actual energy management system.

## References

The documentation cites prior work on ML-based solar PV forecasting, including ensemble methods (Chakraborty et al., 2023, ~96% accuracy), SVM/Random Forest/Gradient Boosting (Subramanian et al., 2023, 99% AUC), ConvLSTM (Bai et al., 2021), Gaussian Process Regression (Zazoum, 2021; Tahir et al., 2024), and hybrid decomposition + deep learning approaches (Xu et al., 2024). See [`Datascience Documentation.pdf`](./Datascience%20Documentation.pdf) for the full reference list.

## Team

Project for a Data Science course (dataset provided by Dr. Anter).

- Ahmed Ashraf
