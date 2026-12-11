# SHARP-7

SHARP-7 is a hybrid machine-learning framework for predicting hypoxemia during sedated gastrointestinal endoscopy. The model uses seven preprocedural predictors and combines calibrated probabilities from histogram-based gradient boosting (HistGBM) and XGBoost with a conditional rescue rule based on TabPFN and gradient boosting.

## Predictors

The model uses the following variables in this order:

1. Neck circumference-to-height ratio
2. Age
3. Post-preoxygenation peripheral oxygen saturation (SpO2)
4. Habitual snoring
5. Chronic pain
6. Ciprofol sedation
7. Junior anaesthesiologist–junior endoscopist pairing

The last four predictors are binary and must be coded as 0 or 1. The outcome is coded as 1 for hypoxemia and 0 otherwise. Hypoxemia is defined as SpO2 below 92% for longer than 10 seconds during sedation.

## Repository contents

- `sharp7.py`: SHARP-7 model fitting, calibration, threshold selection, rescue classification, and prediction.
- `mice_impute.R`: random-forest multiple imputation by chained equations.
- `eight_models.py`: patient-grouped cross-validation and evaluation of eight conventional machine-learning models.
- `test_sharp7.py`: workflow and integration tests for SHARP-7.
- `test_eight_models.py`: tests for model evaluation, patient grouping, and clustered bootstrap sampling.
- `requirements.txt`: Python dependencies.

TabPFN is implemented as a component of the SHARP-7 hybrid model. Together with the eight models in `eight_models.py`, the repository contains the nine algorithms evaluated during model development.

## Method overview

- Stratified, patient-grouped five-fold cross-validation is used in the development cohort.
- Missing predictors are handled within data partitions using random-forest MICE, with 20 imputed datasets and 50 iterations by default.
- Imputation is fitted using predictor data from the training partition and applied to the corresponding held-out data without using held-out outcomes.
- HistGBM and XGBoost probabilities are calibrated using inner out-of-fold predictions and combined with equal weights.
- Operating thresholds are derived from development-cohort out-of-fold predictions.
- Patients below the lower backbone threshold are classified as positive only when both TabPFN and gradient boosting meet their locked rescue thresholds.
- Model parameters, calibration procedures, and thresholds are fixed before external validation.

## Requirements

- Python 3.13
- R 4.1.1
- R packages: `mice` and `ranger`
- Python packages listed in `requirements.txt`

Install the Python dependencies with:

```bash
python -m pip install -r requirements.txt
```

Install the required R packages with:

```r
install.packages(c("mice", "ranger"))
```

TabPFN requires access to its pretrained model and suitable computing resources.

## Input data

The Python implementation expects the following internal feature names:

```text
neck_to_height_ratio
age
post_preoxygenation_spo2
snoring
chronic_pain
ciprofol
junior_clinician_dyad
```

Each row must have a binary outcome and a nonmissing patient identifier. All records from the same patient must use the same identifier so that they remain in the same cross-validation fold.

## Evaluating the comparator models

The eight conventional models can be evaluated from an Excel dataset using:

```bash
python eight_models.py development.xlsx \
  --sheet Sheet1 \
  --group-column patient_id \
  --outcome-column hypoxemia \
  --m 20 \
  --maxit 50 \
  --bootstrap 2000 \
  --out results
```

This produces model-level performance estimates and out-of-fold predictions. Model-specific classification thresholds are selected from the pooled development out-of-fold predictions using the Youden index.

## Fitting SHARP-7

```python
import pandas as pd
from sharp7 import FEATURES, SHARP7

development = pd.read_csv("development.csv")
external = pd.read_csv("external.csv")

model = SHARP7(
    sentinel_rule=("fixed", 0.148),
    confirmatory_rule=("fixed", 0.162),
)

model.fit(
    development[FEATURES],
    development["hypoxemia"],
    development["patient_id"],
)

predictions = model.predict(external[FEATURES])
predictions.to_csv("external_predictions.csv", index=False)
```

The rescue thresholds shown above correspond to the development out-of-fold thresholds used for TabPFN and gradient boosting. Thresholds must remain fixed during external validation and must not be selected using external outcomes.

External predictors with missing values should first be completed using the same training-partition MICE procedure before calling `predict`.

## Outputs

`predict` returns:

- probabilities from HistGBM, XGBoost, TabPFN, and gradient boosting;
- the continuous calibrated backbone risk score;
- the final binary SHARP-7 prediction; and
- the assigned risk stratum.

Threshold-independent metrics are calculated from the continuous backbone risk score. The rescue rule affects the final binary classification and its corresponding classification metrics.

## Reproducibility and data privacy

Use the same feature definitions, units, coding rules, random seed, software versions, and locked thresholds across development and external validation cohorts. Patient-level datasets and fitted artifacts containing patient information should not be uploaded to a public repository.
