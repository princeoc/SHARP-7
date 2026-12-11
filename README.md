# SHARP-7

SHARP-7 is a hybrid machine-learning model for predicting hypoxemia during sedated gastrointestinal endoscopy. It uses seven preprocedural predictors and combines HistGBM, XGBoost, TabPFN, and gradient boosting.

## Files

- `sharp7.py`: SHARP-7 model training and prediction.
- `mice_impute.R`: random-forest multiple imputation using MICE.
- `eight_models.py`: cross-validation and evaluation of eight conventional machine-learning models.
- `test_sharp7.py` and `test_eight_models.py`: workflow tests.
- `requirements.txt`: Python dependencies.

## Requirements

- Python 3.13
- R 4.1.1
- R packages: `mice` and `ranger`

Install the Python dependencies with:

```bash
python -m pip install -r requirements.txt
```

## Data

The model uses seven predictors: neck circumference-to-height ratio, age, post-preoxygenation SpO2, habitual snoring, chronic pain, ciprofol sedation, and junior anaesthesiologist–junior endoscopist pairing.

The binary outcome is hypoxemia, defined as SpO2 below 92% for longer than 10 seconds during sedation. Patient identifiers are required for patient-grouped cross-validation.

## Basic use

```bash
python eight_models.py development.xlsx --group-column patient_id --outcome-column hypoxemia --out results
```

Patient-level data should not be uploaded to a public repository.
