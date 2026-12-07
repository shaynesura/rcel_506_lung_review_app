# Predicting Donor Lung Nonutilization for Secondary Review

**RCEL 506 Enterprise Data Science Project**  
**Engineering Manager:** Shayne Surawijaya  
**AI Junior Assistant:** O.W.L.E.T.-AI

[Open the deployed Streamlit application](https://s8yppewnowumh2c7as7b9k.streamlit.app/)

## Executive summary

Donor lungs are frequently not transplanted, but organ-procurement teams have
limited time to review referrals. This project evaluates whether information
available in an anonymized referral dataset can identify donors who resemble
historical cases in which neither lung was transplanted.

The engineered solution is an optimized random-forest classifier intended to
support **secondary-review prioritization**. It is not a clinical suitability
model and must not be used to accept or reject an organ.

## Business problem and proposed value

The positive class is:

> `lung_nonutilized = 1`: neither the left nor right lung was recorded as
> transplanted.

The proposed workflow uses the model score to flag higher-risk referrals for
additional human review. At the evaluated 0.50 threshold, the model identified
207 of 271 historical nonutilization cases while producing 77 false review
flags. This creates an explicit operational trade-off:

- Lower thresholds can catch more cases but increase review workload.
- Higher thresholds can reduce false alerts but miss more cases.

No causal, clinical, cost-saving, or increased-utilization effect has yet been
demonstrated. Those outcomes would require prospective validation.

## Data and cohort

The source file contains 133,101 anonymized OPO referral records from 2015-2021.
The model cohort includes 3,593 unique donors with at least one recorded lung
outcome:

| Historical outcome | Donors | Percent |
|---|---:|---:|
| At least one lung transplanted (`0`) | 2,240 | 62.34% |
| No lung transplanted (`1`) | 1,353 | 37.66% |

Impossible physical measurements were converted to missing values, BMI was
calculated from height and weight, and missing values were handled inside the
machine-learning pipeline. Patient identifiers and organ-outcome fields were
excluded from the model inputs.

## Modeling approach

1. A stratified 80/20 donor-level train/test split was created.
2. A majority-class `DummyClassifier` established the naive baseline.
3. Logistic regression and random forest were compared with five-fold
   stratified cross-validation.
4. Random forest had the strongest pre-optimization mean F1.
5. `GridSearchCV` optimized four hyperparameters using training-fold F1.
6. The selected pipeline was evaluated once on the untouched test set.

Selected hyperparameters:

```text
class_weight = balanced
max_depth = 15
min_samples_leaf = 5
n_estimators = 100
```

## Final results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Majority baseline | 0.623 | 0.000 | 0.000 | 0.000 | 0.500 |
| Optimized random forest | **0.804** | **0.729** | **0.764** | **0.746** | **0.853** |

Confusion-matrix counts for the optimized model were:

- True negatives: 371
- False positives: 77
- False negatives: 64
- True positives: 207

The observed F1 improvement over the baseline was 0.746. A paired bootstrap
with 2,000 resamples produced a 95% interval of **0.702 to 0.784**, entirely
above zero.

## Model interpretation

Permutation importance identified the following leading predictors:

| Predictor | Mean decrease in test F1 after shuffling |
|---|---:|
| Anonymized OPO | 0.153 |
| Brain-death status | 0.078 |
| Age | 0.060 |
| BMI | 0.032 |

OPO's strong contribution likely captures organizational practice and case-mix
differences. These values measure predictive contribution, not causation.

## Repository contents

```text
.
├── app.py
├── train_model.py
├── requirements.txt
├── MODEL_CARD.md
├── artifacts/
│   └── lung_nonutilization_bundle.joblib
├── data/
│   └── README.md
├── notebooks/
│   └── RCEL506_Final_Notebook.ipynb
├── presentation/
│   └── RCEL506_Final_Presentation.pdf
└── reports/
    ├── OWLET_AI_Performance_Evaluation.pdf
    ├── owlet_metrics.csv
    └── generate_owlet_report.py
```

## Run the Streamlit application locally

Use Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The included model artifact is sufficient to run the application; the raw CSV
is not required.

## Reproduce model training

Authorized users can obtain `OPOReferrals.csv` through the course-approved data
source and run:

```bash
python train_model.py --data /path/to/OPOReferrals.csv
```

The raw donor-level dataset is intentionally excluded from this public
repository. See `data/README.md` for access instructions.

## Limitations

- The model cohort excludes referrals without a recorded lung outcome.
- Nonutilization does not prove medical suitability or preventable discard.
- OPO was the strongest predictor, limiting claims about transfer to unseen OPOs.
- Random splitting does not establish future-year performance.
- The model has not received prospective, temporal, external, or clinical validation.
- The Streamlit application is an educational prototype, not a medical device.

## AI supervision

O.W.L.E.T.-AI assisted with code scaffolding, debugging, visualization,
statistical evaluation, documentation, and deployment. All recommendations were
reviewed by the Engineering Manager. The one-page performance evaluation in
`reports/` documents accepted recommendations, strategic redirections, and the
final management decision.

## AI use Disclosure

ChatGPT was utilized heavily to transfer text files into markdown format and with the transfer of data into Github and Streamlit.


