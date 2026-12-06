# Donor Lung Nonutilization Review Tool

This repository contains the Streamlit companion application for the RCEL 506
Enterprise Data Science project. The application estimates whether a donor
referral resembles historical cases in which no lung was recorded as
transplanted.

> **Educational prototype only.** The score is not a determination of medical
> suitability, preventable discard, or whether an organ should be accepted or
> rejected.

## Evaluated performance

The optimized random forest was evaluated once on an untouched 20% test set.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Majority baseline | 0.623 | 0.000 | 0.000 | 0.000 | 0.500 |
| Optimized random forest | 0.804 | 0.729 | 0.764 | 0.746 | 0.853 |

The optimized model correctly flagged 207 historical nonutilization cases,
missed 64, and produced 77 false review flags. The paired-bootstrap 95%
interval for F1 improvement was 0.702 to 0.784.

## Application sections

- **Overview:** cohort and target definition.
- **Donor Review:** user inputs and a threshold-based secondary-review result.
- **Model Evidence:** baseline comparison, confusion matrix, and permutation
  importance.
- **Limitations:** deployment boundaries and model configuration.

## Repository structure

```text
.
├── app.py
├── train_model.py
├── requirements.txt
├── MODEL_CARD.md
├── DEPLOYMENT_CHECKLIST.md
├── artifacts/
│   └── lung_nonutilization_bundle.joblib
└── data/
    └── README.md
```

The deployable model artifact is included. The raw donor-level CSV is excluded
from version control unless its owner explicitly authorizes public distribution.

## Run locally

Use Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Rebuild the model artifact

Authorized users can regenerate the artifact from the source dataset:

```bash
python train_model.py --data /path/to/OPOReferrals.csv
```

This command recreates the cohort, performs the same stratified 80/20 split,
fits the selected hyperparameters, evaluates the held-out test set, calculates
permutation importance, and saves the Streamlit model bundle.

## Deploy on Streamlit Community Cloud

1. Push this folder to a GitHub repository.
2. Sign in to Streamlit Community Cloud.
3. Select **Create app** and choose the GitHub repository.
4. Set the entry point to `app.py`.
5. Deploy and copy the public application URL.
6. Add that URL to the executive README in the main RCEL 506 repository.

No secrets or raw dataset are required by the deployed application.

## Scope limitations

- The model cohort contains only referrals with at least one recorded lung
  outcome.
- Nonutilization is an observed outcome, not proof of medical suitability or
  preventable discard.
- OPO was the strongest predictor, so performance may not transfer to an unseen
  OPO or changed organizational practice.
- Validation was retrospective and used a random held-out split.
- The model has not received prospective, external, temporal, or clinical
  validation.

