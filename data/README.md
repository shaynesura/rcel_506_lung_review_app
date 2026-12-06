# Data access

The raw `OPOReferrals.csv` file is intentionally excluded from this deployable
application package. It contains donor-level referral records and should not be
published without explicit authorization from the data owner and course
instructor. 

The original dataset is shared with course instructor through google drive.

The included `artifacts/lung_nonutilization_bundle.joblib` file is sufficient to
run the Streamlit application. Authorized reviewers who need to reproduce model
training should obtain the dataset through the course-approved access method and
run:

```bash
python train_model.py --data /path/to/OPOReferrals.csv
```

