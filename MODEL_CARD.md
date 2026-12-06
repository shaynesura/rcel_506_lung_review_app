# Model Card: Lung Nonutilization Review Model

## Model summary

- **Algorithm:** Random forest classifier
- **Positive class:** No lung recorded as transplanted
- **Intended role:** Prioritize secondary review of donor referrals
- **Prohibited role:** Clinical suitability, allocation, acceptance, or rejection

## Data and cohort

The source dataset contains 133,101 referrals. The model cohort contains 3,593
donors with at least one recorded left- or right-lung outcome:

- 2,240 had at least one lung recorded as transplanted.
- 1,353 had no lung recorded as transplanted.

The evaluated model used a stratified 80/20 split with `random_state=42`:

- Training set: 2,874 donors
- Test set: 719 donors

## Inputs

Age, BMI, referral year, gender, race, ABO blood type, brain-death status,
UNOS cause of death, mechanism of death, circumstances of death, anonymized OPO,
and referral day of week.

Patient identifiers and post-outcome organ fields are excluded from the model.

## Performance

| Metric | Majority baseline | Optimized random forest |
|---|---:|---:|
| Accuracy | 0.623 | 0.804 |
| Precision | 0.000 | 0.729 |
| Recall | 0.000 | 0.764 |
| F1 | 0.000 | 0.746 |
| ROC-AUC | 0.500 | 0.853 |

Confusion matrix counts were TN=371, FP=77, FN=64, and TP=207. The paired
bootstrap interval for F1 improvement was 0.702 to 0.784.

## Important behavior

Permutation importance ranked anonymized OPO as the strongest predictor,
followed by brain-death status, age, and BMI. This suggests that the model
captures organizational practice and case-mix differences in addition to donor
characteristics. Importance is predictive, not causal.

## Limitations and risks

1. The cohort excludes referrals without a recorded lung outcome.
2. The target does not distinguish unsuitable organs from potentially
   preventable nonutilization.
3. Random splitting does not establish future-year or unseen-OPO performance.
4. A false positive creates unnecessary review workload.
5. A false negative misses a historical nonutilization case.
6. The model has not received prospective, external, or clinical validation.

## Human oversight

The application may support review prioritization only. A trained transplant
professional must interpret all clinical information and remains responsible
for any decision.

