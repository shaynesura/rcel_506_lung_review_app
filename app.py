from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


APP_DIR = Path(__file__).resolve().parent
BUNDLE_PATH = APP_DIR / "artifacts" / "lung_nonutilization_bundle.joblib"


st.set_page_config(
    page_title="Donor Lung Review Tool",
    page_icon="🫁",
    layout="wide",
)


st.markdown(
    """
    <style>
    .block-container {max-width: 1180px; padding-top: 2rem;}
    .small-note {color: #5d6874; font-size: 0.92rem;}
    .scope-box {
        padding: 1rem 1.1rem;
        border-left: 5px solid #2b6f97;
        background: #eef6fb;
        border-radius: 0.35rem;
        margin: 0.5rem 0 1.25rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_bundle():
    if not BUNDLE_PATH.exists():
        raise FileNotFoundError(
            "The model bundle is missing. Run train_model.py before starting the app."
        )
    return joblib.load(BUNDLE_PATH)


def category_options(bundle, feature):
    return bundle["categories"][feature]


def category_default_index(bundle, feature):
    options = category_options(bundle, feature)
    default = bundle["category_defaults"][feature]
    return options.index(default) if default in options else 0


def missing_category_select(label, bundle, feature, help_text=None):
    missing_label = "Not recorded"
    options = [missing_label] + category_options(bundle, feature)
    default_value = bundle["category_defaults"][feature]
    default_index = options.index(default_value) if default_value in options else 0
    selected = st.selectbox(
        label,
        options,
        index=default_index,
        help=help_text,
    )
    return np.nan if selected == missing_label else selected


try:
    bundle = load_bundle()
except Exception as exc:
    st.error(f"Unable to load the model: {exc}")
    st.stop()


st.title("Donor Lung Nonutilization Review Tool")
st.caption("RCEL 506 educational prototype | Historical pattern recognition")

st.markdown(
    """
    <div class="scope-box">
    <b>Intended use:</b> support a secondary review of donor referrals by estimating
    the historical likelihood that no lung was transplanted. This prototype does
    not determine medical suitability and must not be used to accept or reject an organ.
    </div>
    """,
    unsafe_allow_html=True,
)


overview_tab, review_tab, evidence_tab, limitations_tab = st.tabs(
    ["Overview", "Donor Review", "Model Evidence", "Limitations"]
)


with overview_tab:
    st.subheader("Project purpose")
    st.write(
        "The model identifies referrals that resemble historical cases in which "
        "neither lung was recorded as transplanted. A high score can be used to "
        "prioritize an additional review, not to make a clinical disposition decision."
    )

    original_rows = bundle["cohort"]["original_referrals"]
    cohort_rows = bundle["cohort"]["lung_outcome_donors"]
    utilized_rows = bundle["cohort"]["at_least_one_transplanted"]
    nonutilized_rows = bundle["cohort"]["no_lung_transplanted"]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Original referrals", f"{original_rows:,}")
    col2.metric("Model cohort", f"{cohort_rows:,}")
    col3.metric("At least one transplanted", f"{utilized_rows:,}")
    col4.metric("No lung transplanted", f"{nonutilized_rows:,}")

    st.subheader("Target definition")
    st.markdown(
        "- **0:** At least one lung was recorded as transplanted.\n"
        "- **1:** Neither lung was recorded as transplanted."
    )

    st.info(
        "Only referrals with at least one recorded lung outcome were included. "
        "The target does not distinguish preventable nonutilization from medical "
        "unsuitability or other valid reasons."
    )


with review_tab:
    st.subheader("Enter donor referral characteristics")
    st.write(
        "The form uses the same predictors and preprocessing pipeline as the "
        "evaluated random-forest model."
    )

    with st.form("donor_review_form"):
        left, middle, right = st.columns(3)

        with left:
            age = st.number_input(
                "Age (years)",
                min_value=0.0,
                max_value=100.0,
                value=float(bundle["numeric_defaults"]["age"]),
                step=1.0,
            )
            height_in = st.number_input(
                "Height (inches)",
                min_value=30.0,
                max_value=90.0,
                value=float(bundle["ui_defaults"]["height_in"]),
                step=0.1,
            )
            weight_kg = st.number_input(
                "Weight (kg)",
                min_value=10.0,
                max_value=250.0,
                value=float(bundle["ui_defaults"]["weight_kg"]),
                step=0.1,
            )
            gender = missing_category_select("Gender", bundle, "gender")
            race = missing_category_select("Race", bundle, "race")

        with middle:
            abo = missing_category_select(
                "ABO blood type", bundle, "abo_blood_type"
            )
            brain_death = st.checkbox(
                "Brain death documented",
                value=bool(bundle["category_defaults"]["brain_death"]),
            )
            cause = missing_category_select(
                "UNOS cause of death", bundle, "cause_of_death_unos"
            )
            mechanism = missing_category_select(
                "Mechanism of death", bundle, "mechanism_of_death"
            )
            circumstances = missing_category_select(
                "Circumstances of death", bundle, "circumstances_of_death"
            )

        with right:
            opo_options = category_options(bundle, "opo")
            opo = st.selectbox(
                "Anonymized OPO",
                opo_options,
                index=category_default_index(bundle, "opo"),
                help="The model was evaluated only on the represented anonymized OPOs.",
            )
            year_options = bundle["referral_years"]
            default_year = int(bundle["numeric_defaults"]["referral_year"])
            referral_year = st.selectbox(
                "Referral year",
                year_options,
                index=year_options.index(default_year),
            )
            day = st.selectbox(
                "Referral day of week",
                category_options(bundle, "referral_day_of_week"),
                index=category_default_index(bundle, "referral_day_of_week"),
            )
            threshold = st.slider(
                "Secondary-review threshold",
                min_value=0.10,
                max_value=0.90,
                value=0.50,
                step=0.05,
                help=(
                    "A lower threshold flags more referrals and generally increases "
                    "recall at the cost of more false alerts."
                ),
            )

        submitted = st.form_submit_button(
            "Estimate historical nonutilization likelihood",
            type="primary",
            width="stretch",
        )

    if submitted:
        bmi = weight_kg / ((height_in * 0.0254) ** 2)

        input_row = pd.DataFrame(
            [
                {
                    "age": age,
                    "bmi": bmi,
                    "referral_year": referral_year,
                    "gender": gender,
                    "race": race,
                    "abo_blood_type": abo,
                    "brain_death": brain_death,
                    "cause_of_death_unos": cause,
                    "mechanism_of_death": mechanism,
                    "circumstances_of_death": circumstances,
                    "opo": opo,
                    "referral_day_of_week": day,
                }
            ],
            columns=bundle["model_features"],
        )

        probability = float(bundle["model"].predict_proba(input_row)[0, 1])
        flagged = probability >= threshold

        result_left, result_right = st.columns([1, 2])
        with result_left:
            st.metric(
                "Estimated historical nonutilization likelihood",
                f"{probability:.1%}",
                border=True,
            )
            st.metric("Calculated BMI", f"{bmi:.1f} kg/m²", border=True)

        with result_right:
            if flagged:
                st.warning(
                    "This referral meets the selected threshold for secondary review."
                )
            else:
                st.success(
                    "This referral does not meet the selected threshold for secondary review."
                )

            st.write(
                f"The model score is **{probability:.1%}** and the selected threshold "
                f"is **{threshold:.0%}**. Changing the threshold changes the review "
                "workload; it does not retrain the model."
            )
            st.caption(
                "This score estimates similarity to historical outcomes. It is not a "
                "probability that the lungs are medically unsuitable or that nonutilization "
                "is preventable."
            )


with evidence_tab:
    st.subheader("Held-out test performance")
    metrics = bundle["metrics"]

    metric_cols = st.columns(5)
    for column, key, label in zip(
        metric_cols,
        ["accuracy", "precision", "recall", "f1", "roc_auc"],
        ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"],
    ):
        column.metric(label, f"{metrics[key]:.3f}")

    comparison = pd.DataFrame(
        {
            "Model": ["Majority baseline", "Optimized random forest"],
            "Accuracy": [bundle["baseline_metrics"]["accuracy"], metrics["accuracy"]],
            "Precision": [bundle["baseline_metrics"]["precision"], metrics["precision"]],
            "Recall": [bundle["baseline_metrics"]["recall"], metrics["recall"]],
            "F1": [bundle["baseline_metrics"]["f1"], metrics["f1"]],
            "ROC-AUC": [bundle["baseline_metrics"]["roc_auc"], metrics["roc_auc"]],
        }
    )
    st.dataframe(
        comparison.style.format(
            {name: "{:.3f}" for name in comparison.columns if name != "Model"}
        ),
        hide_index=True,
        width="stretch",
    )

    st.write(
        "The optimized model improved F1 by "
        f"**{bundle['bootstrap']['observed_f1_gain']:.3f}**. The paired bootstrap "
        f"95% interval was **{bundle['bootstrap']['lower_95']:.3f} to "
        f"{bundle['bootstrap']['upper_95']:.3f}**, entirely above zero."
    )

    left_plot, right_plot = st.columns(2)

    with left_plot:
        matrix = np.asarray(bundle["confusion_matrix"])
        fig, ax = plt.subplots(figsize=(5.7, 4.7))
        image = ax.imshow(matrix, cmap="Blues")
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                ax.text(
                    column,
                    row,
                    str(matrix[row, column]),
                    ha="center",
                    va="center",
                    fontsize=13,
                    color="white" if matrix[row, column] > matrix.max() / 2 else "#15202b",
                )
        ax.set_xticks([0, 1], ["At least one\ntransplanted", "No lung\ntransplanted"])
        ax.set_yticks([0, 1], ["At least one\ntransplanted", "No lung\ntransplanted"])
        ax.set_xlabel("Predicted outcome")
        ax.set_ylabel("Actual outcome")
        ax.set_title("Optimized-model confusion matrix")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        tn, fp, fn, tp = matrix.ravel()
        st.caption(
            f"Correctly flagged: {tp}; missed: {fn}; false review flags: {fp}; "
            f"correctly identified utilized donors: {tn}."
        )

    with right_plot:
        importance = pd.DataFrame(bundle["feature_importance"])
        importance = importance.sort_values("mean_importance")
        fig, ax = plt.subplots(figsize=(6.2, 5.4))
        ax.barh(
            importance["feature"],
            importance["mean_importance"],
            xerr=importance["std_importance"],
            color="#2b6f97",
            alpha=0.9,
        )
        ax.set_title("Permutation feature importance")
        ax.set_xlabel("Decrease in test F1 after shuffling")
        ax.set_ylabel("Predictor")
        ax.grid(axis="x", alpha=0.25)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.caption(
            "Importance reflects predictive usefulness, not causation. The strong OPO "
            "signal may capture organizational practice and case-mix differences."
        )


with limitations_tab:
    st.subheader("Required interpretation boundaries")
    st.markdown(
        """
        - **Selected cohort:** The model includes only referrals with at least one recorded
          lung outcome, not all referrals in the original dataset.
        - **Outcome, not suitability:** A label of 1 means no lung was recorded as
          transplanted. It does not mean the lungs were suitable or that nonutilization
          was preventable.
        - **OPO dependence:** OPO was the most influential predictor. Performance may not
          transfer to a new OPO or to changed organizational practices.
        - **Retrospective validation:** The model used a random held-out split. It has not
          undergone prospective, temporal, external, or clinical validation.
        - **Decision support only:** Scores can prioritize secondary review but must not
          replace clinical evaluation, allocation policy, or transplant-team judgment.
        - **No causal interpretation:** Feature importance measures predictive contribution,
          not whether a predictor causes lung nonutilization.
        """
    )

    st.subheader("Model configuration")
    st.json(bundle["model_configuration"], expanded=False)

    st.caption(
        f"Bundle created {bundle['created_date']} | Training donors: "
        f"{bundle['split']['training_donors']:,} | Test donors: "
        f"{bundle['split']['testing_donors']:,}"
    )

