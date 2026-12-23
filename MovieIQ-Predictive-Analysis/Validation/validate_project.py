# ==========================================
# MOVIEIQ - FINAL PROJECT VALIDATION
# ==========================================

import pandas as pd
import numpy as np
import joblib
import json
import ast

from pathlib import Path


# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "Data" / "Processed"
MODELS_DIR = BASE_DIR / "Models"
ASSETS_DIR = BASE_DIR / "Assets"
VALIDATION_DIR = BASE_DIR / "Validation"

results = []


# ==========================================
# VALIDATION HELPER
# ==========================================

def validate(test_name, condition):

    passed = bool(condition)

    results.append({
        "Test_ID": f"T{len(results) + 1:02d}",
        "Test_Case": test_name,
        "Status": "PASS" if passed else "FAIL"
    })

    print(
        f"{'PASS' if passed else 'FAIL'} | "
        f"{test_name}"
    )


# ==========================================
# SECTION 1: FILE VALIDATION
# ==========================================

print("\n--- PROJECT FILE VALIDATION ---\n")

required_files = [
    "MovieIQ.py",
    ".streamlit/config.toml",
    "Data/Raw/movies.csv",
    "Data/Processed/movies_cleaned.csv",
    "Data/Processed/movies_genre.csv",
    "Data/Processed/statistical_test_results.csv",
    "Data/Processed/genre_observed_frequencies.csv",
    "Data/Processed/genre_expected_frequencies.csv",
    "Data/Processed/model_performance_comparison.csv",
    "Data/Processed/model_predictions.csv",
    "Data/Processed/classification_report.csv",
    "Data/Processed/feature_importance_original.csv",
    "Data/Processed/feature_importance_transformed.csv",
    "Data/Processed/feature_eda_comparison.csv",
    "Data/Processed/hyperparameter_tuning_results.csv",
    "Data/Processed/overfitting_summary.csv",
    "Data/Processed/misclassified_movies.csv",
    "Data/Processed/classification_error_rates.csv",
    "Data/Processed/minority_class_performance.csv",
    "Models/random_forest_pipeline.joblib",
    "Models/model_metadata.json",
    "Notebooks/01_Data_Preparation.ipynb",
    "Notebooks/02_Exploratory_Data_Analysis.ipynb",
    "Notebooks/03_Statistical_Hypothesis_Testing.ipynb",
    "Notebooks/04_Predictive_Modeling.ipynb"
]

for filename in required_files:

    validate(
        f"File exists: {filename}",
        (BASE_DIR / filename).is_file()
    )


# ==========================================
# SECTION 2: CHART VALIDATION
# ==========================================

print("\n--- CHART VALIDATION ---\n")

required_charts = [
    "budget_vs_revenue.png",
    "genre_distribution.png",
    "genre_success_rate.png",
    "popularity_vs_success.png",
    "runtime_vs_success.png",
    "vote_average_vs_success.png",
    "correlation_heatmap.png",
    "statistical_test_results.png",
    "model_performance_comparison.png",
    "roc_curve.png",
    "confusion_matrix_comparison.png",
    "feature_importance.png",
    "hyperparameter_tuning_analysis.png"
]

for filename in required_charts:

    chart_path = ASSETS_DIR / filename

    validate(
        f"Chart available: {filename}",
        chart_path.is_file()
        and chart_path.stat().st_size > 0
    )


# ==========================================
# SECTION 3: DATA AND MODEL VALIDATION
# ==========================================

try:

    movies_df = pd.read_csv(
        DATA_DIR / "movies_cleaned.csv"
    )

    genre_df = pd.read_csv(
        DATA_DIR / "movies_genre.csv"
    )

    statistical_results = pd.read_csv(
        DATA_DIR / "statistical_test_results.csv"
    )

    predictions = pd.read_csv(
        DATA_DIR / "model_predictions.csv",
        index_col=0
    )

    feature_importance = pd.read_csv(
        DATA_DIR / "feature_importance_original.csv",
        index_col=0
    )

    with open(
        MODELS_DIR / "model_metadata.json",
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    model = joblib.load(
        MODELS_DIR / "random_forest_pipeline.joblib"
    )

    print("\n--- DATASET VALIDATION ---\n")

    validate(
        "Clean dataset contains 2000 movies",
        len(movies_df) == 2000
    )

    validate(
        "Genre dataset contains 2000 records",
        len(genre_df) == 2000
    )

    validate(
        "No missing values in cleaned dataset",
        movies_df.isna().sum().sum() == 0
    )

    validate(
        "No duplicate cleaned records",
        movies_df.duplicated().sum() == 0
    )

    validate(
        "All budgets are positive",
        (movies_df["budget"] > 0).all()
    )

    validate(
        "All revenues are positive",
        (movies_df["revenue"] > 0).all()
    )

    validate(
        "Success target contains binary labels",
        set(movies_df["success"].unique()) == {0, 1}
    )

    validate(
        "Success definition is correct",
        (
            movies_df["success"]
            == (
                movies_df["revenue"]
                > movies_df["budget"]
            ).astype(int)
        ).all()
    )

    validate(
        "Successful movie count equals 1614",
        movies_df["success"].sum() == 1614
    )

    validate(
        "Unsuccessful movie count equals 386",
        (movies_df["success"] == 0).sum() == 386
    )

    validate(
        "Ten genre categories are available",
        genre_df["genre"].nunique() == 10
    )


    # ======================================
    # SECTION 4: FILTER VALIDATION
    # ======================================

    print("\n--- FILTER VALIDATION ---\n")

    validate(
        "Romance filter returns 220 movies",
        len(
            genre_df[
                genre_df["genre"] == "Romance"
            ]
        ) == 220
    )

    validate(
        "Action filter returns 192 movies",
        len(
            genre_df[
                genre_df["genre"] == "Action"
            ]
        ) == 192
    )

    validate(
        "Unknown filter returns 181 movies",
        len(
            genre_df[
                genre_df["genre"] == "Unknown"
            ]
        ) == 181
    )

    validate(
        "Minimum rating 10 returns empty dataset",
        genre_df[
            genre_df["vote_average"] >= 10
        ].empty
    )

    validate(
        "Overall success rate equals 80.70%",
        np.isclose(
            movies_df["success"].mean(),
            0.807
        )
    )


    # ======================================
    # SECTION 5: STATISTICAL VALIDATION
    # ======================================

    print("\n--- STATISTICAL VALIDATION ---\n")

    validate(
        "Three statistical test results available",
        len(statistical_results) == 3
    )

    validate(
        "Exactly one test is nominally significant",
        (
            statistical_results["P_Value"] < 0.05
        ).sum() == 1
    )

    validate(
        "All p-values are between zero and one",
        statistical_results["P_Value"]
        .between(0, 1).all()
    )


    # ======================================
    # SECTION 6: MODEL VALIDATION
    # ======================================

    print("\n--- MODEL VALIDATION ---\n")

    validate(
        "Model accepts five original features",
        len(metadata["feature_columns"]) == 5
    )

    validate(
        "Revenue excluded from model features",
        "revenue" not in metadata["feature_columns"]
    )

    validate(
        "Title excluded from model features",
        "title" not in metadata["feature_columns"]
    )

    validate(
        "Target excluded from model features",
        "success" not in metadata["feature_columns"]
    )

    validate(
        "Model classes are zero and one",
        set(model.classes_) == {0, 1}
    )

    validate(
        "Testing dataset contains 400 predictions",
        len(predictions) == 400
    )

    validate(
        "Saved model accuracy equals 80.75%",
        np.isclose(
            metadata["test_metrics"]["Accuracy"],
            0.8075
        )
    )

    validate(
        "Saved model balanced accuracy is correct",
        np.isclose(
            metadata["test_metrics"]["Balanced_Accuracy"],
            0.5049455189
        )
    )

    validate(
        "Feature importance sums to one",
        np.isclose(
            feature_importance["Importance"].sum(),
            1.0
        )
    )


    # ======================================
    # SECTION 7: PREDICTION VALIDATION
    # ======================================

    print("\n--- PREDICTION VALIDATION ---\n")

    sample_movie = pd.DataFrame({
        "budget": [75000000],
        "popularity": [72.5],
        "runtime": [125],
        "vote_average": [7.8],
        "genre": ["Action"]
    })

    sample_movie = sample_movie[
        metadata["feature_columns"]
    ]

    predicted_class = model.predict(
        sample_movie
    )[0]

    probabilities = model.predict_proba(
        sample_movie
    )[0]

    probability_map = dict(
        zip(model.classes_, probabilities)
    )

    validate(
        "Sample movie predicts Successful",
        predicted_class == 1
    )

    validate(
        "Sample success probability equals 73%",
        np.isclose(
            probability_map[1],
            0.73
        )
    )

    validate(
        "Sample failure probability equals 27%",
        np.isclose(
            probability_map[0],
            0.27
        )
    )

    validate(
        "Prediction probabilities sum to one",
        np.isclose(
            probabilities.sum(),
            1.0
        )
    )

    # Reproduce saved test predictions

    test_features = predictions[
        metadata["feature_columns"]
    ]

    reproduced_predictions = model.predict(
        test_features
    )

    validate(
        "Saved test predictions are reproducible",
        np.array_equal(
            reproduced_predictions,
            predictions["predicted_success"]
        )
    )

    reproduced_probabilities = model.predict_proba(
        test_features
    )

    success_index = list(model.classes_).index(1)

    validate(
        "Saved test probabilities are reproducible",
        np.allclose(
            reproduced_probabilities[:, success_index],
            predictions["success_probability"]
        )
    )

except Exception as error:

    validate(
        f"Data or model validation execution: {error}",
        False
    )


# ==========================================
# SECTION 8: PYTHON SYNTAX VALIDATION
# ==========================================

print("\n--- APPLICATION SYNTAX VALIDATION ---\n")

try:

    source_code = (
        BASE_DIR / "MovieIQ.py"
    ).read_text(encoding="utf-8")

    ast.parse(source_code)

    validate(
        "MovieIQ.py has valid Python syntax",
        True
    )

except Exception as error:

    validate(
        f"Python syntax validation: {error}",
        False
    )


# ==========================================
# SECTION 9: EXPORT VALIDATION REPORT
# ==========================================

validation_df = pd.DataFrame(results)

total_tests = len(validation_df)

passed_tests = (
    validation_df["Status"] == "PASS"
).sum()

failed_tests = (
    validation_df["Status"] == "FAIL"
).sum()

pass_rate = passed_tests / total_tests * 100

VALIDATION_DIR.mkdir(
    parents=True,
    exist_ok=True
)

output_path = (
    VALIDATION_DIR /
    "final_validation_results.csv"
)

validation_df.to_csv(
    output_path,
    index=False
)


# ==========================================
# FINAL VALIDATION SUMMARY
# ==========================================

print("\n" + "=" * 55)
print("MOVIEIQ - FINAL VALIDATION SUMMARY")
print("=" * 55)

print(f"Total Tests  : {total_tests}")
print(f"Passed Tests : {passed_tests}")
print(f"Failed Tests : {failed_tests}")
print(f"Pass Rate    : {pass_rate:.2f}%")

print(f"\nReport saved to:\n{output_path}")

if failed_tests == 0:

    print("\nALL AUTOMATED VALIDATION TESTS PASSED")

else:

    print("\nSOME VALIDATION TESTS FAILED")

    print(
        validation_df[
            validation_df["Status"] == "FAIL"
        ].to_string(index=False)
    )

print("=" * 55)

raise SystemExit(0 if failed_tests == 0 else 1)