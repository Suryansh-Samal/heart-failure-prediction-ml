"""
===========================================================
Project     : Heart Failure Prediction - Model Comparison
Description : Compare the performance of multiple machine
              learning classification models on the Heart
              Failure Clinical Records dataset.
Dataset     : Heart Failure Clinical Records (Kaggle)
Author      : Suryansh
===========================================================
"""

# ==========================================================
# Import Required Libraries
# ==========================================================

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

# ==========================================================
# Load Dataset
# ==========================================================

try:

    df = pd.read_csv("data/heart_failure_clinical_records_dataset.csv")

    print("=" * 65)
    print("Heart Failure Clinical Records Dataset Loaded Successfully")
    print("=" * 65)

    # ======================================================
    # Define Features (X) and Target Variable (y)
    # ======================================================

    X = df.drop("DEATH_EVENT", axis=1)
    y = df["DEATH_EVENT"]

    # ======================================================
    # Split Dataset into Training and Testing Sets
    # ======================================================

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    # ======================================================
    # Feature Scaling
    # ======================================================

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # ======================================================
    # Machine Learning Models
    # ======================================================

    models = {

        "Logistic Regression": LogisticRegression(),

        "K-Nearest Neighbors (KNN)": KNeighborsClassifier(),

        "Support Vector Machine (SVM)": SVC(),

        "Random Forest": RandomForestClassifier(
            random_state=42
        )

    }

    # ======================================================
    # Variables to Track the Best Model
    # ======================================================

    best_model = ""
    best_accuracy = 0.0

    # ======================================================
    # Train, Predict and Evaluate Each Model
    # ======================================================

    for model_name, model in models.items():

        print("\n" + "=" * 65)
        print(f"Training Model : {model_name}")
        print("=" * 65)

        # --------------------------------------------------
        # Train the Model
        # --------------------------------------------------

        model.fit(X_train_scaled, y_train)

        # --------------------------------------------------
        # Make Predictions
        # --------------------------------------------------

        predictions = model.predict(X_test_scaled)

        # --------------------------------------------------
        # Compare Actual vs Predicted Values
        # --------------------------------------------------

        comparison_df = pd.DataFrame({

            "Actual_DEATH_EVENT": y_test,

            "Predicted_DEATH_EVENT": predictions

        })

        print("\nFirst 10 Predictions\n")

        print(
            comparison_df
            .head(10)
            .to_string(index=False)
        )

        # --------------------------------------------------
        # Evaluate Model Performance
        # --------------------------------------------------

        accuracy = accuracy_score(
            y_test,
            predictions
        )

        if accuracy > best_accuracy:

            best_accuracy = accuracy
            best_model = model_name

        print(f"\nAccuracy : {accuracy * 100:.2f}%")

        print("\nClassification Report\n")

        print(
            classification_report(
                y_test,
                predictions
            )
        )

    # ======================================================
    # Final Model Comparison Summary
    # ======================================================

    print("\n" + "=" * 65)
    print("FINAL MODEL COMPARISON SUMMARY")
    print("=" * 65)

    print(f"Best Performing Model : {best_model}")
    print(f"Highest Accuracy      : {best_accuracy * 100:.2f}%")

    print("=" * 65)

# ==========================================================
# Exception Handling
# ==========================================================

except FileNotFoundError:

    print(
        "Error: Dataset file "
        "'heart_failure_clinical_records_dataset.csv' "
        "was not found inside the 'data' folder."
    )

except Exception as error:

    print(f"An unexpected error occurred: {error}")