"""
===========================================================
Project     : Heart Failure Prediction - Data Visualization
Description : Perform Exploratory Data Analysis (EDA) and
              generate visualizations for the Heart Failure
              Clinical Records dataset.
Dataset     : Heart Failure Clinical Records (Kaggle)
Author      : Suryansh
===========================================================
"""

# ==========================================================
# Import Required Libraries
# ==========================================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================================
# Load Dataset
# ==========================================================

try:

    df = pd.read_csv("data/heart_failure_clinical_records_dataset.csv")

    print("=" * 65)
    print("Heart Failure Clinical Records Dataset Loaded Successfully")
    print("=" * 65)

    # ======================================================
    # Display Dataset Information
    # ======================================================

    print("\nFirst 5 Rows\n")
    print(df.head())

    print("\nDataset Information\n")
    df.info()

    print("\nGenerating Visualizations...\n")

    # ======================================================
    # Categorical Feature Distribution
    # ======================================================

    categorical_features = [

        "anaemia",
        "diabetes",
        "high_blood_pressure",
        "sex",
        "smoking",
        "DEATH_EVENT"

    ]

    for feature in categorical_features:

        plt.figure(figsize=(8, 5))

        sns.countplot(
            x=feature,
            data=df
        )

        plt.title(f"Distribution of {feature}")

        if feature == "sex":

            plt.xlabel("Sex (0 = Female, 1 = Male)")

        else:

            plt.xlabel(f"{feature} (0 = No, 1 = Yes)")

        plt.ylabel("Count")

        plt.tight_layout()

        plt.savefig(f"images/{feature}_distribution.png")

        plt.close()

    # ======================================================
    # Numerical Feature Distribution
    # ======================================================

    numerical_features = [

        "age",
        "creatinine_phosphokinase",
        "ejection_fraction",
        "platelets",
        "serum_creatinine",
        "serum_sodium",
        "time"

    ]

    for feature in numerical_features:

        plt.figure(figsize=(8, 5))

        sns.histplot(
            df[feature],
            kde=True
        )

        plt.title(f"Distribution of {feature}")

        plt.xlabel(feature)

        plt.ylabel("Frequency")

        plt.tight_layout()

        plt.savefig(f"images/{feature}_by_death_event.png")

        plt.close()

    # ======================================================
    # KDE Plots by Death Event
    # ======================================================

    kde_features = {

        "age": "Age",

        "time": "Follow-up Period (Days)",

        "serum_creatinine": "Serum Creatinine (mg/dL)",

        "ejection_fraction": "Ejection Fraction (%)"

    }

    for feature, xlabel in kde_features.items():

        plt.figure(figsize=(10, 6))

        sns.kdeplot(

            data=df,

            x=feature,

            hue="DEATH_EVENT",

            fill=True,

            common_norm=False

        )

        plt.title(f"{xlabel} Distribution by Death Event")

        plt.xlabel(xlabel)

        plt.ylabel("Density")

        plt.tight_layout()

        plt.savefig(f"images/{feature}_by_death_event.png")

        plt.close()

    print("=" * 65)
    print("All visualizations have been generated successfully.")
    print("Images saved inside the 'images' folder.")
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