# ❤️ Heart Failure Prediction using Machine Learning

A machine learning project that compares the performance of multiple classification models for predicting heart failure events using the **Heart Failure Clinical Records Dataset** from Kaggle.

---

## 📌 Project Overview

The objective of this project is to analyze the Heart Failure Clinical Records dataset, perform exploratory data analysis (EDA), visualize important features, and compare the performance of multiple machine learning classification models.

The project includes:

- Data preprocessing
- Exploratory Data Analysis (EDA)
- Data visualization
- Feature scaling
- Model training
- Model evaluation
- Model comparison

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

---

## 🤖 Machine Learning Models

The following classification models were trained and evaluated:

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Support Vector Machine (SVM)
- Random Forest Classifier

---

## 🏆 Best Performing Model

Based on the evaluation conducted in this project, the **Random Forest Classifier** achieved the highest accuracy among the evaluated models.

> *Note: Results may vary slightly depending on the train-test split and random state.*

## 📊 Dataset

**Dataset:** Heart Failure Clinical Records Dataset

Source:
https://www.kaggle.com/datasets/andrewmvd/heart-failure-clinical-data

The dataset contains clinical records of patients with heart failure and is used to predict whether a death event occurs.

---

## 📁 Project Structure

```text
heart-failure-prediction-ml/
│
├── data/
│   └── heart_failure_clinical_records_dataset.csv
│
├── images/
│   ├── age_distribution.png
│   ├── diabetes_distribution.png
│   ├── ...
│
├── src/
│   ├── model_comparison.py
│   └── data_visualization.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 📈 Visualizations

The project generates multiple visualizations automatically, including:

- Distribution of categorical features
- Distribution of numerical features
- Age distribution by death event
- Follow-up time distribution
- Serum Creatinine distribution
- Ejection Fraction distribution

Generated plots are saved inside the **images/** folder.

---

## 📷 Sample Visualizations

### Age Distribution

![Age Distribution](images/age_distribution.png)

### Death Event Distribution

![Death Event Distribution](images/DEATH_EVENT_distribution.png)

### Serum Creatinine Distribution

![Serum Creatinine Distribution](images/serum_creatinine_by_death_event.png)

### Ejection Fraction Distribution

![Ejection Fraction Distribution](images/ejection_fraction_by_death_event.png)

---

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/Suryansh-Samal/heart-failure-prediction-ml.git
```

Move into the project directory:

```bash
cd heart-failure-prediction-ml
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

---

### Download the Dataset

Download the Heart Failure Clinical Records Dataset from Kaggle:

https://www.kaggle.com/datasets/andrewmvd/heart-failure-clinical-data

After downloading, place the file in the following directory:

```text
data/
└── heart_failure_clinical_records_dataset.csv
```

---

## ▶️ Running the Project

Run the visualization script:

```bash
python src/data_visualization.py
```

Run the model comparison script:

```bash
python src/model_comparison.py
```

---

## 📌 Features

- Exploratory Data Analysis (EDA)
- Multiple machine learning models
- Feature scaling
- Classification reports
- Model comparison
- Automatic visualization generation

---

## 🚀 Future Improvements

- Hyperparameter tuning
- Cross-validation
- Additional evaluation metrics
- ROC Curve visualization
- Confusion Matrix visualization

---

## 👨‍💻 Author

**Suryansh**

GitHub: https://github.com/Suryansh-Samal