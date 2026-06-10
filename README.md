# RiskShield AI: Credit Scoring Model & Dashboard

An enterprise-grade Credit Risk Profiling & Intelligence Platform developed using machine learning classification algorithms. This project generates realistic credit financial histories, engineers domain-specific features, trains and optimizes classifiers (Logistic Regression, Decision Trees, and Random Forests), and provides an interactive web dashboard for real-time risk assessment, underwriting analysis, and model performance benchmarking.

## 📁 Project Structure

```
project1/
├── .streamlit/
│   └── config.toml           # Streamlit aesthetic theme & server configs
├── data/
│   ├── generate_dataset.py   # Synthetic credit data simulator (1,500 rows)
│   └── GermanCredit.csv       # Generated dataset
├── notebooks/
│   └── credit_scoring.ipynb  # Jupyter Notebook detailing the full ML lifecycle
├── src/
│   ├── data_preprocessing.py  # Data cleansing, feature engineering, scaling/encoding
│   ├── train.py               # Model training, hyperparameter tuning & evaluation
│   └── predict.py             # Inference pipeline wrapper
├── models/
│   ├── preprocessor.joblib    # Fitted data scaler & encoder pipeline
│   ├── feature_metadata.joblib # Feature names & numeric/categorical column listings
│   ├── logistic_regression_model.joblib # Saved Logistic Regression classifier
│   ├── decision_tree_model.joblib       # Saved Decision Tree classifier
│   └── random_forest_model.joblib       # Saved Random Forest classifier
├── app.py                     # Premium Streamlit web application dashboard
└── requirements.txt           # Required Python packages
```

---

## 🛠️ Setup & Installation

### 1. Install Dependencies
Make sure you have Python 3.8+ installed (tested on Python 3.13). Navigate to the `project1/` directory and run:

```bash
pip install -r requirements.txt
```

### 2. Generate Dataset & Train Models
To generate the synthetic dataset and train the classification models, run:

```bash
# Generate the realistic credit dataset (GermanCredit.csv)
python data/generate_dataset.py

# Train Logistic Regression, Decision Tree, and Random Forest models
python src/train.py
```

*Note: The models, preprocessor pipelines, and evaluation metrics will be exported into the `models/` directory.*

### 3. Launch the Streamlit Dashboard
To run the interactive visual analytics and prediction web dashboard:

```bash
streamlit run app.py
```

Once running, navigate to `http://localhost:8501` in your browser.

---

## 💳 Core Features

### 1. Interactive Credit Risk Predictor
- Allows underwriters to input applicant parameters (Age, Income, Credit Score, DTI, Credit Card Utilization, Savings Balance, Employment Length, Loan Amount, Purpose, etc.).
- Performs real-time inference on the selected model and outputs a **Probability of Default (%)** and an **Internal Credit Risk Score (out of 850)**.
- Renders glowing indicator gauge charts (glowing green/red based on approval status) and provides strategic underwriting recommendations (e.g. DTI alerts, cash reserve ratios, employment tenure guidelines).

### 2. Model Performance Benchmarks
- Compares accuracy, precision, recall, F1-score, and ROC-AUC of all three algorithms side-by-side using interactive Plotly group bar charts.
- Computes and renders interactive ROC Curves and Confusion Matrices.
- Displays the feature importance ranking of the Random Forest Classifier.

### 3. Interactive Data Explorer
- Features a spreadsheet-style tabular inspector.
- Renders interactive histograms for variables like Credit Score, Income, and DTI, overlayed with risk classification.
- Dynamic scatter plots for relationship inspections.
# Credit-Scoring-Model
