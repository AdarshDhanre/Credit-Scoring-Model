import os
import joblib
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
)
from data_preprocessing import prepare_data

def train_and_tune_logistic_regression(X_train, y_train):
    """
    Trains a Logistic Regression model with optimal hyperparameters.
    """
    print("Training Logistic Regression...")
    lr = LogisticRegression(C=1.0, penalty='l2', solver='liblinear', random_state=42, max_iter=1000)
    lr.fit(X_train, y_train)
    return lr

def train_and_tune_decision_tree(X_train, y_train):
    """
    Trains a Decision Tree classifier.
    """
    print("Training Decision Tree...")
    dt = DecisionTreeClassifier(max_depth=5, min_samples_split=5, random_state=42)
    dt.fit(X_train, y_train)
    return dt

def train_and_tune_random_forest(X_train, y_train):
    """
    Trains a Random Forest classifier.
    """
    print("Training Random Forest...")
    rf = RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_split=5, random_state=42)
    rf.fit(X_train, y_train)
    return rf

def train_and_tune_xgboost(X_train, y_train):
    """
    Trains an XGBoost classifier.
    """
    from xgboost import XGBClassifier
    print("Training XGBoost Classifier...")
    xgb = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.05, random_state=42, eval_metric='logloss')
    xgb.fit(X_train, y_train)
    return xgb

def evaluate_model(model, X_test, y_test):
    """
    Evaluates a model and returns a dictionary of performance metrics.
    """
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'roc_auc': roc_auc,
        'confusion_matrix': {'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)}
    }

def main():
    # Define directories
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    csv_path = os.path.join(base_dir, "data", "GermanCredit.csv")
    models_dir = os.path.join(base_dir, "models")
    os.makedirs(models_dir, exist_ok=True)
    
    # 1. Prepare data
    print("Preparing and preprocessing dataset...")
    data_dict = prepare_data(csv_path)
    X_train = data_dict['X_train']
    X_test = data_dict['X_test']
    y_train = data_dict['y_train']
    y_test = data_dict['y_test']
    preprocessor = data_dict['preprocessor']
    feature_names = data_dict['feature_names']
    
    # 2. Save preprocessor
    preprocessor_path = os.path.join(models_dir, "preprocessor.joblib")
    joblib.dump(preprocessor, preprocessor_path)
    print(f"Preprocessor saved to: {preprocessor_path}")
    
    # Save feature names and column metadata for reconstruction
    meta_path = os.path.join(models_dir, "feature_metadata.joblib")
    joblib.dump({
        'feature_names': feature_names,
        'numeric_cols': data_dict['numeric_cols'],
        'categorical_cols': data_dict['categorical_cols']
    }, meta_path)
    print(f"Metadata saved to: {meta_path}")

    # 3. Train Models
    models = {}
    models['Logistic Regression'] = train_and_tune_logistic_regression(X_train, y_train)
    models['Decision Tree'] = train_and_tune_decision_tree(X_train, y_train)
    models['Random Forest'] = train_and_tune_random_forest(X_train, y_train)
    models['XGBoost'] = train_and_tune_xgboost(X_train, y_train)
    
    # 4. Evaluate Models
    results = {}
    for name, model in models.items():
        results[name] = evaluate_model(model, X_test, y_test)
        
        # Save model
        filename = name.lower().replace(" ", "_") + "_model.joblib"
        model_path = os.path.join(models_dir, filename)
        joblib.dump(model, model_path)
        print(f"{name} model saved to: {model_path}")
        
    # 5. Display Comparison Table
    df_results = pd.DataFrame(results).T
    print("\n--- Model Performance Comparison (Test Set) ---")
    print(df_results[['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']].to_string())
    
    # Save results to model folder for dashboard access
    results_path = os.path.join(models_dir, "model_comparison_results.joblib")
    joblib.dump(results, results_path)
    print(f"\nModel evaluation metrics saved to: {results_path}")

if __name__ == "__main__":
    main()
