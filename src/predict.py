import os
import joblib
import pandas as pd
import numpy as np

# Load feature engineering function dynamically or re-implement for speed
from data_preprocessing import engineer_features

class CreditScoringPredictor:
    def __init__(self, models_dir=None):
        if models_dir is None:
            models_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
        
        self.models_dir = models_dir
        
        # Load preprocessor
        self.preprocessor_path = os.path.join(models_dir, "preprocessor.joblib")
        if os.path.exists(self.preprocessor_path):
            self.preprocessor = joblib.load(self.preprocessor_path)
        else:
            raise FileNotFoundError("Fitted preprocessor not found! Run train.py first.")
            
        # Load metadata
        self.meta_path = os.path.join(models_dir, "feature_metadata.joblib")
        if os.path.exists(self.meta_path):
            self.metadata = joblib.load(self.meta_path)
            self.numeric_cols = self.metadata['numeric_cols']
            self.categorical_cols = self.metadata['categorical_cols']
        else:
            raise FileNotFoundError("Feature metadata not found! Run train.py first.")
            
        # Cache for loaded models
        self.loaded_models = {}

    def get_model(self, model_name):
        """
        Loads and caches the model based on the name:
        'Logistic Regression', 'Decision Tree', or 'Random Forest'.
        """
        if model_name in self.loaded_models:
            return self.loaded_models[model_name]
            
        filename = model_name.lower().replace(" ", "_") + "_model.joblib"
        model_path = os.path.join(self.models_dir, filename)
        
        if os.path.exists(model_path):
            model = joblib.load(model_path)
            self.loaded_models[model_name] = model
            return model
        else:
            raise FileNotFoundError(f"Model file {filename} not found in {self.models_dir}. Run train.py first.")

    def predict_risk(self, raw_input_dict, model_name='Random Forest'):
        """
        Predicts credit risk (default probability) for a single client input.
        Inputs:
            raw_input_dict: dict containing key-value pairs matching dataset columns.
            model_name: Name of model to use for inference.
        Returns:
            dict containing class, default probability, and input review.
        """
        # Convert single raw input dict to DataFrame
        df_input = pd.DataFrame([raw_input_dict])
        
        # Engineer features
        df_engineered = engineer_features(df_input)
        
        # Ensure all columns required by the preprocessor are present
        # Fill any missing expected cols with reasonable defaults
        expected_cols = self.numeric_cols + self.categorical_cols
        for col in expected_cols:
            if col not in df_engineered.columns:
                if col in self.numeric_cols:
                    df_engineered[col] = 0
                else:
                    df_engineered[col] = 'Unknown'
        
        # Preprocess features
        X_processed = self.preprocessor.transform(df_engineered)
        
        # Load and run model
        model = self.get_model(model_name)
        prob = model.predict_proba(X_processed)[0, 1]
        prediction = model.predict(X_processed)[0]
        
        risk_class = "High Risk" if prediction == 1 else "Low Risk"
        
        return {
            'probability_of_default': float(prob),
            'risk_score': round((1 - prob) * 850), # Simulate a credit score: 300 to 850
            'risk_rating': risk_class,
            'features_engineered': df_engineered.to_dict(orient='records')[0]
        }

if __name__ == "__main__":
    # Test script run
    import json
    
    # Sample input representing a high credit score, good payer
    sample_good = {
        'Age': 45,
        'EmploymentLength': 10,
        'AnnualIncome': 85000,
        'HomeOwnership': 'Mortgage',
        'LoanAmount': 15000,
        'LoanPurpose': 'Home Improvement',
        'CreditScore': 720,
        'DebtToIncomeRatio': 0.18,
        'PaymentHistory': 0.98,
        'SavingsBalance': 25000,
        'Dependents': 2,
        'CreditCardUtilization': 0.15
    }
    
    # Sample input representing a poor credit score, high DTI payer
    sample_bad = {
        'Age': 24,
        'EmploymentLength': 1,
        'AnnualIncome': 25000,
        'HomeOwnership': 'Rent',
        'LoanAmount': 18000,
        'LoanPurpose': 'Personal',
        'CreditScore': 520,
        'DebtToIncomeRatio': 0.65,
        'PaymentHistory': 0.75,
        'SavingsBalance': 200,
        'Dependents': 1,
        'CreditCardUtilization': 0.95
    }
    
    try:
        predictor = CreditScoringPredictor()
        
        print("--- Testing Inference Pipeline ---")
        print("\nPredicting for GOOD Profile:")
        res_good = predictor.predict_risk(sample_good, 'Random Forest')
        print(json.dumps(res_good, indent=2))
        
        print("\nPredicting for BAD Profile:")
        res_bad = predictor.predict_risk(sample_bad, 'Random Forest')
        print(json.dumps(res_bad, indent=2))
    except Exception as e:
        print(f"Error testing predictor: {e}")
        print("Note: If models are not built yet, this error is expected. Run generate_dataset.py and train.py first.")
