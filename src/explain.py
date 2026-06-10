import os
import joblib
import pandas as pd
import numpy as np
import shap

class CreditExplainer:
    def __init__(self, models_dir=None):
        if models_dir is None:
            models_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
        
        self.models_dir = models_dir
        
        # Load preprocessor
        self.preprocessor_path = os.path.join(models_dir, "preprocessor.joblib")
        self.preprocessor = joblib.load(self.preprocessor_path)
        
        # Load metadata
        self.meta_path = os.path.join(models_dir, "feature_metadata.joblib")
        self.metadata = joblib.load(self.meta_path)
        self.feature_names = self.metadata['feature_names']
        
        # Cache for explainers
        self.explainers = {}
        
        # Load sample training data to use as background for explainers if needed
        # We can load the training data and preprocess it
        self.csv_path = os.path.join(os.path.dirname(models_dir), "data", "GermanCredit.csv")
        self.background_data = None
        if os.path.exists(self.csv_path):
            from data_preprocessing import prepare_data
            data_dict = prepare_data(self.csv_path)
            # Use a sample of 100 rows as background references for general explainers
            self.background_data = data_dict['X_train'][:100]

    def _get_explainer(self, model_name, model):
        """
        Retrieves or initializes a SHAP explainer for a given model.
        """
        if model_name in self.explainers:
            return self.explainers[model_name]
        
        # Initialize explainer based on model type
        if model_name == 'Logistic Regression':
            # Linear explainer using background data
            explainer = shap.Explainer(model, self.background_data)
        elif model_name in ['Random Forest', 'Decision Tree', 'XGBoost']:
            # Tree explainer (fast and exact)
            explainer = shap.TreeExplainer(model)
        else:
            explainer = shap.Explainer(model, self.background_data)
            
        self.explainers[model_name] = explainer
        return explainer

    def explain_prediction(self, raw_input_dict, model_name, model):
        """
        Computes SHAP values for a single client prediction.
        Returns a DataFrame sorted by feature impact.
        """
        # Preprocess the single input row
        from data_preprocessing import engineer_features
        df_input = pd.DataFrame([raw_input_dict])
        df_engineered = engineer_features(df_input)
        
        # Transform using preprocessor
        X_processed = self.preprocessor.transform(df_engineered)
        
        # Get Explainer
        explainer = self._get_explainer(model_name, model)
        
        # Calculate SHAP values
        if model_name == 'Logistic Regression':
            # For linear models
            shap_values_obj = explainer(X_processed)
            shap_values = shap_values_obj.values[0]
            base_value = float(shap_values_obj.base_values[0])
        else:
            # For tree models, TreeExplainer.shap_values returns list [class0, class1] or array
            shap_values_output = explainer.shap_values(X_processed)
            # Handle classification output format (binary)
            if isinstance(shap_values_output, list):
                # Class 1 is default risk (bad)
                shap_values = shap_values_output[1][0]
            elif len(shap_values_output.shape) == 3:
                # Shape is (samples, features, classes)
                shap_values = shap_values_output[0, :, 1]
            else:
                # Array of shape (samples, features) (e.g. regression style or some scikit-learn tree configs)
                shap_values = shap_values_output[0]
                
            base_value = float(explainer.expected_value[1] if isinstance(explainer.expected_value, (list, np.ndarray)) else explainer.expected_value)
            
        # Compile SHAP values with feature names and clean them up
        explanations = []
        for name, val in zip(self.feature_names, shap_values):
            # Clean up feature name formatting
            clean_name = name
            if name.startswith('num__'):
                clean_name = name.replace('num__', '')
            elif name.startswith('cat__'):
                clean_name = name.replace('cat__', '')
            
            # Highlight categorical levels cleanly
            # E.g. "HomeOwnership_Rent" -> "Home Ownership: Rent"
            clean_name = clean_name.replace('_', ': ').replace(':', ':')
            
            # Map raw feature value if possible
            raw_val = None
            orig_col = clean_name.split(':')[0].strip()
            if orig_col in df_engineered.columns:
                raw_val = df_engineered[orig_col].values[0]
                
            explanations.append({
                'Feature': clean_name,
                'SHAP Value': float(val),
                'Impact': abs(val),
                'Direction': 'Increase Risk' if val > 0 else 'Reduce Risk',
                'Raw Value': raw_val
            })
            
        df_expl = pd.DataFrame(explanations)
        # Sort by absolute impact
        df_expl = df_expl.sort_values(by='Impact', ascending=False).reset_index(drop=True)
        
        return df_expl, base_value

if __name__ == "__main__":
    # Test script run
    from predict import CreditScoringPredictor
    
    predictor = CreditScoringPredictor()
    explainer = CreditExplainer()
    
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
    
    model = predictor.get_model('Random Forest')
    df_expl, base_val = explainer.explain_prediction(sample_bad, 'Random Forest', model)
    print("\n--- SHAP Explanations for BAD Profile (Top 5 Factors) ---")
    print(df_expl.head(5).to_string())
