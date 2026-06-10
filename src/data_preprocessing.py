import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

def engineer_features(df):
    """
    Applies feature engineering to the raw credit dataset.
    """
    df_engineered = df.copy()
    
    # 1. Income to Loan Ratio (Leverage)
    df_engineered['IncomeToLoanRatio'] = df_engineered['AnnualIncome'] / df_engineered['LoanAmount']
    
    # 2. Credit Score Categories (FICO scale)
    bins = [300, 580, 670, 740, 800, 851]
    labels = ['Poor', 'Fair', 'Good', 'Very Good', 'Exceptional']
    df_engineered['CreditScoreCategory'] = pd.cut(df_engineered['CreditScore'], bins=bins, labels=labels, right=False)
    # Convert to string to avoid issues with pandas categories in downstream pipelines
    df_engineered['CreditScoreCategory'] = df_engineered['CreditScoreCategory'].astype(str)
    
    # 3. Debt to Income Ratio Tiers
    dti_bins = [0.0, 0.2, 0.4, 1.0]
    dti_labels = ['Low', 'Medium', 'High']
    df_engineered['DebtToIncomeTier'] = pd.cut(df_engineered['DebtToIncomeRatio'], bins=dti_bins, labels=dti_labels, right=False)
    df_engineered['DebtToIncomeTier'] = df_engineered['DebtToIncomeTier'].astype(str)
    
    # 4. High Risk Flag (Heuristic: Poor Credit Score & High Credit Utilization)
    df_engineered['HighRiskFlag'] = ((df_engineered['CreditScore'] < 580) & 
                                     (df_engineered['CreditCardUtilization'] > 0.7)).astype(int)
    
    return df_engineered

def get_preprocessor(numeric_cols, categorical_cols):
    """
    Creates a preprocessor pipeline using ColumnTransformer.
    Scales numerical features and one-hot encodes categorical features.
    """
    numeric_transformer = Pipeline(steps=[
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_cols),
            ('cat', categorical_transformer, categorical_cols)
        ]
    )
    
    return preprocessor

def prepare_data(csv_path, test_size=0.2, random_state=42):
    """
    Loads raw CSV data, performs feature engineering, splits into train/test sets,
    and applies preprocessing. Returns splits and the fitted preprocessor.
    """
    # Load data
    df = pd.read_csv(csv_path)
    
    # Engineer features
    df_feat = engineer_features(df)
    
    # Separate features and target
    X = df_feat.drop(columns=['Risk'])
    y = df_feat['Risk']
    
    # Define column lists
    numeric_cols = [
        'Age', 'EmploymentLength', 'AnnualIncome', 'LoanAmount', 
        'DebtToIncomeRatio', 'PaymentHistory', 'SavingsBalance', 
        'Dependents', 'CreditCardUtilization', 'IncomeToLoanRatio', 'HighRiskFlag'
    ]
    
    categorical_cols = [
        'HomeOwnership', 'LoanPurpose', 'CreditScoreCategory', 'DebtToIncomeTier'
    ]
    
    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # Create and fit preprocessor
    preprocessor = get_preprocessor(numeric_cols, categorical_cols)
    
    # Fit on training data
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    
    # Apply SMOTE to handle class imbalance on training set
    from imblearn.over_sampling import SMOTE
    smote = SMOTE(random_state=random_state)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train_processed, y_train)
    
    # Retrieve engineered feature names for transparency/visualizations
    cat_encoder = preprocessor.named_transformers_['cat'].named_steps['onehot']
    encoded_cat_cols = cat_encoder.get_feature_names_out(categorical_cols).tolist()
    all_features = numeric_cols + encoded_cat_cols
    
    return {
        'X_train_raw': X_train,
        'X_test_raw': X_test,
        'X_train': X_train_resampled,
        'X_test': X_test_processed,
        'y_train': y_train_resampled,
        'y_test': y_test,
        'preprocessor': preprocessor,
        'feature_names': all_features,
        'numeric_cols': numeric_cols,
        'categorical_cols': categorical_cols,
        'X_train_unbalanced': X_train_processed,
        'y_train_unbalanced': y_train
    }

if __name__ == "__main__":
    import os
    # Local verification run
    data_path = os.path.join(os.path.dirname(__file__), "..", "data", "GermanCredit.csv")
    if os.path.exists(data_path):
        print("Data file found. Preprocessing...")
        data_dict = prepare_data(data_path)
        print("Processed Training shape:", data_dict['X_train'].shape)
        print("Processed Testing shape:", data_dict['X_test'].shape)
        print("Engineered Feature names (first 10):", data_dict['feature_names'][:10])
    else:
        print("GermanCredit.csv not found at path. Run generate_dataset.py first.")
