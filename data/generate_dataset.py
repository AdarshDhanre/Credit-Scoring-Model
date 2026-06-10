import os
import numpy as np
import pandas as pd

def generate_credit_data(num_samples=1500, random_seed=42):
    """
    Generates a realistic synthetic credit scoring dataset.
    """
    np.random.seed(random_seed)
    
    # 1. Age (skewed distribution between 18 and 75)
    age = np.random.normal(loc=38, scale=12, size=num_samples).astype(int)
    age = np.clip(age, 18, 75)
    
    # 2. Employment Length (correlated with age)
    # Younger people can't have 30 years of employment
    max_emp_len = np.maximum(0, age - 18)
    employment_length = np.random.exponential(scale=6, size=num_samples)
    employment_length = np.minimum(employment_length, max_emp_len).astype(int)
    
    # 3. Annual Income (log-normal distribution)
    # Most people earn 30k-80k, some earn much more
    income = np.random.lognormal(mean=10.8, sigma=0.5, size=num_samples).astype(int)
    income = np.clip(income, 12000, 200000)
    
    # 4. Home Ownership (Rent, Mortgage, Own)
    # Renters are generally younger or have lower income
    home_ownership_probs = []
    for inc, a in zip(income, age):
        if inc < 30000 or a < 25:
            probs = [0.7, 0.25, 0.05] # Rent, Mortgage, Own
        elif inc > 100000 or a > 50:
            probs = [0.1, 0.5, 0.4]
        else:
            probs = [0.3, 0.6, 0.1]
        home_ownership_probs.append(probs)
    
    home_ownership_choices = ['Rent', 'Mortgage', 'Own']
    home_ownership = [np.random.choice(home_ownership_choices, p=p) for p in home_ownership_probs]
    
    # 5. Loan Amount (correlated with income, but also contains noise)
    # A loan is usually a fraction of annual income
    loan_amount = (income * np.random.uniform(0.1, 0.45, size=num_samples)).astype(int)
    loan_amount = np.clip(loan_amount, 1000, 60000)
    
    # 6. Loan Purpose
    purposes = ['Debt Consolidation', 'Home Improvement', 'Education', 'Personal', 'Major Purchase', 'Venture']
    purpose_probs = [0.4, 0.2, 0.15, 0.1, 0.1, 0.05]
    loan_purpose = np.random.choice(purposes, size=num_samples, p=purpose_probs)
    
    # 7. Credit Score (FICO range 300 to 850)
    # Centered around 670, with dependency on payment history and DTI
    base_score = np.random.normal(loc=670, scale=70, size=num_samples)
    # Adjust score based on age and income slightly
    score_adj = (income / 10000) * 2.5 + (age - 35) * 0.8
    credit_score = (base_score + score_adj).astype(int)
    credit_score = np.clip(credit_score, 300, 850)
    
    # 8. Debt to Income Ratio (DTI)
    # Ranging between 0.05 and 0.85
    dti = np.random.beta(a=2, b=5, size=num_samples) * 0.8 + 0.05
    # Adjust DTI: lower income tends to have higher DTI
    dti_adj = np.where(income < 40000, 0.15, 0.0)
    dti = np.clip(dti + dti_adj, 0.05, 0.85)
    
    # 9. Payment History (ratio of on-time payments, 0.5 to 1.0)
    # Strongly correlated with FICO score
    payment_history = 0.5 + 0.5 * (1.0 / (1.0 + np.exp(-(credit_score - 580) / 45.0)))
    # Add small noise
    payment_history = np.clip(payment_history + np.random.normal(0, 0.03, size=num_samples), 0.5, 1.0)
    
    # 10. Savings Balance (0 to 120,000, correlated with income)
    savings_balance = (np.random.exponential(scale=1.5, size=num_samples) * (income * 0.2)).astype(int)
    savings_balance = np.clip(savings_balance, 0, 120000)
    
    # 11. Dependents
    dependents = np.random.choice([0, 1, 2, 3, 4, 5], size=num_samples, p=[0.45, 0.25, 0.18, 0.08, 0.03, 0.01])
    
    # 12. Credit Card Utilization (0.0 to 1.0)
    # Higher utilization for people with lower income or low credit score
    util_base = np.random.beta(a=2, b=2, size=num_samples)
    util_adj = np.where(credit_score < 600, 0.2, 0.0) - np.where(savings_balance > 20000, 0.15, 0.0)
    credit_card_utilization = np.clip(util_base + util_adj, 0.0, 1.0)
    
    # 13. Default Label Generation (0 = Low Risk, 1 = Default/High Risk)
    # Probability of default based on log-odds combination of features
    log_odds = (
        -1.5 
        + 4.8 * (dti - 0.35) 
        - 0.018 * (credit_score - 640) 
        - 6.5 * (payment_history - 0.92) 
        - 0.00004 * (savings_balance - 4000)
        + 3.2 * (credit_card_utilization - 0.45)
        - 0.06 * employment_length
        - 0.00001 * income
        + np.where(np.array(home_ownership) == 'Rent', 0.5, 0.0)
        - np.where(np.array(home_ownership) == 'Own', 0.4, 0.0)
        + np.where(loan_purpose == 'Venture', 0.4, 0.0)
        + np.where(loan_purpose == 'Education', 0.2, 0.0)
        + dependents * 0.12
    )
    
    # Sigmoid function to get probability
    prob_default = 1.0 / (1.0 + np.exp(-log_odds))
    
    # Add random noise to make the classification task realistic (some high risk don't default, some low risk do)
    default = np.random.rand(num_samples) < prob_default
    default = default.astype(int)
    
    # Construct DataFrame
    df = pd.DataFrame({
        'Age': age,
        'EmploymentLength': employment_length,
        'AnnualIncome': income,
        'HomeOwnership': home_ownership,
        'LoanAmount': loan_amount,
        'LoanPurpose': loan_purpose,
        'CreditScore': credit_score,
        'DebtToIncomeRatio': dti,
        'PaymentHistory': payment_history,
        'SavingsBalance': savings_balance,
        'Dependents': dependents,
        'CreditCardUtilization': credit_card_utilization,
        'Risk': default # 1 = bad (default), 0 = good
    })
    
    return df

if __name__ == "__main__":
    print("Generating synthetic credit dataset...")
    df = generate_credit_data(num_samples=1500, random_seed=42)
    
    # Create directory if not exists
    os.makedirs(os.path.dirname(__file__), exist_ok=True)
    
    # Save to CSV
    csv_path = os.path.join(os.path.dirname(__file__), "GermanCredit.csv")
    df.to_csv(csv_path, index=False)
    
    print(f"Dataset generated successfully and saved to: {csv_path}")
    print(f"Dataset Shape: {df.shape}")
    print("\nTarget Class ('Risk') Distribution:")
    print(df['Risk'].value_counts(normalize=True))
    print("\nFeature Summary:")
    print(df.describe().T[['mean', 'min', 'max']])
