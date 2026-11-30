"""
Generate Synthetic Customer Churn Dataset

Churn = 1 -> Customer likely to leave
Churn = 0 -> Customer likely to stay
"""

import pandas as pd
import numpy as np
import os

# Set a seed so that random values remain the same on every run
# Useful for testing, debugging, and reproducibility
np.random.seed(42)

# Generate 1000 samples
n_samples = 1000

data = {

    # Unique customer IDs from 1 to 1000
    'customer_id': range(1, n_samples + 1),

    # Random age between 18 and 69
    'age': np.random.randint(18, 70, n_samples),

    # Months customer has stayed with company
    # Lower tenure = higher chance of churn
    'tenure_months': np.random.randint(1, 72, n_samples),

    # Monthly bill amount
    # Higher bill = higher chance of churn
    'monthly_charges': np.random.uniform(20, 120, n_samples),

    # Total amount spent by customer
    'total_charges': np.random.uniform(100, 8000, n_samples),

    # Number of customer support calls
    # More complaints/calls = higher chance of churn
    'num_support_calls': np.random.randint(0, 10, n_samples)
}

# ------------------------------------------------------------------
# Calculate churn score
#
# We normalize each feature so its value falls roughly between 0 and 1.
#
# Weighting:
#------------
# Monthly Charges    -> 30% influence
# Support Calls      -> 40% influence
# Tenure             -> 30% influence
# ------------------------------------------------------------------

# Higher charges + more support calls + lower tenure = higher churn risk
churn_score = (
    (data['monthly_charges'] / 120) * 0.30
    + (data['num_support_calls'] / 10) * 0.40
    + (1 - data['tenure_months'] / 72) * 0.30
)

# Deterministic churn assignment
data['churn'] = (churn_score > 0.50).astype(int)

# Create DataFrame
df = pd.DataFrame(data)

# Basic validation
if df.empty:
    raise ValueError("Generated DataFrame is empty")

if not set(df['churn'].unique()).issubset({0, 1}):
    raise ValueError("Invalid values found in churn column")

# Create output directory if it does not exist
output_dir = "data"
os.makedirs(output_dir, exist_ok=True)

output_file = os.path.join(output_dir, "churn_data.csv")

# Save dataset
df.to_csv(output_file, index=False)
print(f"Generated {len(df)} samples")
print(f"Churn rate: {df['churn'].mean():.2%}")
