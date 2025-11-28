"""
Script to create a sample dataset for demonstration
"""

import pandas as pd
import numpy as np
import os

# Create sample_data directory if it doesn't exist
os.makedirs('sample_data', exist_ok=True)

# Set random seed for reproducibility
np.random.seed(42)

# Generate data with different distributions
n_samples = 1000
data = {
    'age': np.random.normal(35, 10, n_samples),
    'income': np.random.lognormal(10, 0.5, n_samples),
    'score': np.random.uniform(0, 100, n_samples),
    'height': np.random.normal(170, 15, n_samples),
    'weight': np.random.normal(70, 15, n_samples),
    'category': np.random.choice(['A', 'B', 'C', 'D'], n_samples),
    'rating': np.random.choice([1, 2, 3, 4, 5], n_samples, p=[0.1, 0.2, 0.3, 0.3, 0.1])
}

df = pd.DataFrame(data)

# Introduce missing values (5-10% missing)
missing_indices = np.random.choice(df.index, size=int(n_samples * 0.08), replace=False)
for idx in missing_indices[:int(n_samples * 0.03)]:
    df.loc[idx, 'age'] = np.nan
for idx in missing_indices[int(n_samples * 0.03):int(n_samples * 0.05)]:
    df.loc[idx, 'income'] = np.nan
for idx in missing_indices[int(n_samples * 0.05):int(n_samples * 0.08)]:
    df.loc[idx, 'score'] = np.nan

# Introduce outliers
outlier_indices = np.random.choice(df.index, size=int(n_samples * 0.05), replace=False)
for idx in outlier_indices:
    if np.random.random() > 0.5:
        df.loc[idx, 'income'] = df.loc[idx, 'income'] * 5  # Extreme high income
    else:
        df.loc[idx, 'age'] = np.random.choice([150, 200, -10])  # Impossible ages

# Calculate BMI
df['bmi'] = df['weight'] / ((df['height'] / 100) ** 2)

# Save to CSV
df.to_csv('sample_data/sample_dataset.csv', index=False)
print(f"Sample dataset created successfully with {len(df)} rows and {len(df.columns)} columns!")
print(f"Saved to: sample_data/sample_dataset.csv")

