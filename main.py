"""
Main Demo Script
Demonstrates the usage of Data Cleaning and Visualization Suite
"""

import pandas as pd
import numpy as np
from data_cleaner import DataCleaner
from visualizer import DataVisualizer
import warnings
warnings.filterwarnings('ignore')


def create_sample_dataset(n_samples=1000):
    """
    Create a sample dataset with various data quality issues for demonstration.
    
    Parameters:
    -----------
    n_samples : int, default=1000
        Number of samples to generate
        
    Returns:
    --------
    pandas.DataFrame
        Sample dataset with missing values, outliers, and various distributions
    """
    np.random.seed(42)
    
    # Generate data with different distributions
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
            df.loc[idx, 'income'] *= 5  # Extreme high income
        else:
            df.loc[idx, 'age'] = np.random.choice([150, 200, -10])  # Impossible ages
    
    # Calculate BMI
    df['bmi'] = df['weight'] / ((df['height'] / 100) ** 2)
    
    return df


def main():
    """
    Main function to demonstrate data cleaning and visualization capabilities.
    """
    print("=" * 80)
    print("Data Cleaning and Visualization Suite - Demo")
    print("=" * 80)
    print()
    
    # Step 1: Create or load sample dataset
    print("Step 1: Creating sample dataset...")
    df = create_sample_dataset(n_samples=1000)
    print(f"Dataset created with shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print()
    
    # Step 2: Initial visualization
    print("Step 2: Initial data visualization...")
    print("-" * 80)
    visualizer_original = DataVisualizer(df, output_dir='output')
    
    # Show initial statistics
    print("\nInitial Dataset Statistics:")
    print(df.describe())
    print(f"\nMissing values:\n{df.isnull().sum()}")
    
    # Create initial visualizations
    print("\nGenerating initial visualizations...")
    visualizer_original.plot_histograms(save=True, filename='01_original_histograms.png')
    visualizer_original.plot_kde(save=True, filename='02_original_kde.png')
    visualizer_original.plot_correlation_heatmap(save=True, filename='03_original_correlation.png')
    visualizer_original.plot_boxplots(save=True, filename='04_original_boxplots.png')
    visualizer_original.plot_missing_data(save=True, filename='05_missing_data.png')
    print()
    
    # Step 3: Data Cleaning
    print("Step 3: Data Cleaning Operations...")
    print("-" * 80)
    cleaner = DataCleaner(df)
    
    # 3.1 Handle missing data
    print("\n3.1 Handling missing data (using mean imputation for numerical columns)...")
    df_cleaned = cleaner.handle_missing_data(strategy='mean', columns=['age', 'income', 'score'])
    cleaner.df = df_cleaned
    print(f"Missing values after imputation:\n{df_cleaned.isnull().sum()}")
    
    # 3.2 Detect outliers
    print("\n3.2 Detecting outliers (IQR method)...")
    outliers = cleaner.detect_outliers(method='iqr', columns=['age', 'income', 'height', 'weight'])
    for col, indices in outliers.items():
        print(f"  {col}: {len(indices)} outliers found")
    
    # 3.3 Handle outliers
    print("\n3.3 Handling outliers (capping method)...")
    df_cleaned = cleaner.handle_outliers(method='iqr', treatment='cap', 
                                         columns=['age', 'income', 'height', 'weight'])
    cleaner.df = df_cleaned
    print("Outliers capped at 1st and 99th percentiles")
    
    # 3.4 Normalize data
    print("\n3.4 Normalizing data (Min-Max scaling)...")
    df_normalized = cleaner.normalize_data(method='min_max', 
                                          columns=['age', 'income', 'score', 'height', 'weight', 'bmi'])
    cleaner.df = df_normalized
    
    # 3.5 Encode categorical variables
    print("\n3.5 Encoding categorical variables (one-hot encoding)...")
    df_final = cleaner.encode_categorical(method='onehot', columns=['category', 'rating'])
    cleaner.df = df_final
    
    print("\nCleaning Summary:")
    summary = cleaner.get_summary()
    for key, value in summary.items():
        print(f"  {key}: {value}")
    print()
    
    # Step 4: Visualize cleaned data
    print("Step 4: Visualizing cleaned data...")
    print("-" * 80)
    visualizer_cleaned = DataVisualizer(df_final, output_dir='output')
    
    # Get numerical columns for comparison (before encoding)
    numerical_cols = ['age', 'income', 'score', 'height', 'weight', 'bmi']
    
    # Create cleaned data visualizations
    print("\nGenerating cleaned data visualizations...")
    visualizer_cleaned.plot_histograms(columns=[col for col in numerical_cols if col in df_final.columns],
                                      save=True, filename='06_cleaned_histograms.png')
    visualizer_cleaned.plot_kde(columns=[col for col in numerical_cols if col in df_final.columns],
                               save=True, filename='07_cleaned_kde.png')
    visualizer_cleaned.plot_correlation_heatmap(save=True, filename='08_cleaned_correlation.png')
    visualizer_cleaned.plot_boxplots(columns=[col for col in numerical_cols if col in df_final.columns],
                                    save=True, filename='09_cleaned_boxplots.png')
    print()
    
    # Step 5: Before/After Comparison
    print("Step 5: Before/After Comparison...")
    print("-" * 80)
    
    # Reset cleaner to get original data
    cleaner.reset()
    
    # Compare specific columns
    comparison_cols = ['age', 'income', 'bmi']
    for col in comparison_cols:
        if col in df.columns and col in df_final.columns:
            print(f"\nComparing {col}...")
            visualizer_original.plot_before_after(
                df, df_final, col, 
                save=True, 
                filename=f'10_before_after_{col}.png'
            )
    
    # Step 6: Final Statistics
    print("\n" + "=" * 80)
    print("Final Dataset Statistics:")
    print("=" * 80)
    print(f"\nOriginal shape: {df.shape}")
    print(f"Final shape: {df_final.shape}")
    print(f"\nOriginal missing values: {df.isnull().sum().sum()}")
    print(f"Final missing values: {df_final.isnull().sum().sum()}")
    print(f"\nOriginal columns: {len(df.columns)}")
    print(f"Final columns: {len(df_final.columns)}")
    
    print("\n" + "=" * 80)
    print("Demo completed successfully!")
    print("=" * 80)
    print("\nAll visualizations have been saved to the 'output' directory.")
    print("You can now review the generated plots to see the impact of data cleaning.")


if __name__ == "__main__":
    main()

