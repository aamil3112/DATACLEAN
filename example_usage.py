"""
Simple Example Usage
Quick start guide for using the Data Cleaning and Visualization Suite
"""

import pandas as pd
from data_cleaner import DataCleaner
from visualizer import DataVisualizer

# Example 1: Load your own dataset
# df = pd.read_csv('your_data.csv')

# Example 2: Use the sample dataset
df = pd.read_csv('sample_data/sample_dataset.csv')

print("=" * 60)
print("Example 1: Basic Data Cleaning")
print("=" * 60)

# Initialize the cleaner
cleaner = DataCleaner(df)

# Check initial state
print("\nInitial missing values:")
print(df.isnull().sum())

# Handle missing data
df_cleaned = cleaner.handle_missing_data(strategy='mean')
print("\nAfter handling missing data:")
print(df_cleaned.isnull().sum())

# Handle outliers
df_cleaned = cleaner.handle_outliers(method='iqr', treatment='cap')
print("\nOutliers handled using IQR method with capping")

# Normalize data
df_normalized = cleaner.normalize_data(method='min_max')
print("\nData normalized using Min-Max scaling")

print("\n" + "=" * 60)
print("Example 2: Basic Visualizations")
print("=" * 60)

# Initialize visualizer
visualizer = DataVisualizer(df, output_dir='output')

# Create visualizations
print("\nGenerating histograms...")
visualizer.plot_histograms(save=True, filename='example_histograms.png')

print("\nGenerating KDE plots...")
visualizer.plot_kde(save=True, filename='example_kde.png')

print("\nGenerating correlation heatmap...")
visualizer.plot_correlation_heatmap(save=True, filename='example_correlation.png')

print("\n" + "=" * 60)
print("Example 3: Complete Workflow")
print("=" * 60)

# Complete workflow: Clean and visualize
cleaner = DataCleaner(df)

# Step 1: Handle missing data
df_step1 = cleaner.handle_missing_data(strategy='median')
cleaner.df = df_step1

# Step 2: Handle outliers
df_step2 = cleaner.handle_outliers(method='zscore', treatment='cap', threshold=3)
cleaner.df = df_step2

# Step 3: Normalize
df_final = cleaner.normalize_data(method='zscore')
cleaner.df = df_final

# Visualize final result
visualizer_final = DataVisualizer(df_final, output_dir='output')
visualizer_final.plot_histograms(save=True, filename='final_histograms.png')
visualizer_final.plot_correlation_heatmap(save=True, filename='final_correlation.png')

print("\nComplete workflow finished!")
print("Check the 'output' directory for generated visualizations.")

