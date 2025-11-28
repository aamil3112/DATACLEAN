# Data Cleaning and Visualization Suite

A comprehensive Python toolkit for data cleaning, preprocessing, and visualization. This project provides scripts for handling missing data, outliers, normalization, transformation, and creating insightful visualizations.

## Features

### Data Cleaning
- **Missing Data Handling**: Multiple strategies for imputation (mean, median, mode, forward fill, backward fill)
- **Outlier Detection & Treatment**: IQR method, Z-score method, and custom percentile-based detection
- **Normalization**: Min-Max scaling, Z-score normalization
- **Data Transformation**: Log transformation, Box-Cox transformation, encoding categorical variables

### Visualizations
- **Histograms**: Distribution analysis for numerical features
- **KDE Plots**: Kernel Density Estimation for smooth distribution curves
- **Correlation Heatmaps**: Visualize relationships between variables
- **Before/After Comparisons**: Visualize the impact of data cleaning

## Project Structure

```
data_cleaning_visualization/
├── README.md
├── requirements.txt
├── data_cleaner.py          # Data cleaning functions
├── visualizer.py            # Visualization functions
├── main.py                  # Example usage and demo
├── sample_data/
│   └── sample_dataset.csv   # Sample dataset for testing
└── output/                  # Generated visualizations
```

## Installation

1. Clone or download this repository
2. Install required packages:
```bash
pip install -r requirements.txt
```

## Usage

### Basic Usage

```python
from data_cleaner import DataCleaner
from visualizer import DataVisualizer
import pandas as pd

# Load your dataset
df = pd.read_csv('your_data.csv')

# Initialize cleaner and visualizer
cleaner = DataCleaner(df)
visualizer = DataVisualizer(df)

# Visualize original data
visualizer.plot_histograms()
visualizer.plot_kde()
visualizer.plot_correlation_heatmap()

# Clean the data
df_cleaned = cleaner.handle_missing_data(strategy='mean')
df_cleaned = cleaner.handle_outliers(method='iqr')
df_cleaned = cleaner.normalize_data(method='min_max')

# Visualize cleaned data
visualizer_cleaned = DataVisualizer(df_cleaned)
visualizer_cleaned.plot_histograms()
visualizer_cleaned.plot_correlation_heatmap()
```

### Run Example

```bash
python main.py
```

This will run a complete demo with a sample dataset, showing all cleaning operations and visualizations.

## Modules

### DataCleaner (`data_cleaner.py`)
- `handle_missing_data()`: Handle missing values
- `handle_outliers()`: Detect and treat outliers
- `normalize_data()`: Normalize numerical features
- `transform_data()`: Apply transformations

### DataVisualizer (`visualizer.py`)
- `plot_histograms()`: Create histograms for all numerical columns
- `plot_kde()`: Create KDE plots
- `plot_correlation_heatmap()`: Generate correlation heatmap
- `plot_before_after()`: Compare distributions before and after cleaning

## Requirements

- Python 3.7+
- pandas
- numpy
- matplotlib
- seaborn
- scipy

## License

This is a self-project for educational purposes.

