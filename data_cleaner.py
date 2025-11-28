"""
Data Cleaning Module
Handles missing data, outliers, normalization, and transformation
"""

import pandas as pd
import numpy as np
from scipy import stats
from scipy.stats import boxcox
import warnings
warnings.filterwarnings('ignore')


class DataCleaner:
    """
    A comprehensive data cleaning class for handling various data quality issues.
    """
    
    def __init__(self, df):
        """
        Initialize the DataCleaner with a dataframe.
        
        Parameters:
        -----------
        df : pandas.DataFrame
            The dataframe to clean
        """
        self.df = df.copy()
        self.original_df = df.copy()
        
    def get_info(self):
        """Print basic information about the dataset."""
        print("Dataset Shape:", self.df.shape)
        print("\nMissing Values:")
        print(self.df.isnull().sum())
        print("\nData Types:")
        print(self.df.dtypes)
        return self.df.info()
    
    def handle_missing_data(self, strategy='mean', columns=None, inplace=False):
        """
        Handle missing data using various strategies.
        
        Parameters:
        -----------
        strategy : str, default='mean'
            Strategy to use: 'mean', 'median', 'mode', 'ffill', 'bfill', 'drop'
        columns : list, optional
            Specific columns to handle. If None, handles all columns
        inplace : bool, default=False
            Whether to modify the dataframe in place
            
        Returns:
        --------
        pandas.DataFrame
            Cleaned dataframe
        """
        df = self.df if inplace else self.df.copy()
        
        if columns is None:
            columns = df.columns
        
        for col in columns:
            if df[col].isnull().sum() > 0:
                if strategy == 'mean':
                    if df[col].dtype in ['int64', 'float64']:
                        df[col].fillna(df[col].mean(), inplace=True)
                elif strategy == 'median':
                    if df[col].dtype in ['int64', 'float64']:
                        df[col].fillna(df[col].median(), inplace=True)
                elif strategy == 'mode':
                    mode_value = df[col].mode()
                    if len(mode_value) > 0:
                        df[col].fillna(mode_value[0], inplace=True)
                elif strategy == 'ffill':
                    df[col].fillna(method='ffill', inplace=True)
                elif strategy == 'bfill':
                    df[col].fillna(method='bfill', inplace=True)
                elif strategy == 'drop':
                    df.dropna(subset=[col], inplace=True)
                else:
                    raise ValueError(f"Unknown strategy: {strategy}")
        
        if not inplace:
            return df
        return self.df
    
    def detect_outliers(self, method='iqr', columns=None, threshold=3):
        """
        Detect outliers in the dataset.
        
        Parameters:
        -----------
        method : str, default='iqr'
            Method to use: 'iqr', 'zscore', 'percentile'
        columns : list, optional
            Specific columns to check. If None, checks all numerical columns
        threshold : float, default=3
            Threshold for z-score method
            
        Returns:
        --------
        dict
            Dictionary with column names as keys and outlier indices as values
        """
        if columns is None:
            columns = self.df.select_dtypes(include=[np.number]).columns
        
        outliers = {}
        
        for col in columns:
            if method == 'iqr':
                Q1 = self.df[col].quantile(0.25)
                Q3 = self.df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                outlier_indices = self.df[(self.df[col] < lower_bound) | 
                                         (self.df[col] > upper_bound)].index.tolist()
                
            elif method == 'zscore':
                z_scores = np.abs(stats.zscore(self.df[col]))
                outlier_indices = self.df[z_scores > threshold].index.tolist()
                
            elif method == 'percentile':
                lower_bound = self.df[col].quantile(0.01)
                upper_bound = self.df[col].quantile(0.99)
                outlier_indices = self.df[(self.df[col] < lower_bound) | 
                                         (self.df[col] > upper_bound)].index.tolist()
            else:
                raise ValueError(f"Unknown method: {method}")
            
            if outlier_indices:
                outliers[col] = outlier_indices
        
        return outliers
    
    def handle_outliers(self, method='iqr', treatment='cap', columns=None, 
                       threshold=3, inplace=False):
        """
        Handle outliers using various methods and treatments.
        
        Parameters:
        -----------
        method : str, default='iqr'
            Detection method: 'iqr', 'zscore', 'percentile'
        treatment : str, default='cap'
            Treatment method: 'cap', 'remove', 'transform'
        columns : list, optional
            Specific columns to handle. If None, handles all numerical columns
        threshold : float, default=3
            Threshold for z-score method
        inplace : bool, default=False
            Whether to modify the dataframe in place
            
        Returns:
        --------
        pandas.DataFrame
            Cleaned dataframe
        """
        df = self.df if inplace else self.df.copy()
        
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns
        
        outliers_dict = self.detect_outliers(method=method, columns=columns, 
                                            threshold=threshold)
        
        for col in columns:
            if col in outliers_dict:
                if treatment == 'cap':
                    # Cap outliers at percentiles
                    lower_bound = df[col].quantile(0.01)
                    upper_bound = df[col].quantile(0.99)
                    df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)
                    
                elif treatment == 'remove':
                    # Remove rows with outliers
                    df = df.drop(outliers_dict[col])
                    
                elif treatment == 'transform':
                    # Apply log transformation (only for positive values)
                    if (df[col] > 0).all():
                        df[col] = np.log1p(df[col])
        
        if not inplace:
            return df
        return self.df
    
    def normalize_data(self, method='min_max', columns=None, inplace=False):
        """
        Normalize numerical data.
        
        Parameters:
        -----------
        method : str, default='min_max'
            Normalization method: 'min_max', 'zscore'
        columns : list, optional
            Specific columns to normalize. If None, normalizes all numerical columns
        inplace : bool, default=False
            Whether to modify the dataframe in place
            
        Returns:
        --------
        pandas.DataFrame
            Normalized dataframe
        """
        df = self.df if inplace else self.df.copy()
        
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns
        
        for col in columns:
            if method == 'min_max':
                min_val = df[col].min()
                max_val = df[col].max()
                if max_val != min_val:
                    df[col] = (df[col] - min_val) / (max_val - min_val)
                    
            elif method == 'zscore':
                mean_val = df[col].mean()
                std_val = df[col].std()
                if std_val != 0:
                    df[col] = (df[col] - mean_val) / std_val
            else:
                raise ValueError(f"Unknown method: {method}")
        
        if not inplace:
            return df
        return self.df
    
    def transform_data(self, method='log', columns=None, inplace=False):
        """
        Apply transformations to data.
        
        Parameters:
        -----------
        method : str, default='log'
            Transformation method: 'log', 'sqrt', 'boxcox', 'square'
        columns : list, optional
            Specific columns to transform. If None, transforms all numerical columns
        inplace : bool, default=False
            Whether to modify the dataframe in place
            
        Returns:
        --------
        pandas.DataFrame
            Transformed dataframe
        """
        df = self.df if inplace else self.df.copy()
        
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns
        
        for col in columns:
            if method == 'log':
                if (df[col] > 0).all():
                    df[col] = np.log1p(df[col])
                else:
                    print(f"Warning: {col} contains non-positive values. Skipping log transform.")
                    
            elif method == 'sqrt':
                if (df[col] >= 0).all():
                    df[col] = np.sqrt(df[col])
                else:
                    print(f"Warning: {col} contains negative values. Skipping sqrt transform.")
                    
            elif method == 'boxcox':
                if (df[col] > 0).all():
                    try:
                        df[col], _ = boxcox(df[col])
                    except:
                        print(f"Warning: Box-Cox transformation failed for {col}")
                else:
                    print(f"Warning: {col} contains non-positive values. Skipping Box-Cox transform.")
                    
            elif method == 'square':
                df[col] = df[col] ** 2
            else:
                raise ValueError(f"Unknown method: {method}")
        
        if not inplace:
            return df
        return self.df
    
    def encode_categorical(self, method='onehot', columns=None, inplace=False):
        """
        Encode categorical variables.
        
        Parameters:
        -----------
        method : str, default='onehot'
            Encoding method: 'onehot', 'label'
        columns : list, optional
            Specific columns to encode. If None, encodes all categorical columns
        inplace : bool, default=False
            Whether to modify the dataframe in place
            
        Returns:
        --------
        pandas.DataFrame
            Encoded dataframe
        """
        df = self.df if inplace else self.df.copy()
        
        if columns is None:
            columns = df.select_dtypes(include=['object', 'category']).columns
        
        for col in columns:
            if method == 'onehot':
                dummies = pd.get_dummies(df[col], prefix=col)
                df = pd.concat([df, dummies], axis=1)
                df.drop(col, axis=1, inplace=True)
                
            elif method == 'label':
                # Manual label encoding without sklearn
                unique_values = df[col].unique()
                label_map = {val: idx for idx, val in enumerate(unique_values)}
                df[col] = df[col].map(label_map)
        
        if not inplace:
            return df
        return self.df
    
    def reset(self):
        """Reset the dataframe to its original state."""
        self.df = self.original_df.copy()
        return self.df
    
    def get_summary(self):
        """Get a summary of cleaning operations."""
        summary = {
            'original_shape': self.original_df.shape,
            'current_shape': self.df.shape,
            'missing_values_original': self.original_df.isnull().sum().sum(),
            'missing_values_current': self.df.isnull().sum().sum(),
            'columns_removed': len(self.original_df.columns) - len(self.df.columns),
            'rows_removed': self.original_df.shape[0] - self.df.shape[0]
        }
        return summary

