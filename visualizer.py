"""
Data Visualization Module
Creates histograms, KDE plots, correlation heatmaps, and comparison visualizations
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set style for better-looking plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)


class DataVisualizer:
    """
    A comprehensive visualization class for data analysis and insights.
    """
    
    def __init__(self, df, output_dir='output'):
        """
        Initialize the DataVisualizer with a dataframe.
        
        Parameters:
        -----------
        df : pandas.DataFrame
            The dataframe to visualize
        output_dir : str, default='output'
            Directory to save visualization files
        """
        self.df = df.copy()
        self.output_dir = output_dir
        
        # Create output directory if it doesn't exist
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
    
    def plot_histograms(self, columns=None, bins=30, figsize=(15, 10), save=False, filename='histograms.png'):
        """
        Create histograms for numerical columns.
        
        Parameters:
        -----------
        columns : list, optional
            Specific columns to plot. If None, plots all numerical columns
        bins : int, default=30
            Number of bins for histograms
        figsize : tuple, default=(15, 10)
            Figure size
        save : bool, default=False
            Whether to save the plot
        filename : str, default='histograms.png'
            Filename to save the plot
        """
        if columns is None:
            columns = self.df.select_dtypes(include=[np.number]).columns.tolist()
        
        if not columns:
            print("No numerical columns found for histogram plotting.")
            return
        
        n_cols = 3
        n_rows = (len(columns) + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
        axes = axes.flatten() if n_rows > 1 else [axes] if n_cols == 1 else axes
        
        for idx, col in enumerate(columns):
            if idx < len(axes):
                axes[idx].hist(self.df[col].dropna(), bins=bins, edgecolor='black', alpha=0.7)
                axes[idx].set_title(f'Histogram of {col}', fontsize=12, fontweight='bold')
                axes[idx].set_xlabel(col)
                axes[idx].set_ylabel('Frequency')
                axes[idx].grid(True, alpha=0.3)
        
        # Hide unused subplots
        for idx in range(len(columns), len(axes)):
            axes[idx].set_visible(False)
        
        plt.tight_layout()
        
        if save:
            filepath = os.path.join(self.output_dir, filename)
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            print(f"Histogram saved to {filepath}")
        
        plt.show()
    
    def plot_kde(self, columns=None, figsize=(15, 10), save=False, filename='kde_plots.png'):
        """
        Create Kernel Density Estimation (KDE) plots for numerical columns.
        
        Parameters:
        -----------
        columns : list, optional
            Specific columns to plot. If None, plots all numerical columns
        figsize : tuple, default=(15, 10)
            Figure size
        save : bool, default=False
            Whether to save the plot
        filename : str, default='kde_plots.png'
            Filename to save the plot
        """
        if columns is None:
            columns = self.df.select_dtypes(include=[np.number]).columns.tolist()
        
        if not columns:
            print("No numerical columns found for KDE plotting.")
            return
        
        n_cols = 3
        n_rows = (len(columns) + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
        axes = axes.flatten() if n_rows > 1 else [axes] if n_cols == 1 else axes
        
        for idx, col in enumerate(columns):
            if idx < len(axes):
                data = self.df[col].dropna()
                axes[idx].hist(data, bins=30, density=True, alpha=0.5, label='Histogram')
                # Use seaborn for KDE plot
                sns.kdeplot(data=data, ax=axes[idx], label='KDE', linewidth=2)
                axes[idx].set_title(f'KDE Plot of {col}', fontsize=12, fontweight='bold')
                axes[idx].set_xlabel(col)
                axes[idx].set_ylabel('Density')
                axes[idx].legend()
                axes[idx].grid(True, alpha=0.3)
        
        # Hide unused subplots
        for idx in range(len(columns), len(axes)):
            axes[idx].set_visible(False)
        
        plt.tight_layout()
        
        if save:
            filepath = os.path.join(self.output_dir, filename)
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            print(f"KDE plot saved to {filepath}")
        
        plt.show()
    
    def plot_correlation_heatmap(self, figsize=(12, 10), annot=True, save=False, 
                                 filename='correlation_heatmap.png', cmap='coolwarm'):
        """
        Create a correlation heatmap for numerical columns.
        
        Parameters:
        -----------
        figsize : tuple, default=(12, 10)
            Figure size
        annot : bool, default=True
            Whether to annotate the heatmap with correlation values
        save : bool, default=False
            Whether to save the plot
        filename : str, default='correlation_heatmap.png'
            Filename to save the plot
        cmap : str, default='coolwarm'
            Colormap for the heatmap
        """
        numerical_cols = self.df.select_dtypes(include=[np.number]).columns
        
        if len(numerical_cols) < 2:
            print("Need at least 2 numerical columns for correlation heatmap.")
            return
        
        corr_matrix = self.df[numerical_cols].corr()
        
        plt.figure(figsize=figsize)
        sns.heatmap(corr_matrix, annot=annot, fmt='.2f', cmap=cmap, 
                   center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8})
        plt.title('Correlation Heatmap', fontsize=16, fontweight='bold', pad=20)
        plt.tight_layout()
        
        if save:
            filepath = os.path.join(self.output_dir, filename)
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            print(f"Correlation heatmap saved to {filepath}")
        
        plt.show()
    
    def plot_before_after(self, df_before, df_after, column, figsize=(15, 5), 
                         save=False, filename='before_after_comparison.png'):
        """
        Compare distributions before and after data cleaning.
        
        Parameters:
        -----------
        df_before : pandas.DataFrame
            Original dataframe before cleaning
        df_after : pandas.DataFrame
            Dataframe after cleaning
        column : str
            Column name to compare
        figsize : tuple, default=(15, 5)
            Figure size
        save : bool, default=False
            Whether to save the plot
        filename : str, default='before_after_comparison.png'
            Filename to save the plot
        """
        if column not in df_before.columns or column not in df_after.columns:
            print(f"Column {column} not found in one or both dataframes.")
            return
        
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        
        # Before
        axes[0].hist(df_before[column].dropna(), bins=30, edgecolor='black', alpha=0.7, color='red')
        axes[0].set_title(f'Before Cleaning: {column}', fontsize=12, fontweight='bold')
        axes[0].set_xlabel(column)
        axes[0].set_ylabel('Frequency')
        axes[0].grid(True, alpha=0.3)
        
        # After
        axes[1].hist(df_after[column].dropna(), bins=30, edgecolor='black', alpha=0.7, color='green')
        axes[1].set_title(f'After Cleaning: {column}', fontsize=12, fontweight='bold')
        axes[1].set_xlabel(column)
        axes[1].set_ylabel('Frequency')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save:
            filepath = os.path.join(self.output_dir, filename)
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            print(f"Before/After comparison saved to {filepath}")
        
        plt.show()
    
    def plot_boxplots(self, columns=None, figsize=(15, 10), save=False, 
                     filename='boxplots.png'):
        """
        Create boxplots for numerical columns to identify outliers.
        
        Parameters:
        -----------
        columns : list, optional
            Specific columns to plot. If None, plots all numerical columns
        figsize : tuple, default=(15, 10)
            Figure size
        save : bool, default=False
            Whether to save the plot
        filename : str, default='boxplots.png'
            Filename to save the plot
        """
        if columns is None:
            columns = self.df.select_dtypes(include=[np.number]).columns.tolist()
        
        if not columns:
            print("No numerical columns found for boxplot plotting.")
            return
        
        n_cols = 3
        n_rows = (len(columns) + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
        axes = axes.flatten() if n_rows > 1 else [axes] if n_cols == 1 else axes
        
        for idx, col in enumerate(columns):
            if idx < len(axes):
                axes[idx].boxplot(self.df[col].dropna())
                axes[idx].set_title(f'Boxplot of {col}', fontsize=12, fontweight='bold')
                axes[idx].set_ylabel(col)
                axes[idx].grid(True, alpha=0.3)
        
        # Hide unused subplots
        for idx in range(len(columns), len(axes)):
            axes[idx].set_visible(False)
        
        plt.tight_layout()
        
        if save:
            filepath = os.path.join(self.output_dir, filename)
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            print(f"Boxplots saved to {filepath}")
        
        plt.show()
    
    def plot_missing_data(self, figsize=(12, 6), save=False, filename='missing_data.png'):
        """
        Visualize missing data patterns.
        
        Parameters:
        -----------
        figsize : tuple, default=(12, 6)
            Figure size
        save : bool, default=False
            Whether to save the plot
        filename : str, default='missing_data.png'
            Filename to save the plot
        """
        missing_counts = self.df.isnull().sum()
        missing_counts = missing_counts[missing_counts > 0]
        
        if len(missing_counts) == 0:
            print("No missing data found.")
            return
        
        plt.figure(figsize=figsize)
        missing_counts.plot(kind='bar')
        plt.title('Missing Data Count by Column', fontsize=14, fontweight='bold')
        plt.xlabel('Columns')
        plt.ylabel('Missing Count')
        plt.xticks(rotation=45, ha='right')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save:
            filepath = os.path.join(self.output_dir, filename)
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            print(f"Missing data plot saved to {filepath}")
        
        plt.show()
    
    def generate_report(self, save=True, filename='visualization_report.html'):
        """
        Generate a comprehensive visualization report.
        
        Parameters:
        -----------
        save : bool, default=True
            Whether to save the report
        filename : str, default='visualization_report.html'
            Filename to save the report
        """
        print("Generating visualization report...")
        print(f"Dataset shape: {self.df.shape}")
        print(f"Numerical columns: {len(self.df.select_dtypes(include=[np.number]).columns)}")
        print(f"Categorical columns: {len(self.df.select_dtypes(include=['object', 'category']).columns)}")
        print(f"Missing values: {self.df.isnull().sum().sum()}")
        
        # Generate all visualizations
        self.plot_histograms(save=save, filename='histograms.png')
        self.plot_kde(save=save, filename='kde_plots.png')
        self.plot_correlation_heatmap(save=save, filename='correlation_heatmap.png')
        self.plot_boxplots(save=save, filename='boxplots.png')
        self.plot_missing_data(save=save, filename='missing_data.png')
        
        print("\nVisualization report generated successfully!")

