"""
EDA Analyzer Module for Rossmann Store Sales Forecasting

This module provides comprehensive exploratory data analysis capabilities with
memory-efficient operations and temporal analysis specifically designed for
retail sales forecasting.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Optional, List, Tuple, Dict, Any
import logging
from statsmodels.tsa.seasonal import seasonal_decompose
import warnings

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set style for better visualizations
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')


class EDA_Analyzer:
    """
    Comprehensive EDA analyzer for Rossmann store sales data.
    
    This class provides memory-efficient exploratory data analysis with focus on
    temporal patterns, store-level analysis, and promotional impact assessment.
    """
    
    def __init__(self, data: pd.DataFrame, date_col: str = 'Date', target: str = 'Sales'):
        """
        Initialize the EDA Analyzer.
        
        Args:
            data: DataFrame containing the Rossmann dataset
            date_col: Name of the date column (should be index)
            target: Name of the target variable (Sales)
        """
        self.data = data.copy()  # Work on a copy to avoid modifying original data
        self.date_col = date_col
        self.target = target
        
        # Validate input data
        self._validate_input()
        
        logger.info(f"EDA Analyzer initialized with data shape: {self.data.shape}")
    
    def _validate_input(self) -> None:
        """
        Validate input data structure.
        
        Raises:
            ValueError: If required columns are missing or data structure is invalid
        """
        if self.data.empty:
            raise ValueError("Input data is empty")
            
        if self.target not in self.data.columns:
            raise ValueError(f"Target column '{self.target}' not found in data")
            
        if not isinstance(self.data.index, pd.DatetimeIndex):
            if self.date_col in self.data.columns:
                self.data[self.date_col] = pd.to_datetime(self.data[self.date_col])
                self.data.set_index(self.date_col, inplace=True)
            else:
                raise ValueError("Data must have a DatetimeIndex or a date column")
    
    def plot_distributions(self, figsize: Tuple[int, int] = (15, 10), 
                          save_path: Optional[str] = None) -> None:
        """
        Plot distributions for key numerical variables with memory efficiency.
        
        Args:
            figsize: Figure size for the plot
            save_path: Optional path to save the plot
        """
        logger.info("Plotting variable distributions...")
        
        # Select key numeric columns for analysis
        numeric_cols = ['Sales', 'Customers', 'CompetitionDistance']
        numeric_cols = [col for col in numeric_cols if col in self.data.columns]
        
        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        axes = axes.ravel()
        
        for i, col in enumerate(numeric_cols):
            if i >= len(axes):
                break
                
            # Sample data for memory efficiency if dataset is large
            if len(self.data) > 100000:
                sample_data = self.data[col].sample(n=50000, random_state=42)
            else:
                sample_data = self.data[col]
            
            # Remove NaN values for plotting
            sample_data = sample_data.dropna()
            
            # Plot histogram with KDE
            axes[i].hist(sample_data, bins=50, alpha=0.7, density=True, 
                        color='skyblue', edgecolor='black')
            
            # Add KDE plot
            try:
                sns.kdeplot(sample_data, ax=axes[i], color='red', linewidth=2)
            except:
                pass  # Skip KDE if it fails
            
            axes[i].set_title(f'Distribution of {col}', fontsize=11, fontweight='bold')
            axes[i].set_xlabel(f'{col} Values', fontsize=10)
            axes[i].set_ylabel('Probability Density', fontsize=10)
            axes[i].grid(True, alpha=0.3)
        
        # Hide unused subplots
        for i in range(len(numeric_cols), len(axes)):
            axes[i].set_visible(False)
        
        plt.suptitle('Rossmann Store Sales - Key Variable Distributions Analysis', fontsize=14, fontweight='bold', y=1.02)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Distribution plot saved to {save_path}")
        
        plt.show()
    
    def plot_time_series_by_store(self, store_ids: Optional[List[int]] = None,
                                 sample_size: int = 5, figsize: Tuple[int, int] = (15, 8),
                                 save_path: Optional[str] = None) -> None:
        """
        Plot time series for selected stores with memory-efficient sampling.
        
        Args:
            store_ids: Specific store IDs to plot. If None, randomly samples stores
            sample_size: Number of stores to plot when store_ids is None
            figsize: Figure size for the plot
            save_path: Optional path to save the plot
        """
        logger.info("Plotting time series by store...")
        
        # Get store IDs to plot
        if store_ids is None:
            # Sample stores randomly for memory efficiency
            all_stores = self.data['Store'].unique()
            store_ids = np.random.choice(all_stores, 
                                       min(sample_size, len(all_stores)), 
                                       replace=False)
        
        # Create subplots
        fig, axes = plt.subplots(len(store_ids), 1, figsize=figsize, 
                                sharex=True)
        if len(store_ids) == 1:
            axes = [axes]
        
        for i, store_id in enumerate(store_ids):
            # Filter data for specific store
            store_data = self.data[self.data['Store'] == store_id].copy()
            
            if store_data.empty:
                logger.warning(f"No data found for store {store_id}")
                continue
            
            # Resample to weekly for better visualization and memory efficiency
            weekly_data = store_data[self.target].resample('W').mean()
            
            # Plot time series
            axes[i].plot(weekly_data.index, weekly_data.values, 
                        linewidth=1.5, alpha=0.8, label=f'Store {store_id}')
            
            # Highlight promotional periods
            promo_data = store_data['Promo'].resample('W').mean()
            axes[i].fill_between(weekly_data.index, 
                                 weekly_data.min(), weekly_data.max(),
                                 where=promo_data > 0.5, alpha=0.2, 
                                 color='green', label='Promo Periods')
            
            axes[i].set_title(f'Store {store_id} - Weekly Sales Trend Analysis', fontsize=12, fontweight='bold')
            axes[i].set_ylabel('Sales Revenue ($)', fontsize=10)
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)
        
        plt.xlabel('Time Period (Weekly)', fontsize=10)
        plt.suptitle('Rossmann Store Sales - Time Series Analysis by Store', fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Time series plot saved to {save_path}")
        
        plt.show()
    
    def seasonal_decomposition_plot(self, freq: str = 'W', 
                                  figsize: Tuple[int, int] = (15, 10),
                                  save_path: Optional[str] = None) -> None:
        """
        Perform and plot seasonal decomposition of aggregated sales.
        
        Args:
            freq: Frequency for aggregation ('D' for daily, 'W' for weekly)
            figsize: Figure size for the plot
            save_path: Optional path to save the plot
        """
        logger.info(f"Performing seasonal decomposition with frequency {freq}...")
        
        # Aggregate data across all stores for decomposition
        # Memory-efficient: aggregate before decomposition
        try:
            aggregated_sales = self.data[self.target].resample(freq).mean()
            
            # Remove any remaining NaN values
            aggregated_sales = aggregated_sales.dropna()
            
            if len(aggregated_sales) < 24:  # Need sufficient data points
                logger.warning("Insufficient data for seasonal decomposition")
                return
            
            # Perform seasonal decomposition
            decomposition = seasonal_decompose(
                aggregated_sales, 
                model='additive', 
                period=7 if freq == 'D' else 52
            )
            
            # Plot decomposition
            fig, axes = plt.subplots(4, 1, figsize=figsize, sharex=True)
            
            decomposition.observed.plot(ax=axes[0], title='Observed Sales Data')
            axes[0].set_ylabel('Sales Revenue ($)', fontsize=10)
            axes[0].grid(True, alpha=0.3)
            
            decomposition.trend.plot(ax=axes[1], title='Long-term Trend Analysis')
            axes[1].set_ylabel('Trend Component', fontsize=10)
            axes[1].grid(True, alpha=0.3)
            
            decomposition.seasonal.plot(ax=axes[2], title='Seasonal Pattern Analysis')
            axes[2].set_ylabel('Seasonal Component', fontsize=10)
            axes[2].grid(True, alpha=0.3)
            
            decomposition.resid.plot(ax=axes[3], title='Residual Analysis (Noise)')
            axes[3].set_ylabel('Residual Component', fontsize=10)
            axes[3].set_xlabel('Time Period', fontsize=10)
            axes[3].grid(True, alpha=0.3)
            
            plt.suptitle('Rossmann Sales - Seasonal Decomposition Analysis', fontsize=14, fontweight='bold', y=1.02)
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"Seasonal decomposition plot saved to {save_path}")
            
            plt.show()
            
        except Exception as e:
            logger.error(f"Error in seasonal decomposition: {e}")
            raise
    
    def promo_impact_plot(self, figsize: Tuple[int, int] = (15, 8),
                         save_path: Optional[str] = None) -> None:
        """
        Analyze and visualize the impact of promotions on sales.
        
        Args:
            figsize: Figure size for the plot
            save_path: Optional path to save the plot
        """
        logger.info("Analyzing promotional impact...")
        
        # Group by promotion status for memory efficiency
        promo_stats = self.data.groupby('Promo')[self.target].agg([
            'mean', 'median', 'std', 'count'
        ]).round(2)
        
        # Create visualization
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        
        # 1. Box plot comparison
        # Sample data for memory efficiency if needed
        if len(self.data) > 100000:
            sample_data = self.data.sample(n=50000, random_state=42)
        else:
            sample_data = self.data
        
        sns.boxplot(data=sample_data, x='Promo', y=self.target, ax=axes[0, 0])
        axes[0, 0].set_title('Sales Distribution by Promotion Status', fontsize=11, fontweight='bold')
        axes[0, 0].set_xlabel('Promotion Active (0=No, 1=Yes)', fontsize=10)
        axes[0, 0].set_ylabel('Sales Revenue ($)', fontsize=10)
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Bar plot of mean sales
        promo_labels = ['No Promotion', 'Promotion Active']
        axes[0, 1].bar(promo_labels, promo_stats['mean'], 
                      color=['lightcoral', 'lightgreen'], alpha=0.8)
        axes[0, 1].set_title('Average Sales by Promotion Status', fontsize=11, fontweight='bold')
        axes[0, 1].set_ylabel('Average Sales Revenue ($)', fontsize=10)
        axes[0, 1].grid(True, alpha=0.3)
        
        # Add value labels on bars
        for i, v in enumerate(promo_stats['mean']):
            axes[0, 1].text(i, v + v*0.01, f'{v:,.0f}', 
                           ha='center', va='bottom', fontweight='bold')
        
        # 3. Time series of promo impact over time
        # Memory-efficient: resample to weekly
        weekly_promo = self.data.groupby('Promo')[self.target].resample('W').mean()
        
        for promo_status in [0, 1]:
            if promo_status in weekly_promo.index.get_level_values('Promo'):
                data = weekly_promo.loc[promo_status]
                axes[1, 0].plot(data.index, data.values, 
                              label=f'Promo={promo_status}', linewidth=2)
        
        axes[1, 0].set_title('Weekly Sales Trend by Promotion Status', fontsize=11, fontweight='bold')
        axes[1, 0].set_ylabel('Average Sales Revenue ($)', fontsize=10)
        axes[1, 0].set_xlabel('Time Period (Weekly)', fontsize=10)
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Summary statistics table
        axes[1, 1].axis('tight')
        axes[1, 1].axis('off')
        
        # Create summary table
        table_data = promo_stats.values
        table_rows = promo_stats.index.map({0: 'No Promotion', 1: 'Promotion Active'})
        table_cols = ['Mean Sales', 'Median Sales', 'Std Dev', 'Sample Size']
        
        table = axes[1, 1].table(cellText=table_data,
                                rowLabels=table_rows,
                                colLabels=table_cols,
                                cellLoc='center',
                                loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1.2, 1.5)
        
        axes[1, 1].set_title('Promotional Impact - Statistical Summary', pad=20, fontsize=11, fontweight='bold')
        
        plt.suptitle('Rossmann Store Sales - Promotional Impact Analysis', fontsize=14, fontweight='bold', y=1.02)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Promotional impact plot saved to {save_path}")
        
        plt.show()
        
        # Print summary statistics
        print("\nPromotional Impact Summary:")
        print("=" * 50)
        print(promo_stats)
        
        # Calculate percentage increase
        if len(promo_stats) == 2:
            increase = ((promo_stats.loc[1, 'mean'] - promo_stats.loc[0, 'mean']) / 
                       promo_stats.loc[0, 'mean']) * 100
            print(f"\nSales increase during promotions: {increase:.1f}%")
    
    def generate_summary_report(self) -> Dict[str, Any]:
        """
        Generate a comprehensive summary report of the dataset.
        
        Returns:
            Dict containing summary statistics and insights
        """
        logger.info("Generating summary report...")
        
        report = {
            'dataset_info': {
                'shape': self.data.shape,
                'date_range': (self.data.index.min(), self.data.index.max()),
                'stores_count': self.data['Store'].nunique(),
                'memory_usage_mb': self.data.memory_usage(deep=True).sum() / 1024**2
            },
            'sales_statistics': {
                'overall_mean': self.data[self.target].mean(),
                'overall_median': self.data[self.target].median(),
                'overall_std': self.data[self.target].std(),
                'min_sales': self.data[self.target].min(),
                'max_sales': self.data[self.target].max()
            },
            'promotional_impact': {
                'promo_days': len(self.data[self.data['Promo'] == 1]),
                'non_promo_days': len(self.data[self.data['Promo'] == 0]),
                'promo_sales_mean': self.data[self.data['Promo'] == 1][self.target].mean(),
                'non_promo_sales_mean': self.data[self.data['Promo'] == 0][self.target].mean()
            },
            'missing_values': self.data.isnull().sum().to_dict(),
            'data_types': self.data.dtypes.to_dict()
        }
        
        return report


# Usage example
if __name__ == "__main__":
    """
    Example usage of the EDA_Analyzer
    
    This demonstrates how to use the EDA analyzer in a script or notebook.
    """
    try:
        # This would typically be loaded using the RossmannDataLoader
        # For demonstration, we'll create a sample dataset
        from src.data.ingest import RossmannDataLoader
        
        # Load data using the data loader
        loader = RossmannDataLoader(data_path="data")
        data = loader.load_data()
        
        # Initialize EDA analyzer
        analyzer = EDA_Analyzer(data, date_col='Date', target='Sales')
        
        # Generate summary report
        report = analyzer.generate_summary_report()
        print("Dataset Summary Report:")
        for key, value in report.items():
            print(f"\n{key}:")
            if isinstance(value, dict):
                for sub_key, sub_value in value.items():
                    print(f"  {sub_key}: {sub_value}")
            else:
                print(f"  {value}")
        
        # Create visualizations
        print("\nGenerating EDA plots...")
        
        # 1. Distribution plots
        analyzer.plot_distributions()
        
        # 2. Time series by store
        analyzer.plot_time_series_by_store(sample_size=3)
        
        # 3. Seasonal decomposition
        analyzer.seasonal_decomposition_plot(freq='W')
        
        # 4. Promotional impact
        analyzer.promo_impact_plot()
        
    except Exception as e:
        logger.error(f"Error in EDA analysis: {e}")
        raise
