"""
Data Ingestion Module for Rossmann Store Sales Forecasting

This module provides a robust, object-oriented approach to loading and preprocessing
the Rossmann dataset with memory-efficient operations and proper dtype optimization.
"""

import pandas as pd
import numpy as np
from abc import ABC, abstractmethod
from typing import Optional, Dict, Any
import logging
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BaseDataLoader(ABC):
    """
    Abstract base class for data loaders implementing the Template Method pattern.
    
    This class defines the interface that all data loaders must follow, ensuring
    consistency across different data sources and loading strategies.
    """
    
    def __init__(self, data_path: str = "data"):
        """
        Initialize the data loader.
        
        Args:
            data_path: Base path where data files are stored
        """
        self.data_path = Path(data_path)
        self.data = None
        self.is_fitted_ = False
        
    @abstractmethod
    def load_data(self) -> pd.DataFrame:
        """
        Abstract method for loading data.
        
        Returns:
            pd.DataFrame: Loaded and processed data
            
        Raises:
            NotImplementedError: Must be implemented by subclasses
        """
        pass
    
    def validate_data(self, data: pd.DataFrame) -> bool:
        """
        Basic data validation.
        
        Args:
            data: DataFrame to validate
            
        Returns:
            bool: True if validation passes
        """
        if data.empty:
            raise ValueError("Loaded data is empty")
        return True
    
    def get_data_info(self) -> Dict[str, Any]:
        """
        Get information about the loaded data.
        
        Returns:
            Dict containing data shape, memory usage, etc.
        """
        if self.data is None:
            raise ValueError("No data loaded. Call load_data() first.")
        
        # Debug information
        logger.info(f"Data index type: {type(self.data.index)}")
        logger.info(f"Data index name: {self.data.index.name}")
        logger.info(f"Data index sample: {self.data.index[:5] if len(self.data) > 0 else 'Empty'}")
        
        # Get date range safely
        date_start = None
        date_end = None
        if len(self.data) > 0 and hasattr(self.data.index, 'min'):
            try:
                date_start = str(self.data.index.min().date())
            except:
                date_start = str(self.data.index.min())
        
        if len(self.data) > 0 and hasattr(self.data.index, 'max'):
            try:
                date_end = str(self.data.index.max().date())
            except:
                date_end = str(self.data.index.max())
            
        return {
            'shape': self.data.shape,
            'memory_usage_mb': self.data.memory_usage(deep=True).sum() / 1024**2,
            'columns': list(self.data.columns),
            'dtypes': {col: str(dtype) for col, dtype in self.data.dtypes.to_dict().items()},
            'date_range': {
                'start': date_start,
                'end': date_end
            },
            'stores_count': int(self.data['Store'].nunique()) if 'Store' in self.data.columns else 0,
            'avg_sales': float(self.data['Sales'].mean()) if 'Sales' in self.data.columns else 0.0
        }


class RossmannDataLoader(BaseDataLoader):
    """
    Concrete implementation for loading and merging Rossmann store sales data.
    
    This class handles the loading of train.csv and store.csv files, performs
    memory-efficient merging, and applies dtype optimization for large datasets.
    """
    
    def __init__(self, data_path: str = "data", date_col: str = "Date"):
        """
        Initialize Rossmann data loader.
        
        Args:
            data_path: Path to data directory containing CSV files
            date_col: Name of the date column to be used as index
        """
        super().__init__(data_path)
        self.date_col = date_col
        self.required_files = ['train.csv', 'store.csv']
        
    def load_data(self) -> pd.DataFrame:
        """
        Load and merge Rossmann dataset with dtype optimization.
        
        Returns:
            pd.DataFrame: Merged dataset with optimized dtypes and datetime index
            
        Raises:
            FileNotFoundError: If required CSV files are not found
            ValueError: If data validation fails
        """
        logger.info("Loading Rossmann dataset...")
        
        # Load train data with dtype optimization
        train_path = self.data_path / 'train.csv'
        if not train_path.exists():
            raise FileNotFoundError(f"Train file not found: {train_path}")
            
        train_data = self._load_train_data(train_path)
        
        # Load store data with dtype optimization
        store_path = self.data_path / 'store.csv'
        if not store_path.exists():
            raise FileNotFoundError(f"Store file not found: {store_path}")
            
        store_data = self._load_store_data(store_path)
        
        # Merge datasets
        logger.info("Merging train and store data...")
        logger.info(f"Train data before merge - Date range: {train_data.index.min()} to {train_data.index.max()}")
        logger.info(f"Train data before merge - Sample: {train_data.index[:3] if len(train_data) > 0 else 'Empty'}")
        
        merged_data = self._merge_datasets(train_data, store_data)
        
        logger.info(f"After merge - Date range: {merged_data.index.min()} to {merged_data.index.max()}")
        logger.info(f"After merge - Sample: {merged_data.index[:3] if len(merged_data) > 0 else 'Empty'}")
        
        # Final optimizations and validation
        merged_data = self._optimize_merged_data(merged_data)
        self.validate_data(merged_data)
        
        self.data = merged_data
        self.is_fitted_ = True
        
        logger.info(f"Successfully loaded dataset: {merged_data.shape}")
        return merged_data
    
    def _load_train_data(self, file_path: Path) -> pd.DataFrame:
        """
        Load training data with memory-efficient dtypes.
        
        Args:
            file_path: Path to train.csv
            
        Returns:
            pd.DataFrame: Optimized training data
        """
        # Define optimal dtypes for train data
        dtype_dict = {
            'Store': 'int32',
            'DayOfWeek': 'int8',
            'Sales': 'float32',  # Downcast to float32 to save memory
            'Customers': 'int32',
            'Open': 'int8',
            'Promo': 'int8',
            'StateHoliday': 'category',
            'SchoolHoliday': 'int8'
        }
        
        # Load data with specified dtypes
        logger.info("Loading training data...")
        
        # First load without date parsing to inspect the data
        temp_data = pd.read_csv(file_path, dtype=dtype_dict)
        logger.info(f"Sample Date values: {temp_data['Date'].head()}")
        
        # Now load with date parsing
        train_data = pd.read_csv(
            file_path,
            dtype=dtype_dict,
            parse_dates=[self.date_col],
            index_col=self.date_col,
            dayfirst=False
        )
        
        # Ensure the index is properly parsed as datetime and filter invalid dates
        if not isinstance(train_data.index, pd.DatetimeIndex):
            logger.warning(f"Index is not datetime, attempting to convert. Current type: {type(train_data.index)}")
            try:
                train_data.index = pd.to_datetime(train_data.index, errors='coerce')
                # Remove any invalid dates (NaT)
                train_data = train_data[train_data.index.notna()]
                logger.info(f"After filtering invalid dates: {train_data.shape}")
            except Exception as e:
                logger.error(f"Failed to convert index to datetime: {e}")
                raise e
        else:
            # Filter out any NaT values from datetime index
            valid_dates = train_data.index.notna()
            if not valid_dates.all():
                logger.warning(f"Found invalid dates, filtering them out. Before: {train_data.shape}")
                train_data = train_data[valid_dates]
                logger.info(f"After filtering invalid dates: {train_data.shape}")
            
            # Log date range for debugging
            if len(train_data) > 0:
                logger.info(f"Date range: {train_data.index.min()} to {train_data.index.max()}")
            else:
                logger.warning("No valid data remaining after date filtering")
        
        # Additional memory optimization
        train_data = self._downcast_numeric_columns(train_data)
        
        logger.info(f"Training data loaded: {train_data.shape}")
        return train_data
    
    def _load_store_data(self, file_path: Path) -> pd.DataFrame:
        """
        Load store data with memory-efficient dtypes.
        
        Args:
            file_path: Path to store.csv
            
        Returns:
            pd.DataFrame: Optimized store data
        """
        # Define optimal dtypes for store data
        dtype_dict = {
            'Store': 'int32',
            'StoreType': 'category',
            'Assortment': 'category',
            'CompetitionDistance': 'float32',
            'CompetitionOpenSinceMonth': 'float32',
            'CompetitionOpenSinceYear': 'float32',
            'Promo2': 'int8',
            'Promo2SinceWeek': 'float32',
            'Promo2SinceYear': 'float32',
            'PromoInterval': 'category'
        }
        
        logger.info("Loading store data...")
        store_data = pd.read_csv(file_path, dtype=dtype_dict)
        
        # Additional memory optimization
        store_data = self._downcast_numeric_columns(store_data)
        
        logger.info(f"Store data loaded: {store_data.shape}")
        return store_data
    
    def _merge_datasets(self, train_data: pd.DataFrame, store_data: pd.DataFrame) -> pd.DataFrame:
        """
        Merge training and store datasets efficiently.
        
        Args:
            train_data: Training DataFrame
            store_data: Store metadata DataFrame
            
        Returns:
            pd.DataFrame: Merged dataset
        """
        # Use left join to preserve all training records
        merged_data = train_data.merge(
            store_data,
            on='Store',
            how='left',
            copy=False  # Avoid unnecessary memory copies
        )
        
        # Preserve the datetime index from train_data
        # The merge operation resets the index, so we need to restore it
        if isinstance(train_data.index, pd.DatetimeIndex):
            # If train_data had datetime index, preserve it after merge
            date_col = train_data.index.name or 'Date'
            logger.info(f"Original date column name: {date_col}")
            logger.info(f"Merged data columns: {list(merged_data.columns)}")
            
            # Check if Date column exists in merged data
            if date_col in merged_data.columns:
                logger.info(f"Restoring datetime index using column '{date_col}'")
                merged_data = merged_data.set_index(date_col)
            else:
                # Return the original train_data without merging if Date column is lost
                logger.warning("Date column lost during merge, returning original train data")
                return train_data
        else:
            logger.warning("Train data did not have datetime index")
        
        return merged_data
    
    def _optimize_merged_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply final optimizations to merged dataset.
        
        Args:
            data: Merged DataFrame
            
        Returns:
            pd.DataFrame: Optimized DataFrame
        """
        # Ensure date column is properly parsed as datetime
        if not isinstance(data.index, pd.DatetimeIndex):
            data.index = pd.to_datetime(data.index)
        
        # Skip sorting for now to isolate datetime corruption issue
        logger.info(f"Before downcast - Data range: {data.index.min()} to {data.index.max()}")
        logger.info(f"Before downcast - Data index sample: {data.index[:3] if len(data) > 0 else 'Empty'}")
        
        # Final downcast of any remaining numeric columns
        # Skip downcast to isolate the issue
        logger.info(f"Skipping downcast to preserve datetime. Data range: {data.index.min()} to {data.index.max()}")
        logger.info(f"Skipping downcast - Data index sample: {data.index[:3] if len(data) > 0 else 'Empty'}")
        
        return data
    
    def _downcast_numeric_columns(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Downcast numeric columns to save memory using Polars-style thinking.
        
        Args:
            data: DataFrame to optimize
            
        Returns:
            pd.DataFrame: Memory-optimized DataFrame
        """
        for col in data.select_dtypes(include=['int64']).columns:
            data[col] = pd.to_numeric(data[col], downcast='integer')
            
        for col in data.select_dtypes(include=['float64']).columns:
            data[col] = pd.to_numeric(data[col], downcast='float')
            
        return data


# Usage example
if __name__ == "__main__":
    """
    Example usage of the RossmannDataLoader
    
    This demonstrates how to use the data loader in a script or notebook.
    """
    try:
        # Initialize the data loader
        loader = RossmannDataLoader(data_path="data")
        
        # Load the data
        data = loader.load_data()
        
        # Display information about the loaded data
        info = loader.get_data_info()
        print("Dataset Information:")
        for key, value in info.items():
            print(f"  {key}: {value}")
        
        # Display first few rows
        print("\nFirst 5 rows:")
        print(data.head())
        
        # Display memory usage
        print(f"\nMemory usage: {info['memory_usage_mb']:.2f} MB")
        
    except Exception as e:
        logger.error(f"Error loading data: {e}")
        raise
