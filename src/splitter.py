"""
Time Series Splitting Module for Rossmann Store Sales Forecasting

This module provides chronological train/validation/test splitting specifically
designed for time series forecasting, ensuring no temporal leakage and proper
evaluation of model performance on future data.
"""

import pandas as pd
import numpy as np
from typing import Tuple, List, Optional, Union, Iterator
import logging
from sklearn.model_selection import TimeSeriesSplit
from datetime import datetime, timedelta

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TimeSeriesSplitter:
    """
    Time series splitter for chronological train/validation/test splits.
    
    This class provides methods for splitting time series data in a chronological
    manner, ensuring that training data always precedes validation and test data
    to prevent temporal leakage in forecasting models.
    """
    
    def __init__(self, 
                 date_col: str = 'Date',
                 store_col: str = 'Store',
                 random_state: int = 42):
        """
        Initialize the time series splitter.
        
        Args:
            date_col: Name of the date column (or index name)
            store_col: Name of the store identifier column
            random_state: Random state for reproducibility
        """
        self.date_col = date_col
        self.store_col = store_col
        self.random_state = random_state
        np.random.seed(random_state)
        
    def split_train_val_test(self, 
                           data: pd.DataFrame,
                           train_ratio: float = 0.7,
                           val_ratio: float = 0.2,
                           test_ratio: float = 0.1) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split data into chronological train, validation, and test sets.
        
        Args:
            data: Input DataFrame with time series data
            train_ratio: Ratio of data for training (default: 0.7)
            val_ratio: Ratio of data for validation (default: 0.2)
            test_ratio: Ratio of data for testing (default: 0.1)
            
        Returns:
            Tuple of (train_data, val_data, test_data)
            
        Raises:
            ValueError: If ratios don't sum to 1.0 or if data is insufficient
        """
        # Validate ratios
        total_ratio = train_ratio + val_ratio + test_ratio
        if not np.isclose(total_ratio, 1.0, atol=1e-3):
            raise ValueError(f"Ratios must sum to 1.0, got {total_ratio}")
        
        # Ensure data is sorted chronologically
        data_sorted = self._ensure_chronological_order(data)
        
        # Calculate split points
        n_samples = len(data_sorted)
        train_end = int(n_samples * train_ratio)
        val_end = int(n_samples * (train_ratio + val_ratio))
        
        # Split data
        train_data = data_sorted.iloc[:train_end].copy()
        val_data = data_sorted.iloc[train_end:val_end].copy()
        test_data = data_sorted.iloc[val_end:].copy()
        
        # Log split information
        self._log_split_info(train_data, val_data, test_data, 
                           train_ratio, val_ratio, test_ratio)
        
        return train_data, val_data, test_data
    
    def split_by_date(self, 
                     data: pd.DataFrame,
                     train_end_date: Union[str, datetime],
                     val_end_date: Union[str, datetime]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split data by specific dates.
        
        Args:
            data: Input DataFrame with time series data
            train_end_date: End date for training data (exclusive)
            val_end_date: End date for validation data (exclusive)
            
        Returns:
            Tuple of (train_data, val_data, test_data)
        """
        # Ensure data is sorted chronologically
        data_sorted = self._ensure_chronological_order(data)
        
        # Convert dates to datetime if they're strings
        if isinstance(train_end_date, str):
            train_end_date = pd.to_datetime(train_end_date)
        if isinstance(val_end_date, str):
            val_end_date = pd.to_datetime(val_end_date)
        
        # Get date index
        date_index = data_sorted.index if isinstance(data_sorted.index, pd.DatetimeIndex) else data_sorted[self.date_col]
        
        # Split by dates
        train_mask = date_index < train_end_date
        val_mask = (date_index >= train_end_date) & (date_index < val_end_date)
        test_mask = date_index >= val_end_date
        
        train_data = data_sorted[train_mask].copy()
        val_data = data_sorted[val_mask].copy()
        test_data = data_sorted[test_mask].copy()
        
        # Log split information
        logger.info(f"Split by date:")
        logger.info(f"  Train: {date_index.min()} to {train_end_date} ({len(train_data)} samples)")
        logger.info(f"  Val: {train_end_date} to {val_end_date} ({len(val_data)} samples)")
        logger.info(f"  Test: {val_end_date} to {date_index.max()} ({len(test_data)} samples)")
        
        return train_data, val_data, test_data
    
    def time_series_cv_split(self, 
                           data: pd.DataFrame,
                           n_splits: int = 5,
                           test_size: Optional[int] = None,
                           gap: int = 0) -> Iterator[Tuple[pd.DataFrame, pd.DataFrame]]:
        """
        Generate time series cross-validation splits.
        
        Args:
            data: Input DataFrame with time series data
            n_splits: Number of CV splits
            test_size: Size of test set for each split (default: 1/n_samples)
            gap: Gap between train and test sets to prevent leakage
            
        Yields:
            Tuple of (train_data, test_data) for each split
        """
        # Ensure data is sorted chronologically
        data_sorted = self._ensure_chronological_order(data)
        
        # Use sklearn's TimeSeriesSplit for consistency
        tscv = TimeSeriesSplit(n_splits=n_splits, test_size=test_size, gap=gap)
        
        # Generate splits
        for train_idx, test_idx in tscv.split(data_sorted):
            train_data = data_sorted.iloc[train_idx].copy()
            test_data = data_sorted.iloc[test_idx].copy()
            
            yield train_data, test_data
    
    def split_by_store(self, 
                      data: pd.DataFrame,
                      train_ratio: float = 0.7,
                      val_ratio: float = 0.2,
                      test_ratio: float = 0.1) -> dict:
        """
        Split data by store, maintaining chronological order within each store.
        
        Args:
            data: Input DataFrame with time series data
            train_ratio: Ratio of data for training
            val_ratio: Ratio of data for validation
            test_ratio: Ratio of data for testing
            
        Returns:
            Dictionary with store IDs as keys and split tuples as values
        """
        store_splits = {}
        
        for store_id in data[self.store_col].unique():
            store_data = data[data[self.store_col] == store_id].copy()
            
            # Split this store's data
            train_store, val_store, test_store = self.split_train_val_test(
                store_data, train_ratio, val_ratio, test_ratio
            )
            
            store_splits[store_id] = {
                'train': train_store,
                'val': val_store,
                'test': test_store
            }
        
        logger.info(f"Split data for {len(store_splits)} stores")
        return store_splits
    
    def get_split_info(self, 
                      train_data: pd.DataFrame,
                      val_data: pd.DataFrame,
                      test_data: pd.DataFrame) -> dict:
        """
        Get detailed information about the data split.
        
        Args:
            train_data: Training data
            val_data: Validation data
            test_data: Test data
            
        Returns:
            Dictionary containing split information
        """
        info = {
            'train': {
                'samples': len(train_data),
                'stores': train_data[self.store_col].nunique() if self.store_col in train_data.columns else 0,
                'date_range': self._get_date_range(train_data),
                'ratio': len(train_data) / (len(train_data) + len(val_data) + len(test_data))
            },
            'val': {
                'samples': len(val_data),
                'stores': val_data[self.store_col].nunique() if self.store_col in val_data.columns else 0,
                'date_range': self._get_date_range(val_data),
                'ratio': len(val_data) / (len(train_data) + len(val_data) + len(test_data))
            },
            'test': {
                'samples': len(test_data),
                'stores': test_data[self.store_col].nunique() if self.store_col in test_data.columns else 0,
                'date_range': self._get_date_range(test_data),
                'ratio': len(test_data) / (len(train_data) + len(val_data) + len(test_data))
            }
        }
        
        return info
    
    def _ensure_chronological_order(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Ensure data is sorted chronologically.
        
        Args:
            data: Input DataFrame
            
        Returns:
            Chronologically sorted DataFrame
        """
        # Get date column
        if isinstance(data.index, pd.DatetimeIndex):
            date_col = data.index
        elif self.date_col in data.columns:
            date_col = data[self.date_col]
        else:
            raise ValueError(f"Date column '{self.date_col}' not found and index is not datetime")
        
        # Sort by store and then by date
        if self.store_col in data.columns:
            if isinstance(data.index, pd.DatetimeIndex):
                # Use index name for sorting
                date_col_name = data.index.name or 'Date'
                data_sorted = data.sort_values([self.store_col, date_col_name])
            else:
                data_sorted = data.sort_values([self.store_col, self.date_col])
        else:
            if isinstance(data.index, pd.DatetimeIndex):
                # Sort by date index only
                data_sorted = data.sort_index()
            else:
                data_sorted = data.sort_values(self.date_col)
        
        return data_sorted
    
    def _get_date_range(self, data: pd.DataFrame) -> Tuple[str, str]:
        """
        Get the date range of the data.
        
        Args:
            data: Input DataFrame
            
        Returns:
            Tuple of (min_date, max_date) as strings
        """
        # Get date column
        if isinstance(data.index, pd.DatetimeIndex):
            dates = data.index
        elif self.date_col in data.columns:
            dates = pd.to_datetime(data[self.date_col])
        else:
            return "Unknown", "Unknown"
        
        return str(dates.min()), str(dates.max())
    
    def _log_split_info(self, 
                       train_data: pd.DataFrame,
                       val_data: pd.DataFrame,
                       test_data: pd.DataFrame,
                       train_ratio: float,
                       val_ratio: float,
                       test_ratio: float) -> None:
        """
        Log information about the data split.
        
        Args:
            train_data: Training data
            val_data: Validation data
            test_data: Test data
            train_ratio: Training ratio
            val_ratio: Validation ratio
            test_ratio: Test ratio
        """
        logger.info("Data split completed:")
        logger.info(f"  Train: {len(train_data)} samples ({train_ratio:.1%})")
        logger.info(f"  Val: {len(val_data)} samples ({val_ratio:.1%})")
        logger.info(f"  Test: {len(test_data)} samples ({test_ratio:.1%})")
        
        # Log date ranges
        train_range = self._get_date_range(train_data)
        val_range = self._get_date_range(val_data)
        test_range = self._get_date_range(test_data)
        
        logger.info(f"  Train date range: {train_range[0]} to {train_range[1]}")
        logger.info(f"  Val date range: {val_range[0]} to {val_range[1]}")
        logger.info(f"  Test date range: {test_range[0]} to {test_range[1]}")
        
        # Log store information
        if self.store_col in train_data.columns:
            train_stores = train_data[self.store_col].nunique()
            val_stores = val_data[self.store_col].nunique()
            test_stores = test_data[self.store_col].nunique()
            
            logger.info(f"  Train stores: {train_stores}")
            logger.info(f"  Val stores: {val_stores}")
            logger.info(f"  Test stores: {test_stores}")


# Usage example
if __name__ == "__main__":
    """
    Example usage of the TimeSeriesSplitter
    
    This demonstrates how to use the time series splitter in a script or notebook.
    """
    try:
        # Create sample time series data
        dates = pd.date_range('2020-01-01', '2022-12-31', freq='D')
        stores = [1, 2, 3]
        
        data = []
        for store in stores:
            for date in dates:
                data.append({
                    'Date': date,
                    'Store': store,
                    'Sales': np.random.randint(100, 1000),
                    'Customers': np.random.randint(10, 100),
                    'Promo': np.random.choice([0, 1]),
                    'Open': 1
                })
        
        df = pd.DataFrame(data)
        df.set_index('Date', inplace=True)
        
        # Initialize splitter
        splitter = TimeSeriesSplitter(date_col='Date', store_col='Store')
        
        # Method 1: Split by ratio
        print("=== Split by Ratio ===")
        train, val, test = splitter.split_train_val_test(df, train_ratio=0.7, val_ratio=0.2, test_ratio=0.1)
        
        # Get split information
        split_info = splitter.get_split_info(train, val, test)
        for split_name, info in split_info.items():
            print(f"{split_name.upper()}:")
            print(f"  Samples: {info['samples']}")
            print(f"  Stores: {info['stores']}")
            print(f"  Date range: {info['date_range']}")
            print(f"  Ratio: {info['ratio']:.1%}")
        
        # Method 2: Split by date
        print("\n=== Split by Date ===")
        train_date, val_date, test_date = splitter.split_by_date(
            df, 
            train_end_date='2021-12-31',
            val_end_date='2022-06-30'
        )
        
        print(f"Train: {len(train_date)} samples")
        print(f"Val: {len(val_date)} samples")
        print(f"Test: {len(test_date)} samples")
        
        # Method 3: Time series CV
        print("\n=== Time Series CV ===")
        cv_splits = list(splitter.time_series_cv_split(df, n_splits=3))
        print(f"Generated {len(cv_splits)} CV splits")
        
        for i, (cv_train, cv_test) in enumerate(cv_splits):
            print(f"  Split {i+1}: Train={len(cv_train)}, Test={len(cv_test)}")
        
        # Method 4: Split by store
        print("\n=== Split by Store ===")
        store_splits = splitter.split_by_store(df, train_ratio=0.7, val_ratio=0.2, test_ratio=0.1)
        
        for store_id, splits in store_splits.items():
            print(f"Store {store_id}: Train={len(splits['train'])}, Val={len(splits['val'])}, Test={len(splits['test'])}")
        
    except Exception as e:
        logger.error(f"Error in time series splitting: {e}")
        raise
