"""
Preprocessing Module for Rossmann Store Sales Forecasting

This module provides a structured, object-oriented preprocessing pipeline with
time-series-aware feature engineering and imputation strategies specifically
designed for retail sales forecasting.
"""

import pandas as pd
import numpy as np
from abc import ABC, abstractmethod
from typing import Optional, Dict, Any, List, Union
import logging
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from datetime import datetime, timedelta
import warnings

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')


class BasePreprocessor(ABC):
    """
    Abstract base class for data preprocessors following sklearn-style API.
    
    This class defines the interface that all preprocessors must follow,
    ensuring consistency in fit/transform semantics across different implementations.
    """
    
    def __init__(self):
        """Initialize the preprocessor."""
        self.is_fitted_ = False
        self.feature_names_in_ = None
        self.n_features_in_ = None
        
    @abstractmethod
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> 'BasePreprocessor':
        """
        Fit the preprocessor to the data.
        
        Args:
            X: Input features DataFrame
            y: Optional target variable
            
        Returns:
            self: Fitted preprocessor instance
            
        Raises:
            NotImplementedError: Must be implemented by subclasses
        """
        pass
    
    @abstractmethod
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform the data using fitted parameters.
        
        Args:
            X: Input features DataFrame
            
        Returns:
            pd.DataFrame: Transformed data
            
        Raises:
            NotImplementedError: Must be implemented by subclasses
        """
        pass
    
    def fit_transform(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> pd.DataFrame:
        """
        Fit the preprocessor and transform the data in one step.
        
        Args:
            X: Input features DataFrame
            y: Optional target variable
            
        Returns:
            pd.DataFrame: Transformed data
        """
        return self.fit(X, y).transform(X)
    
    def get_feature_names_out(self) -> List[str]:
        """
        Get output feature names after transformation.
        
        Returns:
            List[str]: Output feature names
        """
        if not self.is_fitted_:
            raise ValueError("Preprocessor must be fitted before getting feature names")
        return self.feature_names_out_
    
    def _validate_input(self, X: pd.DataFrame) -> None:
        """
        Validate input data.
        
        Args:
            X: Input DataFrame to validate
            
        Raises:
            ValueError: If input validation fails
        """
        if not isinstance(X, pd.DataFrame):
            raise ValueError("Input must be a pandas DataFrame")
            
        if X.empty:
            raise ValueError("Input DataFrame is empty")
            
        if self.is_fitted_ and list(X.columns) != self.feature_names_in_:
            raise ValueError(f"Input columns {list(X.columns)} do not match "
                           f"expected columns {self.feature_names_in_}")


class RossmannDataPreprocessor(BasePreprocessor):
    """
    Concrete preprocessor for Rossmann store sales data with time-series-aware operations.
    
    This class implements sophisticated preprocessing strategies including:
    - Time-series-aware missing value imputation
    - Temporal feature engineering
    - Lag and rolling window features
    - Interaction features
    - Proper handling of competition and promotion dates
    """
    
    def __init__(self, 
                 store_id_col: str = 'Store',
                 date_col: str = 'Date',
                 target_col: str = 'Sales',
                 promo_cols: List[str] = ['Promo', 'Promo2'],
                 competition_cols: List[str] = ['CompetitionOpenSinceMonth', 
                                               'CompetitionOpenSinceYear',
                                               'CompetitionDistance']):
        """
        Initialize Rossmann data preprocessor.
        
        Args:
            store_id_col: Name of the store identifier column
            date_col: Name of the date column (should be index)
            target_col: Name of the target variable
            promo_cols: List of promotion-related columns
            competition_cols: List of competition-related columns
        """
        super().__init__()
        self.store_id_col = store_id_col
        self.date_col = date_col
        self.target_col = target_col
        self.promo_cols = promo_cols
        self.competition_cols = competition_cols
        
        # Storage for fitted parameters
        self.imputers_ = {}
        self.scalers_ = {}
        self.encoders_ = {}
        self.feature_names_out_ = []
        
        # Feature engineering parameters
        self.lag_features_ = [1, 7, 30]  # Default lags
        self.rolling_windows_ = [7, 30]  # Default rolling windows
        
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> 'RossmannDataPreprocessor':
        """
        Fit the preprocessor to the data.
        
        Args:
            X: Input features DataFrame
            y: Optional target variable (Sales)
            
        Returns:
            self: Fitted preprocessor instance
        """
        logger.info("Fitting RossmannDataPreprocessor...")
        
        self._validate_input(X)
        
        # Convert categorical columns to object type to avoid immutable category issues
        X_processed = X.copy()
        categorical_cols = X_processed.select_dtypes(include=['category']).columns
        for col in categorical_cols:
            X_processed[col] = X_processed[col].astype('object')
        
        # Store input feature information
        self.feature_names_in_ = list(X_processed.columns)
        self.n_features_in_ = X_processed.shape[1]
        
        # Fit imputation strategies
        self._fit_imputers(X_processed)
        
        # Fit encoders for categorical variables
        self._fit_encoders(X_processed)
        
        # Fit scalers for numeric variables
        self._fit_scalers(X_processed)
        
        # Store target information if provided
        if y is not None:
            self._fit_target_encoder(y)
        
        self.is_fitted_ = True
        logger.info("Preprocessor fitted successfully")
        
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform the data using fitted preprocessing steps.
        
        Args:
            X: Input features DataFrame
            
        Returns:
            pd.DataFrame: Transformed DataFrame
        """
        if not self.is_fitted_:
            raise ValueError("Preprocessor must be fitted before transform")
        
        logger.info("Transforming data...")
        
        # Convert categorical columns to object type to avoid immutable category issues
        X_transformed = X.copy()
        categorical_cols = X_transformed.select_dtypes(include=['category']).columns
        for col in categorical_cols:
            X_transformed[col] = X_transformed[col].astype('object')
        
        # Apply imputation
        X_transformed = self._apply_imputation(X_transformed)
        
        # Apply categorical encoding
        X_transformed = self._apply_encoding(X_transformed)
        
        # Apply scaling only to columns that were fitted
        X_transformed = self._apply_scaling(X_transformed)
        
        logger.info(f"Data transformed successfully. Shape: {X_transformed.shape}")
        X_transformed = self._add_lag_features(X_transformed)
        
        # Add rolling window features
        X_transformed = self._add_rolling_features(X_transformed)
        
        # Add interaction features
        X_transformed = self._add_interaction_features(X_transformed)
        
        # Update feature names
        self.feature_names_out_ = list(X_transformed.columns)
        
        logger.info(f"Data transformed. Final shape: {X_transformed.shape}")
        return X_transformed
    
    def _fit_imputers(self, X: pd.DataFrame) -> None:
        """
        Fit imputation strategies for missing values.
        
        Args:
            X: Input DataFrame for fitting imputers
        """
        logger.info("Fitting imputation strategies...")
        
        # Competition distance imputation (use median for robustness)
        if 'CompetitionDistance' in X.columns:
            median_distance = X['CompetitionDistance'].median()
            self.imputers_['CompetitionDistance'] = {
                'strategy': 'constant',
                'fill_value': median_distance
            }
        
        # Competition open dates imputation (domain-informed defaults)
        for col in ['CompetitionOpenSinceMonth', 'CompetitionOpenSinceYear']:
            if col in X.columns:
                # Use domain knowledge: assume no competition if missing
                self.imputers_[col] = {
                    'strategy': 'constant',
                    'fill_value': 0  # Indicates no competition opened
                }
        
        # Promo2 dates imputation (domain-informed defaults)
        for col in ['Promo2SinceWeek', 'Promo2SinceYear']:
            if col in X.columns:
                # Use domain knowledge: assume no Promo2 if missing
                self.imputers_[col] = {
                    'strategy': 'constant',
                    'fill_value': 0  # Indicates no Promo2 started
                }
        
        # PromoInterval imputation
        if 'PromoInterval' in X.columns:
            self.imputers_['PromoInterval'] = {
                'strategy': 'constant',
                'fill_value': 'None'  # Indicates no Promo2 interval
            }
    
    def _fit_encoders(self, X: pd.DataFrame) -> None:
        """
        Fit encoders for categorical variables.
        
        Args:
            X: Input DataFrame for fitting encoders
        """
        logger.info("Fitting categorical encoders...")
        
        categorical_cols = X.select_dtypes(include=['object', 'category']).columns
        
        for col in categorical_cols:
            if col not in [self.store_id_col, self.date_col]:
                encoder = LabelEncoder()
                # Handle missing values by filling with 'Missing'
                valid_values = X[col].fillna('Missing')
                
                # Ensure 'Missing' is included in the categories
                unique_values = valid_values.unique()
                if 'Missing' not in unique_values:
                    # Add 'Missing' to ensure it's always available
                    valid_values = pd.concat([valid_values, pd.Series(['Missing'])])
                
                encoder.fit(valid_values)
                self.encoders_[col] = encoder
    
    def _fit_scalers(self, X: pd.DataFrame) -> None:
        """
        Fit scalers for numeric variables.
        
        Args:
            X: Input DataFrame for fitting scalers
        """
        logger.info("Fitting numeric scalers...")
        
        # Select numeric columns (excluding target and ID columns)
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        exclude_cols = [self.store_id_col, self.target_col] + self.promo_cols
        numeric_cols = [col for col in numeric_cols if col not in exclude_cols]
        
        if numeric_cols:
            scaler = StandardScaler()
            scaler.fit(X[numeric_cols].fillna(0))  # Fill NaN with 0 for scaling
            self.scalers_['numeric'] = scaler
    
    def _fit_target_encoder(self, y: pd.Series) -> None:
        """
        Fit target encoder if needed.
        
        Args:
            y: Target variable
        """
        # Store target statistics for potential use in feature engineering
        self.target_stats_ = {
            'mean': y.mean(),
            'std': y.std(),
            'min': y.min(),
            'max': y.max()
        }
    
    def _apply_imputation(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Apply fitted imputation strategies.
        
        Args:
            X: Input DataFrame
            
        Returns:
            pd.DataFrame: DataFrame with imputed values
        """
        X_imputed = X.copy()
        
        for col, imputer_config in self.imputers_.items():
            if col in X_imputed.columns:
                strategy = imputer_config['strategy']
                fill_value = imputer_config['fill_value']
                
                if strategy == 'constant':
                    X_imputed[col] = X_imputed[col].fillna(fill_value)
                elif strategy == 'median':
                    X_imputed[col] = X_imputed[col].fillna(X_imputed[col].median())
                elif strategy == 'mean':
                    X_imputed[col] = X_imputed[col].fillna(X_imputed[col].mean())
        
        return X_imputed
    
    def _apply_encoding(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Apply fitted categorical encoders.
        
        Args:
            X: Input DataFrame
            
        Returns:
            pd.DataFrame: DataFrame with encoded categorical variables
        """
        X_encoded = X.copy()
        
        for col, encoder in self.encoders_.items():
            if col in X_encoded.columns:
                # Handle missing values and unseen categories
                valid_values = X_encoded[col].fillna('Missing')
                
                # Check for unseen categories and handle them
                unique_values = set(valid_values.unique())
                known_categories = set(encoder.classes_)
                
                # Mark unseen categories as 'Missing'
                unseen_mask = ~valid_values.isin(known_categories)
                valid_values = valid_values.copy()
                valid_values[unseen_mask] = 'Missing'
                
                # Ensure 'Missing' is in the encoder classes
                if 'Missing' not in encoder.classes_:
                    # Add 'Missing' to the encoder if not present
                    encoder.classes_ = np.append(encoder.classes_, 'Missing')
                
                X_encoded[col] = encoder.transform(valid_values)
        
        return X_encoded
    
    def _apply_scaling(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Apply fitted scalers to numeric variables.
        
        Args:
            X: Input DataFrame
            
        Returns:
            pd.DataFrame: DataFrame with scaled numeric variables
        """
        X_scaled = X.copy()
        
        for col, scaler in self.scalers_.items():
            if col in X_scaled.columns:
                # Only scale columns that exist
                X_scaled[col] = scaler.transform(X_scaled[[col]].fillna(0))
        
        return X_scaled
    
    def _add_temporal_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Add temporal features based on date information.
        
        Args:
            X: Input DataFrame
            
        Returns:
            pd.DataFrame: DataFrame with temporal features added
        """
        X_temporal = X.copy()
        
        # Ensure we have a datetime index
        if not isinstance(X_temporal.index, pd.DatetimeIndex):
            if self.date_col in X_temporal.columns:
                X_temporal.index = pd.to_datetime(X_temporal[self.date_col])
            else:
                raise ValueError("No datetime information found")
        
        # Add basic temporal features
        X_temporal['day_of_week'] = X_temporal.index.dayofweek
        X_temporal['month'] = X_temporal.index.month
        X_temporal['quarter'] = X_temporal.index.quarter
        X_temporal['year'] = X_temporal.index.year
        X_temporal['day_of_month'] = X_temporal.index.day
        X_temporal['week_of_year'] = X_temporal.index.isocalendar().week
        
        # Add boolean features
        X_temporal['is_weekend'] = (X_temporal.index.dayofweek >= 5).astype(int)
        X_temporal['is_month_start'] = X_temporal.index.is_month_start.astype(int)
        X_temporal['is_month_end'] = X_temporal.index.is_month_end.astype(int)
        
        return X_temporal
    
    def _add_competition_promo_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Add competition and promotion indicator features.
        
        Args:
            X: Input DataFrame
            
        Returns:
            pd.DataFrame: DataFrame with competition/promo features added
        """
        X_features = X.copy()
        
        # Ensure we have date information
        if not isinstance(X_features.index, pd.DatetimeIndex):
            X_features.index = pd.to_datetime(X_features.index)
        
        # Competition has opened indicator
        if all(col in X_features.columns for col in ['CompetitionOpenSinceMonth', 'CompetitionOpenSinceYear']):
            # Create competition open date
            competition_open_date = pd.to_datetime(
                X_features['CompetitionOpenSinceYear'].astype(int).astype(str) + '-' +
                X_features['CompetitionOpenSinceMonth'].astype(int).astype(str) + '-01',
                errors='coerce'
            )
            
            # Competition has opened if current date >= competition open date
            X_features['competition_has_opened'] = (
                (X_features.index >= competition_open_date) & 
                (X_features['CompetitionOpenSinceYear'] > 0)
            ).astype(int)
        
        # Promo2 active indicator
        if all(col in X_features.columns for col in ['Promo2SinceWeek', 'Promo2SinceYear', 'PromoInterval']):
            # Create Promo2 start date
            promo2_start_date = pd.to_datetime(
                X_features['Promo2SinceYear'].astype(int).astype(str) + '-W' +
                X_features['Promo2SinceWeek'].astype(int).astype(str),
                errors='coerce'
            )
            
            # Basic Promo2 active check (simplified - assumes continuous after start)
            X_features['promo2_active'] = (
                (X_features.index >= promo2_start_date) & 
                (X_features['Promo2'] == 1)
            ).astype(int)
        
        return X_features
    
    def _add_lag_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Add lag features for sales data.
        
        Args:
            X: Input DataFrame
            
        Returns:
            pd.DataFrame: DataFrame with lag features added
        """
        X_lagged = X.copy()
        
        # Sort by store and date for proper lag calculation
        if isinstance(X_lagged.index, pd.DatetimeIndex):
            date_col_name = X_lagged.index.name if X_lagged.index.name is not None else 'Date'
            X_lagged = X_lagged.sort_values([self.store_id_col, date_col_name])
        else:
            # If no datetime index, sort by store only
            X_lagged = X_lagged.sort_values([self.store_id_col])
        
        # Add lag features per store
        for lag in self.lag_features_:
            if self.target_col in X_lagged.columns:
                lag_col = f'{self.target_col}_lag_{lag}'
                X_lagged[lag_col] = X_lagged.groupby(self.store_id_col)[self.target_col].shift(lag)
        
        return X_lagged
    
    def _add_rolling_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Add rolling window features for sales data.
        
        Args:
            X: Input DataFrame
            
        Returns:
            pd.DataFrame: DataFrame with rolling features added
        """
        X_rolling = X.copy()
        
        # Sort by store and date for proper rolling calculation
        if isinstance(X_rolling.index, pd.DatetimeIndex):
            date_col_name = X_rolling.index.name if X_rolling.index.name is not None else 'Date'
            X_rolling = X_rolling.sort_values([self.store_id_col, date_col_name])
        else:
            # If no datetime index, sort by store only
            X_rolling = X_rolling.sort_values([self.store_id_col])
        
        # Add rolling features per store
        for window in self.rolling_windows_:
            if self.target_col in X_rolling.columns:
                # Rolling mean
                mean_col = f'{self.target_col}_rolling_mean_{window}'
                X_rolling[mean_col] = X_rolling.groupby(self.store_id_col)[self.target_col] \
                                    .rolling(window=window, min_periods=1).mean().values
                
                # Rolling standard deviation
                std_col = f'{self.target_col}_rolling_std_{window}'
                X_rolling[std_col] = X_rolling.groupby(self.store_id_col)[self.target_col] \
                                   .rolling(window=window, min_periods=1).std().values
        
        return X_rolling
    
    def _add_interaction_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Add interaction features between variables.
        
        Args:
            X: Input DataFrame
            
        Returns:
            pd.DataFrame: DataFrame with interaction features added
        """
        X_interactions = X.copy()
        
        # Promo and holiday interactions
        if 'Promo' in X_interactions.columns and 'StateHoliday' in X_interactions.columns:
            X_interactions['promo__holiday'] = (
                X_interactions['Promo'] * X_interactions['StateHoliday']
            )
        
        # Promo and weekend interactions
        if 'Promo' in X_interactions.columns and 'is_weekend' in X_interactions.columns:
            X_interactions['promo__weekend'] = (
                X_interactions['Promo'] * X_interactions['is_weekend']
            )
        
        # State holiday and school holiday interactions
        if 'StateHoliday' in X_interactions.columns and 'SchoolHoliday' in X_interactions.columns:
            X_interactions['state_holiday__school_holiday'] = (
                X_interactions['StateHoliday'] * X_interactions['SchoolHoliday']
            )
        
        # Competition and promo interactions
        if 'competition_has_opened' in X_interactions.columns and 'Promo' in X_interactions.columns:
            X_interactions['competition__promo'] = (
                X_interactions['competition_has_opened'] * X_interactions['Promo']
            )
        
        return X_interactions


# Usage example
if __name__ == "__main__":
    """
    Example usage of the RossmannDataPreprocessor
    
    This demonstrates how to use the preprocessor in a script or notebook.
    """
    try:
        # This would typically be loaded using the RossmannDataLoader
        from src.data.ingest import RossmannDataLoader
        
        # Load data
        loader = RossmannDataLoader(data_path="data")
        data = loader.load_data()
        
        # Initialize preprocessor
        preprocessor = RossmannDataPreprocessor(
            store_id_col='Store',
            date_col='Date',
            target_col='Sales'
        )
        
        # Fit and transform data
        processed_data = preprocessor.fit_transform(data)
        
        # Display information
        print(f"Original data shape: {data.shape}")
        print(f"Processed data shape: {processed_data.shape}")
        print(f"New features added: {len(processed_data.columns) - len(data.columns)}")
        
        # Show some engineered features
        new_features = [col for col in processed_data.columns if col not in data.columns]
        print(f"\nNew features: {new_features[:10]}...")  # Show first 10
        
        # Display sample of processed data
        print("\nSample of processed data:")
        print(processed_data.head())
        
    except Exception as e:
        logger.error(f"Error in preprocessing: {e}")
        raise
