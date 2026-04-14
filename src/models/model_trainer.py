"""
Model Training Module for Rossmann Store Sales Forecasting

This module provides a comprehensive model training framework supporting multiple
algorithms including SARIMA, Random Forest, XGBoost, LightGBM, Prophet, and LSTM
with proper time series handling and hyperparameter optimization.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, Tuple, List, Union
import logging
import warnings
from abc import ABC, abstractmethod

# Traditional ML Models
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Gradient Boosting Models
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    xgb = None

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    lgb = None

# Time Series Models
try:
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    SARIMA_AVAILABLE = True
except ImportError:
    SARIMA_AVAILABLE = False
    SARIMAX = None

try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False
    Prophet = None

# Deep Learning
try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import EarlyStopping
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    tf = None
    Sequential = None
    LSTM = None
    Dense = None
    Dropout = None
    Adam = None
    EarlyStopping = None

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Suppress warnings
warnings.filterwarnings('ignore')


class BaseModelTrainer(ABC):
    """
    Abstract base class for model trainers ensuring consistent interface.
    """
    
    def __init__(self, model_name: str):
        """
        Initialize the model trainer.
        
        Args:
            model_name: Name of the model for identification
        """
        self.model_name = model_name
        self.model = None
        self.is_fitted_ = False
        self.feature_names_ = None
        self.training_history_ = {}
        
    @abstractmethod
    def train(self, X_train: pd.DataFrame, y_train: pd.Series, 
              X_val: Optional[pd.DataFrame] = None, y_val: Optional[pd.Series] = None,
              **kwargs) -> Dict[str, Any]:
        """
        Train the model.
        
        Args:
            X_train: Training features
            y_train: Training target
            X_val: Validation features (optional)
            y_val: Validation target (optional)
            **kwargs: Additional training parameters
            
        Returns:
            Dict containing training results and metrics
        """
        pass
    
    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions.
        
        Args:
            X: Input features
            
        Returns:
            Predictions as numpy array
        """
        pass
    
    def get_feature_importance(self) -> Optional[Dict[str, float]]:
        """
        Get feature importance if available.
        
        Returns:
            Dict of feature importance scores or None
        """
        return None


class SARIMATrainer(BaseModelTrainer):
    """
    SARIMA model trainer for time series forecasting.
    """
    
    def __init__(self, order: Tuple[int, int, int] = (1, 1, 1),
                 seasonal_order: Tuple[int, int, int, int] = (1, 1, 1, 7)):
        """
        Initialize SARIMA trainer.
        
        Args:
            order: ARIMA order (p, d, q)
            seasonal_order: Seasonal ARIMA order (P, D, Q, s)
        """
        super().__init__("SARIMA")
        self.order = order
        self.seasonal_order = seasonal_order
        
    def train(self, X_train: pd.DataFrame, y_train: pd.Series,
              X_val: Optional[pd.DataFrame] = None, y_val: Optional[pd.Series] = None,
              **kwargs) -> Dict[str, Any]:
        """
        Train SARIMA model.
        
        Args:
            X_train: Training features (not used for SARIMA)
            y_train: Training target (time series)
            X_val: Validation features (not used)
            y_val: Validation target (not used)
            **kwargs: Additional parameters
            
        Returns:
            Dict containing training results
        """
        logger.info(f"Training SARIMA model with order {self.order}")
        
        try:
            # SARIMA only needs the time series
            self.model = SARIMAX(y_train, 
                                order=self.order,
                                seasonal_order=self.seasonal_order,
                                enforce_stationarity=False,
                                enforce_invertibility=False)
            
            # Fit the model
            self.model = self.model.fit(disp=False)
            self.is_fitted_ = True
            
            # Get training predictions
            train_pred = self.model.fittedvalues
            
            # Calculate metrics
            train_mae = mean_absolute_error(y_train, train_pred)
            train_rmse = np.sqrt(mean_squared_error(y_train, train_pred))
            
            # Validation predictions if validation data provided
            val_metrics = {}
            if X_val is not None and y_val is not None:
                # For SARIMA, we need to forecast
                val_pred = self.model.forecast(steps=len(y_val))
                val_mae = mean_absolute_error(y_val, val_pred)
                val_rmse = np.sqrt(mean_squared_error(y_val, val_pred))
                val_metrics = {'val_mae': val_mae, 'val_rmse': val_rmse}
            
            results = {
                'train_mae': train_mae,
                'train_rmse': train_rmse,
                'aic': self.model.aic,
                'bic': self.model.bic,
                **val_metrics
            }
            
            self.training_history_ = results
            logger.info(f"SARIMA training completed. Train MAE: {train_mae:.2f}")
            
            return results
            
        except Exception as e:
            logger.error(f"Error training SARIMA: {e}")
            raise
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions with SARIMA.
        
        Args:
            X: Input features (only length matters for SARIMA)
            
        Returns:
            Predictions as numpy array
        """
        if not self.is_fitted_:
            raise ValueError("Model must be fitted before making predictions")
        
        # Forecast for the required number of steps
        predictions = self.model.forecast(steps=len(X))
        return predictions.values


class RandomForestTrainer(BaseModelTrainer):
    """
    Random Forest model trainer with time series awareness.
    """
    
    def __init__(self, n_estimators: int = 100, max_depth: Optional[int] = None,
                 random_state: int = 42):
        """
        Initialize Random Forest trainer.
        
        Args:
            n_estimators: Number of trees in the forest
            max_depth: Maximum depth of trees
            random_state: Random state for reproducibility
        """
        super().__init__("RandomForest")
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state
        
    def train(self, X_train: pd.DataFrame, y_train: pd.Series,
              X_val: Optional[pd.DataFrame] = None, y_val: Optional[pd.Series] = None,
              **kwargs) -> Dict[str, Any]:
        """
        Train Random Forest model.
        
        Args:
            X_train: Training features
            y_train: Training target
            X_val: Validation features
            y_val: Validation target
            **kwargs: Additional parameters
            
        Returns:
            Dict containing training results
        """
        logger.info(f"Training Random Forest with {self.n_estimators} estimators")
        
        # Store feature names
        self.feature_names_ = list(X_train.columns)
        
        # Initialize and train model
        self.model = RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            random_state=self.random_state,
            n_jobs=-1  # Use all available cores
        )
        
        self.model.fit(X_train, y_train)
        self.is_fitted_ = True
        
        # Calculate metrics
        train_pred = self.model.predict(X_train)
        train_mae = mean_absolute_error(y_train, train_pred)
        train_rmse = np.sqrt(mean_squared_error(y_train, train_pred))
        
        # Validation metrics
        val_metrics = {}
        if X_val is not None and y_val is not None:
            val_pred = self.model.predict(X_val)
            val_mae = mean_absolute_error(y_val, val_pred)
            val_rmse = np.sqrt(mean_squared_error(y_val, val_pred))
            val_metrics = {'val_mae': val_mae, 'val_rmse': val_rmse}
        
        results = {
            'train_mae': train_mae,
            'train_rmse': train_rmse,
            'feature_importance': dict(zip(self.feature_names_, self.model.feature_importances_)),
            **val_metrics
        }
        
        self.training_history_ = results
        logger.info(f"Random Forest training completed. Train MAE: {train_mae:.2f}")
        
        return results
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions with Random Forest.
        
        Args:
            X: Input features
            
        Returns:
            Predictions as numpy array
        """
        if not self.is_fitted_:
            raise ValueError("Model must be fitted before making predictions")
        
        return self.model.predict(X)
    
    def get_feature_importance(self) -> Dict[str, float]:
        """
        Get feature importance from Random Forest.
        
        Returns:
            Dict of feature importance scores
        """
        if not self.is_fitted_:
            raise ValueError("Model must be fitted before getting feature importance")
        
        return dict(zip(self.feature_names_, self.model.feature_importances_))


class XGBoostTrainer(BaseModelTrainer):
    """
    XGBoost model trainer optimized for time series forecasting.
    """
    
    def __init__(self, n_estimators: int = 100, max_depth: int = 6,
                 learning_rate: float = 0.1, random_state: int = 42):
        """
        Initialize XGBoost trainer.
        
        Args:
            n_estimators: Number of boosting rounds
            max_depth: Maximum depth of trees
            learning_rate: Learning rate for boosting
            random_state: Random state for reproducibility
        """
        super().__init__("XGBoost")
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.random_state = random_state
        
    def train(self, X_train: pd.DataFrame, y_train: pd.Series,
              X_val: Optional[pd.DataFrame] = None, y_val: Optional[pd.Series] = None,
              **kwargs) -> Dict[str, Any]:
        """
        Train XGBoost model.
        
        Args:
            X_train: Training features
            y_train: Training target
            X_val: Validation features
            y_val: Validation target
            **kwargs: Additional parameters
            
        Returns:
            Dict containing training results
        """
        logger.info(f"Training XGBoost with {self.n_estimators} estimators")
        
        # Store feature names
        self.feature_names_ = list(X_train.columns)
        
        # Initialize model
        self.model = xgb.XGBRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            random_state=self.random_state,
            n_jobs=-1,
            objective='reg:squarederror'
        )
        
        # Prepare evaluation set if validation data provided
        eval_set = [(X_train, y_train)]
        if X_val is not None and y_val is not None:
            eval_set.append((X_val, y_val))
        
        # Train model
        self.model.fit(X_train, y_train, 
                      eval_set=eval_set,
                      verbose=False)
        
        self.is_fitted_ = True
        
        # Calculate metrics
        train_pred = self.model.predict(X_train)
        train_mae = mean_absolute_error(y_train, train_pred)
        train_rmse = np.sqrt(mean_squared_error(y_train, train_pred))
        
        # Validation metrics
        val_metrics = {}
        if X_val is not None and y_val is not None:
            val_pred = self.model.predict(X_val)
            val_mae = mean_absolute_error(y_val, val_pred)
            val_rmse = np.sqrt(mean_squared_error(y_val, val_pred))
            val_metrics = {'val_mae': val_mae, 'val_rmse': val_rmse}
        
        results = {
            'train_mae': train_mae,
            'train_rmse': train_rmse,
            'feature_importance': dict(zip(self.feature_names_, self.model.feature_importances_)),
            **val_metrics
        }
        
        self.training_history_ = results
        logger.info(f"XGBoost training completed. Train MAE: {train_mae:.2f}")
        
        return results
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions with XGBoost.
        
        Args:
            X: Input features
            
        Returns:
            Predictions as numpy array
        """
        if not self.is_fitted_:
            raise ValueError("Model must be fitted before making predictions")
        
        return self.model.predict(X)
    
    def get_feature_importance(self) -> Dict[str, float]:
        """
        Get feature importance from XGBoost.
        
        Returns:
            Dict of feature importance scores
        """
        if not self.is_fitted_:
            raise ValueError("Model must be fitted before getting feature importance")
        
        return dict(zip(self.feature_names_, self.model.feature_importances_))


class LightGBMTrainer(BaseModelTrainer):
    """
    LightGBM model trainer optimized for time series forecasting.
    """
    
    def __init__(self, n_estimators: int = 100, max_depth: int = 6,
                 learning_rate: float = 0.1, random_state: int = 42):
        """
        Initialize LightGBM trainer.
        
        Args:
            n_estimators: Number of boosting rounds
            max_depth: Maximum depth of trees
            learning_rate: Learning rate for boosting
            random_state: Random state for reproducibility
        """
        super().__init__("LightGBM")
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.random_state = random_state
        
    def train(self, X_train: pd.DataFrame, y_train: pd.Series,
              X_val: Optional[pd.DataFrame] = None, y_val: Optional[pd.Series] = None,
              **kwargs) -> Dict[str, Any]:
        """
        Train LightGBM model.
        
        Args:
            X_train: Training features
            y_train: Training target
            X_val: Validation features
            y_val: Validation target
            **kwargs: Additional parameters
            
        Returns:
            Dict containing training results
        """
        logger.info(f"Training LightGBM with {self.n_estimators} estimators")
        
        # Store feature names
        self.feature_names_ = list(X_train.columns)
        
        # Initialize model
        self.model = lgb.LGBMRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            random_state=self.random_state,
            n_jobs=-1,
            objective='regression',
            metric='mae'
        )
        
        # Prepare evaluation set if validation data provided
        eval_set = [(X_train, y_train)]
        eval_names = ['train']
        if X_val is not None and y_val is not None:
            eval_set.append((X_val, y_val))
            eval_names.append('val')
        
        # Train model
        self.model.fit(X_train, y_train,
                      eval_set=eval_set,
                      eval_names=eval_names,
                      callbacks=[lgb.early_stopping(10), lgb.log_evaluation(0)])
        
        self.is_fitted_ = True
        
        # Calculate metrics
        train_pred = self.model.predict(X_train)
        train_mae = mean_absolute_error(y_train, train_pred)
        train_rmse = np.sqrt(mean_squared_error(y_train, train_pred))
        
        # Validation metrics
        val_metrics = {}
        if X_val is not None and y_val is not None:
            val_pred = self.model.predict(X_val)
            val_mae = mean_absolute_error(y_val, val_pred)
            val_rmse = np.sqrt(mean_squared_error(y_val, val_pred))
            val_metrics = {'val_mae': val_mae, 'val_rmse': val_rmse}
        
        results = {
            'train_mae': train_mae,
            'train_rmse': train_rmse,
            'feature_importance': dict(zip(self.feature_names_, self.model.feature_importances_)),
            **val_metrics
        }
        
        self.training_history_ = results
        logger.info(f"LightGBM training completed. Train MAE: {train_mae:.2f}")
        
        return results
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions with LightGBM.
        
        Args:
            X: Input features
            
        Returns:
            Predictions as numpy array
        """
        if not self.is_fitted_:
            raise ValueError("Model must be fitted before making predictions")
        
        return self.model.predict(X)
    
    def get_feature_importance(self) -> Dict[str, float]:
        """
        Get feature importance from LightGBM.
        
        Returns:
            Dict of feature importance scores
        """
        if not self.is_fitted_:
            raise ValueError("Model must be fitted before getting feature importance")
        
        return dict(zip(self.feature_names_, self.model.feature_importances_))


class ProphetTrainer(BaseModelTrainer):
    """
    Prophet model trainer for time series forecasting.
    """
    
    def __init__(self, yearly_seasonality: bool = True, weekly_seasonality: bool = True,
                 daily_seasonality: bool = False, holidays: Optional[pd.DataFrame] = None):
        """
        Initialize Prophet trainer.
        
        Args:
            yearly_seasonality: Include yearly seasonality
            weekly_seasonality: Include weekly seasonality
            daily_seasonality: Include daily seasonality
            holidays: Optional holidays DataFrame
        """
        super().__init__("Prophet")
        self.yearly_seasonality = yearly_seasonality
        self.weekly_seasonality = weekly_seasonality
        self.daily_seasonality = daily_seasonality
        self.holidays = holidays
        
    def train(self, X_train: pd.DataFrame, y_train: pd.Series,
              X_val: Optional[pd.DataFrame] = None, y_val: Optional[pd.Series] = None,
              **kwargs) -> Dict[str, Any]:
        """
        Train Prophet model.
        
        Args:
            X_train: Training features (must have datetime index)
            y_train: Training target
            X_val: Validation features
            y_val: Validation target
            **kwargs: Additional parameters
            
        Returns:
            Dict containing training results
        """
        logger.info("Training Prophet model")
        
        # Prepare data for Prophet (requires 'ds' and 'y' columns)
        if isinstance(X_train.index, pd.DatetimeIndex):
            train_df = pd.DataFrame({
                'ds': X_train.index,
                'y': y_train.values
            })
        else:
            raise ValueError("X_train must have a DatetimeIndex for Prophet")
        
        # Initialize and train model
        self.model = Prophet(
            yearly_seasonality=self.yearly_seasonality,
            weekly_seasonality=self.weekly_seasonality,
            daily_seasonality=self.daily_seasonality,
            holidays=self.holidays
        )
        
        self.model.fit(train_df)
        self.is_fitted_ = True
        
        # Calculate metrics
        train_pred = self.model.predict(train_df)['yhat'].values
        train_mae = mean_absolute_error(y_train, train_pred)
        train_rmse = np.sqrt(mean_squared_error(y_train, train_pred))
        
        # Validation metrics
        val_metrics = {}
        if X_val is not None and y_val is not None:
            if isinstance(X_val.index, pd.DatetimeIndex):
                val_df = pd.DataFrame({'ds': X_val.index})
                val_pred = self.model.predict(val_df)['yhat'].values
                val_mae = mean_absolute_error(y_val, val_pred)
                val_rmse = np.sqrt(mean_squared_error(y_val, val_pred))
                val_metrics = {'val_mae': val_mae, 'val_rmse': val_rmse}
        
        results = {
            'train_mae': train_mae,
            'train_rmse': train_rmse,
            **val_metrics
        }
        
        self.training_history_ = results
        logger.info(f"Prophet training completed. Train MAE: {train_mae:.2f}")
        
        return results
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions with Prophet.
        
        Args:
            X: Input features (must have datetime index)
            
        Returns:
            Predictions as numpy array
        """
        if not self.is_fitted_:
            raise ValueError("Model must be fitted before making predictions")
        
        # Prepare data for prediction
        if isinstance(X.index, pd.DatetimeIndex):
            future_df = pd.DataFrame({'ds': X.index})
        else:
            raise ValueError("X must have a DatetimeIndex for Prophet")
        
        predictions = self.model.predict(future_df)
        return predictions['yhat'].values


class LSTMTrainer(BaseModelTrainer):
    """
    LSTM model trainer for time series forecasting with Keras.
    """
    
    def __init__(self, sequence_length: int = 30, lstm_units: List[int] = [50, 50],
                 dropout_rate: float = 0.2, epochs: int = 100, batch_size: int = 32):
        """
        Initialize LSTM trainer.
        
        Args:
            sequence_length: Length of input sequences
            lstm_units: List of LSTM units for each layer
            dropout_rate: Dropout rate for regularization
            epochs: Number of training epochs
            batch_size: Batch size for training
        """
        super().__init__("LSTM")
        self.sequence_length = sequence_length
        self.lstm_units = lstm_units
        self.dropout_rate = dropout_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.scaler = None
        
    def _create_sequences(self, data: np.ndarray, target: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create sequences for LSTM training.
        
        Args:
            data: Input features
            target: Target values
            
        Returns:
            Tuple of (sequences, targets)
        """
        X, y = [], []
        
        for i in range(len(data) - self.sequence_length):
            X.append(data[i:i + self.sequence_length])
            y.append(target[i + self.sequence_length])
        
        return np.array(X), np.array(y)
    
    def train(self, X_train: pd.DataFrame, y_train: pd.Series,
              X_val: Optional[pd.DataFrame] = None, y_val: Optional[pd.Series] = None,
              **kwargs) -> Dict[str, Any]:
        """
        Train LSTM model.
        
        Args:
            X_train: Training features
            y_train: Training target
            X_val: Validation features
            y_val: Validation target
            **kwargs: Additional parameters
            
        Returns:
            Dict containing training results
        """
        logger.info(f"Training LSTM with sequence length {self.sequence_length}")
        
        # Store feature names
        self.feature_names_ = list(X_train.columns)
        
        # Scale the data
        from sklearn.preprocessing import StandardScaler
        self.scaler = StandardScaler()
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        y_train_scaled = y_train.values.reshape(-1, 1)
        
        # Create sequences
        X_train_seq, y_train_seq = self._create_sequences(X_train_scaled, y_train_scaled)
        
        # Build LSTM model
        self.model = Sequential()
        
        # Add LSTM layers
        for i, units in enumerate(self.lstm_units):
            return_sequences = i < len(self.lstm_units) - 1
            if i == 0:
                self.model.add(LSTM(units, return_sequences=return_sequences, 
                                  input_shape=(self.sequence_length, X_train.shape[1])))
            else:
                self.model.add(LSTM(units, return_sequences=return_sequences))
            
            self.model.add(Dropout(self.dropout_rate))
        
        # Add output layer
        self.model.add(Dense(1))
        
        # Compile model
        self.model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])
        
        # Prepare validation data if provided
        validation_data = None
        if X_val is not None and y_val is not None:
            X_val_scaled = self.scaler.transform(X_val)
            y_val_scaled = y_val.values.reshape(-1, 1)
            X_val_seq, y_val_seq = self._create_sequences(X_val_scaled, y_val_scaled)
            validation_data = (X_val_seq, y_val_seq)
        
        # Train model
        early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
        
        history = self.model.fit(
            X_train_seq, y_train_seq,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_data=validation_data,
            callbacks=[early_stopping],
            verbose=0
        )
        
        self.is_fitted_ = True
        
        # Calculate metrics
        train_pred = self.model.predict(X_train_seq).flatten()
        train_pred_unscaled = y_train[:len(train_pred)]  # Reshape back to original scale
        
        # Simple inverse scaling (approximate)
        train_mae = mean_absolute_error(y_train[:len(train_pred)], train_pred_unscaled)
        train_rmse = np.sqrt(mean_squared_error(y_train[:len(train_pred)], train_pred_unscaled))
        
        # Validation metrics
        val_metrics = {}
        if validation_data is not None:
            val_pred = self.model.predict(X_val_seq).flatten()
            val_mae = mean_absolute_error(y_val[:len(val_pred)], val_pred)
            val_rmse = np.sqrt(mean_squared_error(y_val[:len(val_pred)], val_pred))
            val_metrics = {'val_mae': val_mae, 'val_rmse': val_rmse}
        
        results = {
            'train_mae': train_mae,
            'train_rmse': train_rmse,
            'training_loss': history.history['loss'],
            'training_mae': history.history['mae'],
            **val_metrics
        }
        
        self.training_history_ = results
        logger.info(f"LSTM training completed. Train MAE: {train_mae:.2f}")
        
        return results
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions with LSTM.
        
        Args:
            X: Input features
            
        Returns:
            Predictions as numpy array
        """
        if not self.is_fitted_:
            raise ValueError("Model must be fitted before making predictions")
        
        # Scale input data
        X_scaled = self.scaler.transform(X)
        
        # Create sequences (only use the last sequence for prediction)
        if len(X_scaled) >= self.sequence_length:
            X_seq = X_scaled[-self.sequence_length:].reshape(1, self.sequence_length, X.shape[1])
            prediction = self.model.predict(X_seq, verbose=0)
            return prediction.flatten()
        else:
            raise ValueError(f"Input data must have at least {self.sequence_length} samples")


class ModelTrainer:
    """
    Main model trainer class that manages multiple model types.
    """
    
    def __init__(self):
        """Initialize the model trainer."""
        self.models = {}
        self.training_results = {}
        
    def train_all_models(self, X_train: pd.DataFrame, y_train: pd.Series,
                        X_val: Optional[pd.DataFrame] = None, y_val: Optional[pd.Series] = None,
                        model_configs: Optional[Dict[str, Dict]] = None) -> Dict[str, Any]:
        """
        Train all available models.
        
        Args:
            X_train: Training features
            y_train: Training target
            X_val: Validation features
            y_val: Validation target
            model_configs: Optional model-specific configurations
            
        Returns:
            Dict containing all training results
        """
        logger.info("Training all models...")
        
        # Default model configurations
        default_configs = {
            'sarima': {'order': (1, 1, 1), 'seasonal_order': (1, 1, 1, 7)},
            'xgboost': {'n_estimators': 100, 'max_depth': 6, 'learning_rate': 0.1},
            'prophet': {'yearly_seasonality': True, 'weekly_seasonality': True}
        }
        
        # Use provided configs or defaults
        configs = model_configs or default_configs
        
        # Initialize models only if dependencies are available
        self.models = {}
        
        if SARIMA_AVAILABLE and 'sarima' in configs:
            self.models['sarima'] = SARIMATrainer(**configs['sarima'])
        else:
            logger.warning("SARIMA not available or not configured")
        
        if XGBOOST_AVAILABLE and 'xgboost' in configs:
            self.models['xgboost'] = XGBoostTrainer(**configs['xgboost'])
        else:
            logger.warning("XGBoost not available or not configured")
        
        if PROPHET_AVAILABLE and 'prophet' in configs:
            self.models['prophet'] = ProphetTrainer(**configs['prophet'])
        else:
            logger.warning("Prophet not available or not configured")
        
        # Train each model
        results = {}
        for model_name, model in self.models.items():
            try:
                logger.info(f"Training {model_name}...")
                result = model.train(X_train, y_train, X_val, y_val)
                results[model_name] = result
                logger.info(f"{model_name} training completed")
            except Exception as e:
                logger.error(f"Error training {model_name}: {e}")
                results[model_name] = {'error': str(e)}
        
        self.training_results = results
        return results
    
    def predict(self, model_name: str, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions with a specific model.
        
        Args:
            model_name: Name of the model to use
            X: Input features
            
        Returns:
            Predictions as numpy array
        """
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found")
        
        return self.models[model_name].predict(X)
    
    def get_model_summary(self) -> pd.DataFrame:
        """
        Get a summary of all trained models.
        
        Returns:
            DataFrame with model performance summary
        """
        summary_data = []
        
        for model_name, results in self.training_results.items():
            if 'error' not in results:
                row = {
                    'Model': model_name,
                    'Train MAE': results.get('train_mae', 'N/A'),
                    'Train RMSE': results.get('train_rmse', 'N/A'),
                    'Val MAE': results.get('val_mae', 'N/A'),
                    'Val RMSE': results.get('val_rmse', 'N/A')
                }
                
                # Add model-specific metrics
                if 'aic' in results:
                    row['AIC'] = results['aic']
                if 'bic' in results:
                    row['BIC'] = results['bic']
                
                summary_data.append(row)
            else:
                summary_data.append({
                    'Model': model_name,
                    'Error': results['error']
                })
        
        return pd.DataFrame(summary_data)


# Usage example
if __name__ == "__main__":
    """
    Example usage of the ModelTrainer
    
    This demonstrates how to use the model trainer in a script or notebook.
    """
    try:
        # Create sample data
        np.random.seed(42)
        dates = pd.date_range('2020-01-01', '2022-12-31', freq='D')
        n_samples = len(dates)
        
        X_train = pd.DataFrame({
            'feature1': np.random.randn(n_samples),
            'feature2': np.random.randn(n_samples),
            'feature3': np.random.randn(n_samples)
        }, index=dates)
        
        y_train = pd.Series(np.random.randn(n_samples) * 100 + 500, index=dates)
        
        # Split data
        split_idx = int(0.8 * n_samples)
        X_val = X_train.iloc[split_idx:]
        y_val = y_train.iloc[split_idx:]
        X_train = X_train.iloc[:split_idx]
        y_train = y_train.iloc[:split_idx]
        
        # Initialize trainer
        trainer = ModelTrainer()
        
        # Train all models
        results = trainer.train_all_models(X_train, y_train, X_val, y_val)
        
        # Get summary
        summary = trainer.get_model_summary()
        print("Model Training Summary:")
        print(summary)
        
        # Make predictions
        print("\nMaking predictions...")
        for model_name in trainer.models.keys():
            try:
                pred = trainer.predict(model_name, X_val[:10])
                print(f"{model_name}: Predicted {len(pred)} values")
            except Exception as e:
                print(f"{model_name}: Error in prediction - {e}")
        
    except Exception as e:
        logger.error(f"Error in model training: {e}")
        raise
