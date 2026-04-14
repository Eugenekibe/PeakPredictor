"""
Evaluation Module for Rossmann Store Sales Forecasting

This module provides comprehensive evaluation capabilities including multiple
metrics, segmented analysis, and visualizations specifically designed for
retail sales forecasting models.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Tuple, Optional, Union
import logging
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Suppress warnings
warnings.filterwarnings('ignore')


class ModelEvaluator:
    """
    Comprehensive model evaluator for retail sales forecasting.
    
    This class provides evaluation metrics, segmented analysis by promotional
    periods and seasons, and detailed visualizations for model performance.
    """
    
    def __init__(self, date_col: str = 'Date', target_col: str = 'Sales',
                 promo_col: str = 'Promo', store_col: str = 'Store'):
        """
        Initialize the model evaluator.
        
        Args:
            date_col: Name of the date column
            target_col: Name of the target variable
            promo_col: Name of the promotion column
            store_col: Name of the store column
        """
        self.date_col = date_col
        self.target_col = target_col
        self.promo_col = promo_col
        self.store_col = store_col
        self.evaluation_results = {}
        
    def calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """
        Calculate comprehensive evaluation metrics.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            Dict containing calculated metrics
        """
        try:
            # Convert to numpy arrays if needed
            y_true = np.asarray(y_true)
            y_pred = np.asarray(y_pred)
            
            # Remove any NaN or infinite values
            mask = np.isfinite(y_true) & np.isfinite(y_pred)
            y_true_clean = y_true[mask]
            y_pred_clean = y_pred[mask]
            
            if len(y_true_clean) == 0:
                logger.warning("No valid data points after cleaning")
                return {
                    'MAE': float('inf'),
                    'RMSE': float('inf'),
                    'MSE': float('inf'),
                    'MAPE': float('inf'),
                    'SMAPE': float('inf'),
                    'R2': float('-inf'),
                    'Bias': float('inf')
                }
            
            # Basic metrics
            mae = mean_absolute_error(y_true_clean, y_pred_clean)
            mse = mean_squared_error(y_true_clean, y_pred_clean)
            rmse = np.sqrt(mse)
            
            # MAPE (Mean Absolute Percentage Error) - handle zero values
            y_true_nonzero = np.maximum(y_true_clean, 1e-8)
            mape = np.mean(np.abs((y_true_clean - y_pred_clean) / y_true_nonzero)) * 100
            
            # SMAPE (Symmetric Mean Absolute Percentage Error)
            smape = np.mean(2 * np.abs(y_pred_clean - y_true_clean) / 
                           (np.abs(y_pred_clean) + np.abs(y_true_clean) + 1e-8)) * 100
            
            # Additional metrics
            y_mean = np.mean(y_true_clean)
            if y_mean != 0:
                r2 = 1 - (np.sum((y_true_clean - y_pred_clean) ** 2) / 
                          np.sum((y_true_clean - y_mean) ** 2))
            else:
                r2 = 0.0
            
            # Bias (mean prediction error)
            bias = np.mean(y_pred_clean - y_true_clean)
            
            logger.info(f"Calculated metrics for {len(y_true_clean)} samples: MAE={mae:.2f}, RMSE={rmse:.2f}")
            
            return {
                'MAE': mae,
                'RMSE': rmse,
                'MSE': mse,
                'MAPE': mape,
                'SMAPE': smape,
                'R2': r2,
                'Bias': bias
            }
            
        except Exception as e:
            logger.error(f"Error calculating metrics: {e}")
            import traceback
            logger.error(f"Full traceback: {traceback.format_exc()}")
            return {
                'MAE': float('inf'),
                'RMSE': float('inf'),
                'MSE': float('inf'),
                'MAPE': float('inf'),
                'SMAPE': float('inf'),
                'R2': float('-inf'),
                'Bias': float('inf'),
                'error': str(e)
            }
    
    def evaluate_model(self, y_true: np.ndarray, y_pred: np.ndarray,
                      X_data: Optional[pd.DataFrame] = None,
                      model_name: str = 'Model') -> Dict[str, Any]:
        """
        Comprehensive model evaluation with segmentation.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            X_data: Optional feature data for segmentation
            model_name: Name of the model being evaluated
            
        Returns:
            Dict containing comprehensive evaluation results
        """
        try:
            logger.info(f"Evaluating model: {model_name}")
            
            # Validate inputs
            if len(y_true) == 0 or len(y_pred) == 0:
                raise ValueError("Empty input arrays for evaluation")
            
            if len(y_true) != len(y_pred):
                raise ValueError(f"Length mismatch: y_true={len(y_true)}, y_pred={len(y_pred)}")
            
            # Overall metrics
            overall_metrics = self.calculate_metrics(y_true, y_pred)
            
            # Check if metrics calculation failed
            if 'error' in overall_metrics:
                raise ValueError(f"Metrics calculation failed: {overall_metrics['error']}")
            
            results = {
                'model_name': model_name,
                'overall_metrics': overall_metrics,
                'n_samples': len(y_true),
                'segmented_metrics': {}
            }
            
            # Segmented analysis if feature data provided
            if X_data is not None:
                try:
                    # Promotional periods analysis
                    if self.promo_col in X_data.columns:
                        promo_metrics = self._evaluate_by_promotion(y_true, y_pred, X_data[self.promo_col])
                        results['segmented_metrics']['promotion'] = promo_metrics
                    
                    # Store-level analysis
                    if self.store_col in X_data.columns:
                        store_metrics = self._evaluate_by_store(y_true, y_pred, X_data[self.store_col])
                        results['segmented_metrics']['store'] = store_metrics
                    
                    # Temporal analysis
                    if hasattr(X_data, 'index') and isinstance(X_data.index, pd.DatetimeIndex):
                        temporal_metrics = self._evaluate_by_time(y_true, y_pred, X_data.index)
                        results['segmented_metrics']['temporal'] = temporal_metrics
                        
                except Exception as e:
                    logger.warning(f"Segmented analysis failed for {model_name}: {e}")
                    results['segmented_metrics'] = {'error': str(e)}
            
            self.evaluation_results[model_name] = results
            logger.info(f"Model {model_name} evaluation completed successfully")
            return results
            
        except Exception as e:
            logger.error(f"Error evaluating model {model_name}: {e}")
            import traceback
            logger.error(f"Full traceback: {traceback.format_exc()}")
            
            # Return error results
            error_results = {
                'model_name': model_name,
                'overall_metrics': {
                    'MAE': float('inf'),
                    'RMSE': float('inf'),
                    'MSE': float('inf'),
                    'MAPE': float('inf'),
                    'SMAPE': float('inf'),
                    'R2': float('-inf'),
                    'Bias': float('inf'),
                    'error': str(e)
                },
                'n_samples': len(y_true) if y_true is not None else 0,
                'segmented_metrics': {'error': str(e)}
            }
            
            self.evaluation_results[model_name] = error_results
            return error_results
    
    def _evaluate_by_promotion(self, y_true: np.ndarray, y_pred: np.ndarray,
                              promo_data: pd.Series) -> Dict[str, Dict[str, float]]:
        """
        Evaluate model performance by promotional status.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            promo_data: Promotion status data
            
        Returns:
            Dict containing metrics by promotional status
        """
        promo_results = {}
        
        for promo_status in [0, 1]:
            mask = promo_data == promo_status
            if mask.sum() > 0:
                promo_label = 'No Promotion' if promo_status == 0 else 'Promotion'
                promo_metrics = self.calculate_metrics(y_true[mask], y_pred[mask])
                promo_results[promo_label] = promo_metrics
                promo_results[promo_label]['n_samples'] = mask.sum()
        
        return promo_results
    
    def _evaluate_by_store(self, y_true: np.ndarray, y_pred: np.ndarray,
                          store_data: pd.Series) -> Dict[str, Any]:
        """
        Evaluate model performance by store.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            store_data: Store ID data
            
        Returns:
            Dict containing metrics by store
        """
        store_results = {}
        store_metrics = []
        
        for store_id in store_data.unique():
            mask = store_data == store_id
            if mask.sum() > 0:
                metrics = self.calculate_metrics(y_true[mask], y_pred[mask])
                metrics['store_id'] = store_id
                metrics['n_samples'] = mask.sum()
                store_metrics.append(metrics)
        
        # Convert to DataFrame for easier analysis
        store_df = pd.DataFrame(store_metrics)
        
        # Calculate summary statistics
        summary_stats = {
            'mean_mae': store_df['MAE'].mean(),
            'std_mae': store_df['MAE'].std(),
            'mean_rmse': store_df['RMSE'].mean(),
            'std_rmse': store_df['RMSE'].std(),
            'best_store': store_df.loc[store_df['MAE'].idxmin(), 'store_id'],
            'worst_store': store_df.loc[store_df['MAE'].idxmax(), 'store_id']
        }
        
        return {
            'per_store': store_df.to_dict('records'),
            'summary': summary_stats
        }
    
    def _evaluate_by_time(self, y_true: np.ndarray, y_pred: np.ndarray,
                         date_index: pd.DatetimeIndex) -> Dict[str, Dict[str, float]]:
        """
        Evaluate model performance by time periods.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            date_index: Datetime index
            
        Returns:
            Dict containing metrics by time periods
        """
        temporal_results = {}
        
        # By day of week
        temporal_results['day_of_week'] = {}
        for day in range(7):
            mask = date_index.dayofweek == day
            if mask.sum() > 0:
                day_name = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'][day]
                metrics = self.calculate_metrics(y_true[mask], y_pred[mask])
                temporal_results['day_of_week'][day_name] = metrics
                temporal_results['day_of_week'][day_name]['n_samples'] = mask.sum()
        
        # By month
        temporal_results['month'] = {}
        for month in range(1, 13):
            mask = date_index.month == month
            if mask.sum() > 0:
                month_name = pd.to_datetime(month, format='%m').strftime('%B')
                metrics = self.calculate_metrics(y_true[mask], y_pred[mask])
                temporal_results['month'][month_name] = metrics
                temporal_results['month'][month_name]['n_samples'] = mask.sum()
        
        # By quarter
        temporal_results['quarter'] = {}
        for quarter in range(1, 5):
            mask = date_index.quarter == quarter
            if mask.sum() > 0:
                metrics = self.calculate_metrics(y_true[mask], y_pred[mask])
                temporal_results['quarter'][f'Q{quarter}'] = metrics
                temporal_results['quarter'][f'Q{quarter}']['n_samples'] = mask.sum()
        
        return temporal_results
    
    def compare_models(self, model_results: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
        """
        Compare multiple models side by side.
        
        Args:
            model_results: Dict containing evaluation results for multiple models
            
        Returns:
            DataFrame with model comparison
        """
        comparison_data = []
        
        for model_name, results in model_results.items():
            if 'overall_metrics' in results and 'error' not in results['overall_metrics']:
                row = {'Model': model_name}
                metrics = results['overall_metrics']
                
                # Only include valid metrics (not errors or infinities)
                for metric, value in metrics.items():
                    if metric != 'error' and isinstance(value, (int, float)) and not np.isinf(value):
                        row[metric] = value
                
                row['n_samples'] = results.get('n_samples', 0)
                comparison_data.append(row)
            else:
                # Handle error case
                logger.warning(f"Skipping {model_name} in comparison due to evaluation errors")
        
        if not comparison_data:
            # Return empty DataFrame with expected columns if no valid results
            return pd.DataFrame(columns=['Model', 'MAE', 'RMSE', 'MAPE', 'R2', 'n_samples'])
        
        comparison_df = pd.DataFrame(comparison_data)
        
        # Sort by MAE if available, otherwise by first numeric column
        if 'MAE' in comparison_df.columns:
            comparison_df = comparison_df.sort_values('MAE')
        else:
            # Find first numeric column to sort by
            numeric_cols = comparison_df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                comparison_df = comparison_df.sort_values(numeric_cols[0])
        
        return comparison_df
    
    def plot_predictions_vs_actual(self, y_true: np.ndarray, y_pred: np.ndarray,
                                  dates: Optional[pd.DatetimeIndex] = None,
                                  sample_size: Optional[int] = None,
                                  figsize: Tuple[int, int] = (15, 8),
                                  save_path: Optional[str] = None,
                                  model_name: str = "Model") -> None:
        """
        Plot predictions vs actual values.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            dates: Optional dates for x-axis
            sample_size: Optional sample size for large datasets
            figsize: Figure size
            save_path: Optional path to save plot
            model_name: Name of the model for title
        """
        # Sample data if needed
        if sample_size and len(y_true) > sample_size:
            indices = np.random.choice(len(y_true), sample_size, replace=False)
            y_true_plot = y_true[indices]
            y_pred_plot = y_pred[indices]
            if dates is not None:
                dates_plot = dates[indices]
            else:
                dates_plot = None
        else:
            y_true_plot = y_true
            y_pred_plot = y_pred
            dates_plot = dates
        
        plt.figure(figsize=figsize)
        
        if dates_plot is not None:
            plt.plot(dates_plot, y_true_plot, label='Actual', alpha=0.7, linewidth=2)
            plt.plot(dates_plot, y_pred_plot, label='Predicted', alpha=0.7, linewidth=2)
            plt.xlabel('Date')
        else:
            plt.plot(y_true_plot, label='Actual', alpha=0.7, linewidth=2)
            plt.plot(y_pred_plot, label='Predicted', alpha=0.7, linewidth=2)
            plt.xlabel('Sample Index')
        
        plt.ylabel('Sales Revenue ($)', fontsize=12)
        plt.title(f'{model_name} - Predictions vs Actual Sales', fontsize=14, fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Prediction plot saved to {save_path}")
        
        plt.show()
    
    def plot_residuals(self, y_true: np.ndarray, y_pred: np.ndarray,
                      figsize: Tuple[int, int] = (15, 10),
                      save_path: Optional[str] = None,
                      model_name: str = "Model") -> None:
        """
        Plot residual analysis.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            figsize: Figure size
            save_path: Optional path to save plot
            model_name: Name of the model for title
        """
        residuals = y_true - y_pred
        
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        
        # Residuals vs Predicted
        axes[0, 0].scatter(y_pred, residuals, alpha=0.5)
        axes[0, 0].axhline(y=0, color='r', linestyle='--')
        axes[0, 0].set_xlabel('Predicted Sales Revenue ($)', fontsize=10)
        axes[0, 0].set_ylabel('Residuals ($)', fontsize=10)
        axes[0, 0].set_title('Residuals vs Predicted Values', fontsize=11, fontweight='bold')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Histogram of residuals
        axes[0, 1].hist(residuals, bins=50, alpha=0.7, edgecolor='black')
        axes[0, 1].set_xlabel('Residuals ($)', fontsize=10)
        axes[0, 1].set_ylabel('Frequency', fontsize=10)
        axes[0, 1].set_title('Residuals Distribution Analysis', fontsize=11, fontweight='bold')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Q-Q plot
        from scipy import stats
        stats.probplot(residuals, dist="norm", plot=axes[1, 0])
        axes[1, 0].set_title('Normality Test - Q-Q Plot', fontsize=11, fontweight='bold')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Residuals over time (if dates available)
        axes[1, 1].plot(residuals, alpha=0.7)
        axes[1, 1].axhline(y=0, color='r', linestyle='--')
        axes[1, 1].set_xlabel('Time Index', fontsize=10)
        axes[1, 1].set_ylabel('Residuals ($)', fontsize=10)
        axes[1, 1].set_title('Residuals Time Series Analysis', fontsize=11, fontweight='bold')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.suptitle(f'{model_name} - Residual Analysis - Diagnostic Plots', fontsize=14, fontweight='bold', y=1.02)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Residual plot saved to {save_path}")
        
        plt.show()
    
    def plot_segmented_performance(self, model_results: Dict[str, Dict[str, Any]],
                                 figsize: Tuple[int, int] = (15, 10),
                                 save_path: Optional[str] = None) -> None:
        """
        Plot segmented performance analysis.
        
        Args:
            model_results: Model evaluation results
            figsize: Figure size
            save_path: Optional path to save plot
        """
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        
        # Get first model's results for segmented analysis
        first_model = list(model_results.keys())[0]
        results = model_results[first_model]
        
        # Get best model for title
        comparison = self.compare_models(model_results)
        if not comparison.empty:
            best_model = comparison.iloc[0]['Model']
            best_model_name = best_model.replace('_', ' ').title()
        else:
            best_model_name = first_model.replace('_', ' ').title()
        
        if 'segmented_metrics' in results:
            # Promotion performance
            if 'promotion' in results['segmented_metrics']:
                promo_data = results['segmented_metrics']['promotion']
                promo_labels = list(promo_data.keys())
                mae_values = [promo_data[label]['MAE'] for label in promo_labels]
                
                axes[0, 0].bar(promo_labels, mae_values, alpha=0.7, color=['lightcoral', 'lightgreen'])
                axes[0, 0].set_title('Model Performance by Promotion Status', fontsize=11, fontweight='bold')
                axes[0, 0].set_ylabel('Mean Absolute Error ($)', fontsize=10)
                axes[0, 0].set_xlabel('Promotion Status', fontsize=10)
                axes[0, 0].tick_params(axis='x', rotation=45)
                axes[0, 0].grid(True, alpha=0.3)
            
            # Day of week performance
            if 'temporal' in results['segmented_metrics'] and 'day_of_week' in results['segmented_metrics']['temporal']:
                dow_data = results['segmented_metrics']['temporal']['day_of_week']
                dow_labels = list(dow_data.keys())
                mae_values = [dow_data[label]['MAE'] for label in dow_labels]
                
                axes[0, 1].bar(dow_labels, mae_values, alpha=0.7, color='skyblue')
                axes[0, 1].set_title('Model Performance by Day of Week', fontsize=11, fontweight='bold')
                axes[0, 1].set_ylabel('Mean Absolute Error ($)', fontsize=10)
                axes[0, 1].set_xlabel('Day of Week', fontsize=10)
                axes[0, 1].tick_params(axis='x', rotation=45)
                axes[0, 1].grid(True, alpha=0.3)
            
            # Monthly performance
            if 'temporal' in results['segmented_metrics'] and 'month' in results['segmented_metrics']['temporal']:
                month_data = results['segmented_metrics']['temporal']['month']
                month_labels = list(month_data.keys())
                mae_values = [month_data[label]['MAE'] for label in month_labels]
                
                axes[1, 0].bar(month_labels, mae_values, alpha=0.7, color='lightblue')
                axes[1, 0].set_title('Model Performance by Month', fontsize=11, fontweight='bold')
                axes[1, 0].set_ylabel('Mean Absolute Error ($)', fontsize=10)
                axes[1, 0].set_xlabel('Month', fontsize=10)
                axes[1, 0].tick_params(axis='x', rotation=45)
                axes[1, 0].grid(True, alpha=0.3)
                axes[1, 0].set_ylabel('MAE')
                axes[1, 0].tick_params(axis='x', rotation=45)
                axes[1, 0].grid(True, alpha=0.3)
            
            # Model comparison
            model_comparison = self.compare_models(model_results)
            if not model_comparison.empty:
                axes[1, 1].bar(model_comparison['Model'], model_comparison['MAE'], alpha=0.7, color=['gold', 'green', 'blue'])
                axes[1, 1].set_title('Overall Model Performance Comparison', fontsize=11, fontweight='bold')
                axes[1, 1].set_ylabel('Mean Absolute Error ($)', fontsize=10)
                axes[1, 1].set_xlabel('Machine Learning Models', fontsize=10)
                axes[1, 1].tick_params(axis='x', rotation=45)
                axes[1, 1].grid(True, alpha=0.3)
        
        plt.suptitle(f'Rossmann Sales Forecasting - Segmented Performance Analysis (Best: {best_model_name})', fontsize=14, fontweight='bold', y=1.02)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Segmented performance plot saved to {save_path}")
        
        plt.show()
    
    def generate_evaluation_report(self, model_results: Dict[str, Dict[str, Any]]) -> str:
        """
        Generate a comprehensive evaluation report.
        
        Args:
            model_results: Model evaluation results
            
        Returns:
            String containing the evaluation report
        """
        report = []
        report.append("=" * 80)
        report.append("ROSSMANN STORE SALES FORECASTING - MODEL EVALUATION REPORT")
        report.append("=" * 80)
        report.append("")
        
        # Model comparison
        comparison = self.compare_models(model_results)
        if not comparison.empty:
            report.append("MODEL COMPARISON")
            report.append("-" * 40)
            report.append(comparison.to_string(index=False))
            report.append("")
        
        # Detailed analysis for each model
        for model_name, results in model_results.items():
            if 'overall_metrics' in results:
                report.append(f"DETAILED ANALYSIS - {model_name.upper()}")
                report.append("-" * 40)
                
                # Overall metrics
                report.append("Overall Performance:")
                for metric, value in results['overall_metrics'].items():
                    report.append(f"  {metric}: {value:.4f}")
                report.append("")
                
                # Segmented analysis
                if 'segmented_metrics' in results:
                    # Promotion analysis
                    if 'promotion' in results['segmented_metrics']:
                        report.append("Promotional Period Analysis:")
                        promo_data = results['segmented_metrics']['promotion']
                        for promo_status, metrics in promo_data.items():
                            report.append(f"  {promo_status}: MAE={metrics['MAE']:.4f}, "
                                        f"Samples={metrics['n_samples']}")
                        report.append("")
                    
                    # Store analysis
                    if 'store' in results['segmented_metrics']:
                        store_summary = results['segmented_metrics']['store']['summary']
                        report.append("Store-Level Performance Summary:")
                        report.append(f"  Mean MAE: {store_summary['mean_mae']:.4f}")
                        report.append(f"  Std MAE: {store_summary['std_mae']:.4f}")
                        report.append(f"  Best Store: {store_summary['best_store']}")
                        report.append(f"  Worst Store: {store_summary['worst_store']}")
                        report.append("")
                    
                    # Temporal analysis
                    if 'temporal' in results['segmented_metrics']:
                        report.append("Temporal Performance:")
                        temporal = results['segmented_metrics']['temporal']
                        
                        # Best and worst days
                        if 'day_of_week' in temporal:
                            dow_mae = {day: metrics['MAE'] for day, metrics in temporal['day_of_week'].items()}
                            best_day = min(dow_mae, key=dow_mae.get)
                            worst_day = max(dow_mae, key=dow_mae.get)
                            report.append(f"  Best Day: {best_day} (MAE={dow_mae[best_day]:.4f})")
                            report.append(f"  Worst Day: {worst_day} (MAE={dow_mae[worst_day]:.4f})")
                        
                        # Best and worst months
                        if 'month' in temporal:
                            month_mae = {month: metrics['MAE'] for month, metrics in temporal['month'].items()}
                            best_month = min(month_mae, key=month_mae.get)
                            worst_month = max(month_mae, key=month_mae.get)
                            report.append(f"  Best Month: {best_month} (MAE={month_mae[best_month]:.4f})")
                            report.append(f"  Worst Month: {worst_month} (MAE={month_mae[worst_month]:.4f})")
                        
                        report.append("")
        
        report.append("=" * 80)
        report.append("END OF REPORT")
        report.append("=" * 80)
        
        return "\n".join(report)


# Usage example
if __name__ == "__main__":
    """
    Example usage of the ModelEvaluator
    
    This demonstrates how to use the evaluator in a script or notebook.
    """
    try:
        # Create sample data
        np.random.seed(42)
        n_samples = 1000
        
        y_true = np.random.randn(n_samples) * 100 + 500
        y_pred1 = y_true + np.random.randn(n_samples) * 20  # Model 1
        y_pred2 = y_true + np.random.randn(n_samples) * 30  # Model 2
        
        # Create feature data for segmentation
        dates = pd.date_range('2020-01-01', periods=n_samples, freq='D')
        X_data = pd.DataFrame({
            'Store': np.random.choice([1, 2, 3, 4, 5], n_samples),
            'Promo': np.random.choice([0, 1], n_samples),
            'Customers': np.random.randint(10, 100, n_samples)
        }, index=dates)
        
        # Initialize evaluator
        evaluator = ModelEvaluator()
        
        # Evaluate models
        results1 = evaluator.evaluate_model(y_true, y_pred1, X_data, 'Model_1')
        results2 = evaluator.evaluate_model(y_true, y_pred2, X_data, 'Model_2')
        
        model_results = {
            'Model_1': results1,
            'Model_2': results2
        }
        
        # Compare models
        comparison = evaluator.compare_models(model_results)
        print("Model Comparison:")
        print(comparison)
        
        # Generate visualizations
        print("\nGenerating visualizations...")
        evaluator.plot_predictions_vs_actual(y_true, y_pred1, dates, sample_size=200)
        evaluator.plot_residuals(y_true, y_pred1)
        evaluator.plot_segmented_performance(model_results)
        
        # Generate report
        report = evaluator.generate_evaluation_report(model_results)
        print("\n" + report)
        
    except Exception as e:
        logger.error(f"Error in evaluation: {e}")
        raise
