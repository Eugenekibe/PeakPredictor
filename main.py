"""
Main Pipeline for Peak Predictor - Sales Forecasting Pipeline

This module provides the main orchestration for the Peak Predictor sales forecasting pipeline.
It integrates all components including data loading, EDA, preprocessing, model training, and evaluation.
Designed for production-ready MLOps workflows with comprehensive logging
and error handling.
"""

import pandas as pd
import numpy as np
import logging
import warnings
from pathlib import Path
import argparse
from typing import Dict, Any, Optional
import json
import time

# Import all modules
from src.data.ingest import RossmannDataLoader
from src.eda.eda_analyzer import EDA_Analyzer
from src.preprocessing.preprocessor import RossmannDataPreprocessor
from src.splitter import TimeSeriesSplitter
from src.models.model_trainer import ModelTrainer
from src.evaluation.evaluator import ModelEvaluator

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('rossmann_pipeline.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Suppress warnings
warnings.filterwarnings('ignore')


class RossmannForecastingPipeline:
    """
    Complete pipeline for Rossmann store sales forecasting.
    
    This class orchestrates the entire ML workflow from data loading to
    model evaluation with proper error handling and logging.
    """
    
    def __init__(self, data_path: str = "data", config_path: Optional[str] = None):
        """
        Initialize the forecasting pipeline.
        
        Args:
            data_path: Path to data directory
            config_path: Optional path to configuration file
        """
        self.data_path = data_path
        self.config_path = config_path
        self.config = self._load_config()
        
        # Initialize components
        self.data_loader = None
        self.preprocessor = None
        self.splitter = None
        self.model_trainer = None
        self.evaluator = None
        
        # Store results
        self.data = None
        self.processed_data = None
        self.train_data = None
        self.val_data = None
        self.test_data = None
        self.X_train = None
        self.y_train = None
        self.X_val = None
        self.y_val = None
        self.X_test = None
        self.y_test = None
        self.training_results = None
        self.evaluation_results = None
        
        logger.info("Rossmann Forecasting Pipeline initialized")
    
    def _load_config(self) -> Dict[str, Any]:
        """
        Load configuration from file or use defaults.
        
        Returns:
            Configuration dictionary
        """
        default_config = {
            "data": {
                "date_col": "Date",
                "target_col": "Sales",
                "store_col": "Store"
            },
            "preprocessing": {
                "lag_features": [1, 7, 30],
                "rolling_windows": [7, 30]
            },
            "splitting": {
                "train_ratio": 0.7,
                "val_ratio": 0.2,
                "test_ratio": 0.1
            },
            "models": {
                "sarima": {"order": (1, 1, 1), "seasonal_order": (1, 1, 1, 7)},
                "random_forest": {"n_estimators": 100, "max_depth": 10},
                "xgboost": {"n_estimators": 100, "max_depth": 6, "learning_rate": 0.1},
                "lightgbm": {"n_estimators": 100, "max_depth": 6, "learning_rate": 0.1},
                "prophet": {"yearly_seasonality": True, "weekly_seasonality": True},
                "lstm": {"sequence_length": 30, "lstm_units": [50, 50], "epochs": 50}
            },
            "evaluation": {
                "save_plots": True,
                "plot_dir": "plots"
            }
        }
        
        if self.config_path and Path(self.config_path).exists():
            try:
                with open(self.config_path, 'r') as f:
                    user_config = json.load(f)
                # Merge with defaults
                default_config.update(user_config)
                logger.info(f"Configuration loaded from {self.config_path}")
            except Exception as e:
                logger.warning(f"Error loading config file: {e}. Using defaults.")
        
        return default_config
    
    def load_data(self) -> None:
        """
        Load the Rossmann dataset.
        """
        logger.info("Loading data...")
        
        try:
            self.data_loader = RossmannDataLoader(data_path=self.data_path)
            self.data = self.data_loader.load_data()
            
            # Log data information
            info = self.data_loader.get_data_info()
            logger.info(f"Data loaded successfully: {info['shape']}")
            logger.info(f"Memory usage: {info['memory_usage_mb']:.2f} MB")
            
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            raise
    
    def perform_eda(self) -> None:
        """
        Perform exploratory data analysis.
        """
        logger.info("Performing EDA...")
        
        try:
            analyzer = EDA_Analyzer(
                self.data, 
                date_col=self.config['data']['date_col'],
                target=self.config['data']['target_col']
            )
            
            # Generate summary report
            report = analyzer.generate_summary_report()
            logger.info("EDA Summary Report:")
            logger.info(f"  Dataset shape: {report['dataset_info']['shape']}")
            logger.info(f"  Date range: {report['dataset_info']['date_range']}")
            logger.info(f"  Number of stores: {report['dataset_info']['stores_count']}")
            logger.info(f"  Average sales: {report['sales_statistics']['overall_mean']:.2f}")
            
            # Generate visualizations
            plot_dir = Path(self.config['evaluation']['plot_dir'])
            plot_dir.mkdir(exist_ok=True)
            
            analyzer.plot_distributions(save_path=plot_dir / "distributions.png")
            analyzer.plot_time_series_by_store(sample_size=3, save_path=plot_dir / "time_series.png")
            analyzer.seasonal_decomposition_plot(save_path=plot_dir / "seasonal_decomposition.png")
            analyzer.promo_impact_plot(save_path=plot_dir / "promo_impact.png")
            
            logger.info("EDA completed successfully")
            
        except Exception as e:
            logger.error(f"Error in EDA: {e}")
            raise
    
    def preprocess_data(self) -> None:
        """
        Preprocess the data with feature engineering.
        """
        logger.info("Preprocessing data...")
        
        try:
            self.preprocessor = RossmannDataPreprocessor(
                store_id_col=self.config['data']['store_col'],
                date_col=self.config['data']['date_col'],
                target_col=self.config['data']['target_col']
            )
            
            # Set lag and rolling window features from config
            self.preprocessor.lag_features_ = self.config['preprocessing']['lag_features']
            self.preprocessor.rolling_windows_ = self.config['preprocessing']['rolling_windows']
            
            # Fit and transform data
            self.processed_data = self.preprocessor.fit_transform(self.data)
            
            logger.info(f"Data preprocessing completed")
            logger.info(f"Original shape: {self.data.shape}")
            logger.info(f"Processed shape: {self.processed_data.shape}")
            logger.info(f"New features added: {len(self.processed_data.columns) - len(self.data.columns)}")
            
        except Exception as e:
            logger.error(f"Error in preprocessing: {e}")
            raise
    
    def split_data(self) -> None:
        """
        Split data into train, validation, and test sets.
        """
        logger.info("Splitting data...")
        
        try:
            self.splitter = TimeSeriesSplitter(
                date_col=self.config['data']['date_col'],
                store_col=self.config['data']['store_col']
            )
            
            # Split data
            self.train_data, self.val_data, self.test_data = self.splitter.split_train_val_test(
                self.processed_data,
                train_ratio=self.config['splitting']['train_ratio'],
                val_ratio=self.config['splitting']['val_ratio'],
                test_ratio=self.config['splitting']['test_ratio']
            )
            
            # Prepare features and targets
            target_col = self.config['data']['target_col']
            
            self.X_train = self.train_data.drop(columns=[target_col])
            self.y_train = self.train_data[target_col]
            
            self.X_val = self.val_data.drop(columns=[target_col])
            self.y_val = self.val_data[target_col]
            
            self.X_test = self.test_data.drop(columns=[target_col])
            self.y_test = self.test_data[target_col]
            
            # Log split information
            split_info = self.splitter.get_split_info(self.train_data, self.val_data, self.test_data)
            logger.info("Data split completed:")
            for split_name, info in split_info.items():
                logger.info(f"  {split_name.capitalize()}: {info['samples']} samples, "
                           f"{info['stores']} stores, {info['ratio']:.1%}")
            
        except Exception as e:
            logger.error(f"Error in data splitting: {e}")
            raise
    
    def train_models(self) -> None:
        """
        Train all models.
        """
        logger.info("Training models...")
        
        # Check if data is available
        if self.X_train is None or self.y_train is None:
            raise ValueError("No training data available. Please split data first.")
        
        try:
            self.model_trainer = ModelTrainer()
            
            # Train all models
            start_time = time.time()
            self.training_results = self.model_trainer.train_all_models(
                self.X_train, self.y_train,
                self.X_val, self.y_val,
                model_configs=self.config['models']
            )
            training_time = time.time() - start_time
            
            logger.info(f"Model training completed in {training_time:.2f} seconds")
            
            # Log training summary
            summary = self.model_trainer.get_model_summary()
            logger.info("Training Summary:")
            logger.info(summary.to_string())
            
        except Exception as e:
            logger.error(f"Error in model training: {e}")
            raise
    
    def evaluate_models(self) -> None:
        """
        Evaluate all trained models.
        """
        logger.info("Evaluating models...")
        
        # Check if models have been trained
        if not hasattr(self, 'model_trainer') or self.model_trainer is None:
            raise ValueError("No model trainer available. Please train models first.")
        
        if not hasattr(self.model_trainer, 'models') or not self.model_trainer.models:
            raise ValueError("No models available for evaluation. Please train models first.")
        
        # Check if test data is available
        if self.X_test is None or self.y_test is None:
            raise ValueError("No test data available for evaluation. Please split data first.")
        
        try:
            self.evaluator = ModelEvaluator(
                date_col=self.config['data']['date_col'],
                target_col=self.config['data']['target_col'],
                promo_col='Promo',
                store_col=self.config['data']['store_col']
            )
            
            self.evaluation_results = {}
            
            # Evaluate each model
            for model_name in self.model_trainer.models.keys():
                try:
                    logger.info(f"Evaluating model: {model_name}")
                    
                    # Make predictions
                    y_pred = self.model_trainer.predict(model_name, self.X_test)
                    
                    # Evaluate
                    results = self.evaluator.evaluate_model(
                        self.y_test.values, y_pred,
                        self.X_test, model_name
                    )
                    
                    self.evaluation_results[model_name] = results
                    logger.info(f"{model_name} evaluation completed")
                    
                except Exception as e:
                    logger.error(f"Error evaluating {model_name}: {e}")
                    self.evaluation_results[model_name] = {'error': str(e)}
            
            # Generate comparison
            successful_results = {k: v for k, v in self.evaluation_results.items() if 'error' not in v}
            if successful_results:
                comparison = self.evaluator.compare_models(successful_results)
                logger.info("Model Comparison:")
                logger.info(comparison.to_string())
            
            # Generate visualizations
            if self.config['evaluation']['save_plots'] and successful_results:
                self._generate_evaluation_plots()
            
            # Generate report
            if successful_results:
                report = self.evaluator.generate_evaluation_report(successful_results)
                self._save_report(report)
            
        except Exception as e:
            logger.error(f"Error in model evaluation: {e}")
            raise
    
    def _generate_evaluation_plots(self) -> None:
        """
        Generate evaluation plots.
        """
        # Check if evaluator is available
        if not hasattr(self, 'evaluator') or self.evaluator is None:
            logger.warning("No evaluator available for plot generation")
            return
        
        try:
            plot_dir = Path(self.config['evaluation']['plot_dir'])
            plot_dir.mkdir(exist_ok=True)
            
            # Get best model for detailed plots
            comparison = self.evaluator.compare_models(self.evaluation_results)
            if not comparison.empty:
                best_model = comparison.iloc[0]['Model']
                
                # Make predictions with best model
                y_pred = self.model_trainer.predict(best_model, self.X_test)
                
                # Generate plots
                self.evaluator.plot_predictions_vs_actual(
                    self.y_test.values, y_pred,
                    self.X_test.index,
                    sample_size=500,
                    save_path=plot_dir / f"{best_model}_predictions.png",
                    model_name=best_model.replace('_', ' ').title()
                )
                
                self.evaluator.plot_residuals(
                    self.y_test.values, y_pred,
                    save_path=plot_dir / f"{best_model}_residuals.png",
                    model_name=best_model.replace('_', ' ').title()
                )
            
            # Segmented performance plot
            self.evaluator.plot_segmented_performance(
                self.evaluation_results,
                save_path=plot_dir / "segmented_performance.png"
            )
            
            logger.info(f"Evaluation plots saved to {plot_dir}")
            
        except Exception as e:
            logger.error(f"Error generating plots: {e}")
    
    def _save_report(self, report: str) -> None:
        """
        Save evaluation report to file.
        
        Args:
            report: Evaluation report string
        """
        try:
            report_path = Path("evaluation_report.txt")
            with open(report_path, 'w') as f:
                f.write(report)
            
            logger.info(f"Evaluation report saved to {report_path}")
            
        except Exception as e:
            logger.error(f"Error saving report: {e}")
    
    def run_complete_pipeline(self) -> Dict[str, Any]:
        """
        Run the complete forecasting pipeline.
        
        Returns:
            Dict containing all results
        """
        logger.info("Starting complete forecasting pipeline...")
        
        try:
            # Step 1: Load data
            self.load_data()
            
            # Step 2: Perform EDA
            self.perform_eda()
            
            # Step 3: Preprocess data
            self.preprocess_data()
            
            # Step 4: Split data
            self.split_data()
            
            # Step 5: Train models
            self.train_models()
            
            # Step 6: Evaluate models
            self.evaluate_models()
            
            # Compile results
            logger.info("Compiling results...")
            
            try:
                # Get data info
                data_info = self.data_loader.get_data_info()
                logger.info(f"Data info compiled: {data_info}")
                
                # Get training results
                training_results = getattr(self, 'training_results', {})
                logger.info(f"Training results compiled: {len(training_results)} models")
                
                # Get evaluation results
                evaluation_results = getattr(self, 'evaluation_results', {})
                logger.info(f"Evaluation results compiled: {len(evaluation_results)} models")
                
                # Get model comparison with error handling
                try:
                    if evaluation_results and self.evaluator:
                        model_comparison = self.evaluator.compare_models(evaluation_results)
                        if model_comparison.empty:
                            logger.warning("Model comparison returned empty DataFrame")
                            model_comparison_dict = {'error': 'No valid model results for comparison'}
                        else:
                            model_comparison_dict = model_comparison.to_dict()
                            logger.info(f"Model comparison compiled: {len(model_comparison)} models compared")
                    else:
                        logger.warning("No evaluation results or evaluator available for comparison")
                        model_comparison_dict = {'error': 'No evaluation results available'}
                except Exception as e:
                    logger.error(f"Error in model comparison: {e}")
                    model_comparison_dict = {'error': f'Comparison failed: {str(e)}'}
                
                results = {
                    'data_info': data_info,
                    'training_results': training_results,
                    'evaluation_results': evaluation_results,
                    'model_comparison': model_comparison_dict,
                    'config': self.config
                }
                
                logger.info("Results compilation completed successfully!")
                
            except Exception as e:
                logger.error(f"Error compiling results: {e}")
                # Return partial results if compilation fails
                results = {
                    'data_info': getattr(self.data_loader, 'get_data_info', lambda: {})(),
                    'training_results': getattr(self, 'training_results', {}),
                    'evaluation_results': getattr(self, 'evaluation_results', {}),
                    'model_comparison': {'error': f'Compilation failed: {str(e)}'},
                    'config': self.config
                }
            
            logger.info("Complete pipeline finished successfully!")
            return results
            
        except Exception as e:
            logger.error(f"Error in pipeline: {e}")
            raise
    
    def save_results(self, results: Dict[str, Any], output_path: str = "results.json") -> None:
        """
        Save results to JSON file.
        
        Args:
            results: Results dictionary
            output_path: Output file path
        """
        try:
            # Convert numpy arrays to lists for JSON serialization
            def convert_numpy(obj):
                if isinstance(obj, np.ndarray):
                    return obj.tolist()
                elif isinstance(obj, np.integer):
                    return int(obj)
                elif isinstance(obj, np.floating):
                    return float(obj)
                elif isinstance(obj, dict):
                    return {key: convert_numpy(value) for key, value in obj.items()}
                elif isinstance(obj, list):
                    return [convert_numpy(item) for item in obj]
                return obj
            
            results_serializable = convert_numpy(results)
            
            with open(output_path, 'w') as f:
                json.dump(results_serializable, f, indent=2, default=str)
            
            logger.info(f"Results saved to {output_path}")
            
        except Exception as e:
            logger.error(f"Error saving results: {e}")


def main():
    """
    Main function to run the pipeline.
    """
    parser = argparse.ArgumentParser(description="Rossmann Store Sales Forecasting Pipeline")
    parser.add_argument("--data-path", default="data", help="Path to data directory")
    parser.add_argument("--config", help="Path to configuration file")
    parser.add_argument("--output", default="results.json", help="Output file path")
    
    args = parser.parse_args()
    
    try:
        # Initialize pipeline
        pipeline = RossmannForecastingPipeline(
            data_path=args.data_path,
            config_path=args.config
        )
        
        # Run complete pipeline
        results = pipeline.run_complete_pipeline()
        
        # Save results
        pipeline.save_results(results, args.output)
        
        print("\n" + "="*80)
        print("PIPELINE COMPLETED SUCCESSFULLY!")
        print("="*80)
        print(f"Results saved to: {args.output}")
        print("Plots saved to: plots/")
        print("Evaluation report: evaluation_report.txt")
        print("Pipeline log: rossmann_pipeline.log")
        
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        print(f"\nPipeline failed: {e}")
        print("Check rossmann_pipeline.log for details")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
