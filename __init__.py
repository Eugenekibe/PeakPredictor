"""
Rossmann Store Sales Forecasting Pipeline

A production-ready, object-oriented machine learning pipeline for retail sales forecasting.
"""

__version__ = "1.0.0"
__author__ = "Data Science Practicum Team"
__email__ = "team@meru.ac.ke"
__description__ = "Production-ready ML pipeline for retail sales forecasting"

# Import main classes for easy access
from .main import RossmannForecastingPipeline
from .src.data.ingest import RossmannDataLoader
from .src.preprocessing.preprocessor import RossmannDataPreprocessor
from .src.models.model_trainer import ModelTrainer
from .src.evaluation.evaluator import ModelEvaluator
from .src.splitter import TimeSeriesSplitter

__all__ = [
    'RossmannForecastingPipeline',
    'RossmannDataLoader',
    'RossmannDataPreprocessor', 
    'ModelTrainer',
    'ModelEvaluator',
    'TimeSeriesSplitter'
]
