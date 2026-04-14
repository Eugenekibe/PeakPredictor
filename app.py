"""
Peak Predictor - Sales Forecasting Web Application

This module provides a web interface for the Peak Predictor sales forecasting pipeline,
allowing users to upload data, run predictions, and visualize results interactively.
"""

import os
import json
import pandas as pd
import numpy as np
from flask import Flask, render_template, request, jsonify, send_file
from werkzeug.utils import secure_filename
import logging
from pathlib import Path
import base64
from io import BytesIO
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# Import ML pipeline components
from src.data.ingest import RossmannDataLoader
from src.eda.eda_analyzer import EDA_Analyzer
from src.preprocessing.preprocessor import RossmannDataPreprocessor
from src.splitter import TimeSeriesSplitter
from src.models.model_trainer import ModelTrainer
from src.evaluation.evaluator import ModelEvaluator
from main import RossmannForecastingPipeline

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global variables for pipeline and results
pipeline = None
current_results = None

# Ensure upload directory exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('static/plots', exist_ok=True)


@app.route('/')
def index():
    """Render the main dashboard page."""
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload_data():
    """Handle data file uploads."""
    try:
        logger.info("Upload endpoint called")
        
        # Check if data already exists locally
        train_path = os.path.join('data', 'train.csv')
        store_path = os.path.join('data', 'store.csv')
        
        logger.info(f"Checking for files: {train_path}, {store_path}")
        logger.info(f"Train file exists: {os.path.exists(train_path)}")
        logger.info(f"Store file exists: {os.path.exists(store_path)}")
        
        if os.path.exists(train_path) and os.path.exists(store_path):
            # Use existing local data
            try:
                logger.info("Reading local data files...")
                train_df = pd.read_csv(train_path)
                store_df = pd.read_csv(store_path)
                
                logger.info(f"Data loaded successfully. Train shape: {train_df.shape}, Store shape: {store_df.shape}")
                
                # Basic validation
                required_train_cols = ['Store', 'DayOfWeek', 'Date', 'Sales', 'Customers']
                required_store_cols = ['Store', 'StoreType', 'Assortment']
                
                missing_train = [col for col in required_train_cols if col not in train_df.columns]
                missing_store = [col for col in required_store_cols if col not in store_df.columns]
                
                if missing_train or missing_store:
                    logger.error(f"Missing columns. Train: {missing_train}, Store: {missing_store}")
                    return jsonify({
                        'error': f'Missing required columns. Train: {missing_train}, Store: {missing_store}'
                    }), 400
                
                logger.info("Returning successful response")
                
                # Handle NaN values by converting to None for JSON compatibility
                train_preview = train_df.head().to_dict('records')
                store_preview = store_df.head().to_dict('records')
                
                # Replace NaN with None for JSON compatibility
                for record in train_preview:
                    for key, value in record.items():
                        if pd.isna(value):
                            record[key] = None
                
                for record in store_preview:
                    for key, value in record.items():
                        if pd.isna(value):
                            record[key] = None
                
                return jsonify({
                    'success': True,
                    'message': 'Using existing local data files',
                    'train_shape': train_df.shape,
                    'store_shape': store_df.shape,
                    'train_preview': train_preview,
                    'store_preview': store_preview,
                    'source': 'local'
                })
                
            except Exception as e:
                logger.error(f"Error reading local files: {str(e)}")
                return jsonify({'error': f'Error reading local files: {str(e)}'}), 400
        
        # If local files don't exist, handle upload
        if 'train_file' not in request.files or 'store_file' not in request.files:
            return jsonify({'error': 'Both train.csv and store.csv files are required'}), 400
        
        train_file = request.files['train_file']
        store_file = request.files['store_file']
        
        if train_file.filename == '' or store_file.filename == '':
            return jsonify({'error': 'No files selected'}), 400
        
        # Save uploaded files
        train_filename = secure_filename(train_file.filename)
        store_filename = secure_filename(store_file.filename)
        
        train_path = os.path.join(app.config['UPLOAD_FOLDER'], 'train.csv')
        store_path = os.path.join(app.config['UPLOAD_FOLDER'], 'store.csv')
        
        train_file.save(train_path)
        store_file.save(store_path)
        
        # Validate file formats
        try:
            train_df = pd.read_csv(train_path)
            store_df = pd.read_csv(store_path)
            
            # Basic validation
            required_train_cols = ['Store', 'DayOfWeek', 'Date', 'Sales', 'Customers']
            required_store_cols = ['Store', 'StoreType', 'Assortment']
            
            missing_train = [col for col in required_train_cols if col not in train_df.columns]
            missing_store = [col for col in required_store_cols if col not in store_df.columns]
            
            if missing_train or missing_store:
                return jsonify({
                    'error': f'Missing required columns. Train: {missing_train}, Store: {missing_store}'
                }), 400
            
            return jsonify({
                'success': True,
                'message': 'Files uploaded successfully',
                'train_shape': train_df.shape,
                'store_shape': store_df.shape,
                'train_preview': train_df.head().to_dict('records'),
                'store_preview': store_df.head().to_dict('records'),
                'source': 'upload'
            })
            
        except Exception as e:
            return jsonify({'error': f'Error reading files: {str(e)}'}), 400
            
    except Exception as e:
        logger.error(f"Upload error: {str(e)}")
        return jsonify({'error': f'Upload failed: {str(e)}'}), 500


@app.route('/test', methods=['POST'])
def test_endpoint():
    """Test endpoint to isolate issues."""
    try:
        logger.info("Test endpoint called")
        return jsonify({
            'success': True,
            'message': 'Test endpoint working',
            'timestamp': str(datetime.now())
        })
    except Exception as e:
        logger.error(f"Test endpoint error: {str(e)}")
        return jsonify({'error': f'Test failed: {str(e)}'}), 500


@app.route('/initialize', methods=['POST'])
def initialize_pipeline():
    """Initialize the forecasting pipeline."""
    global pipeline
    try:
        logger.info("=== INITIALIZE ENDPOINT CALLED ===")
        
        # Handle JSON parsing more robustly
        try:
            config = request.get_json() or {}
            logger.info(f"Received config: {config}")
        except Exception as e:
            logger.warning(f"Failed to parse JSON, using empty config: {str(e)}")
            config = {}
        
        # Check if we should use local data or uploaded data
        train_path = os.path.join('data', 'train.csv')
        store_path = os.path.join('data', 'store.csv')
        
        logger.info(f"Checking data paths: {train_path}, {store_path}")
        logger.info(f"Train exists: {os.path.exists(train_path)}")
        logger.info(f"Store exists: {os.path.exists(store_path)}")
        
        if os.path.exists(train_path) and os.path.exists(store_path):
            data_path = 'data'
            logger.info("Using local data directory")
        else:
            data_path = app.config['UPLOAD_FOLDER']
            logger.info("Using upload directory")
        
        logger.info(f"About to create pipeline with data_path: {data_path}")
        
        # Create a simple pipeline test first
        try:
            logger.info("Creating RossmannForecastingPipeline...")
            pipeline = RossmannForecastingPipeline(
                data_path=data_path,
                config_path=config.get('config_path')
            )
            logger.info("Pipeline object created successfully")
        except Exception as e:
            logger.error(f"Pipeline creation failed: {str(e)}")
            logger.error(f"Error type: {type(e).__name__}")
            import traceback
            logger.error(f"Full traceback: {traceback.format_exc()}")
            return jsonify({'error': f'Initialization failed: {str(e)}'}), 500
        
        logger.info("Pipeline creation successful, proceeding with data loading...")
        
        try:
            logger.info("Loading data...")
            pipeline.load_data()
            logger.info("Data loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load data: {str(e)}")
            import traceback
            logger.error(f"Data loading traceback: {traceback.format_exc()}")
            return jsonify({'error': f'Initialization failed: {str(e)}'}), 500
        
        try:
            logger.info("Getting data info...")
            data_info = pipeline.data_loader.get_data_info()
            logger.info(f"Data info retrieved: {data_info}")
        except Exception as e:
            logger.error(f"Failed to get data info: {str(e)}")
            import traceback
            logger.error(f"Data info traceback: {traceback.format_exc()}")
            return jsonify({'error': f'Initialization failed: {str(e)}'}), 500
        
        logger.info("=== INITIALIZATION SUCCESSFUL ===")
        return jsonify({
            'success': True,
            'data_info': data_info,
            'message': 'Pipeline initialized successfully',
            'data_source': data_path
        })
        
    except Exception as e:
        logger.error(f"=== INITIALIZATION FAILED: {str(e)}")
        logger.error(f"Error type: {type(e).__name__}")
        import traceback
        logger.error(f"Full traceback: {traceback.format_exc()}")
        return jsonify({'error': f'Initialization failed: {str(e)}'}), 500


@app.route('/eda', methods=['POST'])
def run_eda():
    """Run exploratory data analysis."""
    global pipeline
    try:
        if pipeline is None:
            return jsonify({'error': 'Pipeline not initialized'}), 400
        
        pipeline.perform_eda()
        
        # Generate sample plots as base64
        plots = {}
        plot_dir = Path('static/plots')
        
        plot_files = {
            'distributions': 'distributions.png',
            'time_series': 'time_series.png',
            'seasonal_decomposition': 'seasonal_decomposition.png',
            'promo_impact': 'promo_impact.png'
        }
        
        for plot_name, filename in plot_files.items():
            plot_path = plot_dir / filename
            if plot_path.exists():
                with open(plot_path, 'rb') as f:
                    plots[plot_name] = base64.b64encode(f.read()).decode('utf-8')
        
        return jsonify({
            'success': True,
            'plots': plots,
            'message': 'EDA completed successfully'
        })
        
    except Exception as e:
        logger.error(f"EDA error: {str(e)}")
        return jsonify({'error': f'EDA failed: {str(e)}'}), 500


@app.route('/run_pipeline', methods=['POST'])
def run_complete_pipeline():
    """Run the complete forecasting pipeline."""
    global pipeline, current_results
    try:
        logger.info("=== RUNNING COMPLETE PIPELINE ===")
        
        # Step 1: Initialize pipeline
        logger.info("Step 1: Initializing pipeline...")
        if pipeline is None:
            # Initialize with local data
            data_path = 'data' if os.path.exists('data/train.csv') else app.config['UPLOAD_FOLDER']
            pipeline = RossmannForecastingPipeline(data_path=data_path)
        
        pipeline.load_data()
        logger.info("Pipeline initialized and data loaded")
        
        # Step 2: Run EDA
        logger.info("Step 2: Running EDA...")
        pipeline.perform_eda()
        logger.info("EDA completed")
        
        # Step 3: Preprocess and split data
        logger.info("Step 3: Preprocessing data...")
        pipeline.preprocess_data()
        pipeline.split_data()
        logger.info("Data preprocessing completed")
        
        # Step 4: Train models
        logger.info("Step 4: Training models...")
        pipeline.train_models()
        logger.info("Model training completed")
        
        # Step 5: Evaluate models
        logger.info("Step 5: Evaluating models...")
        pipeline.evaluate_models()
        current_results = pipeline.evaluation_results
        
        # Get model comparison
        comparison = pipeline.evaluator.compare_models(current_results)
        logger.info("Model evaluation completed")
        
        # Step 6: Generate plots
        logger.info("Step 6: Generating plots...")
        plots = {}
        plot_dir = Path('static/plots')
        plot_dir.mkdir(exist_ok=True)
        
        # Generate evaluation plots
        pipeline._generate_evaluation_plots()
        
        # Load plots as base64
        plot_files = {
            'distributions': 'distributions.png',
            'time_series': 'time_series.png', 
            'seasonal_decomposition': 'seasonal_decomposition.png',
            'promo_impact': 'promo_impact.png'
        }
        
        for plot_name, filename in plot_files.items():
            plot_path = plot_dir / filename
            if plot_path.exists():
                with open(plot_path, 'rb') as f:
                    plots[plot_name] = base64.b64encode(f.read()).decode('utf-8')
        
        # Add evaluation plots
        eval_plot_files = {
            'predictions': None,
            'residuals': None,
            'segmented_performance': 'segmented_performance.png'
        }
        
        if not comparison.empty:
            best_model = comparison.iloc[0]['Model']
            eval_plot_files['predictions'] = f"{best_model}_predictions.png"
            eval_plot_files['residuals'] = f"{best_model}_residuals.png"
        
        for plot_name, filename in eval_plot_files.items():
            if filename:
                plot_path = plot_dir / filename
                if plot_path.exists():
                    with open(plot_path, 'rb') as f:
                        plots[plot_name] = base64.b64encode(f.read()).decode('utf-8')
        
        logger.info("=== PIPELINE COMPLETED SUCCESSFULLY ===")
        
        return jsonify({
            'success': True,
            'message': 'Complete pipeline executed successfully',
            'evaluation_results': current_results,
            'model_comparison': comparison.to_dict('records'),
            'plots': plots,
            'training_summary': pipeline.model_trainer.get_model_summary().to_dict('records') if hasattr(pipeline.model_trainer, 'get_model_summary') else None,
            'data_info': pipeline.data_loader.get_data_info() if hasattr(pipeline.data_loader, 'get_data_info') else None
        })
        
    except Exception as e:
        logger.error(f"Pipeline execution failed: {str(e)}")
        import traceback
        logger.error(f"Full traceback: {traceback.format_exc()}")
        return jsonify({'error': f'Pipeline execution failed: {str(e)}'}), 500


@app.route('/train', methods=['POST'])
def train_models():
    """Train all models."""
    global pipeline, current_results
    try:
        if pipeline is None:
            return jsonify({'error': 'Pipeline not initialized'}), 400
        
        # Get training configuration
        config = request.get_json() or {}
        selected_models = config.get('models', ['sarima', 'random_forest', 'xgboost'])
        
        # Update pipeline config with selected models
        if selected_models:
            filtered_models = {}
            for model in selected_models:
                if model in pipeline.config['models']:
                    filtered_models[model] = pipeline.config['models'][model]
            pipeline.config['models'] = filtered_models
        
        # Run preprocessing, splitting, and training
        pipeline.preprocess_data()
        pipeline.split_data()
        pipeline.train_models()
        
        # Get training summary
        summary = pipeline.model_trainer.get_model_summary()
        
        return jsonify({
            'success': True,
            'training_summary': summary.to_dict('records'),
            'message': 'Model training completed successfully'
        })
        
    except Exception as e:
        logger.error(f"Training error: {str(e)}")
        return jsonify({'error': f'Training failed: {str(e)}'}), 500


@app.route('/evaluate', methods=['POST'])
def evaluate_models():
    """Evaluate trained models."""
    global pipeline, current_results
    try:
        if pipeline is None:
            return jsonify({'error': 'Pipeline not initialized'}), 400
        
        pipeline.evaluate_models()
        current_results = pipeline.evaluation_results
        
        # Get model comparison
        comparison = pipeline.evaluator.compare_models(current_results)
        
        # Generate evaluation plots
        plots = {}
        plot_dir = Path('static/plots')
        
        plot_files = {
            'predictions': None,  # Will be set based on best model
            'residuals': None,    # Will be set based on best model
            'segmented_performance': 'segmented_performance.png'
        }
        
        # Find best model for prediction plots
        if not comparison.empty:
            best_model = comparison.iloc[0]['Model']
            plot_files['predictions'] = f"{best_model}_predictions.png"
            plot_files['residuals'] = f"{best_model}_residuals.png"
        
        for plot_name, filename in plot_files.items():
            if filename:
                plot_path = plot_dir / filename
                if plot_path.exists():
                    with open(plot_path, 'rb') as f:
                        plots[plot_name] = base64.b64encode(f.read()).decode('utf-8')
        
        return jsonify({
            'success': True,
            'evaluation_results': current_results,
            'model_comparison': comparison.to_dict('records'),
            'plots': plots,
            'message': 'Model evaluation completed successfully'
        })
        
    except Exception as e:
        logger.error(f"Evaluation error: {str(e)}")
        return jsonify({'error': f'Evaluation failed: {str(e)}'}), 500


@app.route('/predict', methods=['POST'])
def make_predictions():
    """Make predictions on new data."""
    global pipeline
    try:
        if pipeline is None:
            return jsonify({'error': 'Pipeline not initialized'}), 400
        
        data = request.get_json()
        model_name = data.get('model', 'xgboost')
        
        # Make predictions on test set
        y_pred = pipeline.model_trainer.predict(model_name, pipeline.X_test)
        
        # Create prediction results
        results = {
            'predictions': y_pred.tolist()[:100],  # Limit to first 100 for display
            'actual': pipeline.y_test.tolist()[:100],
            'dates': pipeline.X_test.index[:100].tolist(),
            'model': model_name
        }
        
        return jsonify({
            'success': True,
            'results': results,
            'message': f'Predictions generated using {model_name}'
        })
        
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500


@app.route('/results')
def get_results():
    """Get current results."""
    global current_results
    if current_results is None:
        return jsonify({'error': 'No results available'}), 404
    
    return jsonify({
        'success': True,
        'results': current_results
    })


@app.route('/download/<filename>')
def download_file(filename):
    """Download generated files."""
    try:
        if filename == 'results':
            return send_file('results.json', as_attachment=True)
        elif filename == 'report':
            return send_file('evaluation_report.txt', as_attachment=True)
        elif filename == 'logs':
            return send_file('rossmann_pipeline.log', as_attachment=True)
        else:
            return jsonify({'error': 'File not found'}), 404
    except Exception as e:
        return jsonify({'error': f'Download failed: {str(e)}'}), 500


@app.route('/health')
def health_check():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'pipeline_initialized': pipeline is not None
    })


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
