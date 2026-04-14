# Peak Predictor - Sales Forecasting Pipeline

A production-ready, object-oriented machine learning pipeline for retail sales forecasting that captures complex interactions between seasonal trends, holidays, and store-level promotional activities.

## 🚀 Features

- **Production-Ready MLOps**: Clean, modular, testable, and resource-efficient codebase
- **Three Advanced Algorithms**: SARIMA, XGBoost, Prophet
- **Time-Series-Aware**: Proper chronological splitting and feature engineering
- **Memory Efficient**: Polars-style thinking with aggressive dtype optimization
- **Comprehensive Evaluation**: Segmented metrics by promotions, seasons, and stores
- **Interactive Visualizations**: Modern plots with professional design elements
- **Extensive Logging**: Structured logging for debugging and reproducibility

## 📁 Project Structure

```
rossmann-forecasting/
├── src/
│   ├── data/
│   │   └── ingest.py              # Data ingestion with memory optimization
│   ├── eda/
│   │   └── eda_analyzer.py        # Exploratory data analysis
│   ├── preprocessing/
│   │   └── preprocessor.py        # Feature engineering & preprocessing
│   ├── models/
│   │   └── model_trainer.py       # Model training for all algorithms
│   ├── evaluation/
│   │   └── evaluator.py           # Comprehensive model evaluation
│   └── splitter.py                # Time series data splitting
├── data/                          # Data directory (add train.csv, store.csv)
├── plots/                         # Generated visualizations
├── main.py                        # Main pipeline script
├── requirements.txt               # Dependencies
└── README.md                      # This file
```

## 🛠️ Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd rossmann-forecasting
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Add your data files to the `data/` directory:
- `train.csv` - Rossmann training data
- `store.csv` - Store metadata

## 🎯 Quick Start

### Basic Usage

Run the complete pipeline with default settings:

```bash
python main.py
```

### Advanced Usage

```bash
python main.py --data-path custom_data --config config.json --output results.json
```

### Programmatic Usage

```python
from main import RossmannForecastingPipeline

# Initialize pipeline
pipeline = RossmannForecastingPipeline(data_path="data")

# Run complete pipeline
results = pipeline.run_complete_pipeline()

# Save results
pipeline.save_results(results, "my_results.json")
```

## 📊 Models Included

### Traditional Time Series
- **SARIMA**: Seasonal AutoRegressive Integrated Moving Average
- **Prophet**: Facebook's forecasting tool with seasonality

### Tree-Based Models
- **Random Forest**: Ensemble decision trees
- **XGBoost**: Gradient boosting with regularization
- **LightGBM**: Lightweight gradient boosting

### Deep Learning
- **LSTM**: Long Short-Term Memory neural networks for sequence modeling

## 🔧 Configuration

Create a `config.json` file to customize the pipeline:

```json
{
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
    "sarima": {"order": [1, 1, 1], "seasonal_order": [1, 1, 1, 7]},
    "xgboost": {"n_estimators": 100, "max_depth": 6}
  },
  "evaluation": {
    "save_plots": true,
    "plot_dir": "plots"
  }
}
```

## 📈 Feature Engineering

### Temporal Features
- Day of week, month, quarter, year
- Weekend indicators
- Month start/end flags

### Competition & Promotion Features
- Competition opened indicators
- Promo2 active status
- Holiday interaction features

### Lag & Rolling Features
- Sales lags (1, 7, 30 days)
- Rolling means and standard deviations
- Per-store calculations to prevent leakage

### Interaction Features
- Promo × Holiday interactions
- Competition × Promo interactions
- Weekend × Promo interactions

## 📊 Evaluation Metrics

### Overall Metrics
- **MAE**: Mean Absolute Error
- **RMSE**: Root Mean Square Error
- **MAPE**: Mean Absolute Percentage Error
- **SMAPE**: Symmetric Mean Absolute Percentage Error
- **R²**: Coefficient of Determination
- **Bias**: Mean prediction error

### Segmented Analysis
- **Promotional vs Non-promotional periods**
- **Store-level performance**
- **Seasonal patterns (monthly, quarterly)**
- **Day of week analysis**

## 🎨 Visualizations

The pipeline generates comprehensive visualizations:

- **EDA Plots**: Distributions, time series, seasonal decomposition
- **Prediction Plots**: Actual vs predicted comparisons
- **Residual Analysis**: Residual plots and Q-Q plots
- **Segmented Performance**: Performance by segments
- **Model Comparison**: Side-by-side model metrics

## 📝 Logging

The pipeline provides comprehensive logging:

- **Pipeline Log**: `rossmann_pipeline.log`
- **Structured Logging**: Timestamps, component names, levels
- **Error Tracking**: Detailed error messages and stack traces
- **Progress Tracking**: Step-by-step progress updates

## 🔬 Memory Optimization

The pipeline implements several memory optimization strategies:

- **Dtype Optimization**: Downcast numeric columns (float32, int32)
- **Categorical Encoding**: Efficient category dtypes
- **Lazy Operations**: Minimize intermediate copies
- **Per-Store Processing**: Group operations to reduce memory usage
- **Sampling for EDA**: Large datasets sampled for visualization

## 🧪 Testing

Run unit tests (when available):

```bash
python -m pytest tests/
```

## 📚 API Reference

### Core Classes

#### `RossmannDataLoader`
- Loads and merges train/store data
- Optimizes memory usage with dtype downcasting
- Handles datetime parsing and indexing

#### `RossmannDataPreprocessor`
- Time-series-aware feature engineering
- Domain-informed missing value imputation
- Lag and rolling window features
- Interaction feature creation

#### `ModelTrainer`
- Trains all supported models
- Hyperparameter configuration
- Model comparison and summary

#### `ModelEvaluator`
- Comprehensive evaluation metrics
- Segmented performance analysis
- Visualization generation
- Report generation

## 🏗️ Architecture

The pipeline follows modern MLOps principles:

- **Object-Oriented Design**: Clean inheritance and interfaces
- **Sklearn-Style API**: Consistent fit/transform semantics
- **Template Method Pattern**: Extensible base classes
- **Dependency Injection**: Configurable components
- **Error Handling**: Robust exception management
- **Logging**: Comprehensive debug information

## 🚀 Production Deployment

### Docker Support

```dockerfile
FROM python:3.9-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
CMD ["python", "main.py"]
```

### Environment Variables

```bash
export DATA_PATH="/data"
export CONFIG_PATH="/config/config.json"
export OUTPUT_PATH="/results/results.json"
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 📞 Support

For questions or issues:

1. Check the logs: `rossmann_pipeline.log`
2. Review the evaluation report: `evaluation_report.txt`
3. Examine the generated plots in `plots/`
4. Create an issue with detailed error information

## 🎯 Performance Tips

1. **Memory**: Use sampling for large datasets during EDA
2. **Speed**: Adjust model hyperparameters for faster training
3. **Accuracy**: Use segmented analysis to identify improvement areas
4. **Storage**: Clean up intermediate files and logs regularly

## 🔄 Version History

- **v1.0.0**: Initial release with complete pipeline
- Support for 6 model types
- Comprehensive evaluation
- Production-ready architecture

---

**Built with ❤️ for Meru University of Science and Technology Data Science Practicum**
