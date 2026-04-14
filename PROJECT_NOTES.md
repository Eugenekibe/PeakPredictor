# Peak Predictor - Project Notes

## 🎯 Project Overview

**Objective**: Build a production-ready, object-oriented ML pipeline for retail sales forecasting that captures complex interactions between seasonal trends, holidays, and store-level promotional activities.

**Target**: Meru University Data Science Practicum - 2026 MLOps standards

**Dataset**: Rossmann Store Sales (Kaggle) - 1M+ records across 1,115 stores

**Project Name**: Peak Predictor - Advanced Sales Forecasting System

---

## 🎨 Frontend Features & Interactive Dashboard

### **Frontend Technology Stack**
- **Framework**: React with TypeScript
- **Styling**: TailwindCSS with custom dark theme
- **Components**: shadcn/ui component library
- **Icons**: Lucide React icons
- **Animations**: Framer Motion for smooth transitions
- **Charts**: Chart.js / Recharts for data visualization
- **State Management**: React Context / Redux Toolkit

### **Dashboard Layout & Navigation**
```
┌─────────────────────────────────────────────────────────┐
│ Header (Logo, Navigation, User Profile)                 │
├─────────────────────────────────────────────────────────┤
│ Sidebar │ Main Content Area                              │
│ ├─Data   │ ┌─Overview Cards (Metrics, KPIs)             │
│ ├─Models │ ├─Model Performance Comparison               │
│ ├─EDA    │ ├─Interactive Charts (Sales, Trends)        │
│ ├─Eval   │ ├─Feature Importance Visualization           │
│ └─Settings│ └─Prediction Interface                      │
└─────────────────────────────────────────────────────────┘
```

### **Key Frontend Features**

#### **1. Data Overview Dashboard**
- **Real-time Metrics**: Live sales figures, store counts, data quality indicators
- **Interactive Data Table**: Sortable, filterable dataset preview
- **Data Quality Report**: Missing values, data types, statistics
- **Upload Interface**: Drag-and-drop CSV file upload
- **Date Range Selector**: Interactive calendar for filtering data

#### **2. Exploratory Data Analysis (EDA) Section**
- **Distribution Plots**: Interactive histograms with KDE overlays
- **Time Series Viewer**: Zoomable, panable sales trends by store
- **Seasonal Decomposition**: Interactive trend/seasonal/residual components
- **Promotional Impact Analysis**: Before/after comparison charts
- **Store Comparison**: Multi-store performance heatmaps

#### **3. Model Training Interface**
- **Model Selection Panel**: Checkbox selection for models to train
- **Hyperparameter Controls**: Sliders and inputs for model parameters
- **Training Progress**: Real-time progress bars with metrics
- **Training History**: Past training runs with results comparison
- **Resource Monitoring**: CPU, memory usage during training

#### **4. Model Performance Dashboard**
- **Performance Comparison Table**: Sortable model metrics (MAE, RMSE, MAPE)
- **Model Ranking**: Visual ranking with star ratings
- **Performance Charts**: Bar charts comparing model metrics
- **Best Model Highlight**: Automatic best performer identification
- **Detailed Metrics**: Expandable rows with detailed statistics

#### **5. Prediction Interface**
- **Store Selector**: Dropdown with store search functionality
- **Date Picker**: Interactive calendar for prediction dates
- **Feature Input**: Manual feature adjustment sliders
- **Real-time Prediction**: Instant forecast generation
- **Confidence Intervals**: Prediction uncertainty visualization
- **Batch Prediction**: Upload CSV for multiple predictions

#### **6. Segmented Analysis Views**
- **Promotional vs Non-Promotional**: Side-by-side performance comparison
- **Seasonal Performance**: Monthly/quarterly performance heatmaps
- **Store-Level Analysis**: Individual store performance drill-down
- **Day of Week Analysis**: Weekly pattern visualization
- **Holiday Impact Analysis**: Holiday effect on sales

#### **7. Interactive Visualizations**
- **Sales Trend Charts**: Multi-store trend lines with legend toggle
- **Residual Analysis**: Interactive residual plots with zoom
- **Feature Importance**: Horizontal bar charts with hover details
- **Correlation Heatmap**: Interactive feature correlation matrix
- **Prediction vs Actual**: Scatter plots with regression line

### **Advanced Frontend Controls**

#### **Data Controls**
```javascript
// Data Upload Component
<DataUpload 
  onFileUpload={handleDataUpload}
  acceptedFormats={['.csv', '.xlsx']}
  maxFileSize={100}
  validationRules={dataValidationSchema}
/>

// Date Range Selector
<DateRangePicker
  startDate={startDate}
  endDate={endDate}
  onDateChange={handleDateChange}
  minDate={minAvailableDate}
  maxDate={maxAvailableDate}
/>

// Store Filter
<StoreFilter
  stores={availableStores}
  selectedStores={selectedStores}
  onSelectionChange={handleStoreSelection}
  multiSelect={true}
  searchEnabled={true}
/>
```

#### **Model Configuration Controls**
```javascript
// Model Selection Panel
<ModelSelector
  models={availableModels}
  selectedModels={selectedModels}
  onModelToggle={handleModelToggle}
  modelDescriptions={modelInfo}
/>

// Hyperparameter Controls
<HyperparameterControls
  model={selectedModel}
  parameters={modelParameters}
  onParameterChange={handleParameterChange}
  validationRules={parameterValidation}
/>

// Training Controls
<TrainingControls
  onStartTraining={handleTrainingStart}
  onStopTraining={handleTrainingStop}
  trainingProgress={trainingProgress}
  estimatedTime={estimatedTime}
/>
```

#### **Visualization Controls**
```javascript
// Chart Configuration
<ChartControls
  chartType={chartType}
  metrics={availableMetrics}
  selectedMetrics={selectedMetrics}
  onChartTypeChange={handleChartTypeChange}
  onMetricToggle={handleMetricToggle}
  timeRange={timeRange}
/>

// Interactive Features
<ChartInteractions
  zoomEnabled={true}
  panEnabled={true}
  crosshairEnabled={true}
  tooltipEnabled={true}
  exportFormats={['png', 'svg', 'pdf']}
/>
```

### **User Experience Features**

#### **Responsive Design**
- **Mobile Optimized**: Fully responsive layout for all screen sizes
- **Touch Friendly**: Large touch targets for mobile devices
- **Progressive Web App**: Offline capability with service workers
- **Dark/Light Theme**: Toggle between dark and light themes

#### **Accessibility Features**
- **Screen Reader Support**: ARIA labels and descriptions
- **Keyboard Navigation**: Full keyboard accessibility
- **High Contrast Mode**: Enhanced contrast for visibility
- **Text Resizing**: Scalable text for better readability

#### **Performance Optimizations**
- **Lazy Loading**: Components loaded on demand
- **Virtual Scrolling**: Efficient large dataset rendering
- **Chart Optimization**: Canvas-based rendering for performance
- **Caching Strategy**: Intelligent data caching and invalidation

#### **Error Handling & Feedback**
- **Loading States**: Skeleton loaders during data processing
- **Error Boundaries**: Graceful error handling with recovery options
- **Toast Notifications**: Non-intrusive success/error messages
- **Progress Indicators**: Real-time progress for long operations

### **Dashboard Customization**

#### **Widget Configuration**
```javascript
// Draggable Widgets
<DashboardGrid>
  <Widget id="metrics" title="Key Metrics" draggable={true} />
  <Widget id="charts" title="Sales Charts" resizable={true} />
  <Widget id="models" title="Model Performance" collapsible={true} />
</DashboardGrid>

// Custom Layouts
<LayoutSelector
  layouts={availableLayouts}
  currentLayout={currentLayout}
  onLayoutChange={handleLayoutChange}
  customLayoutEnabled={true}
/>
```

#### **Personalization Settings**
```javascript
// User Preferences
<UserSettings>
  <ThemeSelector themes={['dark', 'light', 'auto']} />
  <LanguageSelector languages={['en', 'es', 'fr']} />
  <TimeZoneSelector default="UTC" />
  <NotificationSettings />
</UserSettings>
```

### **Integration Features**

#### **API Integration**
- **Real-time Updates**: WebSocket connection for live data
- **RESTful API**: Complete CRUD operations for models and data
- **Authentication**: JWT-based secure API access
- **Rate Limiting**: Client-side rate limiting for API calls

#### **Export & Sharing**
- **Report Generation**: PDF/Excel report generation
- **Dashboard Sharing**: Shareable dashboard links
- **Data Export**: Export predictions and results
- **Model Export**: Download trained models

### **Technical Implementation**

#### **State Management**
```javascript
// Redux Store Structure
const store = {
  data: {
    rawDataset: null,
    processedData: null,
    metadata: {}
  },
  models: {
    trainedModels: [],
    trainingProgress: {},
    modelConfigurations: {}
  },
  ui: {
    selectedStores: [],
    dateRange: {},
    activeCharts: [],
    theme: 'dark'
  }
}
```

#### **Component Architecture**
```javascript
// Component Hierarchy
<App>
  <Header />
  <Sidebar />
  <MainContent>
    <Overview />
    <DataExplorer />
    <ModelTrainer />
    <Evaluation />
    <Predictions />
  </MainContent>
  <Footer />
</App>
```

---

## 📊 Models Implemented

### 1. **SARIMA (Seasonal AutoRegressive Integrated Moving Average)**
- **Type**: Statistical time series model
- **Use Case**: Captures seasonal patterns and trends
- **Parameters**: Order (p,d,q), Seasonal Order (P,D,Q,s)
- **Strengths**: Interpretable, handles seasonality well
- **Weaknesses**: Assumes linearity, slow on large datasets

### 2. **Random Forest**
- **Type**: Ensemble decision trees
- **Use Case**: General purpose forecasting with feature interactions
- **Parameters**: n_estimators=100, max_depth=10
- **Strengths**: Handles non-linear relationships, robust to outliers
- **Weaknesses**: Less interpretable, memory intensive

### 3. **XGBoost (Extreme Gradient Boosting)**
- **Type**: Gradient boosting trees
- **Use Case**: High-performance tabular forecasting
- **Parameters**: n_estimators=100, max_depth=6, learning_rate=0.1
- **Strengths**: State-of-the-art performance, handles missing data
- **Weaknesses**: Complex tuning, can overfit

### 4. **LightGBM (Light Gradient Boosting Machine)**
- **Type**: Gradient boosting with leaf-wise growth
- **Use Case**: Fast, efficient gradient boosting
- **Parameters**: n_estimators=100, max_depth=6, learning_rate=0.1
- **Strengths**: Very fast training, low memory usage
- **Weaknesses**: Can overfit on small datasets

### 5. **Prophet**
- **Type**: Decomposable time series model (Facebook)
- **Use Case**: Business forecasting with holidays/seasonality
- **Parameters**: yearly/weekly/daily seasonality
- **Strengths**: Automatic holiday detection, easy tuning
- **Weaknesses**: Less flexible than custom models

### 6. **LSTM (Long Short-Term Memory)**
- **Type**: Recurrent neural network
- **Use Case**: Complex sequence modeling
- **Parameters**: sequence_length=30, units=[50,50], epochs=50
- **Strengths**: Captures complex temporal patterns
- **Weaknesses**: Data hungry, long training time

---

## 🛠️ Training Methods & Techniques

### **Data Preprocessing**
1. **Memory Optimization**: Dtype downcasting (float32, int32, category)
2. **Missing Value Handling**: Domain-informed defaults for competition/promo dates
3. **Feature Engineering**: 15+ engineered features

### **Feature Engineering Techniques**
1. **Temporal Features**
   - Day of week, month, quarter, year
   - Weekend indicators, month start/end flags

2. **Lag Features**
   - sales_lag_1, sales_lag_7, sales_lag_30
   - Per-store calculation to prevent leakage

3. **Rolling Window Features**
   - Rolling means/std: 7-day, 30-day windows
   - Per-store rolling calculations

4. **Interaction Features**
   - promo__holiday, promo__weekend
   - competition__promo, state_holiday__school_holiday

5. **Competition/Promo Indicators**
   - competition_has_opened (boolean)
   - promo2_active (boolean)

### **Training Strategies**
1. **Time Series Split**: Chronological train/val/test (70/20/10)
2. **Cross-Validation**: TimeSeriesSplit for hyperparameter tuning
3. **Early Stopping**: Prevents overfitting (LSTM, LightGBM)
4. **Feature Scaling**: StandardScaler for numeric features
5. **Categorical Encoding**: Label encoding for store types

### **Hyperparameter Optimization**
- **Grid Search**: For Random Forest
- **Early Stopping**: For boosting models and LSTM
- **Default Parameters**: Optimized for retail forecasting

---

## 📈 Evaluation Metrics

### **Overall Metrics**
- **MAE** (Mean Absolute Error): Average absolute prediction error
- **RMSE** (Root Mean Square Error): Penalizes large errors
- **MAPE** (Mean Absolute Percentage Error): Relative error measure
- **SMAPE** (Symmetric MAPE): Balanced percentage error
- **R²** (R-squared): Variance explained by model
- **Bias**: Mean prediction error (systematic over/under prediction)

### **Segmented Analysis**
1. **Promotional Periods**: Promo vs Non-promo performance
2. **Store Level**: Per-store performance metrics
3. **Temporal**: Day of week, monthly, quarterly analysis
4. **Holiday Impact**: State/School holiday effects

---

## 🎛️ Dashboard Controls & Features

### **Main Pipeline Controls**
```bash
# Basic Usage
python main.py

# Advanced Controls
python main.py --data-path custom_data --config config.json --output results.json
```

### **Configuration Controls** (`config.json`)
```json
{
  "data": {
    "date_col": "Date",        // Date column name
    "target_col": "Sales",      // Target variable
    "store_col": "Store"        // Store identifier
  },
  "preprocessing": {
    "lag_features": [1, 7, 30],    // Lag periods
    "rolling_windows": [7, 30]      // Rolling window sizes
  },
  "splitting": {
    "train_ratio": 0.7,       // Training data ratio
    "val_ratio": 0.2,         // Validation ratio
    "test_ratio": 0.1         // Test ratio
  }
}
```

### **Model Configuration Controls**
```json
{
  "models": {
    "sarima": {
      "order": [1, 1, 1],           // ARIMA parameters
      "seasonal_order": [1, 1, 1, 7]  // Seasonal parameters
    },
    "xgboost": {
      "n_estimators": 100,          // Number of trees
      "max_depth": 6,               // Tree depth
      "learning_rate": 0.1          // Learning rate
    },
    "lstm": {
      "sequence_length": 30,        // Input sequence length
      "lstm_units": [50, 50],       // LSTM layer sizes
      "epochs": 50,                 // Training epochs
      "batch_size": 32              // Batch size
    }
  }
}
```

### **Programmatic Controls**
```python
# Initialize pipeline
pipeline = RossmannForecastingPipeline(
    data_path="data",
    config_path="config.json"
)

# Run complete pipeline
results = pipeline.run_complete_pipeline()

# Individual component controls
pipeline.load_data()           # Step 1: Data loading
pipeline.perform_eda()          # Step 2: Exploratory analysis
pipeline.preprocess_data()     # Step 3: Feature engineering
pipeline.split_data()          # Step 4: Data splitting
pipeline.train_models()        # Step 5: Model training
pipeline.evaluate_models()     # Step 6: Model evaluation
```

### **Visualization Controls**
```python
# EDA Visualizations
analyzer.plot_distributions()           # Feature distributions
analyzer.plot_time_series_by_store()    # Store time series
analyzer.seasonal_decomposition_plot()  # Seasonal patterns
analyzer.promo_impact_plot()           # Promotion effects

# Evaluation Visualizations
evaluator.plot_predictions_vs_actual()  # Prediction accuracy
evaluator.plot_residuals()              # Residual analysis
evaluator.plot_segmented_performance()  # Segmented metrics
```

### **Data Controls**
- **Data Path**: Specify custom data directory
- **Date Range**: Filter by specific time periods
- **Store Selection**: Train on specific stores
- **Feature Selection**: Choose which features to use

### **Output Controls**
- **Results Format**: JSON, CSV, or DataFrame
- **Plot Generation**: Enable/disable visualizations
- **Report Generation**: Detailed evaluation reports
- **Logging Level**: DEBUG, INFO, WARNING, ERROR

---

## 🔧 Advanced Controls

### **Memory Management**
- **Sampling Controls**: Sample large datasets for EDA
- **Batch Processing**: Process data in chunks
- **Dtype Optimization**: Automatic memory optimization

### **Model Selection**
- **Single Model Training**: Train specific models only
- **Ensemble Methods**: Combine multiple models
- **Custom Models**: Add new model implementations

### **Evaluation Controls**
- **Metric Selection**: Choose specific evaluation metrics
- **Segmentation**: Define custom segments for analysis
- **Threshold Setting**: Set performance thresholds

---

## 📊 Key Performance Indicators

### **Model Performance**
- **Best Model**: Typically XGBoost or LightGBM
- **Training Time**: LSTM > XGBoost > LightGBM > RF > Prophet > SARIMA
- **Memory Usage**: LSTM > RF > XGBoost > LightGBM > Prophet > SARIMA

### **Business Metrics**
- **Forecast Accuracy**: MAE typically 200-500 for daily sales
- **Promotional Impact**: 20-40% sales increase during promotions
- **Seasonal Patterns**: Strong weekly and monthly seasonality
- **Store Variability**: Significant performance differences across stores

---

## 🚀 Production Features

### **MLOps Capabilities**
- **Structured Logging**: Comprehensive pipeline logging
- **Error Handling**: Robust exception management
- **Configuration Management**: JSON-based configuration
- **Modular Design**: Easy to extend and modify

### **Scalability**
- **Memory Efficiency**: Optimized for large datasets
- **Parallel Processing**: Multi-core model training
- **Batch Processing**: Handle datasets of any size
- **Incremental Learning**: Support for online learning

---

## 📚 Quick Reference

### **Installation**
```bash
pip install -r requirements.txt
```

### **Data Requirements**
- `train.csv`: Sales data with Date, Store, Sales, Customers, Promo, etc.
- `store.csv`: Store metadata with competition and promotion info

### **Running Pipeline**
```bash
# Default run
python main.py

# Custom configuration
python main.py --config custom_config.json

# Custom data path
python main.py --data-path /path/to/data
```

### **Output Files**
- `results.json`: Complete pipeline results
- `evaluation_report.txt`: Detailed evaluation report
- `rossmann_pipeline.log`: Pipeline execution log
- `plots/`: All generated visualizations

---

**🎓 Designed for Meru University Data Science Practicum - 2026 MLOps Standards**

**Project**: Peak Predictor - Advanced Sales Forecasting System
