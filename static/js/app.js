// Rossmann Sales Forecasting Dashboard JavaScript

// Global variables
let performanceChart = null;
let predictionsChart = null;

// Utility functions
function showAlert(message, type = 'info') {
    const alertsContainer = document.getElementById('alerts');
    const alertDiv = document.createElement('div');
    alertDiv.className = `alert alert-${type} alert-dismissible fade show`;
    alertDiv.innerHTML = `
        ${message}
        <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
    `;
    alertsContainer.appendChild(alertDiv);
    
    // Auto-dismiss after 5 seconds
    setTimeout(() => {
        alertDiv.remove();
    }, 5000);
}

function updateStatus(status, type = 'success') {
    const statusElement = document.getElementById('status');
    const statusIcon = statusElement.previousElementSibling;
    
    statusElement.textContent = status;
    statusIcon.className = `fas fa-circle text-${type} me-2`;
}

function showProgress(show = true) {
    const progressCard = document.getElementById('progressCard');
    progressCard.style.display = show ? 'block' : 'none';
}

function updateProgress(percentage, text) {
    const progressBar = document.getElementById('progressBar');
    const progressMessage = document.getElementById('progressMessage');
    
    progressBar.style.width = `${percentage}%`;
    progressBar.textContent = `${percentage}%`;
    progressMessage.textContent = text;
}

function getSelectedModels() {
    const models = [];
    const checkboxes = document.querySelectorAll('input[type="checkbox"]:checked');
    checkboxes.forEach(checkbox => {
        models.push(checkbox.value);
    });
    return models;
}

// API call functions
async function apiCall(endpoint, method = 'GET', data = null) {
    const options = {
        method: method,
        headers: {
            'Content-Type': 'application/json',
        }
    };
    
    if (data && method !== 'GET') {
        options.body = JSON.stringify(data);
    }
    
    try {
        const response = await fetch(endpoint, options);
        const result = await response.json();
        
        if (!response.ok) {
            throw new Error(result.error || `HTTP error! status: ${response.status}`);
        }
        
        return result;
    } catch (error) {
        console.error('API call failed:', error);
        throw error;
    }
}

// Data upload function
async function uploadData() {
    try {
        updateStatus('Checking for data...', 'info');
        showProgress(true);
        updateProgress(10, 'Checking for local data files...');
        
        const response = await fetch('/upload', {
            method: 'POST',
            body: new FormData() // Empty form - let server check for local data
        });
        
        const result = await response.json();
        
        if (!response.ok) {
            throw new Error(result.error || 'Upload failed');
        }
        
        updateProgress(50, 'Data files loaded successfully');
        
        let message = `Data loaded successfully! Train: ${result.train_shape}, Store: ${result.store_shape}`;
        if (result.source === 'local') {
            message = `Using local data files! Train: ${result.train_shape}, Store: ${result.store_shape}`;
        }
        
        showAlert(message, 'success');
        updateStatus('Data ready', 'success');
        
        // Show data preview
        showDataPreview(result);
        
        setTimeout(() => {
            showProgress(false);
        }, 1000);
        
    } catch (error) {
        console.error('Upload error:', error);
        showAlert(`Data loading failed: ${error.message}`, 'danger');
        updateStatus('Data loading failed', 'danger');
        showProgress(false);
    }
}

function showDataPreview(data) {
    const dataInfoCard = document.getElementById('dataInfoCard');
    dataInfoCard.style.display = 'block';
    
    // Update data info (this would be populated after pipeline initialization)
    document.getElementById('trainShape').textContent = data.train_shape || 'Loading...';
    document.getElementById('memoryUsage').textContent = 'Calculating...';
}

// Pipeline initialization
async function initializePipeline() {
    try {
        updateStatus('Initializing pipeline...', 'warning');
        updateProgress(10, 'Initializing pipeline...');
        
        // Check if data is already loaded
        const dataInfoCard = document.getElementById('dataInfoCard');
        if (dataInfoCard && dataInfoCard.style.display !== 'none') {
            updateProgress(30, 'Data already loaded, initializing pipeline...');
            updateStatus('Data ready, initializing pipeline...', 'info');
        } else {
            // Load data first if not available
            updateProgress(15, 'Loading data first...');
            await uploadData();
        }
        
        const result = await apiCall('/initialize', 'POST');
        
        updateProgress(30, 'Pipeline initialized');
        
        // Update data info
        const dataInfo = result.data_info;
        document.getElementById('trainShape').textContent = dataInfo.shape;
        document.getElementById('memoryUsage').textContent = dataInfo.memory_usage_mb.toFixed(2);
        document.getElementById('dateRange').textContent = `${dataInfo.date_range.start} to ${dataInfo.date_range.end}`;
        document.getElementById('numStores').textContent = dataInfo.stores_count;
        document.getElementById('avgSales').textContent = dataInfo.avg_sales.toFixed(2);
        
        updateStatus('Pipeline ready', 'success');
        return result;
        
    } catch (error) {
        showAlert(`Pipeline initialization failed: ${error.message}`, 'danger');
        updateStatus('Initialization failed', 'danger');
        throw error;
    }
}

// EDA functions
async function runEDA() {
    try {
        showProgress(true);
        updateProgress(20, 'Initializing pipeline...');
        
        await initializePipeline();
        
        updateProgress(40, 'Running exploratory data analysis...');
        const result = await apiCall('/eda', 'POST');
        
        updateProgress(80, 'Generating visualizations...');
        
        // Display EDA plots
        displayEDAPlots(result.plots);
        
        updateProgress(100, 'EDA completed');
        showAlert('Exploratory Data Analysis completed successfully!', 'success');
        updateStatus('EDA completed', 'success');
        
        setTimeout(() => {
            showProgress(false);
        }, 1000);
        
    } catch (error) {
        showAlert(`EDA failed: ${error.message}`, 'danger');
        updateStatus('EDA failed', 'danger');
        showProgress(false);
    }
}

function displayEDAPlots(plots) {
    const edaPlotsCard = document.getElementById('edaPlotsCard');
    edaPlotsCard.style.display = 'block';
    
    // Update plot images
    if (plots.distributions) {
        document.getElementById('distributionsPlot').src = `data:image/png;base64,${plots.distributions}`;
    }
    if (plots.time_series) {
        document.getElementById('timeseriesPlot').src = `data:image/png;base64,${plots.time_series}`;
    }
    if (plots.seasonal_decomposition) {
        document.getElementById('seasonalPlot').src = `data:image/png;base64,${plots.seasonal_decomposition}`;
    }
    if (plots.promo_impact) {
        document.getElementById('promoPlot').src = `data:image/png;base64,${plots.promo_impact}`;
    }
}

// Model training functions
async function trainModels() {
    try {
        showProgress(true);
        updateProgress(20, 'Initializing pipeline...');
        
        // Check if data is loaded first
        const dataInfoCard = document.getElementById('dataInfoCard');
        if (dataInfoCard && dataInfoCard.style.display === 'none') {
            showAlert('Please load data first using "Load Local Data" button', 'warning');
            updateProgress(0, 'Data not loaded');
            return;
        }
        
        await initializePipeline();
        
        updateProgress(40, 'Preprocessing data...');
        
        const models = getSelectedModels();
        if (models.length === 0) {
            showAlert('Please select at least one model', 'warning');
            return;
        }
        
        updateProgress(60, 'Training models...');
        const result = await apiCall('/train', 'POST', { models: models });
        
        updateProgress(100, 'Training completed');
        
        // Display training results
        displayTrainingResults(result.training_summary);
        
        showAlert('Model training completed successfully!', 'success');
        updateStatus('Models trained', 'success');
        
        setTimeout(() => {
            showProgress(false);
        }, 1000);
        
    } catch (error) {
        showAlert(`Training failed: ${error.message}`, 'danger');
        updateStatus('Training failed', 'danger');
        showProgress(false);
    }
}

function displayTrainingResults(trainingSummary) {
    // Create a simple table with training results
    let html = '<div class="table-responsive"><table class="table table-sm">';
    html += '<thead><tr><th>Model</th><th>Status</th><th>Details</th></tr></thead><tbody>';
    
    trainingSummary.forEach(model => {
        html += `<tr>
            <td>${model.Model || model.model}</td>
            <td><span class="badge bg-success">Trained</span></td>
            <td>${model.Details || 'Ready for evaluation'}</td>
        </tr>`;
    });
    
    html += '</tbody></table></div>';
    
    // Show in a modal or card
    showAlert('Training results: ' + trainingSummary.length + ' models trained successfully', 'info');
}

// Model evaluation functions
async function evaluateModels() {
    try {
        showProgress(true);
        updateProgress(20, 'Evaluating models...');
        
        // Check if data is loaded first
        const dataInfoCard = document.getElementById('dataInfoCard');
        if (dataInfoCard && dataInfoCard.style.display === 'none') {
            showAlert('Please load data first using "Load Local Data" button', 'warning');
            updateProgress(0, 'Data not loaded');
            return;
        }
        
        const result = await apiCall('/evaluate', 'POST');
        
        updateProgress(80, 'Generating evaluation plots...');
        
        // Display evaluation results
        displayEvaluationResults(result.evaluation_results, result.model_comparison);
        displayEvaluationPlots(result.plots);
        
        updateProgress(100, 'Evaluation completed');
        showAlert('Model evaluation completed successfully!', 'success');
        updateStatus('Evaluation completed', 'success');
        
        setTimeout(() => {
            showProgress(false);
        }, 1000);
        
    } catch (error) {
        showAlert(`Evaluation failed: ${error.message}`, 'danger');
        updateStatus('Evaluation failed', 'danger');
        showProgress(false);
    }
}

function displayEvaluationResults(evaluationResults, modelComparison) {
    const modelPerformanceCard = document.getElementById('modelPerformanceCard');
    modelPerformanceCard.style.display = 'block';
    
    // Create performance chart
    const ctx = document.getElementById('performanceChart').getContext('2d');
    
    const models = modelComparison.map(m => m.Model);
    const rmseValues = modelComparison.map(m => m.RMSE);
    const maeValues = modelComparison.map(m => m.MAE);
    
    if (performanceChart) {
        performanceChart.destroy();
    }
    
    performanceChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: models,
            datasets: [
                {
                    label: 'RMSE',
                    data: rmseValues,
                    backgroundColor: 'rgba(255, 99, 132, 0.2)',
                    borderColor: 'rgba(255, 99, 132, 1)',
                    borderWidth: 1
                },
                {
                    label: 'MAE',
                    data: maeValues,
                    backgroundColor: 'rgba(54, 162, 235, 0.2)',
                    borderColor: 'rgba(54, 162, 235, 1)',
                    borderWidth: 1
                }
            ]
        },
        options: {
            responsive: true,
            scales: {
                y: {
                    beginAtZero: true
                }
            },
            plugins: {
                title: {
                    display: true,
                    text: 'Model Performance Comparison'
                }
            }
        }
    });
    
    // Display model rankings
    const rankingsHtml = modelComparison.map((model, index) => `
        <div class="d-flex justify-content-between align-items-center mb-2">
            <span>${index + 1}. ${model.Model}</span>
            <span class="badge bg-primary">RMSE: ${model.RMSE.toFixed(2)}</span>
        </div>
    `).join('');
    
    document.getElementById('modelRankings').innerHTML = rankingsHtml;
}

function displayEvaluationPlots(plots) {
    const evaluationPlotsCard = document.getElementById('evaluationPlotsCard');
    evaluationPlotsCard.style.display = 'block';
    
    // Update plot images
    if (plots.predictions) {
        document.getElementById('predictionsEvalPlot').src = `data:image/png;base64,${plots.predictions}`;
    }
    if (plots.residuals) {
        document.getElementById('residualsPlot').src = `data:image/png;base64,${plots.residuals}`;
    }
    if (plots.segmented_performance) {
        document.getElementById('segmentedPlot').src = `data:image/png;base64,${plots.segmented_performance}`;
    }
}

// Full pipeline execution
async function runPipeline() {
    try {
        showProgress(true);
        updateProgress(10, 'Starting complete pipeline...');
        updateStatus('Running complete pipeline...', 'info');
        
        // Simulate progress steps while waiting for backend
        let progressSteps = [
            { progress: 20, message: 'Loading and preprocessing data...' },
            { progress: 30, message: 'Initializing models...' },
            { progress: 40, message: 'Training SARIMA model...' },
            { progress: 50, message: 'Training XGBoost model...' },
            { progress: 60, message: 'Training Prophet model...' },
            { progress: 70, message: 'Evaluating models...' },
            { progress: 80, message: 'Generating visualizations...' },
            { progress: 90, message: 'Compiling results...' }
        ];
        
        let currentStep = 0;
        const progressInterval = setInterval(() => {
            if (currentStep < progressSteps.length) {
                updateProgress(progressSteps[currentStep].progress, progressSteps[currentStep].message);
                currentStep++;
            } else {
                clearInterval(progressInterval);
            }
        }, 3000); // Update every 3 seconds
        
        // Run complete pipeline in one call
        const result = await apiCall('/run_pipeline', 'POST');
        clearInterval(progressInterval);
        
        updateProgress(95, 'Displaying results...');
        
        // Display all results
        if (result.model_comparison) {
            displayModelComparison(result.model_comparison);
        }
        
        if (result.evaluation_results) {
            displayEvaluationResults(result.evaluation_results, result.model_comparison);
        }
        
        if (result.plots) {
            displayEvaluationPlots(result.plots);
        }
        
        if (result.training_summary) {
            displayTrainingSummary(result.training_summary);
        }
        
        updateProgress(100, 'Pipeline completed successfully!');
        showAlert('Full pipeline executed successfully!', 'success');
        updateStatus('Pipeline completed', 'success');
        
        setTimeout(() => {
            showProgress(false);
        }, 2000);
        
    } catch (error) {
        showAlert(`Pipeline execution failed: ${error.message}`, 'danger');
        updateStatus('Pipeline failed', 'danger');
        showProgress(false);
    }
}

// Display model comparison
function displayModelComparison(comparison) {
    const comparisonDiv = document.getElementById('modelComparison');
    if (!comparisonDiv) return;
    
    let tableHtml = `
        <table class="table table-dark table-striped">
            <thead>
                <tr>
                    <th>Model</th>
                    <th>MAE</th>
                    <th>RMSE</th>
                    <th>MAPE</th>
                    <th>Status</th>
                </tr>
            </thead>
            <tbody>
    `;
    
    comparison.forEach(model => {
        const status = model.MAE < 500 ? 'success' : model.MAE < 1000 ? 'warning' : 'danger';
        const statusIcon = model.MAE < 500 ? 'check' : model.MAE < 1000 ? 'exclamation' : 'times';
        
        tableHtml += `
            <tr>
                <td><strong>${model.Model}</strong></td>
                <td>${model.MAE ? model.MAE.toFixed(2) : 'N/A'}</td>
                <td>${model.RMSE ? model.RMSE.toFixed(2) : 'N/A'}</td>
                <td>${model.MAPE ? model.MAPE.toFixed(2) + '%' : 'N/A'}</td>
                <td><span class="badge bg-${status}"><i class="fas fa-${statusIcon} me-1"></i>${status}</span></td>
            </tr>
        `;
    });
    
    tableHtml += '</tbody></table>';
    comparisonDiv.innerHTML = tableHtml;
    
    // Show results card
    const resultsCard = document.getElementById('resultsCard');
    if (resultsCard) {
        resultsCard.style.display = 'block';
    }
}

// Display training summary
function displayTrainingSummary(summary) {
    const summaryDiv = document.getElementById('trainingSummary');
    if (!summaryDiv || !summary) return;
    
    let summaryHtml = '<div class="table-responsive"><table class="table table-dark table-striped"><thead><tr><th>Model</th><th>Status</th><th>Training Time</th></tr></thead><tbody>';
    
    summary.forEach(model => {
        summaryHtml += `
            <tr>
                <td><strong>${model.Model}</strong></td>
                <td><span class="badge bg-success">Trained</span></td>
                <td>${model.Training_Time || 'N/A'}</td>
            </tr>
        `;
    });
    
    summaryHtml += '</tbody></table></div>';
    summaryDiv.innerHTML = summaryHtml;
}

// Display evaluation plots
function displayEvaluationPlots(plots) {
    // EDA plots
    if (plots.distributions) {
        document.getElementById('distributionsPlot').src = `data:image/png;base64,${plots.distributions}`;
    }
    if (plots.time_series) {
        document.getElementById('timeSeriesPlot').src = `data:image/png;base64,${plots.time_series}`;
    }
    if (plots.seasonal_decomposition) {
        document.getElementById('seasonalPlot').src = `data:image/png;base64,${plots.seasonal_decomposition}`;
    }
    if (plots.promo_impact) {
        document.getElementById('promoImpactPlot').src = `data:image/png;base64,${plots.promo_impact}`;
    }
    
    // Evaluation plots
    if (plots.predictions) {
        document.getElementById('predictionsEvalPlot').src = `data:image/png;base64,${plots.predictions}`;
    }
    if (plots.residuals) {
        document.getElementById('residualsPlot').src = `data:image/png;base64,${plots.residuals}`;
    }
    if (plots.segmented_performance) {
        document.getElementById('segmentedPlot').src = `data:image/png;base64,${plots.segmented_performance}`;
    }
    
    // Show plot cards
    const edaCard = document.getElementById('edaPlotsCard');
    if (edaCard) {
        edaCard.style.display = 'block';
    }
    
    const evalCard = document.getElementById('evaluationPlotsCard');
    if (evalCard) {
        evalCard.style.display = 'block';
    }
}

// Display evaluation results
function displayEvaluationResults(results, comparison) {
    // This function is already implemented above
    console.log('Evaluation results displayed');
}

// Download functions
function downloadFile(filename) {
    window.open(`/download/${filename}`, '_blank');
}

// Initialize the application
document.addEventListener('DOMContentLoaded', function() {
    // Check server health
    fetch('/health')
        .then(response => response.json())
        .then(data => {
            if (data.status === 'healthy') {
                updateStatus('Connected to server', 'success');
            } else {
                updateStatus('Server issues detected', 'warning');
            }
        })
        .catch(error => {
            updateStatus('Cannot connect to server', 'danger');
            showAlert('Cannot connect to the server. Please ensure the Flask app is running.', 'danger');
        });
    
    // Add file input change handlers
    document.getElementById('trainFile').addEventListener('change', function(e) {
        if (e.target.files.length > 0) {
            showAlert(`Selected: ${e.target.files[0].name}`, 'info');
            // If both files are selected, enable upload
            const storeFile = document.getElementById('storeFile').files[0];
            if (storeFile) {
                showAlert('Both files selected - ready to upload!', 'success');
            }
        }
    });
    
    document.getElementById('storeFile').addEventListener('change', function(e) {
        if (e.target.files.length > 0) {
            showAlert(`Selected: ${e.target.files[0].name}`, 'info');
            // If both files are selected, enable upload
            const trainFile = document.getElementById('trainFile').files[0];
            if (trainFile) {
                showAlert('Both files selected - ready to upload!', 'success');
            }
        }
    });
    
    // Auto-load local data on page load
    setTimeout(() => {
        uploadData();
    }, 1000);
});
