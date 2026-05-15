// Main JavaScript file for AutoRAG

// Global variables
let currentWorkflowId = null;
let refreshInterval = null;

// Initialize the application
document.addEventListener('DOMContentLoaded', function() {
    initializeApp();
});

function initializeApp() {
    // Initialize tooltips
    initializeTooltips();
    
    // Initialize file upload handlers
    initializeFileUpload();
    
    // Initialize form handlers
    initializeFormHandlers();
    
    // Initialize progress tracking
    initializeProgressTracking();
    
    console.log('Model Comparison Lab initialized');
}

// Tooltip initialization
function initializeTooltips() {
    const tooltipTriggerList = [].slice.call(document.querySelectorAll('[data-bs-toggle="tooltip"]'));
    tooltipTriggerList.map(function (tooltipTriggerEl) {
        return new bootstrap.Tooltip(tooltipTriggerEl);
    });
}

// File upload functionality
function initializeFileUpload() {
    const fileInput = document.getElementById('file-input');
    const uploadArea = document.getElementById('upload-area');
    
    if (fileInput && uploadArea) {
        // Drag and drop functionality
        uploadArea.addEventListener('dragover', handleDragOver);
        uploadArea.addEventListener('dragleave', handleDragLeave);
        uploadArea.addEventListener('drop', handleDrop);
        
        // Click to upload
        uploadArea.addEventListener('click', () => fileInput.click());
        
        // File input change
        fileInput.addEventListener('change', handleFileSelect);
    }
}

function handleDragOver(e) {
    e.preventDefault();
    e.currentTarget.classList.add('drag-over');
}

function handleDragLeave(e) {
    e.preventDefault();
    e.currentTarget.classList.remove('drag-over');
}

function handleDrop(e) {
    e.preventDefault();
    e.currentTarget.classList.remove('drag-over');
    
    const files = e.dataTransfer.files;
    if (files.length > 0) {
        handleFiles(files);
    }
}

function handleFileSelect(e) {
    const files = e.target.files;
    if (files.length > 0) {
        handleFiles(files);
    }
}

function handleFiles(files) {
    const fileList = document.getElementById('file-list');
    if (!fileList) return;
    
    // Clear existing files
    fileList.innerHTML = '';
    
    // Add new files
    Array.from(files).forEach(file => {
        const fileItem = createFileItem(file);
        fileList.appendChild(fileItem);
    });
    
    // Update file count
    updateFileCount(files.length);
}

function createFileItem(file) {
    const item = document.createElement('div');
    item.className = 'list-group-item d-flex justify-content-between align-items-center';
    
    item.innerHTML = `
        <div>
            <i class="bi bi-file-earmark-text text-primary me-2"></i>
            <span class="fw-medium">${file.name}</span>
            <small class="text-muted ms-2">(${formatFileSize(file.size)})</small>
        </div>
        <button class="btn btn-sm btn-outline-danger" onclick="removeFile(this)">
            <i class="bi bi-x"></i>
        </button>
    `;
    
    return item;
}

function removeFile(button) {
    const fileItem = button.closest('.list-group-item');
    fileItem.remove();
    
    // Update file count
    const fileList = document.getElementById('file-list');
    const remainingFiles = fileList.children.length;
    updateFileCount(remainingFiles);
}

function updateFileCount(count) {
    const fileCount = document.getElementById('file-count');
    if (fileCount) {
        fileCount.textContent = count;
    }
}

function formatFileSize(bytes) {
    if (bytes === 0) return '0 Bytes';
    
    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    
    return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
}

// Form handlers
function initializeFormHandlers() {
    // Workflow form submission
    const workflowForm = document.getElementById('workflow-form');
    if (workflowForm) {
        workflowForm.addEventListener('submit', handleWorkflowSubmission);
    }
    
    // PubMed form submission
    const pubmedForm = document.getElementById('pubmed-form');
    if (pubmedForm) {
        pubmedForm.addEventListener('submit', handlePubMedSubmission);
    }
    
    // Synthetic dataset form submission
    const syntheticForm = document.getElementById('synthetic-form');
    if (syntheticForm) {
        syntheticForm.addEventListener('submit', handleSyntheticSubmission);
    }
}

async function handleWorkflowSubmission(e) {
    e.preventDefault();
    
    const formData = new FormData(e.target);
    const submitBtn = e.target.querySelector('button[type="submit"]');
    
    // Disable submit button
    submitBtn.disabled = true;
    submitBtn.innerHTML = '<i class="bi bi-hourglass"></i> Starting Workflow...';
    
    try {
        const response = await fetch('/api/workflows', {
            method: 'POST',
            body: formData
        });
        
        if (response.ok) {
            const result = await response.json();
            currentWorkflowId = result.workflow_id;
            
            showAlert('Workflow started successfully!', 'success');
            
            // Redirect to workflow status page
            setTimeout(() => {
                window.location.href = `/workflow/${currentWorkflowId}`;
            }, 1500);
        } else {
            const error = await response.json();
            throw new Error(error.error || 'Failed to start workflow');
        }
    } catch (error) {
        showAlert('Error starting workflow: ' + error.message, 'danger');
    } finally {
        // Re-enable submit button
        submitBtn.disabled = false;
        submitBtn.innerHTML = '<i class="bi bi-play"></i> Start Workflow';
    }
}

async function handlePubMedSubmission(e) {
    e.preventDefault();
    
    const formData = new FormData(e.target);
    const submitBtn = e.target.querySelector('button[type="submit"]');
    
    // Disable submit button
    submitBtn.disabled = true;
    submitBtn.innerHTML = '<i class="bi bi-hourglass"></i> Fetching Articles...';
    
    try {
        const response = await fetch('/api/pubmed/fetch', {
            method: 'POST',
            body: formData
        });
        
        if (response.ok) {
            const result = await response.json();
            showAlert(`Successfully fetched ${result.count} articles from PubMed`, 'success');
            
            // Update file list if on the same page
            if (result.files && result.files.length > 0) {
                updateFileList(result.files);
            }
        } else {
            const error = await response.json();
            throw new Error(error.error || 'Failed to fetch PubMed articles');
        }
    } catch (error) {
        showAlert('Error fetching PubMed articles: ' + error.message, 'danger');
    } finally {
        // Re-enable submit button
        submitBtn.disabled = false;
        submitBtn.innerHTML = '<i class="bi bi-download"></i> Fetch Articles';
    }
}

async function handleSyntheticSubmission(e) {
    e.preventDefault();
    
    const formData = new FormData(e.target);
    const submitBtn = e.target.querySelector('button[type="submit"]');
    
    // Disable submit button
    submitBtn.disabled = true;
    submitBtn.innerHTML = '<i class="bi bi-hourglass"></i> Generating Dataset...';
    
    try {
        const response = await fetch('/api/synthetic/generate', {
            method: 'POST',
            body: formData
        });
        
        if (response.ok) {
            const result = await response.json();
            showAlert(`Successfully generated ${result.count} synthetic documents`, 'success');
            
            // Update file list if on the same page
            if (result.files && result.files.length > 0) {
                updateFileList(result.files);
            }
        } else {
            const error = await response.json();
            throw new Error(error.error || 'Failed to generate synthetic dataset');
        }
    } catch (error) {
        showAlert('Error generating synthetic dataset: ' + error.message, 'danger');
    } finally {
        // Re-enable submit button
        submitBtn.disabled = false;
        submitBtn.innerHTML = '<i class="bi bi-plus-circle"></i> Generate Dataset';
    }
}

// Progress tracking
function initializeProgressTracking() {
    // Check if we're on a workflow status page
    const workflowId = getWorkflowIdFromUrl();
    if (workflowId) {
        startProgressTracking(workflowId);
    }
}

function getWorkflowIdFromUrl() {
    const path = window.location.pathname;
    const match = path.match(/\/workflow\/([a-f0-9-]+)/);
    return match ? match[1] : null;
}

function startProgressTracking(workflowId) {
    currentWorkflowId = workflowId;
    
    // Start periodic updates
    refreshInterval = setInterval(() => {
        updateWorkflowStatus(workflowId);
    }, 2000);
    
    // Initial update
    updateWorkflowStatus(workflowId);
}

function stopProgressTracking() {
    if (refreshInterval) {
        clearInterval(refreshInterval);
        refreshInterval = null;
    }
}

async function updateWorkflowStatus(workflowId) {
    try {
        const response = await fetch(`/api/workflows/${workflowId}/status`);
        if (response.ok) {
            const status = await response.json();
            updateStatusDisplay(status);
            
            // Stop tracking if workflow is complete
            if (status.status === 'completed' || status.status === 'failed') {
                stopProgressTracking();
            }
        }
    } catch (error) {
        console.error('Error updating workflow status:', error);
    }
}

function updateStatusDisplay(status) {
    // Update status badge
    const statusBadge = document.getElementById('status-badge');
    if (statusBadge) {
        statusBadge.className = `badge bg-${getStatusColor(status.status)}`;
        statusBadge.textContent = status.status;
    }
    
    // Update progress bar
    const progressBar = document.getElementById('progress-bar');
    if (progressBar && status.progress !== undefined) {
        progressBar.style.width = `${status.progress}%`;
        progressBar.setAttribute('aria-valuenow', status.progress);
    }
    
    // Update progress text
    const progressText = document.getElementById('progress-text');
    if (progressText && status.progress !== undefined) {
        progressText.textContent = `${status.progress}%`;
    }
    
    // Update current step
    const currentStep = document.getElementById('current-step');
    if (currentStep && status.current_step) {
        currentStep.textContent = status.current_step;
    }
    
    // Update logs
    if (status.logs && status.logs.length > 0) {
        updateLogs(status.logs);
    }
}

function getStatusColor(status) {
    const colors = {
        'running': 'primary',
        'completed': 'success',
        'failed': 'danger',
        'queued': 'warning',
        'error': 'danger'
    };
    return colors[status] || 'secondary';
}

function updateLogs(logs) {
    const logsContainer = document.getElementById('logs-container');
    if (!logsContainer) return;
    
    const logsHtml = logs.map(log => `
        <div class="log-entry">
            <span class="text-muted">${formatTimestamp(log.timestamp)}</span>
            <span class="ms-2">${log.message}</span>
        </div>
    `).join('');
    
    logsContainer.innerHTML = logsHtml;
    
    // Scroll to bottom
    logsContainer.scrollTop = logsContainer.scrollHeight;
}

function formatTimestamp(timestamp) {
    const date = new Date(timestamp);
    return date.toLocaleTimeString();
}

// Utility functions
function showAlert(message, type = 'info') {
    // Remove existing alerts
    const existingAlerts = document.querySelectorAll('.alert');
    existingAlerts.forEach(alert => alert.remove());
    
    // Create new alert
    const alertDiv = document.createElement('div');
    alertDiv.className = `alert alert-${type} alert-dismissible fade show`;
    alertDiv.innerHTML = `
        ${message}
        <button type="button" class="btn-close" data-bs-dismiss="alert" aria-label="Close"></button>
    `;
    
    // Insert at the top of the main content
    const mainContent = document.querySelector('.container-fluid, .container');
    if (mainContent) {
        mainContent.insertBefore(alertDiv, mainContent.firstChild);
    }
    
    // Auto-dismiss after 5 seconds
    setTimeout(() => {
        if (alertDiv.parentNode) {
            alertDiv.remove();
        }
    }, 5000);
}

function updateFileList(files) {
    const fileList = document.getElementById('file-list');
    if (!fileList) return;
    
    // Clear existing files
    fileList.innerHTML = '';
    
    // Add new files
    files.forEach(file => {
        const fileItem = createFileItemFromData(file);
        fileList.appendChild(fileItem);
    });
    
    // Update file count
    updateFileCount(files.length);
}

function createFileItemFromData(file) {
    const item = document.createElement('div');
    item.className = 'list-group-item d-flex justify-content-between align-items-center';
    
    item.innerHTML = `
        <div>
            <i class="bi bi-file-earmark-text text-primary me-2"></i>
            <span class="fw-medium">${file.name}</span>
            <small class="text-muted ms-2">(${formatFileSize(file.size)})</small>
        </div>
        <div>
            <span class="badge bg-success">Added</span>
        </div>
    `;
    
    return item;
}

// Export functions for global access
window.showAlert = showAlert;
window.removeFile = removeFile;
window.updateFileList = updateFileList;