/**
 * Update Progress Tracker
 * Real-time progress tracking for document updates with stage-by-stage visualization
 */

class UpdateProgressTracker {
    constructor() {
        this.updateId = null;
        this.pollInterval = null;
        this.stages = [
            { id: 'started', label: 'Starting update', weight: 5 },
            { id: 'version_created', label: 'Creating version snapshot', weight: 10 },
            { id: 'changes_analyzed', label: 'Analyzing changes', weight: 15 },
            { id: 'content_chunked', label: 'Chunking content', weight: 20 },
            { id: 'embeddings_model_1', label: 'Generating embeddings (PubMedBERT)', weight: 20 },
            { id: 'embeddings_model_2', label: 'Generating embeddings (BGE-Large)', weight: 20 },
            { id: 'embeddings_model_3', label: 'Generating embeddings (GTE-Large)', weight: 20 },
            { id: 'vector_db_updated', label: 'Updating vector database', weight: 15 },
            { id: 'quality_validated', label: 'Validating quality', weight: 10 },
            { id: 'completed', label: 'Update complete', weight: 5 }
        ];
        this.currentStage = 0;
    }
    
    /**
     * Start tracking an update operation
     * @param {string} updateId - Update operation ID
     */
    start(updateId) {
        this.updateId = updateId;
        this.currentStage = 0;
        this.showProgressModal();
        this.startPolling();
    }
    
    /**
     * Show progress modal
     */
    showProgressModal() {
        const modalHtml = `
            <div class="modal is-active" id="update-progress-modal">
                <div class="modal-background"></div>
                <div class="modal-card">
                    <header class="modal-card-head">
                        <p class="modal-card-title">
                            <span class="icon"><i class="fas fa-spinner fa-spin"></i></span>
                            <span>Updating Document...</span>
                        </p>
                    </header>
                    <section class="modal-card-body">
                        <div class="content">
                            <!-- Overall Progress -->
                            <div class="mb-4">
                                <p class="heading mb-2">Overall Progress</p>
                                <progress class="progress is-primary" id="overall-progress" value="0" max="100">
                                    0%
                                </progress>
                                <p class="help has-text-centered" id="progress-percentage">0%</p>
                            </div>
                            
                            <!-- Current Stage -->
                            <div class="box has-background-light mb-4">
                                <p class="heading mb-2">Current Stage</p>
                                <p class="title is-6" id="current-stage">Initializing...</p>
                                <p class="help" id="stage-detail"></p>
                            </div>
                            
                            <!-- Stage Checklist -->
                            <div class="mb-4">
                                <p class="heading mb-3">Progress Stages</p>
                                <div id="stages-checklist">
                                    ${this.renderStagesChecklist()}
                                </div>
                            </div>
                            
                            <!-- Statistics -->
                            <div class="columns is-mobile is-multiline">
                                <div class="column is-6">
                                    <p class="heading">Chunks Processed</p>
                                    <p class="title is-6" id="chunks-processed">0 / 0</p>
                                </div>
                                <div class="column is-6">
                                    <p class="heading">Embeddings Generated</p>
                                    <p class="title is-6" id="embeddings-generated">0</p>
                                </div>
                                <div class="column is-6">
                                    <p class="heading">Time Elapsed</p>
                                    <p class="title is-6" id="time-elapsed">0s</p>
                                </div>
                                <div class="column is-6">
                                    <p class="heading">Est. Remaining</p>
                                    <p class="title is-6" id="time-remaining">-</p>
                                </div>
                            </div>
                        </div>
                    </section>
                    <footer class="modal-card-foot">
                        <button class="button is-small is-light" onclick="updateProgressTracker.pause()" id="pause-btn">
                            <span class="icon"><i class="fas fa-pause"></i></span>
                            <span>Pause</span>
                        </button>
                        <button class="button is-small is-danger is-light" onclick="updateProgressTracker.cancel()">
                            <span class="icon"><i class="fas fa-times"></i></span>
                            <span>Cancel</span>
                        </button>
                    </footer>
                </div>
            </div>
        `;
        
        // Add to document if not exists
        if (!document.getElementById('update-progress-modal')) {
            document.body.insertAdjacentHTML('beforeend', modalHtml);
        } else {
            document.getElementById('update-progress-modal').classList.add('is-active');
        }
        
        this.startTime = Date.now();
    }
    
    /**
     * Render stages checklist
     */
    renderStagesChecklist() {
        return this.stages.map((stage, index) => `
            <div class="field stage-item" id="stage-${index}">
                <label class="checkbox">
                    <input type="checkbox" disabled id="stage-check-${index}">
                    <span id="stage-label-${index}">${stage.label}</span>
                </label>
            </div>
        `).join('');
    }
    
    /**
     * Start polling for progress updates
     */
    startPolling() {
        this.pollInterval = setInterval(() => {
            this.pollProgress();
        }, 1000);
    }
    
    /**
     * Stop polling
     */
    stopPolling() {
        if (this.pollInterval) {
            clearInterval(this.pollInterval);
            this.pollInterval = null;
        }
    }
    
    /**
     * Poll for progress updates
     */
    async pollProgress() {
        if (!this.updateId) return;
        
        try {
            const response = await fetch(`/api/updates/${this.updateId}/progress`);
            if (!response.ok) return;
            
            const data = await response.json();
            
            if (data.status === 'completed') {
                this.stopPolling();
                this.showComplete(data);
            } else if (data.status === 'failed') {
                this.stopPolling();
                this.showError(data.error);
            } else {
                this.updateDisplay(data);
            }
            
        } catch (error) {
            console.error('Error polling progress:', error);
        }
    }
    
    /**
     * Update progress display
     * @param {Object} data - Progress data from API
     */
    updateDisplay(data) {
        // Update overall progress
        const progress = data.progress || 0;
        document.getElementById('overall-progress').value = progress;
        document.getElementById('progress-percentage').textContent = `${Math.round(progress)}%`;
        
        // Update current stage
        if (data.current_stage) {
            document.getElementById('current-stage').textContent = data.current_stage_label || data.current_stage;
            document.getElementById('stage-detail').textContent = data.stage_detail || '';
        }
        
        // Update stage checklist
        if (data.completed_stages) {
            data.completed_stages.forEach(stageId => {
                const stageIndex = this.stages.findIndex(s => s.id === stageId);
                if (stageIndex >= 0) {
                    const checkbox = document.getElementById(`stage-check-${stageIndex}`);
                    if (checkbox) {
                        checkbox.checked = true;
                    }
                }
            });
        }
        
        // Update statistics
        if (data.chunks_processed !== undefined) {
            document.getElementById('chunks-processed').textContent = 
                `${data.chunks_processed} / ${data.total_chunks || 0}`;
        }
        
        if (data.embeddings_generated !== undefined) {
            document.getElementById('embeddings-generated').textContent = data.embeddings_generated;
        }
        
        // Update time
        const elapsed = Math.round((Date.now() - this.startTime) / 1000);
        document.getElementById('time-elapsed').textContent = `${elapsed}s`;
        
        if (data.estimated_remaining_seconds) {
            document.getElementById('time-remaining').textContent = `${Math.round(data.estimated_remaining_seconds)}s`;
        }
    }
    
    /**
     * Show completion message
     * @param {Object} data - Completion data
     */
    showComplete(data) {
        const modal = document.getElementById('update-progress-modal');
        
        const completionHtml = `
            <div class="modal is-active" id="update-complete-modal">
                <div class="modal-background"></div>
                <div class="modal-card">
                    <header class="modal-card-head has-background-success-light">
                        <p class="modal-card-title has-text-success">
                            <span class="icon"><i class="fas fa-check-circle"></i></span>
                            <span>Update Successful!</span>
                        </p>
                    </header>
                    <section class="modal-card-body">
                        <div class="content">
                            <div class="notification is-success is-light mb-4">
                                <p class="title is-5">✅ Document Updated Successfully</p>
                                <p class="subtitle is-6 mb-0">Processing time: ${((Date.now() - this.startTime) / 1000).toFixed(1)}s</p>
                            </div>
                            
                            <div class="box">
                                <h5 class="subtitle is-6 mb-3">Update Summary</h5>
                                <div class="columns">
                                    <div class="column">
                                        <p class="heading">Efficiency Gain</p>
                                        <p class="title is-4">${data.efficiency_gain?.toFixed(1) || 0}%</p>
                                    </div>
                                    <div class="column">
                                        <p class="heading">Chunks Updated</p>
                                        <p class="title is-4">${data.chunks_updated || 0}</p>
                                    </div>
                                    <div class="column">
                                        <p class="heading">Quality Score</p>
                                        <p class="title is-4">${data.quality_score?.toFixed(2) || 'N/A'}</p>
                                    </div>
                                </div>
                            </div>
                            
                            ${data.version_created ? `
                                <div class="message is-info">
                                    <div class="message-body">
                                        <strong>Version Created:</strong> ${data.version_created}
                                    </div>
                                </div>
                            ` : ''}
                        </div>
                    </section>
                    <footer class="modal-card-foot">
                        <button class="button" onclick="location.reload()">
                            <span>Close</span>
                        </button>
                        <button class="button is-primary" onclick="location.href='/document-management'">
                            <span>View Document</span>
                        </button>
                    </footer>
                </div>
            </div>
        `;
        
        modal.outerHTML = completionHtml;
    }
    
    /**
     * Show error message
     * @param {string} error - Error message
     */
    showError(error) {
        const modal = document.getElementById('update-progress-modal');
        
        const errorHtml = `
            <div class="modal is-active" id="update-error-modal">
                <div class="modal-background"></div>
                <div class="modal-card">
                    <header class="modal-card-head has-background-danger-light">
                        <p class="modal-card-title has-text-danger">
                            <span class="icon"><i class="fas fa-exclamation-circle"></i></span>
                            <span>Update Failed</span>
                        </p>
                    </header>
                    <section class="modal-card-body">
                        <div class="content">
                            <div class="notification is-danger is-light">
                                <p class="mb-2"><strong>An error occurred during the update:</strong></p>
                                <p>${error}</p>
                            </div>
                            
                            <p class="mt-4">The document has been preserved in its original state. You can try again or contact support if the issue persists.</p>
                        </div>
                    </section>
                    <footer class="modal-card-foot">
                        <button class="button" onclick="location.reload()">
                            <span>Close</span>
                        </button>
                        <button class="button is-primary" onclick="location.href='/support?error=' + encodeURIComponent('${error}')">
                            <span>Contact Support</span>
                        </button>
                    </footer>
                </div>
            </div>
        `;
        
        modal.outerHTML = errorHtml;
    }
    
    /**
     * Pause update operation
     */
    pause() {
        if (!this.updateId) return;
        
        // Would send pause request to API
        console.log('Pause requested for update:', this.updateId);
        this.stopPolling();
        
        const pauseBtn = document.getElementById('pause-btn');
        pauseBtn.innerHTML = '<span class="icon"><i class="fas fa-play"></i></span><span>Resume</span>';
        pauseBtn.onclick = () => this.resume();
    }
    
    /**
     * Resume update operation
     */
    resume() {
        if (!this.updateId) return;
        
        // Would send resume request to API
        console.log('Resume requested for update:', this.updateId);
        this.startPolling();
        
        const pauseBtn = document.getElementById('pause-btn');
        pauseBtn.innerHTML = '<span class="icon"><i class="fas fa-pause"></i></span><span>Pause</span>';
        pauseBtn.onclick = () => this.pause();
    }
    
    /**
     * Cancel update operation
     */
    async cancel() {
        if (!this.updateId) return;
        
        if (!confirm('Are you sure you want to cancel this update? Changes will be rolled back.')) {
            return;
        }
        
        try {
            const response = await fetch(`/api/updates/${this.updateId}/cancel`, {
                method: 'POST'
            });
            
            if (response.ok) {
                this.stopPolling();
                this.showCancelled();
            } else {
                alert('Failed to cancel update');
            }
            
        } catch (error) {
            console.error('Error cancelling update:', error);
            alert('Error cancelling update: ' + error.message);
        }
    }
    
    /**
     * Show cancellation confirmation
     */
    showCancelled() {
        const modal = document.getElementById('update-progress-modal');
        modal.innerHTML = `
            <div class="modal-background"></div>
            <div class="modal-card">
                <header class="modal-card-head has-background-warning-light">
                    <p class="modal-card-title">
                        <span class="icon"><i class="fas fa-ban"></i></span>
                        <span>Update Cancelled</span>
                    </p>
                </header>
                <section class="modal-card-body">
                    <div class="notification is-warning is-light">
                        <p>The update operation has been cancelled and changes have been rolled back.</p>
                        <p class="mt-2">Your document remains in its original state.</p>
                    </div>
                </section>
                <footer class="modal-card-foot">
                    <button class="button" onclick="location.reload()">
                        <span>Close</span>
                    </button>
                </footer>
            </div>
        `;
    }
    
    /**
     * Close progress modal
     */
    close() {
        this.stopPolling();
        const modal = document.getElementById('update-progress-modal');
        if (modal) {
            modal.classList.remove('is-active');
        }
    }
}

// Create global instance
const updateProgressTracker = new UpdateProgressTracker();

// Export for use in other scripts
window.UpdateProgressTracker = UpdateProgressTracker;
window.updateProgressTracker = updateProgressTracker;

