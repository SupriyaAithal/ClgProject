# Remote Server GPU Setup Guide

This guide explains how to configure and run the synthetic dataset generation and workflow evaluation on a remote server with a single GPU, maximizing GPU utilization.

## Prerequisites

1. Remote server with:
   - Single NVIDIA GPU
   - CUDA installed and configured
   - Ollama installed and running
   - Python environment with required packages

2. SSH access to the remote server

## Configuration

### 1. Environment Variables

The `.env` file in `model_comparison_lab/` directory has been configured with:

```bash
# Ollama Configuration
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_NUM_GPU=-1  # Use all available GPU layers

# GPU Configuration for Remote Server
CUDA_VISIBLE_DEVICES=0
PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512,roundup_power2_divisions:2

# Synthetic Dataset Generation Optimization
SYNTHETIC_DATASET_MAX_CONCURRENT_REQUESTS=2
SYNTHETIC_DATASET_MAX_TOKENS_PER_BATCH=1200
SYNTHETIC_DATASET_USE_ASYNC=true
```

### 2. Ollama GPU Configuration

Ensure Ollama is configured to use GPU. The `OLLAMA_NUM_GPU=-1` setting tells Ollama to use all available GPU layers.

```bash
# Check if Ollama can see GPU
ollama show llama3.1:8b --modelfile

# Pull model with GPU support
ollama pull llama3.1:8b
```

### 3. Verify GPU Setup

Before running workflows, verify GPU is accessible:

```bash
# Check CUDA availability
python3 -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"

# Check GPU memory
nvidia-smi

# Check Ollama connectivity
curl http://localhost:11434/api/tags
```

## Running Workflows

### 1. SSH into Remote Server

```bash
ssh user@remote-server
cd /path/to/Dara/model_comparison_lab
```

### 2. Activate Environment

```bash
# Activate conda/virtual environment
conda activate myenv
# or
source myenv/bin/activate
```

### 3. Run Synthetic Dataset Generation

The synthetic dataset generation will automatically:
- Use GPU via Ollama (configured via `OLLAMA_NUM_GPU`)
- Use async processing with concurrent requests (configured via `SYNTHETIC_DATASET_MAX_CONCURRENT_REQUESTS`)
- Optimize batch processing for GPU throughput

### 4. Run Workflow Evaluation

Workflow evaluation will automatically:
- Use CUDA for embedding models
- Adjust batch sizes based on GPU memory
- Use GPU for fine-tuning with memory-efficient settings
- Clear GPU cache between operations

## GPU Memory Optimization

The system automatically adjusts based on GPU memory:

### Fine-Tuning Batch Sizes
- **<8GB GPU**: batch_size=4, grad_accum=16
- **8-16GB GPU**: batch_size=8, grad_accum=8 (default)
- **>16GB GPU**: batch_size=16, grad_accum=4

### Embedding Batch Sizes
- Default: 16 (reduced from 32 for single GPU)
- Adaptive: 8-32 based on GPU memory pressure

### Memory Management
- Automatic GPU cache clearing between operations
- Gradient checkpointing for large models
- Model unloading when not in use
- Memory pressure detection to prevent OOM

## Monitoring GPU Usage

### During Execution

Monitor GPU usage in real-time:

```bash
# Watch GPU usage
watch -n 1 nvidia-smi

# Or use continuous monitoring
nvidia-smi -l 1
```

### Check GPU Memory

```python
import torch
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Total Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    print(f"Allocated: {torch.cuda.memory_allocated(0) / 1024**3:.2f} GB")
    print(f"Reserved: {torch.cuda.memory_reserved(0) / 1024**3:.2f} GB")
```

## Troubleshooting

### GPU Not Detected

1. Verify CUDA installation:
   ```bash
   nvidia-smi
   python3 -c "import torch; print(torch.cuda.is_available())"
   ```

2. Check CUDA_VISIBLE_DEVICES:
   ```bash
   echo $CUDA_VISIBLE_DEVICES
   ```

### Out of Memory (OOM) Errors

1. Reduce batch sizes in configuration
2. Enable gradient checkpointing (already enabled for large models)
3. Reduce `SYNTHETIC_DATASET_MAX_CONCURRENT_REQUESTS` if Ollama is using too much GPU memory
4. Process smaller batches

### Ollama Not Using GPU

1. Check Ollama logs:
   ```bash
   journalctl -u ollama -f
   ```

2. Verify model is loaded with GPU:
   ```bash
   ollama show llama3.1:8b
   ```

3. Restart Ollama service:
   ```bash
   sudo systemctl restart ollama
   ```

### Performance Issues

1. Monitor GPU utilization:
   ```bash
   nvidia-smi dmon -s u
   ```

2. Check if GPU is being used:
   - GPU utilization should be >80% during processing
   - Memory usage should be high but not at 100%

3. Verify Ollama GPU configuration:
   - Check `OLLAMA_NUM_GPU` in `.env`
   - Ensure Ollama service has GPU access

## Best Practices

1. **Single GPU Usage**: Always set `CUDA_VISIBLE_DEVICES=0` to ensure only one GPU is used

2. **Memory Management**: The system automatically manages GPU memory, but monitor usage during long runs

3. **Ollama Configuration**: Use `OLLAMA_NUM_GPU=-1` for maximum GPU utilization unless you need to reserve GPU memory for other processes

4. **Batch Processing**: The system automatically adjusts batch sizes based on GPU memory - no manual tuning needed

5. **Async Processing**: Synthetic dataset generation uses async processing by default for better GPU utilization

6. **Monitoring**: Always monitor GPU usage during first runs to ensure optimal configuration

## Performance Expectations

With proper GPU configuration:

- **Synthetic Dataset Generation**: 
  - GPU utilization: 60-90% (Ollama inference)
  - Throughput: Depends on model size and GPU
  - Async processing enables concurrent requests for better GPU utilization

- **Workflow Evaluation**:
  - GPU utilization: 70-95% (embedding + fine-tuning)
  - Memory usage: 60-85% of total GPU memory

- **Fine-Tuning**:
  - GPU utilization: 85-98% (training)
  - Memory usage: 70-90% of total GPU memory

## Additional Resources

- [Ollama GPU Documentation](https://github.com/ollama/ollama/blob/main/docs/gpu.md)
- [PyTorch CUDA Best Practices](https://pytorch.org/docs/stable/notes/cuda.html)
- [NVIDIA GPU Monitoring](https://developer.nvidia.com/nvidia-system-management-interface)

