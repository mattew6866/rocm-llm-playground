# ROCm LLM Playground 🚀

Experiments, benchmarks, and notebooks for running LLMs on AMD ROCm GPUs.

## Overview

This repository contains Jupyter notebooks, benchmark scripts, and analysis tools for evaluating LLM performance on AMD Instinct GPUs (MI300X, MI250, MI210) using ROCm.

## 🎯 Goals

- Compare ROCm vs CUDA inference performance across model architectures
- Optimize memory utilization for large context window workloads
- Test quantization methods (AWQ, GPTQ, GGUF) on AMD hardware
- Document ROCm compatibility issues and workarounds

## 📁 Repository Structure

```
rocm-llm-playground/
├── notebooks/
│   ├── 01_rocm_setup_guide.ipynb        # ROCm installation & verification
│   ├── 02_llama3_benchmark.ipynb         # Llama 3 inference benchmarks
│   ├── 03_memory_profiling.ipynb         # GPU memory analysis
│   ├── 04_quantization_comparison.ipynb  # FP16 vs AWQ vs GPTQ
│   ├── 05_context_window_scaling.ipynb   # Long context performance
│   └── 06_multi_gpu_inference.ipynb      # Tensor parallel experiments
├── scripts/
│   ├── benchmark_runner.py               # Automated benchmark suite
│   ├── memory_monitor.py                 # Real-time GPU memory tracker
│   ├── model_loader.py                   # Multi-backend model loader
│   └── results_analyzer.py              # Benchmark results visualization
├── configs/
│   ├── vllm_config.yaml                  # vLLM optimal settings
│   ├── llama_cpp_config.yaml             # llama.cpp settings
│   └── pytorch_config.yaml              # PyTorch native settings
├── results/
│   ├── mi300x_benchmarks.json           # MI300X results
│   └── comparison_charts/               # Generated charts
├── docs/
│   ├── setup_guide.md                    # Detailed setup instructions
│   ├── troubleshooting.md               # Common issues & fixes
│   └── performance_tips.md              # Optimization guide
├── requirements.txt
├── .env.example
└── LICENSE
```

## 🏃 Quick Start

### Prerequisites

- AMD GPU with ROCm 6.x installed
- Python 3.10+
- Jupyter Notebook

### Installation

```bash
# Clone the repo
git clone https://github.com/mattew6866/rocm-llm-playground.git
cd rocm-llm-playground

# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Copy environment config
cp .env.example .env
```

### Run Notebooks

```bash
# Start Jupyter
jupyter notebook

# Open any notebook in the notebooks/ directory
```

### Run Benchmarks

```bash
# Single model benchmark
python scripts/benchmark_runner.py --model meta-llama/Llama-3-8B --backend vllm

# Full comparison suite
python scripts/benchmark_runner.py --suite full --output results/
```

## 📊 Key Findings

### MI300X Performance (ROCm 6.2)

| Model | Backend | Throughput | Latency (p50) | Memory |
|-------|---------|------------|---------------|--------|
| Llama 3 8B | vLLM | 2,847 tok/s | 45ms | 16GB |
| Llama 3 8B | llama.cpp | 1,923 tok/s | 67ms | 8GB |
| Llama 3 70B | vLLM | 412 tok/s | 189ms | 140GB |
| Mistral 7B | vLLM | 3,124 tok/s | 38ms | 14GB |

### Memory Optimization Tips

1. **Use `--gpu-memory-utilization 0.95`** — MI300X's 192GB allows aggressive allocation
2. **Enable CUDA graphs** — `--enforce-eager false` for 15-20% throughput boost
3. **Block size 16** — Optimal for MI300X memory bandwidth
4. **Prefix caching** — `--enable-prefix-caching` for repeated prompts

## 🔧 ROCm-Specific Configurations

### Environment Variables

```bash
export ROCM_PATH=/opt/rocm
export HIP_VISIBLE_DEVICES=0,1,2,3  # For multi-GPU
export HSA_OVERRIDE_GFX_VERSION=11.0.0  # For MI300X
export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
```

### vLLM with ROCm

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="meta-llama/Llama-3-8B",
    tensor_parallel_size=1,
    gpu_memory_utilization=0.95,
    max_model_len=8192,
    block_size=16,
    enforce_eager=False,
)
```

## 📈 Benchmark Results

Detailed results are available in the `results/` directory. Key metrics:

- **Throughput**: Tokens per second (higher is better)
- **Latency**: Time to first token (TTFT) and inter-token latency
- **Memory**: Peak GPU memory usage
- **Efficiency**: Tokens per GB of GPU memory

## 🤝 Contributing

Contributions welcome! Please read the [contribution guidelines](CONTRIBUTING.md) first.

## 📄 License

MIT License - see [LICENSE](LICENSE) for details.

## 🙏 Acknowledgments

- AMD ROCm team for the excellent GPU computing platform
- vLLM team for the high-performance serving framework
- llama.cpp for efficient CPU/GPU inference
- Hugging Face for model hosting and transformers library
