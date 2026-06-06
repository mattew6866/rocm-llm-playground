#!/usr/bin/env python3
"""
Multi-backend Model Loader for ROCm
Unified interface for loading models with different backends.
"""

import os
import sys
import argparse
import logging
from typing import Optional, Any
from dataclasses import dataclass
from enum import Enum

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Backend(Enum):
    VLLM = "vllm"
    LLAMA_CPP = "llama_cpp"
    PYTORCH = "pytorch"
    TRANSFORMERS = "transformers"


@dataclass
class ModelConfig:
    model_name: str
    backend: Backend
    gpu_memory_utilization: float = 0.90
    max_model_len: int = 8192
    tensor_parallel_size: int = 1
    quantization: Optional[str] = None
    dtype: str = "auto"
    device: str = "cuda"


class ModelLoader:
    def __init__(self, config: ModelConfig):
        self.config = config
        self.model = None
        self.tokenizer = None

    def load(self) -> Any:
        """Load model with the configured backend."""
        logger.info(f"Loading {self.config.model_name} with {self.config.backend.value}")

        if self.config.backend == Backend.VLLM:
            return self._load_vllm()
        elif self.config.backend == Backend.LLAMA_CPP:
            return self._load_llama_cpp()
        elif self.config.backend == Backend.PYTORCH:
            return self._load_pytorch()
        elif self.config.backend == Backend.TRANSFORMERS:
            return self._load_transformers()
        else:
            raise ValueError(f"Unknown backend: {self.config.backend}")

    def _load_vllm(self):
        """Load model with vLLM backend."""
        try:
            from vllm import LLM, SamplingParams
        except ImportError:
            logger.error("vLLM not installed. Install with: pip install vllm")
            sys.exit(1)

        kwargs = {
            "model": self.config.model_name,
            "gpu_memory_utilization": self.config.gpu_memory_utilization,
            "max_model_len": self.config.max_model_len,
            "tensor_parallel_size": self.config.tensor_parallel_size,
            "dtype": self.config.dtype,
            "enforce_eager": False,
            "block_size": 16,
        }

        if self.config.quantization:
            kwargs["quantization"] = self.config.quantization

        self.model = LLM(**kwargs)
        self.sampling_params = SamplingParams(
            temperature=0.7,
            top_p=0.9,
            max_tokens=512
        )
        return self.model

    def _load_llama_cpp(self):
        """Load model with llama.cpp backend."""
        try:
            from llama_cpp import Llama
        except ImportError:
            logger.error("llama-cpp-python not installed. Install with: pip install llama-cpp-python")
            sys.exit(1)

        # For llama.cpp, model_name should be a path to GGUF file
        kwargs = {
            "model_path": self.config.model_name,
            "n_ctx": self.config.max_model_len,
            "n_gpu_layers": -1,  # Offload all layers to GPU
            "verbose": False
        }

        self.model = Llama(**kwargs)
        return self.model

    def _load_pytorch(self):
        """Load model with native PyTorch."""
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError:
            logger.error("PyTorch/Transformers not installed")
            sys.exit(1)

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_name,
            trust_remote_code=True
        )

        kwargs = {
            "pretrained_model_name_or_path": self.config.model_name,
            "torch_dtype": torch.float16 if self.config.dtype == "auto" else getattr(torch, self.config.dtype),
            "device_map": "auto",
            "trust_remote_code": True,
        }

        if self.config.quantization == "bitsandbytes":
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16
            )

        self.model = AutoModelForCausalLM.from_pretrained(**kwargs)
        return self.model

    def _load_transformers(self):
        """Load model with Hugging Face Transformers pipeline."""
        try:
            from transformers import pipeline
        except ImportError:
            logger.error("Transformers not installed")
            sys.exit(1)

        kwargs = {
            "model": self.config.model_name,
            "torch_dtype": "auto",
            "device_map": "auto",
            "trust_remote_code": True,
        }

        if self.config.quantization:
            kwargs["model_kwargs"] = {"quantization_config": self.config.quantization}

        self.model = pipeline("text-generation", **kwargs)
        return self.model

    def generate(self, prompt: str, **kwargs) -> str:
        """Generate text from prompt."""
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load() first.")

        if self.config.backend == Backend.VLLM:
            outputs = self.model.generate([prompt], self.sampling_params)
            return outputs[0].outputs[0].text

        elif self.config.backend == Backend.LLAMA_CPP:
            output = self.model(prompt, **kwargs)
            return output["choices"][0]["text"]

        elif self.config.backend == Backend.PYTORCH:
            import torch
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=kwargs.get("max_tokens", 512),
                    temperature=kwargs.get("temperature", 0.7),
                    do_sample=True
                )
            return self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        elif self.config.backend == Backend.TRANSFORMERS:
            output = self.model(prompt, **kwargs)
            return output[0]["generated_text"]

    def unload(self):
        """Unload model and free memory."""
        del self.model
        self.model = None

        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        logger.info("Model unloaded and GPU memory freed")


def main():
    parser = argparse.ArgumentParser(description="Multi-backend Model Loader")
    parser.add_argument("--model", required=True, help="Model name or path")
    parser.add_argument("--backend", choices=["vllm", "llama_cpp", "pytorch", "transformers"],
                        default="vllm", help="Backend to use")
    parser.add_argument("--quantization", help="Quantization method")
    parser.add_argument("--max-len", type=int, default=8192, help="Max model length")
    parser.add_argument("--gpu-mem", type=float, default=0.90, help="GPU memory utilization")
    parser.add_argument("--prompt", default="Hello, how are you?", help="Test prompt")

    args = parser.parse_args()

    config = ModelConfig(
        model_name=args.model,
        backend=Backend(args.backend),
        gpu_memory_utilization=args.gpu_mem,
        max_model_len=args.max_len,
        quantization=args.quantization
    )

    loader = ModelLoader(config)
    loader.load()

    # Test generation
    logger.info(f"Generating response for: {args.prompt}")
    response = loader.generate(args.prompt)
    logger.info(f"Response: {response}")

    loader.unload()


if __name__ == "__main__":
    main()
