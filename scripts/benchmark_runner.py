#!/usr/bin/env python3
"""
ROCm LLM Benchmark Runner
Automated benchmark suite for comparing LLM inference on AMD GPUs.
"""

import os
import sys
import json
import time
import argparse
import logging
from pathlib import Path
from datetime import datetime
from typing import Optional, List, Dict, Any
from dataclasses import dataclass, asdict

import httpx
from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)
console = Console()


@dataclass
class BenchmarkResult:
    model: str
    backend: str
    throughput: float  # tokens/second
    latency_p50: float  # milliseconds
    latency_p95: float
    latency_p99: float
    memory_used: float  # GB
    total_requests: int
    successful_requests: int
    failed_requests: int
    total_time: float  # seconds
    timestamp: str


class BenchmarkRunner:
    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        model: str = "meta-llama/Llama-3-8B",
        concurrency: int = 8,
        num_requests: int = 100,
        max_tokens: int = 256
    ):
        self.base_url = base_url
        self.model = model
        self.concurrency = concurrency
        self.num_requests = num_requests
        self.max_tokens = max_tokens
        self.results: List[BenchmarkResult] = []

    def check_health(self) -> bool:
        """Check if the vLLM server is healthy."""
        try:
            r = httpx.get(f"{self.base_url}/health", timeout=5)
            return r.status_code == 200
        except Exception:
            return False

    def get_model_info(self) -> Optional[Dict[str, Any]]:
        """Get model information from the server."""
        try:
            r = httpx.get(f"{self.base_url}/v1/models", timeout=5)
            if r.status_code == 200:
                return r.json()
        except Exception:
            pass
        return None

    def run_single_request(self, prompt: str) -> Optional[float]:
        """Run a single inference request and return latency."""
        payload = {
            "model": self.model,
            "prompt": prompt,
            "max_tokens": self.max_tokens,
            "temperature": 0.7,
            "stream": False
        }

        try:
            start = time.time()
            r = httpx.post(
                f"{self.base_url}/v1/completions",
                json=payload,
                timeout=120
            )
            latency = time.time() - start

            if r.status_code == 200:
                return latency
            else:
                logger.warning(f"Request failed: {r.status_code}")
                return None
        except Exception as e:
            logger.error(f"Request error: {e}")
            return None

    def run_benchmark(self) -> BenchmarkResult:
        """Run the full benchmark suite."""
        from concurrent.futures import ThreadPoolExecutor, as_completed

        console.print(f"\n[bold blue]Starting benchmark for {self.model}[/]")
        console.print(f"Concurrency: {self.concurrency}")
        console.print(f"Total requests: {self.num_requests}")
        console.print(f"Max tokens: {self.max_tokens}\n")

        prompts = [
            "Explain the theory of relativity in simple terms.",
            "Write a Python function to calculate fibonacci numbers.",
            "What are the main differences between Python and JavaScript?",
            "Explain how neural networks learn through backpropagation.",
            "Write a SQL query to find the top 10 customers by revenue.",
            "What is the significance of the Turing test?",
            "Explain the concept of quantum entanglement.",
            "Write a bash script to monitor disk usage.",
            "What are the SOLID principles in software engineering?",
            "Explain how blockchain technology works.",
        ]

        latencies = []
        errors = 0
        start_time = time.time()

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console
        ) as progress:
            task = progress.add_task(
                f"Running {self.num_requests} requests...",
                total=self.num_requests
            )

            with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
                futures = []
                for i in range(self.num_requests):
                    prompt = prompts[i % len(prompts)]
                    futures.append(pool.submit(self.run_single_request, prompt))

                for future in as_completed(futures):
                    result = future.result()
                    if result is not None:
                        latencies.append(result)
                    else:
                        errors += 1
                    progress.advance(task)

        total_time = time.time() - start_time

        # Calculate statistics
        if latencies:
            sorted_latencies = sorted(latencies)
            p50 = sorted_latencies[len(sorted_latencies) // 2] * 1000
            p95 = sorted_latencies[int(len(sorted_latencies) * 0.95)] * 1000
            p99 = sorted_latencies[int(len(sorted_latencies) * 0.99)] * 1000

            # Estimate throughput (assuming ~50 tokens per response)
            total_tokens = len(latencies) * 50
            throughput = total_tokens / total_time

            # Estimate memory (would need pynvml for accurate measurement)
            memory_used = 0.0
            try:
                import pynvml
                pynvml.nvmlInit()
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                memory_used = mem_info.used / (1024 ** 3)  # Convert to GB
            except Exception:
                pass
        else:
            p50 = p95 = p99 = throughput = memory_used = 0.0

        result = BenchmarkResult(
            model=self.model,
            backend="vllm",
            throughput=throughput,
            latency_p50=p50,
            latency_p95=p95,
            latency_p99=p99,
            memory_used=memory_used,
            total_requests=self.num_requests,
            successful_requests=len(latencies),
            failed_requests=errors,
            total_time=total_time,
            timestamp=datetime.now().isoformat()
        )

        self.results.append(result)
        return result

    def print_results(self, result: BenchmarkResult):
        """Print benchmark results in a formatted table."""
        table = Table(title=f"Benchmark Results - {result.model}")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="green")

        table.add_row("Throughput", f"{result.throughput:.2f} tokens/s")
        table.add_row("Latency (p50)", f"{result.latency_p50:.0f}ms")
        table.add_row("Latency (p95)", f"{result.latency_p95:.0f}ms")
        table.add_row("Latency (p99)", f"{result.latency_p99:.0f}ms")
        table.add_row("Memory Used", f"{result.memory_used:.2f} GB")
        table.add_row("Successful", f"{result.successful_requests}/{result.total_requests}")
        table.add_row("Failed", str(result.failed_requests))
        table.add_row("Total Time", f"{result.total_time:.2f}s")

        console.print(table)

    def save_results(self, output_dir: str = "results"):
        """Save benchmark results to JSON."""
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{output_dir}/benchmark_{timestamp}.json"

        with open(filename, "w") as f:
            json.dump([asdict(r) for r in self.results], f, indent=2)

        console.print(f"\n[green]Results saved to {filename}[/]")
        return filename


def main():
    parser = argparse.ArgumentParser(description="ROCm LLM Benchmark Runner")
    parser.add_argument("--model", default="meta-llama/Llama-3-8B",
                        help="Model to benchmark")
    parser.add_argument("--url", default="http://localhost:8000",
                        help="vLLM server URL")
    parser.add_argument("--concurrency", type=int, default=8,
                        help="Number of concurrent requests")
    parser.add_argument("--requests", type=int, default=100,
                        help="Total number of requests")
    parser.add_argument("--max-tokens", type=int, default=256,
                        help="Max tokens per request")
    parser.add_argument("--output", default="results",
                        help="Output directory")
    parser.add_argument("--suite", choices=["quick", "standard", "full"],
                        default="standard",
                        help="Benchmark suite to run")

    args = parser.parse_args()

    # Adjust parameters based on suite
    if args.suite == "quick":
        args.requests = 20
        args.concurrency = 4
    elif args.suite == "full":
        args.requests = 500
        args.concurrency = 16

    runner = BenchmarkRunner(
        base_url=args.url,
        model=args.model,
        concurrency=args.concurrency,
        num_requests=args.requests,
        max_tokens=args.max_tokens
    )

    # Check server health
    if not runner.check_health():
        console.print("[red]ERROR: Server not healthy![/]")
        console.print("Start the server with: docker compose up -d")
        sys.exit(1)

    # Get model info
    model_info = runner.get_model_info()
    if model_info:
        console.print(f"[green]Server running with model: {model_info}[/]")

    # Run benchmark
    result = runner.run_benchmark()
    runner.print_results(result)
    runner.save_results(args.output)


if __name__ == "__main__":
    main()
