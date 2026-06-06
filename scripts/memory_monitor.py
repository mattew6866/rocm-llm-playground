#!/usr/bin/env python3
"""
GPU Memory Monitor for ROCm
Real-time GPU memory tracking and profiling.
"""

import os
import sys
import time
import argparse
import json
from datetime import datetime
from typing import Optional, List, Dict
from dataclasses import dataclass, asdict

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    import pynvml
    HAS_PYNVML = True
except ImportError:
    HAS_PYNVML = False


@dataclass
class MemorySnapshot:
    timestamp: str
    device_id: int
    device_name: str
    total_memory: float  # GB
    used_memory: float   # GB
    free_memory: float   # GB
    utilization: float   # Percentage


class GPUMemoryMonitor:
    def __init__(self, device_id: int = 0):
        self.device_id = device_id
        self.snapshots: List[MemorySnapshot] = []
        self._init_backend()

    def _init_backend(self):
        """Initialize the GPU monitoring backend."""
        if HAS_PYNVML:
            try:
                pynvml.nvmlInit()
                self.handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_id)
                self.device_name = pynvml.nvmlDeviceGetName(self.handle)
                if isinstance(self.device_name, bytes):
                    self.device_name = self.device_name.decode()
                self.backend = "pynvml"
                return
            except Exception:
                pass

        if HAS_TORCH and torch.cuda.is_available():
            self.device_name = torch.cuda.get_device_name(self.device_id)
            self.backend = "torch"
            return

        self.backend = "none"
        self.device_name = "Unknown"

    def get_memory_info(self) -> MemorySnapshot:
        """Get current GPU memory information."""
        if self.backend == "pynvml":
            mem_info = pynvml.nvmlDeviceGetMemoryInfo(self.handle)
            total = mem_info.total / (1024 ** 3)
            used = mem_info.used / (1024 ** 3)
            free = mem_info.free / (1024 ** 3)
            util = (used / total) * 100 if total > 0 else 0

        elif self.backend == "torch":
            total = torch.cuda.get_device_properties(self.device_id).total_memory / (1024 ** 3)
            used = torch.cuda.memory_allocated(self.device_id) / (1024 ** 3)
            free = total - used
            util = (used / total) * 100 if total > 0 else 0

        else:
            total = used = free = util = 0.0

        snapshot = MemorySnapshot(
            timestamp=datetime.now().isoformat(),
            device_id=self.device_id,
            device_name=self.device_name,
            total_memory=round(total, 2),
            used_memory=round(used, 2),
            free_memory=round(free, 2),
            utilization=round(util, 1)
        )

        self.snapshots.append(snapshot)
        return snapshot

    def monitor(self, duration: int = 60, interval: float = 1.0):
        """Monitor GPU memory for a specified duration."""
        print(f"Monitoring GPU {self.device_id} ({self.device_name})")
        print(f"Duration: {duration}s, Interval: {interval}s")
        print("-" * 60)

        try:
            start = time.time()
            while time.time() - start < duration:
                snapshot = self.get_memory_info()
                print(
                    f"[{snapshot.timestamp}] "
                    f"Used: {snapshot.used_memory:.2f}/{snapshot.total_memory:.2f} GB "
                    f"({snapshot.utilization:.1f}%)"
                )
                time.sleep(interval)
        except KeyboardInterrupt:
            print("\nMonitoring stopped.")

    def save_report(self, output_file: str = "memory_report.json"):
        """Save monitoring report to JSON."""
        report = {
            "device": self.device_name,
            "device_id": self.device_id,
            "backend": self.backend,
            "snapshots": [asdict(s) for s in self.snapshots],
            "summary": self._calculate_summary()
        }

        with open(output_file, "w") as f:
            json.dump(report, f, indent=2)

        print(f"Report saved to {output_file}")

    def _calculate_summary(self) -> Dict:
        """Calculate summary statistics."""
        if not self.snapshots:
            return {}

        used_values = [s.used_memory for s in self.snapshots]
        return {
            "min_used": min(used_values),
            "max_used": max(used_values),
            "avg_used": sum(used_values) / len(used_values),
            "samples": len(used_values)
        }


def main():
    parser = argparse.ArgumentParser(description="GPU Memory Monitor for ROCm")
    parser.add_argument("--device", type=int, default=0,
                        help="GPU device ID")
    parser.add_argument("--duration", type=int, default=60,
                        help="Monitoring duration in seconds")
    parser.add_argument("--interval", type=float, default=1.0,
                        help="Sampling interval in seconds")
    parser.add_argument("--output", type=str, default="memory_report.json",
                        help="Output file for report")

    args = parser.parse_args()

    monitor = GPUMemoryMonitor(device_id=args.device)
    monitor.monitor(duration=args.duration, interval=args.interval)
    monitor.save_report(args.output)


if __name__ == "__main__":
    main()
