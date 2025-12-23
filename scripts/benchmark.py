import os
import re
import subprocess
from pathlib import Path

# Configuration
N_VALUES = [1000000, 10000000, 50000000, 100000000, 200000000]
TARGETS = ["cpu_serial","cpu_openmp","gpu_v1", "gpu_v2","gpu_v3","gpu_v4","gpu_v5","gpu_v6","gpu_v7", "gpu_v8", "gpu_cub"]

# Resolve paths based on script location (robust to different working directories)
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
COMMON_H_PATH = REPO_ROOT / "src" / "common.h"
BUILD_DIR = REPO_ROOT / "build"
CSV_PATH = SCRIPT_DIR / "benchmark_results.csv"

def update_n_in_header(n_val):
    with open(COMMON_H_PATH, "r", encoding="utf-8") as f:
        content = f.read()
    
    # Replace N value using regex
    new_content = re.sub(r"constexpr int N = \d+;", f"constexpr int N = {n_val};", content)
    
    with open(COMMON_H_PATH, "w", encoding="utf-8") as f:
        f.write(new_content)
    print(f"Updated N to {n_val}")

def compile_targets():
    print("Compiling...")
    # We only need to compile the specific targets we are benchmarking
    cmd = ["cmake", "--build", str(BUILD_DIR), "--target"] + TARGETS + ["--parallel", "32"]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print("Compilation failed!")
        print(result.stderr)
        return False
    return True

def find_executable(target: str) -> Path | None:
    """
    Locate the built executable across common CMake generator layouts.
    - single-config: build/<target>(.exe)
    - multi-config:  build/<Config>/<target>.exe
    """
    candidates = [
        BUILD_DIR / target,
        BUILD_DIR / f"{target}.exe",
        BUILD_DIR / "Release" / target,
        BUILD_DIR / "Release" / f"{target}.exe",
        BUILD_DIR / "Debug" / target,
        BUILD_DIR / "Debug" / f"{target}.exe",
        BUILD_DIR / "RelWithDebInfo" / target,
        BUILD_DIR / "RelWithDebInfo" / f"{target}.exe",
        BUILD_DIR / "MinSizeRel" / target,
        BUILD_DIR / "MinSizeRel" / f"{target}.exe",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None

def run_benchmark(target):
    executable_path = find_executable(target)
    if executable_path is None:
        print(f"Could not find executable for target '{target}'. Did you build successfully?")
        return 0.0
    try:
        result = subprocess.run([str(executable_path)], capture_output=True, text=True, timeout=600)
        output = result.stdout
        # Extract Bandwidth
        match = re.search(r"Bandwidth: ([\d\.]+) GB/s", output)
        if match:
            return float(match.group(1))
        else:
            print(f"Could not parse bandwidth from {target}")
            return 0.0
    except Exception as e:
        print(f"Error running {target}: {e}")
        return 0.0

def main():
    results = {target: [] for target in TARGETS}
    
    # Backup original header
    with open(COMMON_H_PATH, "r", encoding="utf-8") as f:
        original_header = f.read()

    try:
        for n in N_VALUES:
            print(f"\n--- Benchmarking N = {n} ---")
            update_n_in_header(n)
            
            if not compile_targets():
                continue
            
            for target in TARGETS:
                bw = run_benchmark(target)
                results[target].append(bw)
                print(f"{target}: {bw} GB/s")
                
    finally:
        # Restore original header
        with open(COMMON_H_PATH, "w", encoding="utf-8") as f:
            f.write(original_header)
        print("\nRestored src/common.h")

    # Print Summary Table
    print("\n\n=== Benchmark Results (Bandwidth in GB/s) ===")
    header = f"{'N':<15} | " + " | ".join([f"{t:<10}" for t in TARGETS])
    print(header)
    print("-" * len(header))
    
    for i, n in enumerate(N_VALUES):
        row = f"{n:<15} | " + " | ".join([f"{results[t][i]:<10.2f}" for t in TARGETS])
        print(row)

    # Save to CSV file
    with open(CSV_PATH, "w", encoding="utf-8", newline="") as f:
        # Write header
        f.write("N," + ",".join(TARGETS) + "\n")
        # Write rows
        for i, n in enumerate(N_VALUES):
            f.write(f"{n}," + ",".join([f"{results[t][i]:.2f}" for t in TARGETS]) + "\n")
    
    print(f"\nResults saved to {CSV_PATH}")

if __name__ == "__main__":
    main()
