from datetime import datetime
from pathlib import Path
import csv
import json
import subprocess
import sys
import time

import psutil

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

STEP_COUNTS = (10, 30, 100)
GUIDANCE = 7
GB = 2**30

# Windows RAM type codes 26 and 34 mean DDR4 and DDR5.
WINDOWS_HARDWARE = f"""
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
$ram = @(Get-CimInstance Win32_PhysicalMemory)
$disk = Get-PhysicalDisk | Where-Object DeviceId -eq (Get-Partition -DriveLetter '{HERE.drive[0]}' | Get-Disk).Number
[ordered]@{{
    cpu = $cpu.Name.Trim(); cpu_cores = $cpu.NumberOfCores; cpu_threads = $cpu.NumberOfLogicalProcessors
    cpu_max_mhz = $cpu.MaxClockSpeed
    ram_gb = ($ram | Measure-Object Capacity -Sum).Sum / 1GB; ram_modules = $ram.Count
    ram_type = @{{26 = 'DDR4'; 34 = 'DDR5'}}[[int]$ram[0].SMBIOSMemoryType]; ram_mhz = $ram[0].ConfiguredClockSpeed
    disk = $disk.FriendlyName; disk_type = "$($disk.MediaType) $($disk.BusType)"
}} | ConvertTo-Json
"""
GPU_FIELDS = ["gpu", "gpu_driver", "gpu_memory_mb", "gpu_max_core_mhz", "gpu_max_memory_mhz", "gpu_pcie_generation",
              "gpu_pcie_lanes", "gpu_power_limit_w"]


def hardware():
    found = json.loads(subprocess.run(["powershell.exe", "-NoProfile", "-Command", WINDOWS_HARDWARE],
                                      capture_output=True, text=True).stdout)
    gpu = subprocess.run(["nvidia-smi", "--format=csv,noheader,nounits", "--query-gpu=name,driver_version,"
                          "memory.total,clocks.max.graphics,clocks.max.memory,pcie.link.gen.max,pcie.link.width.max,"
                          "power.limit"], capture_output=True, text=True).stdout.splitlines()[0]
    return {**found, **dict(zip(GPU_FIELDS, (value.strip() for value in gpu.split(","))))}


def peak_ram_gb():
    return round(psutil.Process().memory_info().peak_wset / GB, 2)


# Include the initial imports in the load time.
t0 = time.perf_counter()
import torch
from model import Generator, system_info
from terrain import read_json, settings, write_json
generator = Generator(settings()["lora"])
load_s = time.perf_counter() - t0

machine = hardware()
system = system_info()
results = HERE / f"results-{'-'.join(machine['gpu'].split())}"
done = sorted(results.glob("*-steps/*/speed.json"))
write_json(results / f"load-{datetime.now():%Y%m%d-%H%M%S}.json",
           dict(load_s=load_s, peak_ram_gb=peak_ram_gb(), peak_vram_gb=round(torch.cuda.max_memory_reserved() / GB, 2),
                heightmaps_already_made=len(done), hardware=machine, os=system["os"], python=system["python"],
                cuda=system["cuda"], packages=system["packages"], base_model=settings()["base_model"],
                lora=settings()["lora"]))
print(f"Model loaded in {load_s:.1f} s on {machine['gpu']}, {machine['cpu']}", flush=True)

with open(HERE / "prompts.csv", encoding="utf-8-sig") as f:   # Accept the BOM added by Excel.
    prompts = list(csv.DictReader(f))
for steps in STEP_COUNTS:
    for row in prompts:
        folder = results / f"{steps:03}-steps" / f"{int(row['number']):03}"
        if (folder / "speed.json").is_file():
            continue
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        out, values, info = generator.run(row["prompt"], "LoRA", int(row["seed"]), steps, GUIDANCE, folder=folder)
        total_s = time.perf_counter() - t0
        write_json(folder / "speed.json",
                   dict(total_s=total_s, peak_ram_gb=peak_ram_gb(),
                        peak_vram_allocated_gb=round(torch.cuda.max_memory_allocated() / GB, 2),
                        peak_vram_reserved_gb=round(torch.cuda.max_memory_reserved() / GB, 2)))
        print(f"{steps} steps, {row['number']}/{len(prompts)}: {info['inference_s']:.1f} s", flush=True)

columns = ["steps", "number", "prompt", "seed", "guidance", "inference_s", "processing_s", "total_s", "peak_ram_gb",
           "peak_vram_allocated_gb", "peak_vram_reserved_gb", "status", "measured_category", "category_match",
           "attribute_match"]
with open(results / "results.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(columns)
    for path in sorted(results.glob("*-steps/*/speed.json")):
        info = {**read_json(path.parent / "metadata.json"), **read_json(path), "number": int(path.parent.name)}
        writer.writerow([info[c] for c in columns])
print(f"Done. Results are in {results}", flush=True)
