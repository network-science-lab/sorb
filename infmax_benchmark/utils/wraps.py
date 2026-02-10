import functools
import logging
import os
import statistics
import threading
import time
import tracemalloc

import psutil
import torch


def log_execution(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        process = psutil.Process(os.getpid())

        running = True
        cpu_ram = []
        gpu_ram = []
        timeline = []

        if device.type != "cpu":
            torch.cuda.reset_peak_memory_stats(device)
            start_gpu_mem = torch.cuda.memory_allocated(device) / 1024**2

        def monitor(interval=0.05):
            t0 = time.perf_counter()
            while running:
                timeline.append(time.perf_counter() - t0)
                cpu_ram.append(process.memory_info().rss / 1024**2)
                if device.type != "cpu":
                    gpu_ram.append(
                        torch.cuda.memory_allocated(device) / 1024**2
                    )
                time.sleep(interval)

        monitor_thread = threading.Thread(target=monitor, daemon=True)
        monitor_thread.start()

        tracemalloc.start()
        start = time.perf_counter()

        logging.info(
            f"Calling {func.__name__} with args={args}, kwargs={kwargs}"
        )

        result = func(*args, **kwargs)

        duration = time.perf_counter() - start
        _, peak_py = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        running = False
        monitor_thread.join()

        cpu_peak = max(cpu_ram) if cpu_ram else 0.0
        cpu_avg = statistics.mean(cpu_ram) if cpu_ram else 0.0

        if device.type != "cpu":
            peak_gpu_mem = torch.cuda.max_memory_allocated(device) / 1024**2
            avg_gpu_mem = statistics.mean(gpu_ram) if gpu_ram else 0.0
            end_gpu_mem = torch.cuda.memory_allocated(device) / 1024**2

        final_log = f"{func.__name__};\n"
        final_log += f"kwargs={kwargs};\n"
        final_log += f"result={result};\n"
        final_log += f"Function finished in {duration:.4f}s\n"
        final_log += f"Peak Python memory during {func.__name__}: {peak_py / (1024*1024):.2f} MB\n"
        final_log += (
            f"CPU peak memory during {func.__name__}: {cpu_peak:.2f} MB\n"
        )
        final_log += (
            f"CPU average memory during {func.__name__}: {cpu_avg:.2f} MB\n"
        )

        if device.type != "cpu":
            final_log += f"GPU start memory: {start_gpu_mem:.2f} MB\n"
            final_log += f"GPU end memory: {end_gpu_mem:.2f} MB\n"
            final_log += f"GPU peak during call: {peak_gpu_mem:.2f} MB\n"
            final_log += f"GPU average memory during {func.__name__}: {avg_gpu_mem:.2f} MB\n"

        logging.info(final_log)

        return result

    return wrapper
