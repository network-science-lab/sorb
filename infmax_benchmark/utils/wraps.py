import functools
import logging
import time
import tracemalloc

import torch


def log_execution(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Reset GPU memory counter
        if device.type != "cpu":
            torch.cuda.reset_peak_memory_stats(device)
            start_gpu_mem = torch.cuda.memory_allocated(device)

        tracemalloc.start()
        start = time.perf_counter()

        logging.info(
            f"Calling {func.__name__} with args={args}, kwargs={kwargs}"
        )

        result = func(*args, **kwargs)

        duration = time.perf_counter() - start
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        if device.type != "cpu":
            peak_gpu_mem = torch.cuda.max_memory_allocated(device)
            end_gpu_mem = torch.cuda.memory_allocated(device)

        final_log = f"{func.__name__}; \n"
        final_log += f"kwargs={kwargs}; \n"
        final_log += f"result={result}; \n"
        final_log += f"Function finished in {duration:.4f}s \n"
        final_log += f"Peak Python memory during {func.__name__}: {peak / (1024*1024):.2f} MB\n"

        if device.type != "cpu":
            final_log += f"GPU start: {start_gpu_mem / (1024**2):.2f} MB\n"
            final_log += f"GPU end: {end_gpu_mem / (1024**2):.2f} MB\n"
            final_log += (
                f"GPU peak during call: {peak_gpu_mem / (1024**2):.2f} MB\n"
            )
        logging.info(final_log)

        return result

    return wrapper
