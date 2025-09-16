import functools
import logging
import time
import tracemalloc


def log_execution(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        tracemalloc.start()
        start = time.perf_counter()

        logging.info(
            f"Calling {func.__name__} with args={args}, kwargs={kwargs}"
        )

        result = func(*args, **kwargs)

        duration = time.perf_counter() - start
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        final_log = f"{func.__name__}; \n"
        final_log += f"kwargs={kwargs}; \n"
        final_log += f"result={result}; \n"
        final_log += f"Function finished in {duration:.4f}s \n"
        final_log += f"Peak Python memory during {func.__name__}: {peak / (1024*1024):.2f} MB"
        logging.info(final_log)

        return result

    return wrapper
