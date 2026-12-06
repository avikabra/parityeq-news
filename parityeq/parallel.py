"""Ordered reader evaluation and optional parallel scoring of independent swaps."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager


reader_pool = None
swap_pool = None
swap_batch = 1
reader_batch = 0


@contextmanager
def workers(readers, swaps, batch=0):
    global reader_pool, swap_pool, swap_batch, reader_batch
    with ExitStack() as stack:
        try:
            if readers > 1:
                reader_pool = stack.enter_context(ThreadPoolExecutor(readers))
            if swaps > 1:
                swap_pool = stack.enter_context(ThreadPoolExecutor(swaps))
            swap_batch = swaps
            reader_batch = batch
            yield
        finally:
            stack.close()  # Wait for swap scorers before shutting down their reader workers.
            reader_pool = swap_pool = None
            swap_batch = 1
            reader_batch = 0


def map_readers(fn, people):
    return list(reader_pool.map(fn, people) if reader_pool else map(fn, people))
