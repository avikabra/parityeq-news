"""Ordered reader evaluation and optional parallel scoring of independent swaps."""
from collections import deque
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


def map_swaps(fn, candidates):
    """Keep workers supplied across slow swaps and return scores in input order."""
    if swap_pool is None:
        yield from map(fn, candidates)
        return
    pending = deque()
    try:
        for candidate in candidates:
            pending.append(swap_pool.submit(fn, candidate))
            # Bound work submitted before earlier candidates can tighten the cutoff.
            if len(pending) >= 2 * swap_batch:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()
    finally:
        for future in pending:
            future.cancel()
