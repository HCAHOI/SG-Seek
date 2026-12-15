"""Bounded host prefetch for index builders; no GPU work runs on the producer."""
from concurrent.futures import ThreadPoolExecutor


def prefetched(source):
    """One chunk ahead, preserving boundaries and order; reader errors propagate to the consumer."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(next, source, None)
        while (buf := pending.result()) is not None:
            pending = pool.submit(next, source, None)
            yield buf
