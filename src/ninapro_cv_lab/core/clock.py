"""Monotonic clock shared by every stage."""

from time import perf_counter_ns

now_ns = perf_counter_ns


def ms_between(start_ns: int, end_ns: int) -> float:
    return (end_ns - start_ns) / 1e6
