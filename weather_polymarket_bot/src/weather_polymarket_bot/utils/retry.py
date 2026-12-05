"""Retry helpers for external APIs."""

from __future__ import annotations

import asyncio
import inspect
import random
import time
from collections.abc import Callable
from functools import wraps
from typing import ParamSpec, TypeVar


P = ParamSpec("P")
T = TypeVar("T")


def retry(
    *,
    exceptions: tuple[type[BaseException], ...],
    attempts: int = 3,
    base_delay: float = 0.5,
    max_delay: float = 8.0,
    jitter: float = 0.1,
) -> Callable[[Callable[P, T]], Callable[P, T]]:
    """Retry sync or async functions with exponential backoff."""

    def decorator(func: Callable[P, T]) -> Callable[P, T]:
        if inspect.iscoroutinefunction(func):

            @wraps(func)
            async def async_wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
                delay = base_delay
                for attempt in range(1, attempts + 1):
                    try:
                        return await func(*args, **kwargs)  # type: ignore[misc]
                    except exceptions:
                        if attempt == attempts:
                            raise
                        await asyncio.sleep(delay + random.uniform(0.0, jitter))
                        delay = min(delay * 2.0, max_delay)

            return async_wrapper  # type: ignore[return-value]

        @wraps(func)
        def sync_wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
            delay = base_delay
            for attempt in range(1, attempts + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions:
                    if attempt == attempts:
                        raise
                    time.sleep(delay + random.uniform(0.0, jitter))
                    delay = min(delay * 2.0, max_delay)
            raise RuntimeError("unreachable retry state")

        return sync_wrapper

    return decorator
