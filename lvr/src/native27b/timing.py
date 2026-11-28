from contextlib import contextmanager
from time import perf_counter
import torch

@contextmanager
def measured(model, name):
    enabled = getattr(model, '_life_vlr_profile_active', False)
    if enabled and torch.cuda.is_available():
        torch.cuda.synchronize()
    start = perf_counter()
    try:
        yield
    finally:
        if enabled:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            model._life_vlr_timings[name + '_s'] = perf_counter() - start
