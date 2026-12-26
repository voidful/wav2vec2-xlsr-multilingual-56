"""Shared mono, 16 kHz input for local and Common Voice preparation."""
from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


RATE = 16000


def read_mono(path):
    samples, rate = sf.read(path, always_2d=True, dtype="float32")
    if not len(samples) or not np.isfinite(samples).all():
        raise ValueError("empty or non-finite audio")
    mono = samples.mean(axis=1)
    if rate != RATE:
        factor = gcd(rate, RATE)
        mono = resample_poly(mono, RATE // factor, rate // factor)
    return np.ascontiguousarray(mono, dtype=np.float32)


def input_tensor(path, processor):
    import torch

    values = processor(read_mono(path), sampling_rate=RATE).input_values[0]
    return torch.as_tensor(values, dtype=torch.float32).contiguous()
