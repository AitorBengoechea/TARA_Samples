"""Reproducible sample selection without changing the sampler RNG."""
import hashlib
import random


def acceptance_sample_id(seed: int, material: str, engine: str, n_samples: int) -> int:
    """Select one reproducible stochastic ID without changing TARA's random state."""
    digest = hashlib.sha256(f"acceptance:{seed}:{material}:{engine}".encode()).digest()
    return random.Random(int.from_bytes(digest, "big")).randint(1, n_samples)
