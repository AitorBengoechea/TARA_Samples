"""Portable UTF-8 JSON stored as schema-6 byte arrays."""
import json
import numpy as np


def write_json_array(dataset, group, name, values):
    """Store the existing deterministic, finite-only JSON representation."""
    encoded = json.dumps(values, allow_nan=False, sort_keys=True).encode("utf-8")
    dataset.create_array(group, name, np.frombuffer(encoded, dtype=np.uint8))


def decode_json_array(values):
    """Decode the supplied byte array without changing its HDF5 read policy."""
    return json.loads(values.tobytes().decode("utf-8"))
