"""Structured, portable reconstruction parameter storage (no source files)."""

import json

import numpy as np

ENGINE_FOR_SUFFIX = {".leapr": "njoy", ".ncmat": "ncrystal"}
ENGINES = tuple(sorted(ENGINE_FOR_SUFFIX.values()))


def require_backend():
    """Fail before sampling if the scientific integration is unfinished."""
    from . import tara_backend
    if not tara_backend.READY:
        raise RuntimeError(
            "TARA extraction and ENDF export adapter is not integrated; "
            "no dataset can be generated or published by this development build."
        )
    return tara_backend


def extract_parameters(settings, sources):
    """Extract complete parameter dictionaries for every available source engine."""
    result = require_backend().extract_parameters(settings, sources)
    if not isinstance(result, dict) or not result:
        raise ValueError("No reconstruction parameters extracted.")
    required = {ENGINE_FOR_SUFFIX[suffix] for suffix in sources}
    if not required.issubset(result) or not set(result).issubset(ENGINES):
        raise ValueError("Missing native reconstruction engine or unexpected engine.")
    for engine, parameters in result.items():
        if not isinstance(parameters, dict) or not parameters:
            raise ValueError(f"Empty reconstruction parameters for {engine}.")
        # JSON only; NaN/Inf, arbitrary objects and binary source blobs are rejected.
        json.dumps(parameters, allow_nan=False)
    return result


def write_parameters(info, parameters):
    """Write portable JSON parameter dictionaries once per engine."""
    root = info.create_group("/", "reconstruction")
    for engine, values in sorted(parameters.items()):
        if engine not in ENGINES or not isinstance(values, dict) or not values:
            raise ValueError(f"Invalid reconstruction parameters for {engine}.")
        group = info.create_group(root, engine)
        raw = json.dumps(values, allow_nan=False, sort_keys=True).encode("utf-8")
        info.create_array(group, "parameters_json", np.frombuffer(raw, dtype=np.uint8))


def read_parameters(info):
    """Read reconstruction parameter dictionaries without accessing source files."""
    root = info.root.reconstruction
    result = {}
    for engine, group in root._v_groups.items():
        if engine not in ENGINES:
            raise ValueError(f"Unknown reconstruction engine {engine}.")
        parameters = json.loads(group.parameters_json.read().tobytes().decode("utf-8"))
        if not isinstance(parameters, dict) or not parameters:
            raise ValueError(f"Invalid reconstruction parameters for {engine}.")
        json.dumps(parameters, allow_nan=False)
        result[engine] = parameters
    if not result:
        raise ValueError("No reconstruction parameters stored.")
    return result
