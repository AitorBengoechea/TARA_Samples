"""Synthetic compact XS summary fixtures; no native scientific calculations."""
import numpy as np
from tara_samples._shared.ensemble_cross_sections import TEMPERATURES_K, ENERGY_POINTS


def xs_summary(metadata, accepted=4, requested=1000):
    """Produce a valid constant-spread storage fixture for four temperatures."""
    count = min(accepted, requested)
    grid = np.geomspace(1e-5, 1.0, ENERGY_POINTS)
    values = np.broadcast_to(np.arange(1, 5, dtype=np.float64)[:, None],
                             (len(TEMPERATURES_K), len(grid))).copy()
    result = dict(temperatures_k=np.array(TEMPERATURES_K, dtype=np.float64), energy_ev=grid,
                  selected_sample_ids=np.tile(np.arange(1, count + 1, dtype=np.int64), (4, 1)),
                  requested_samples=requested, provenance=[])
    for factor, name in ((2, "total"), (1, "inelastic")):
        result[name] = dict(reference=factor * values, mean=factor * values,
                            min=factor * values, max=factor * values, std=np.zeros_like(values))
    for t in TEMPERATURES_K:
        result["provenance"].append(dict(temperature_k=t, engine="ncrystal",
            runtime=dict(engine="ncrystal", tara_version=metadata["tara_version"],
                         tara_commit=metadata["tara_commit"], ncrystal_version="4.4.6"),
            principal_atom_count=1, input_kind="reconstructed_ncmat", input_set_sha256="a" * 64))
    return result
