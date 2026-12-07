"""Synthetic HDF5 and ENDF fixtures; no native scientific calculations."""
import json
from types import SimpleNamespace
import numpy as np
import tables
from dataset_generation.persistence.reconstruction import write_parameters


def make_file(path, engines, schema=6, n_samples=2, case_sizes=None):
    """Minimal real HDF5 fixture matching the compact storage contract."""
    case_sizes = (n_samples,) if case_sizes is None else case_sizes
    n_samples = sum(case_sizes)
    with tables.open_file(path, "w") as info:
        info.root._v_attrs.dataset_id = "test-id"
        info.root._v_attrs.schema_version = schema
        source_formats = {"njoy": ".leapr", "ncrystal": ".ncmat"}
        sources = {source_formats[e]: {"filename": "fixture" + source_formats[e],
                    "sha256": "0" * 64, "nuclear_data_library": "fixture-library"} for e in engines}
        info.root._v_attrs.metadata_json = json.dumps(dict(
            material=path.stem, n_samples=n_samples, reference_format=next(iter(sources))[1:],
            sources=sources, state="solid", atom_label="C", temperature_k=293.6,
            nuclear_data_library="fixture-library", auto_normalize_reference=True))
        reference = info.create_group("/", "reference")
        reference._v_attrs.sample_id = 0
        reference._v_attrs.original_starts_at_zero = True
        info.create_array(reference, "energy_ev", np.array([0., .01, .02]))
        info.create_array(reference, "density_per_ev", np.array([0., 100., 0.]))
        info.create_group("/", "samples")
        index = []
        first = 1
        for case_id, count in enumerate(case_sizes, start=1):
            stop = first + count
            group = info.create_group("/samples", f"case_{case_id:06d}")
            group._v_attrs.evaluation_mode = "stochastic"
            config = dict(n_samples=count, variable_coupling="independent", correlation_strategy="independent")
            for name in ("config_json", "generation_json"):
                info.create_array(group, name, np.frombuffer(json.dumps(config).encode(), dtype=np.uint8))
            block = info.create_group(group, "block_000000")
            block._v_attrs.n_domains = 1
            block._v_attrs.first_sample_id = first
            block._v_attrs.stop_sample_id = stop
            info.create_array(block, "sample_id", np.arange(first, stop, dtype=np.int64))
            info.create_array(block, "boundaries_ev", np.array([[0., .02]]))
            info.create_array(block, "spatial_multipliers", np.resize(np.array([[.2], [-.3]]), (count, 1)))
            info.create_array(block, "amplitude_multipliers", np.resize(np.array([[.1], [.4]]), (count, 1)))
            index.append((case_id, first, stop, count))
            first = stop
        dtype = [(k, "i8") for k in ("case_id", "first_sample_id", "stop_sample_id", "n_samples")]
        info.create_table("/", "case_index", obj=np.array(index, dtype=dtype))
        write_parameters(info, {engine: {"fixture": 1} for engine in engines})


def fake_spectrum(info, sample_id):
    """Test double for scientific replay; actual replay has separate tests."""
    return SimpleNamespace(energy_grid=np.array([0., .01, .02]),
                           density_values=np.array([0., 100., 0.]), original_starts_at_zero=True)


def fake_expected(*materials, n_samples=2):
    return {material: {0: (np.array([0., .01, .02]), np.array([0., 100., 0.]), True),
                       **{i: (np.array([0., .01, .02]), np.array([0., 100., 0.]))
                          for i in range(1, n_samples + 1)}} for material in materials}


def fake_endf(workdir):
    """Synthetic record fixture, not a real nuclear-data evaluation."""
    file = workdir / "synthetic.endf"
    file.write_text("".join(" " * 66 + f"{125:4d}{7:2d}{mt:3d}{i:5d}\n"
                            for i, mt in enumerate((4, 4, 0), 1)), encoding="ascii")
    return file
