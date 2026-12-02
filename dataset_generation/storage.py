"""Write one compact HDF5 dataset per material, without sampled spectra."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import tables

from core.config import TaraConfig
from core.data.input_pdos import PhononSpectra
from core.data.spectra_ensemble import SpectraEnsemble

from . import RunSettings, SCHEMA_VERSION
from .sampling import case_role, generate_ensemble
from .reconstruction import write_parameters
from .validation import acceptance_sample_id


def _write_reference(dataset: tables.File, reference: PhononSpectra) -> None:
    """Save the unperturbed spectrum separately from the stochastic rows.

    Parameters
    ----------
    dataset : tables.File
        Writable HDF5 file.
    reference : PhononSpectra
        Source spectrum used to generate the ensemble.
    """
    reference_group = dataset.create_group("/", "reference")
    dataset.create_array(reference_group, "energy_ev", reference.energy_grid)
    dataset.create_array(reference_group, "density_per_ev", reference.density_values)
    reference_group._v_attrs.sample_id = 0
    reference_group._v_attrs.original_starts_at_zero = reference.original_starts_at_zero


def _write_perturbations(
    settings: RunSettings, dataset: tables.File, group: tables.Group,
    ensemble: SpectraEnsemble, sample_ids: np.ndarray,
) -> None:
    """Store the original float64 stochastic state, without expanding it.

    Parameters
    ----------
    settings : RunSettings
        HDF5 chunk size.
    dataset : tables.File
        Writable compact dataset.
    group : tables.Group
        Sampling case group.
    ensemble : SpectraEnsemble
        Original TARA ensemble, including its compact sampling blocks.
    sample_ids : numpy.ndarray
        Dataset-wide stochastic sample IDs in original order.
    """
    filters = tables.Filters(complevel=4, complib="zlib", shuffle=True, fletcher32=True)
    expected = 0
    for number, block in enumerate(ensemble.sampling_blocks):
        start, stop = block.start_index, block.end_index
        if start != expected or not start < stop <= len(ensemble):
            raise ValueError("Sampling blocks must cover the ensemble in order.")
        node = dataset.create_group(group, f"block_{number:06d}")
        dataset.create_array(node, "sample_id", sample_ids[start:stop])
        dataset.create_array(node, "boundaries_ev", block.boundaries)
        node._v_attrs.n_domains = len(block.boundaries)
        node._v_attrs.first_sample_id = int(sample_ids[start])
        node._v_attrs.stop_sample_id = int(sample_ids[stop - 1]) + 1
        for name, values in (("spatial_multipliers", block.spatial_multipliers),
                             ("amplitude_multipliers", block.amplitude_multipliers)):
            if values is None:
                if name != "amplitude_multipliers" or ensemble.generation.variable_coupling != "coupled":
                    raise ValueError(f"Missing {name} in sampling block.")
                continue
            if (values.dtype != np.float64 or values.ndim != 2 or values.shape[0] != stop-start
                    or values.shape[1] not in (1, len(block.boundaries))):
                raise ValueError(f"Unexpected compact array layout for {name}.")
            array = dataset.create_carray(
                node, name, tables.Float64Atom(), values.shape, filters=filters,
                chunkshape=(min(settings.hdf5_chunk_rows, stop-start), values.shape[1]),
            )
            array[:] = values
        expected = stop
    if expected != len(ensemble):
        raise ValueError("Sampling blocks do not cover the full ensemble.")


def _write_json(dataset: tables.File, group: tables.Group, name: str, values: dict) -> None:
    """Store UTF-8 JSON as a portable byte array."""
    encoded = json.dumps(values, allow_nan=False, sort_keys=True).encode("utf-8")
    dataset.create_array(group, name, np.frombuffer(encoded, dtype=np.uint8))


def _write_cases(
    settings: RunSettings,
    dataset: tables.File,
    reference: PhononSpectra,
    cases: list[TaraConfig],
    selected_ids: set[int],
) -> dict:
    """Generate and write one case at a time; retain only acceptance spectra.

    Parameters
    ----------
    settings : RunSettings
        Run settings supplied by the entry point.
    dataset : tables.File
        Writable compact dataset.
    reference : PhononSpectra
        Reference used for every case.
    cases : list of TaraConfig
        Sampling configurations in dataset order.
    selected_ids : set of int
        Random acceptance IDs selected before generation.

    Returns
    -------
    dict
        Only the original spectra selected for final numerical comparison.
    """
    groups = dataset.create_group("/", "samples")
    expected_spectra = {}
    index_dtype = np.dtype([
        ("case_id", "<i8"), ("first_sample_id", "<i8"), ("stop_sample_id", "<i8"),
        ("n_samples", "<i8"), ("n_domains", "<i8"), ("freeze_origin", "?"),
        ("partition_role", "S16"), ("random_seed", "<u4"),
    ])
    case_index = np.empty(len(cases), dtype=index_dtype)
    first_id = 1
    for case_number, config in enumerate(cases, start=1):
        print(
            f"Case {case_number}/{len(cases)} | {config.n_samples:,} samples "
            f"| freeze_origin={config.freeze_origin}",
            flush=True,
        )
        ensemble = generate_ensemble(settings, reference, config)
        if len(ensemble) != config.n_samples:
            raise RuntimeError("The sampler returned a different number of samples than requested.")

        stop_id = first_id + len(ensemble)
        sample_ids = np.arange(first_id, stop_id, dtype=np.int64)
        name = f"case_{case_number:06d}"
        group = dataset.create_group(groups, name)
        role = case_role(settings, config)
        domain_counts = {len(block.boundaries) for block in ensemble.sampling_blocks}
        n_domains = next(iter(domain_counts)) if len(domain_counts) == 1 else -1
        case_index[case_number - 1] = (
            case_number, first_id, stop_id, len(ensemble), n_domains,
            config.freeze_origin, role.encode(), config.random_seed,
        )
        _write_json(dataset, group, "config_json", asdict(config))
        _write_json(dataset, group, "generation_json", asdict(ensemble.generation))
        group._v_attrs.evaluation_mode = "stochastic"
        _write_perturbations(settings, dataset, group, ensemble, sample_ids)
        for sample_id in sorted(selected_ids):
            if first_id <= sample_id < stop_id:
                sample = ensemble.sample(sample_id - first_id)
                expected_spectra[sample_id] = (sample.energy_grid.copy(), sample.density_values.copy())
        first_id = stop_id
        del ensemble
    if first_id != settings.n_samples + 1:
        raise RuntimeError("Generated stochastic sample count does not match N_SAMPLES.")
    dataset.create_table("/", "case_index", obj=case_index)
    if set(expected_spectra) != selected_ids:
        raise RuntimeError("Not all original acceptance samples were retained.")
    return expected_spectra


def write_dataset(
    settings: RunSettings,
    destination: Path,
    reference: PhononSpectra,
    cases: list[TaraConfig],
    reconstruction: dict,
    metadata: dict,
) -> dict:
    """Write one schema-6 material file; return temporary acceptance spectra.

    Parameters
    ----------
    settings : RunSettings
        Sampling and storage options.
    destination : pathlib.Path
        Private staging file, named <material>.h5.
    reference : PhononSpectra
        Exact standardized reference used in sampling.
    cases : list of TaraConfig
        Realized case configurations.
    reconstruction : dict
        Structured engine-specific nuclear data input parameters.
    metadata : dict
        Material and numerical environment provenance.

    Returns
    -------
    dict
        Original energy and density arrays for the selected acceptance IDs.
        These arrays are used only for comparison and never published.
    """
    selected_ids = {
        acceptance_sample_id(settings.random_seed, metadata["material"], engine, settings.n_samples)
        for engine in reconstruction
    }
    with tables.open_file(destination, mode="w") as dataset:
        dataset.root._v_attrs.dataset_id = uuid4().hex
        dataset.root._v_attrs.schema_version = SCHEMA_VERSION
        metadata = dict(metadata)
        manifest = metadata.pop("tara_python_source_hashes", None)
        dataset.root._v_attrs.metadata_json = json.dumps(metadata, allow_nan=False)
        if manifest is not None:
            _write_json(dataset, dataset.root, "tara_source_manifest_json", manifest)
        write_parameters(dataset, reconstruction)
        _write_reference(dataset, reference)
        return _write_cases(settings, dataset, reference, cases, selected_ids)
