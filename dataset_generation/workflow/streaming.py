"""Write one compact HDF5 dataset per material, without sampled spectra."""

from __future__ import annotations

from collections import deque
from contextlib import ExitStack
from dataclasses import asdict
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import tables

from core.config import TaraConfig
from core.data.input_pdos import PhononSpectra
from core.data.spectra_batch import SpectrumBatch
from core.data.spectra_ensemble import SamplingBlock

from dataset_generation import RunSettings, SCHEMA_VERSION
from dataset_generation.sampling_engine.cases import case_role, stream_ensemble
from dataset_generation.reporting.performance import measure, record_batch, record_dataset
from dataset_generation.persistence.reconstruction import write_parameters
from dataset_generation.sampling_engine.selection import acceptance_sample_id
from dataset_generation.sampling_engine.duplicate_index import ThermodynamicDuplicateIndex
from dataset_generation.persistence.ensemble_property_store import EnsemblePropertyStore
from dataset_generation.analysis.ensemble_vdos import EnsembleVDOSAccumulator
from dataset_generation.persistence.ensemble_vdos import write_ensemble_vdos
from dataset_generation.analysis.ensemble_statistics import summarize_ensemble, histogram_ensemble
from dataset_generation.analysis.ensemble_thermodynamics import EnsembleThermodynamicCalculator, PROPERTY_COLUMNS
from dataset_generation.persistence.ensemble_thermodynamics import write_ensemble_thermodynamics
from dataset_generation.analysis.duplicate_descriptors import (PROPERTY_NAMES, VALIDATION_TEMPERATURE_K, RELATIVE_TOLERANCE,
                             MSD_MASS_AMU, thermodynamic_properties)
from dataset_generation.persistence.compact import (write_reference as _write_reference,
    write_perturbation_block as _write_perturbation_block)
from dataset_generation.persistence.json_arrays import write_json_array as _write_json


def _streamed_spectrum_arrays(spectra: SpectrumBatch, row: int) -> tuple[np.ndarray, np.ndarray]:
    """Normalize a canonical streamed row as the legacy TARA constructor does.

    Use only its physical support, not the padded batch capacity. The fast
    path is restricted to already sorted, valid float64 zero-origin arrays;
    other inputs retain TARA's own preprocessing (including Debye extension).
    Keep the same trapezoidal area and multiplication by its reciprocal even
    if the sampler already normalized the row. Never mutate the batch.
    Returned energy may be a view: callers retaining it must copy it.
    """
    n = int(spectra.sample_lengths[row])
    if not 2 <= n <= spectra.energy_grid.size:
        raise ValueError("Invalid streamed spectrum length.")
    energy = spectra.energy_grid[:n]
    density = spectra.density[row, :n]
    if (energy.dtype == np.float64 and density.dtype == np.float64
            and energy[0] == 0.0 and np.isfinite(energy).all()
            and np.isfinite(density).all() and np.all(np.diff(energy) > 0)
            and np.all(density >= 0)):
        area = float(np.trapezoid(density, energy))
        if not np.isfinite(area) or area <= 0.0:
            raise ValueError("Streamed spectrum must have a finite positive integral.")
        return energy, density * (1.0 / area)
    sample = PhononSpectra(pd.Series(density.copy(), index=energy.copy()), auto_normalize=True)
    return sample.energy_grid, sample.density_values


def _characterize_accepted_batch(spectra, prepared, descriptors, rows, calculator):
    """Use exactly the P13 prepared zero-origin rows and aligned descriptors.

    Positive-origin input must use P16's independent Debye continuation,
    not descriptors computed from the potentially different P13 extension.
    The common grid is retained when possible for native calculator reuse.
    """
    grid = np.asarray(spectra.energy_grid)
    if grid[0] > 0.0:
        return calculator.evaluate(grid, spectra.density[rows],
                                   np.asarray(spectra.sample_lengths)[rows],
                                   duplicate_descriptors=descriptors[rows])
    accepted = [prepared[row] for row in rows]
    lengths = np.array([len(e) for e, _ in accepted], dtype=np.int64)
    if any(not np.array_equal(e, grid[:len(e)]) for e, _ in accepted):
        # Noncanonical input delegated to TARA preprocessing may have
        # changed the grid. Only batch compatible physical prefixes.
        grid = accepted[int(np.argmax(lengths))][0]
        if any(not np.array_equal(e, grid[:len(e)]) for e, _ in accepted):
            raise ValueError("Prepared ensemble spectra do not share an energy grid.")
    density = np.zeros((len(rows), len(grid)), dtype=np.float64)
    for i, (_, values) in enumerate(accepted):
        density[i, :lengths[i]] = values
    return calculator.evaluate(grid, density, lengths,
                               duplicate_descriptors=descriptors[rows])


def _write_cases(
    settings: RunSettings,
    dataset: tables.File,
    reference: PhononSpectra,
    cases: list[TaraConfig],
    selected_ids: set[int],
    *, duplicate_index=None, validation=None,
    ensemble_calculator=None, property_store=None, vdos_accumulator=None,
) -> dict:
    """Stream candidates once, discarding duplicates before compressing multipliers.

    ``selected_ids`` refer to candidate positions. For a rejected acceptance
    candidate use the next surviving candidate, or the first survivor if no
    later one exists. The mapping is recorded for HDF5-only acceptance.
    The optional unfiltered path is used by sampling-only regression tests.
    """
    if ((ensemble_calculator is None) != (property_store is None)
            or (property_store is not None and duplicate_index is None)):
        raise ValueError("Ensemble characterization requires duplicate detection and temporary storage.")
    if vdos_accumulator is not None and duplicate_index is None:
        raise ValueError("VDOS characterization requires accepted stochastic rows.")
    groups = dataset.create_group("/", "samples")
    expected_spectra = {}
    pending = deque(sorted(selected_ids))
    selected = {}
    index_dtype = np.dtype([
        ("case_id", "<i8"), ("first_sample_id", "<i8"), ("stop_sample_id", "<i8"),
        ("n_samples", "<i8"), ("n_domains", "<i8"), ("freeze_origin", "?"),
        ("partition_role", "S16"), ("random_seed", "<u4"),
    ])
    case_index = []
    candidate_cases = []
    first_id = candidate_first = 1
    for case_number, config in enumerate(cases, start=1):
        print(f"Case {case_number}/{len(cases)} | {config.n_samples:,} candidates "
              f"| freeze_origin={config.freeze_origin}", flush=True)
        stored_case = len(case_index) + 1
        group = dataset.create_group(groups, f"case_{stored_case:06d}")
        role = case_role(settings, config)
        group._v_attrs.evaluation_mode = "stochastic"
        next_index = block_start = block_stop = block_number = accepted = 0
        domain_counts = set()
        accepted_mask = None

        @measure("callback")
        def consume_batch(block: SamplingBlock, start_index: int, spectra: SpectrumBatch) -> None:
            nonlocal next_index, block_start, block_stop, block_number, accepted, accepted_mask
            count = len(spectra.sample_lengths)
            if (start_index != next_index or not 0 < count <= settings.batch_size
                    or not 0 <= block.start_index <= start_index < start_index + count
                    <= block.end_index <= config.n_samples):
                raise ValueError("Streamed batches must cover the case in order within topology blocks.")
            if start_index == block_stop:
                if block.start_index != start_index:
                    raise ValueError("Streamed topology blocks must cover the case in order.")
                block_start, block_stop = block.start_index, block.end_index
                accepted_mask = np.zeros(block_stop - block_start, dtype=bool)
            elif (block.start_index, block.end_index) != (block_start, block_stop):
                raise ValueError("Streamed topology changed within a block.")
            # Keep the actual normalized arrays used for the descriptors,
            # only for this batch. VDOS also uses the native noncanonical preparation.
            prepared = ([] if vdos_accumulator is not None or
                        (property_store is not None and spectra.energy_grid[0] == 0.0)
                        else None)
            if duplicate_index is not None:
                properties = np.empty((count, len(PROPERTY_NAMES)), dtype=np.float64)
                with measure("thermodynamics_with_preparation"):
                    for row in range(count):
                        energy, density = _streamed_spectrum_arrays(spectra, row)
                        properties[row] = thermodynamic_properties(energy, density)
                        if prepared is not None:
                            prepared.append((energy, density))
                with measure("duplicate_index"):
                    unique = duplicate_index.add_batch_if_unique(properties)
            else:
                unique = np.ones(count, dtype=bool)
            accepted_rows = np.flatnonzero(unique)
            record_batch(count, len(accepted_rows))
            if property_store is not None and len(accepted_rows):
                with measure("ensemble_thermodynamics"):
                    values = _characterize_accepted_batch(
                        spectra, prepared, properties, accepted_rows, ensemble_calculator)
                    if values.shape != (len(accepted_rows), len(PROPERTY_COLUMNS)):
                        raise ValueError("Ensemble thermodynamic rows do not match accepted samples.")
                with measure("ensemble_property_store"):
                    property_store.append(values)
            if vdos_accumulator is not None and len(accepted_rows):
                with measure("ensemble_vdos_accumulator"):
                    vdos_accumulator.append(prepared[row] for row in accepted_rows)
            for row in accepted_rows:
                candidate_id = candidate_first + start_index + int(row)
                accepted_mask[start_index + row - block_start] = True
                sample_id = first_id + accepted
                retain = accepted == 0
                while pending and pending[0] <= candidate_id:
                    selected[pending.popleft()] = sample_id
                    retain = True
                if retain:
                    # Only the small acceptance subset needs retained arrays.
                    energy, density = _streamed_spectrum_arrays(spectra, row)
                    expected_spectra[sample_id] = (energy.copy(), density.copy())
                accepted += 1
            next_index += count
            if next_index == block_stop:
                rows = np.flatnonzero(accepted_mask)
                if len(rows):
                    with measure("hdf5_multiplier_write"):
                        _write_perturbation_block(settings, dataset, group, block, block_number,
                                                  first_id + accepted - len(rows),
                                                  config.variable_coupling == "coupled", rows)
                    block_number += 1
                    domain_counts.add(len(block.boundaries))

        with measure("stream"):
            generation = stream_ensemble(settings, reference, config, consume_batch)
        if (next_index != config.n_samples or block_stop != next_index
                or generation.n_samples != config.n_samples
                or generation.variable_coupling != config.variable_coupling):
            raise RuntimeError("The sampler returned incomplete or inconsistent generation metadata.")
        candidate_cases.append({"configuration": asdict(config), "accepted_samples": accepted,
                                "stored_case_id": stored_case if accepted else None})
        if accepted:
            # Keep original candidate configuration in validation provenance.
            # The existing compact schema describes the retained rows only.
            _write_json(dataset, group, "config_json", dict(asdict(config), n_samples=accepted))
            _write_json(dataset, group, "generation_json", dict(asdict(generation), n_samples=accepted))
            n_domains = next(iter(domain_counts)) if len(domain_counts) == 1 else -1
            case_index.append((stored_case, first_id, first_id + accepted, accepted, n_domains,
                               config.freeze_origin, role.encode(), config.random_seed))
            first_id += accepted
        else:
            dataset.remove_node(group, recursive=True)
        candidate_first += config.n_samples
        print(f"Case {case_number} | accepted={accepted:,} | duplicates={config.n_samples-accepted:,}", flush=True)
    if candidate_first != settings.n_samples + 1:
        raise RuntimeError("Generated candidate count does not match N_SAMPLES.")
    if first_id == 1:
        raise RuntimeError("No unique stochastic samples survived thermodynamic validation.")
    while pending:
        selected[pending.popleft()] = 1
    dataset.create_table("/", "case_index", obj=np.array(case_index, dtype=index_dtype))
    if validation is not None:
        validation.update(candidate_samples=settings.n_samples, accepted_samples=first_id-1,
                          rejected_duplicates=settings.n_samples-first_id+1,
                          candidate_cases=candidate_cases, acceptance_selection=selected)
    return expected_spectra


@measure("storage_workflow")
def write_dataset(
    settings: RunSettings,
    destination: Path,
    reference: PhononSpectra,
    cases: list[TaraConfig],
    reconstruction: dict,
    metadata: dict,
    *, reference_characterization: dict | None = None, xs_base_endf: Path | None = None,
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
    reference_characterization : dict or None
        Physical reference properties from the production entry point.
        None supports legacy low-level writers and non-solid materials.
    xs_base_endf : pathlib.Path or None
        Verified neutron source snapshot, used only for the NJOY XS fallback.

    Returns
    -------
    dict
        Original energy and density arrays for the first sample of each
        case and the selected engine acceptance IDs. ID 0 additionally
        contains the reference's original energy-origin flag.
        These values are used only for comparison and never published.
    """
    selected_ids = {
        acceptance_sample_id(settings.random_seed, metadata["material"], engine, settings.n_samples)
        for engine in reconstruction
    }
    expected_reference = (reference.energy_grid.copy(), reference.density_values.copy(),
                          bool(reference.original_starts_at_zero))
    with tables.open_file(destination, mode="w") as dataset, ExitStack() as stack:
        dataset_id = uuid4().hex
        dataset.root._v_attrs.dataset_id = dataset_id
        record_dataset(dataset_id=dataset_id, candidate_cases=len(cases))
        dataset.root._v_attrs.schema_version = SCHEMA_VERSION
        metadata = dict(metadata)
        manifest = metadata.pop("tara_python_source_hashes", None)
        if manifest is not None:
            _write_json(dataset, dataset.root, "tara_source_manifest_json", manifest)
        write_parameters(dataset, reconstruction)
        _write_reference(dataset, reference)
        ensemble_calculator = property_store = vdos_accumulator = None
        if reference_characterization is not None:
            from dataset_generation.persistence.reference_thermodynamics import write_reference_thermodynamics
            with measure("reference_characterization_write"):
                write_reference_thermodynamics(dataset, reference_characterization)
            metadata["has_reference_thermodynamics"] = True
            ensemble_calculator = EnsembleThermodynamicCalculator(
                mass_amu=reference_characterization["mass_amu"])
            with measure("ensemble_property_store"):
                property_store = stack.enter_context(EnsemblePropertyStore(
                    max_samples=settings.n_samples, n_properties=len(PROPERTY_COLUMNS),
                    directory=destination.parent))
            with measure("ensemble_vdos_accumulator"):
                vdos_accumulator = EnsembleVDOSAccumulator(
                    settings.n_samples, reference.energy_grid)
        index = ThermodynamicDuplicateIndex()
        with measure("reference_thermodynamic_index"):
            index.add_if_unique(thermodynamic_properties(reference.energy_grid, reference.density_values))
        validation = dict(temperature_k=VALIDATION_TEMPERATURE_K, relative_tolerance=RELATIVE_TOLERANCE,
                          properties=list(PROPERTY_NAMES), msd_mass_amu=MSD_MASS_AMU,
                          equality="symmetric_relative", policy="keep_first_no_replacement",
                          includes_reference=True)
        expected = _write_cases(settings, dataset, reference, cases, selected_ids,
                                duplicate_index=index, validation=validation,
                                ensemble_calculator=ensemble_calculator, property_store=property_store,
                                vdos_accumulator=vdos_accumulator)
        if property_store is not None:
            count = validation["accepted_samples"]
            if property_store.count != count:
                raise ValueError("Ensemble property population does not match stored samples.")
            reference_values = np.concatenate((
                reference_characterization["temperature_independent"]["values"],
                np.ravel(reference_characterization["temperature_dependent"]["values"])))
            with measure("ensemble_statistics"):
                statistics = summarize_ensemble(property_store.values, reference_values)
            with measure("ensemble_histograms"):
                histograms = histogram_ensemble(property_store.values, reference_values)
            with measure("ensemble_characterization_write"):
                write_ensemble_thermodynamics(dataset, statistics, histograms, accepted_samples=count)
            metadata["has_ensemble_thermodynamics"] = True
        if vdos_accumulator is not None:
            count = validation["accepted_samples"]
            if vdos_accumulator.count != count:
                raise ValueError("Ensemble VDOS population does not match stored samples.")
            with measure("ensemble_vdos_statistics"):
                arrays = vdos_accumulator.summarize()
            with measure("ensemble_vdos_write"):
                write_ensemble_vdos(dataset, arrays, accepted_samples=count)
            metadata["has_ensemble_vdos"] = True
        selection = validation.pop("acceptance_selection")
        candidate_cases = validation.pop("candidate_cases")
        record_dataset(stored_cases=sum(case["stored_case_id"] is not None for case in candidate_cases))
        _write_json(dataset, dataset.root, "candidate_cases_json", candidate_cases)
        metadata["n_samples"] = validation["accepted_samples"]
        metadata["thermodynamic_validation"] = validation
        metadata["acceptance_sample_ids"] = {
            engine: selection[acceptance_sample_id(settings.random_seed, metadata["material"], engine,
                                                   settings.n_samples)]
            for engine in reconstruction
        }
        dataset.root._v_attrs.metadata_json = json.dumps(metadata, allow_nan=False)
        xs_count = getattr(settings, "xs_sample_count", None)
        if xs_count is not None:
            if property_store is None:
                raise ValueError("XS characterization requires the complete accepted thermodynamic matrix.")
            from dataset_generation.analysis.ensemble_cross_sections import characterize_ensemble_xs
            from dataset_generation.persistence.ensemble_cross_sections import write_ensemble_xs
            from dataset_generation.persistence.reconstruction import read_parameters

            # XS replay uses the complete compact staging file, not original
            # generated spectra. The aligned property store is still open.
            dataset.flush()
            with measure("ensemble_xs_characterization"):
                summary = characterize_ensemble_xs(
                    dataset, metadata, read_parameters(dataset), property_store.values,
                    xs_count, base_endf=xs_base_endf,
                    scratch_parent=destination.parent)
            with measure("ensemble_xs_write"):
                write_ensemble_xs(dataset, summary, accepted_samples=metadata["n_samples"], metadata=metadata)
            metadata["has_ensemble_cross_sections"] = True
            dataset.root._v_attrs.metadata_json = json.dumps(metadata, allow_nan=False)
        expected[0] = expected_reference
        return expected
