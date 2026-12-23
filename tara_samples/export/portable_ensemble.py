"""Write portable, selected-only schema-6 replay data after ENDF acceptance.

The original IDs identify rows in the source dataset. Local sample IDs are
exactly the ENDF export indices (0 is the reference). Case configurations,
recorded topologies, and multipliers are copied without scientific changes.
This is a distinct derived dataset, not an expert-generated population.

Portable schema 1 extends the schema-6 replay layout with /sample_mapping,
/thermodynamics, optional /vdos_statistics and /provenance. Metadata describes the subset count, while
provenance records the parent count, ID, hash, selection and runtime. The
thermodynamic matrices are in export-index order; raw TARA values are kept
separately from audited physical columns. Reconstruction records are optional
independently for each backend. Source case configurations remain unchanged.
"""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .. import dataset as published
from .._shared.thermodynamics import checked_native_values
from ..selection.thermodynamic_scan import QUALIFICATION_PROPERTIES as PROPERTIES

PORTABLE_SCHEMA_VERSION = 1
_BACKENDS = {"njoy": "leapr", "ncrystal": "ncmat"}
_METADATA_FIELDS = ("material", "state", "temperature_model", "temperature_k",
                    "reference_format", "atom_label", "secondary_label",
                    "nuclear_data_library", "reference_vdos_temperature_k",
                    "selected_leapr_temperature_k", "auto_normalize_reference",
                    "sources", "spectra_storage")
_COPY_BATCH = 4096


def _json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _source_provenance(manifest):
    """Project archive provenance onto the unchanged portable schema-1 identity."""
    runtime = manifest["runtime"]
    if not isinstance(runtime, dict):
        raise ValueError("Invalid portable source runtime.")
    provenance = {key: manifest[key] for key in ("material", "dataset_id", "dataset_sha256",
                  "dataset_sample_count", "temperature_k", "selection_seed")}
    # Subset reconstruction/thermodynamics use TARA, not the ENDF or ACE engine.
    provenance["runtime"] = {key: runtime[key] for key in ("tara_version", "tara_commit")
                             if key in runtime}
    provenance["selection"] = manifest.get("selection")
    if "selected_component" in manifest:
        if manifest["selected_component"] not in ("H", "C") or manifest.get("xs_basis") != "selected_principal_atom":
            raise ValueError("Invalid selected component provenance.")
        provenance.update(selected_component=manifest["selected_component"], xs_basis=manifest["xs_basis"])
    return provenance


def _json_array(target, parent, name, value):
    import numpy as np

    return target.create_array(parent, name, np.frombuffer(_json_bytes(value), dtype=np.uint8))


def _copy_attrs(source, target, exclude=()):
    for key in source._v_attrs._f_list("user"):
        if key not in exclude:
            target._v_attrs[key] = source._v_attrs[key]


def _copy_array(target, parent, source):
    node = target.create_array(parent, source._v_name, source.read())
    _copy_attrs(source, node)
    return node


def _mapping(manifest):
    records = [manifest["reference"], *manifest["samples"]]
    ids = [row["sample_id"] for row in records]
    if (len(ids) < 2 or any(type(i) is not int for i in ids) or ids[0] != 0
            or ids != sorted(set(ids)) or any(row["export_index"] != i
            or row["role"] != ("reference" if i == 0 else "stochastic")
            for i, row in enumerate(records))):
        raise ValueError("Invalid portable ensemble sample mapping.")
    return ids


def _copy_selected_rows(source, target, parent, name, rows):
    """Copy only the requested rows; retain exact stored dtype and column shape."""
    import numpy as np
    import tables

    node = source._f_get_child(name)
    if node.ndim != 2 or node.dtype.kind != "f" or not node.shape[1]:
        raise ValueError(f"Invalid stored multiplier array: {node._v_pathname}.")
    out = target.create_carray(parent, name, atom=tables.Atom.from_dtype(node.dtype),
                               shape=(len(rows), node.shape[1]),
                               filters=tables.Filters(complevel=1, complib="zlib", shuffle=True))
    _copy_attrs(node, out)
    for start in range(0, len(rows), _COPY_BATCH):
        stop = min(start + _COPY_BATCH, len(rows))
        values = node[rows[start:stop], :]
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite stored multipliers.")
        out[start:stop] = values
        if not np.array_equal(out[start:stop], values):
            raise ValueError("Portable multiplier storage round-trip failed.")


def _copy_samples(source, target, ids):
    """Remap contiguous case/block intervals without changing topology or config."""
    import numpy as np

    samples = target.create_group("/", "samples")
    case_table = target.create_table("/", "case_index", source.root.case_index.dtype)
    position = 1
    for case_row in source.root.case_index:
        case_ids = published._ids_in_range(ids, int(case_row["first_sample_id"]),
                                           int(case_row["stop_sample_id"]))
        if not case_ids:
            continue
        if case_ids != ids[position - 1:position - 1 + len(case_ids)]:
            raise ValueError("Missing, overlapping or unordered source case intervals.")
        case_start = position
        original = source.get_node(source.root.samples, f"case_{case_row['case_id']:06d}")
        case = target.create_group(samples, original._v_name)
        _copy_attrs(original, case)
        _copy_array(target, case, original.config_json)
        _copy_array(target, case, original.generation_json)
        blocks = sorted(original._f_iter_nodes("Group"),
                        key=lambda node: int(node._v_attrs.first_sample_id))
        for block in blocks:
            first = int(block._v_attrs.first_sample_id)
            chosen = published._ids_in_range(case_ids, first, int(block._v_attrs.stop_sample_id))
            if not chosen:
                continue
            if chosen != ids[position - 1:position - 1 + len(chosen)]:
                raise ValueError("Missing, overlapping or unordered source topology blocks.")
            rows = np.asarray(chosen, dtype=np.int64) - first
            if not np.array_equal(block.sample_id[rows], chosen):
                raise ValueError("Stored source sample IDs differ from the selected rows.")
            child = target.create_group(case, f"block_{position:012d}")
            _copy_attrs(block, child, ("first_sample_id", "stop_sample_id"))
            child._v_attrs.first_sample_id = position
            child._v_attrs.stop_sample_id = position + len(chosen)
            _copy_array(target, child, block.boundaries_ev)
            target.create_array(child, "sample_id", np.arange(position, position + len(chosen), dtype=np.int64))
            _copy_selected_rows(block, target, child, "spatial_multipliers", rows)
            if "amplitude_multipliers" in block._v_children:
                _copy_selected_rows(block, target, child, "amplitude_multipliers", rows)
            position += len(chosen)
        if position != case_start + len(case_ids):
            raise ValueError("Selected source case has incomplete topology coverage.")
        row = np.array([case_row.fetch_all_fields()], dtype=case_table.dtype)
        row["first_sample_id"], row["stop_sample_id"], row["n_samples"] = case_start, position, len(case_ids)
        case_table.append(row)
    case_table.flush()
    if position != len(ids) + 1:
        raise ValueError("Portable ensemble is missing selected source sample IDs.")


def _copy_backends(source, target):
    """Preserve available backend records independently, without synthesizing either."""
    reconstruction = target.create_group("/", "reconstruction")
    formats = []
    for backend, name in _BACKENDS.items():
        path = f"/reconstruction/{backend}/parameters_json"
        if path not in source:
            continue
        parameters = source.get_node(path)
        if not isinstance(published._read_json(parameters), dict):
            raise ValueError(f"Invalid stored {name} reconstruction parameters.")
        group = target.create_group(reconstruction, backend)
        _copy_array(target, group, parameters)
        formats.append(name)
    return formats


def _evaluate_selected(source, metadata, ids, temperature, *, spectra_out=None):
    """Seeded/legacy plans have no retained scan; evaluate only these selected rows."""
    import numpy as np
    from analyzer.physics.thermodynamics import ThermodynamicBatchCalculator

    reference = published._read_reference(source, metadata)
    spectra = published._reconstruct(source, metadata, ids[1:], reference=reference)
    values = []
    calculator = None
    previous_grid = None

    def evaluate(spectrum):
        nonlocal calculator, previous_grid
        x = spectrum.energy_grid
        y = spectrum.density_values
        if previous_grid is None or not np.array_equal(previous_grid, x):
            calculator = ThermodynamicBatchCalculator(x, temperature, properties=PROPERTIES)
            previous_grid = x.copy()
        return checked_native_values(calculator.evaluate(y[None, :], np.array([len(x)], dtype=np.int64)),
                                     (1, len(PROPERTIES)), invalid="Invalid native thermodynamics.")[0]

    values.append(evaluate(reference))

    def evaluated():
        for expected, (sample_id, spectrum) in zip(ids[1:], spectra, strict=True):
            if sample_id != expected:
                raise ValueError("Portable thermodynamic replay changed the selected ID order.")
            values.append(evaluate(spectrum))
            yield sample_id, spectrum

    if spectra_out is None:
        for _ in evaluated():
            pass
    else:
        from ..selection.spectral_summary import summarize_spectra
        spectra_out.update(summarize_spectra(reference, evaluated(), ids[1:]))
    return np.asarray(values, dtype=np.float64)


def _thermodynamic_values(source, metadata, manifest, ids, characterization):
    """Reuse the retained selection rows, or calculate only a seeded/legacy draw."""
    retained = None if characterization is None else characterization.get("selected_thermodynamics")
    spectra = None if characterization is None else characterization.get("spectra")
    if characterization is not None and (characterization["dataset_id"] != manifest["dataset_id"]
            or characterization["temperature_k"] != manifest["temperature_k"]
            or characterization["tara_version"] != manifest["runtime"]["tara_version"]):
        raise ValueError("Retained characterization does not match the accepted selection.")
    # Older transient plans stored VDOS percentiles, not moments. They cannot
    # supply the new statistics; retain their native thermodynamic rows.
    if spectra is not None and "mean_per_ev" not in spectra and "p5_per_ev" in spectra:
        spectra = None
    if retained is None:
        computed = {} if spectra is None else None
        values = _evaluate_selected(source, metadata, ids, manifest["temperature_k"], spectra_out=computed)
        if spectra is None:
            spectra = computed
        method = "selected_only_replay"
    else:
        if retained["source_sample_ids"] != ids or retained["properties"] != list(PROPERTIES):
            raise ValueError("Retained thermodynamics do not match the accepted selection.")
        values = retained["native_values"]
        method = "selection_features"
        if spectra is None:
            from ..selection.spectral_summary import summarize_spectra
            reference = published._read_reference(source, metadata)
            spectra = summarize_spectra(reference, published._reconstruct(
                source, metadata, ids[1:], reference=reference), ids[1:])
    values = checked_native_values(values, (len(ids), len(PROPERTIES)),
                                  invalid="Invalid portable thermodynamic values.")
    return values, method, spectra


def _write_thermodynamics(target, source, metadata, manifest, ids, characterization):
    import numpy as np
    from .._shared.physical_units import INDEPENDENT_PROPERTIES, DEPENDENT_PROPERTIES
    from ..selection.characterization import physical_thermodynamics_supported

    values, method, spectra = _thermodynamic_values(source, metadata, manifest, ids, characterization)
    group = target.create_group("/", "thermodynamics")
    group._v_attrs.temperature_k = manifest["temperature_k"]
    group._v_attrs.tara_version = manifest["runtime"]["tara_version"]
    group._v_attrs.method = method
    _json_array(target, group, "properties_json", list(PROPERTIES))
    target.create_array(group, "native_values", values)
    x, y = source.root.reference.energy_ev.read(), source.root.reference.density_per_ev.read()
    physical = physical_thermodynamics_supported(source, metadata, x, y)
    group._v_attrs.physical_units_available = physical
    if physical:
        definitions = {name: (unit, factor) for name, unit, factor in
                       INDEPENDENT_PROPERTIES + DEPENDENT_PROPERTIES}
        factors = np.asarray([definitions[name][1] for name in PROPERTIES], dtype=np.float64)
        converted = checked_native_values(values * factors, values.shape,
                                          invalid="Invalid converted portable thermodynamics.")
        target.create_array(group, "physical_values", converted)
        _json_array(target, group, "units_json", [definitions[name][0] for name in PROPERTIES])
    return physical, method, spectra


def write_ensemble(source_path, destination, manifest, *, characterization=None, report_out=None):
    """Atomically create a new portable dataset and return its manifest descriptor.

    The caller provides the already validated ENDF manifest. Both source identity
    and bytes are checked; a failed write never replaces an existing dataset.
    Raw native thermodynamic columns are always retained. Physical columns are
    added only when the existing audited report-unit gate permits them.
    An optional empty report_out mapping receives the selected-only summary
    after successful publication; it is not part of the archive manifest.
    """
    import numpy as np
    import tables

    from .._shared.selected_vdos import write_selected_vdos

    if report_out is not None and report_out:
        raise ValueError("Portable report output must be empty.")
    source_path, destination = Path(source_path), Path(destination)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    ids = _mapping(manifest)
    source_hash = manifest["dataset_sha256"]
    if published._sha256(source_path) != source_hash:
        raise ValueError("Source dataset changed before portable ensemble creation.")
    provenance = _source_provenance(manifest)
    identity = hashlib.sha256(_json_bytes({"source": provenance, "source_sample_ids": ids,
                                           "portable_schema_version": PORTABLE_SCHEMA_VERSION})).hexdigest()
    with TemporaryDirectory(dir=destination.parent) as directory:
        staged = Path(directory) / "ensemble.h5"
        with tables.open_file(source_path, mode="r") as source, tables.open_file(staged, mode="w") as target:
            metadata, source_id = published._dataset_metadata(source, manifest["material"],
                                                              manifest["temperature_k"], manifest["engine"])
            if (source_id != manifest["dataset_id"] or metadata["n_samples"] != manifest["dataset_sample_count"]
                    or ids[-1] > metadata["n_samples"] or metadata["state"] != manifest["material_state"]
                    or source.root.reference._v_attrs.sample_id != 0):
                raise ValueError("Portable ensemble source does not match the accepted evaluation.")
            if provenance.get("selected_component") is not None and metadata["atom_label"] != provenance["selected_component"]:
                raise ValueError("Portable selected component differs from dataset metadata.")
            portable_metadata = {key: metadata[key] for key in _METADATA_FIELDS if key in metadata}
            portable_metadata.update(n_samples=len(ids) - 1, dataset_kind="selected_ensemble",
                                     has_selected_vdos=True)
            target.root._v_attrs.schema_version = 6
            target.root._v_attrs.portable_schema_version = PORTABLE_SCHEMA_VERSION
            target.root._v_attrs.dataset_kind = "selected_ensemble"
            target.root._v_attrs.dataset_id = identity
            target.root._v_attrs.metadata_json = _json_bytes(portable_metadata).decode("utf-8")
            reference = target.create_group("/", "reference")
            _copy_attrs(source.root.reference, reference)
            _copy_array(target, reference, source.root.reference.energy_ev)
            _copy_array(target, reference, source.root.reference.density_per_ev)
            mapping = target.create_group("/", "sample_mapping")
            target.create_array(mapping, "export_index", np.arange(len(ids), dtype=np.int64))
            target.create_array(mapping, "source_sample_id", np.asarray(ids, dtype=np.int64))
            provenance_group = target.create_group("/", "provenance")
            _json_array(target, provenance_group, "source_json", provenance)
            _copy_samples(source, target, ids[1:])
            formats = _copy_backends(source, target)
            physical, method, spectra = _write_thermodynamics(target, source, metadata, manifest, ids, characterization)
            write_selected_vdos(target, spectra, source_ids=ids, source_id=source_id,
                                tara_version=manifest["runtime"]["tara_version"])
            _json_array(target, provenance_group, "reconstruction_formats_json", formats)
        if published._sha256(source_path) != source_hash:
            raise ValueError("Source dataset changed during portable ensemble creation.")
        digest = published._sha256(staged)
        destination.hardlink_to(staged)
    if report_out is not None:
        report_out.update(dataset_id=manifest["dataset_id"], temperature_k=manifest["temperature_k"],
                          tara_version=manifest["runtime"]["tara_version"], spectra=spectra,
                          thermodynamics=None if characterization is None else characterization.get("thermodynamics"))
    return {"file": "ensemble.h5", "sha256": digest, "dataset_id": identity,
            "portable_schema_version": PORTABLE_SCHEMA_VERSION,
            "reconstruction_records": formats, "thermodynamic_properties": list(PROPERTIES),
            "physical_units_available": physical, "thermodynamic_method": method,
            "has_selected_vdos": True}
