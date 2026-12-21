"""Private CAT-00c polyethylene generation and source-free native XS qualification."""
from __future__ import annotations

from contextlib import ExitStack
from importlib.metadata import version
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

from tools.generate_test_fixture import ROOT, digest, workspace_path

DEFAULT_WORKSPACE = ROOT / ".tara-local/poliatomic-solid-fixture"
TARA_COMMIT = "88ec3b8fe4c1bc018dff58ff27e2fec69e4d0c1e"
SEED = 42
XS_SAMPLES = 2
PE = "ncrystal_tsl_HinCH2.ncmat"
CASES = {"polyethylene_h": ("H", "n_1-H-001g.jeff", 8, "[true, false]"),
         "polyethylene_c": ("C", "n_6-C-012g.jeff", 4, "true")}
FILES = (PE, *(case[1] for case in CASES.values()))
SOFTWARE_KEYS = ("generator_sha256", "tara_commit", "tara_version",
                 "tara_python_source_sha256", "dependencies", "python_version")


def _identity(njoy):
    from dataset_generation.reporting.provenance import software_metadata

    from tara_samples._shared.runtime_provenance import ncrystal_identity

    software = software_metadata()
    if software["tara_commit"] != TARA_COMMIT:
        raise ValueError(f"CAT-00c requires installed TARA revision {TARA_COMMIT}.")
    return dict({key: software[key] for key in SOFTWARE_KEYS},
                **ncrystal_identity(),
                endf_parserpy_version=version("endf-parserpy"),
                njoy_sha256=digest(njoy), random_seed=SEED, xs_requested_samples=XS_SAMPLES)


def _definition(atom, neutron, count, origins, hashes):
    # Diagnostic bounds, not a calibrated material uncertainty model.
    return f"""[material]
material_state = "solid"
atom_label = "{atom}"
reference_format = "ncmat"

[sources.ncmat]
library = "TARA native polyethylene fixture @ {TARA_COMMIT}"
path = "../inputs/{PE}"
sha256 = "{hashes[PE]}"

[sources.neutron_endf]
library = "JEFF-4.0"
path = "../inputs/{neutron}"
sha256 = "{hashes[neutron]}"

[sampling]
n_samples = {count}
freeze_origin = {origins}
max_energy_shift_mev = 5.0
max_amplitude_shift_pct = 5.0
grid_partition_method = "automatic"
automatic_partition_prominence_pct = 1.0
domain_splitting_strategy = "fixed"

[sampling_provenance]
basis = "CAT-00c diagnostic fixture"
scientific_justification = "Small fixed-topology component isolation and replay regression; not calibrated uncertainty."
"""


def _inputs(run, checkout):
    """Snapshot exact committed fixture bytes, never a dirty worktree file."""
    checkout = Path(checkout).resolve(strict=True)
    actual = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    if actual != TARA_COMMIT:
        raise ValueError(f"TARA fixture checkout must be at {TARA_COMMIT}.")
    inputs, definitions = run / "inputs", run / "definitions"
    inputs.mkdir()
    definitions.mkdir()
    for name in FILES:
        contents = subprocess.check_output(
            ["git", "-C", str(checkout), "show", f"{TARA_COMMIT}:tests/fixtures/{name}"])
        if not contents or contents.startswith(b"version https://git-lfs.github.com/spec/v1"):
            raise ValueError(f"Missing actual fixture bytes: {name}")
        (inputs / name).write_bytes(contents)
    hashes = {name: digest(inputs / name) for name in FILES}
    for material, case in CASES.items():
        (definitions / f"{material}.toml").write_text(_definition(*case, hashes), encoding="utf-8")
    return hashes


def _generate(run, njoy):
    from dataset_generation import dataset_parameters, sampling_parameters
    from dataset_generation.workflow import production

    with ExitStack() as stack:
        stack.enter_context(patch.multiple(dataset_parameters,
            DATASET_ROOT=run, MATERIALS_ROOT=run / "materials",
            PUBLIC_MATERIALS_ROOT=ROOT / "materials",
            SOURCE_MATERIALS_ROOT=run / "definitions", SELECTED_MATERIALS=list(CASES),
            XS_CHARACTERIZATION_SAMPLES=XS_SAMPLES))
        stack.enter_context(patch.object(sampling_parameters, "RANDOM_SEED", SEED))
        stack.enter_context(patch.object(sys, "argv", ["generate_test_fixture"]))
        stack.enter_context(patch.dict(os.environ, {"TARA_NJOY_EXEC": str(njoy)}))
        production.main()


def _inspect(run, expected, hashes):
    import tables
    from dataset_generation.persistence.publication_validation import validate_publication_dataset
    from tara_samples._shared.ensemble_cross_sections import read_optional_ensemble_xs

    materials = run / "materials"
    entries, observed = {}, {}
    for material, (atom, neutron, candidates, _) in CASES.items():
        path = materials / f"{material}.h5"
        definition = run / "definitions" / f"{material}.toml"
        if any(p.is_symlink() for p in (materials, path, definition)):
            raise ValueError("Fixture outputs must not be symlinks.")
        if definition.read_text(encoding="utf-8") != _definition(*CASES[material], hashes):
            raise ValueError("Private fixture definition changed.")
        entry = entries[material] = validate_publication_dataset(path)
        with tables.open_file(path, mode="r") as data:
            meta = json.loads(data.root._v_attrs.metadata_json)
            count = entry["n_samples"]
            validation = entry["thermodynamic_validation"]
            xs = read_optional_ensemble_xs(data, meta, accepted_samples=count, required=True)
            origins = {bool(row["freeze_origin"]) for row in data.root.case_index}
            if (meta["atom_label"] != atom or meta["random_seed"] != SEED
                    or validation["candidate_samples"] != candidates
                    or not 1 <= count <= candidates
                    or origins != ({True, False} if atom == "H" else {True})
                    or (atom == "H" and count < XS_SAMPLES)
                    or xs["requested_samples"] != XS_SAMPLES
                    or set(data.root.reconstruction._v_groups) != {"ncrystal"}
                    or any(meta[key] != expected[key] for key in SOFTWARE_KEYS)
                    or meta["sources"][".ncmat"]["sha256"] != hashes[PE]
                    or meta["external_sources"]["sources"]["neutron_endf"]["sha256"] != hashes[neutron]):
                raise ValueError(f"Unexpected fixture population, source or provenance: {material}")
            for record in xs["provenance"]:
                if (record.get("selected_component") != atom
                        or record.get("mf7_generation_engine") != "ncrystal"
                        or record["mf7_generation_runtime"]["ncrystal_version"] != expected["ncrystal_version"]
                        or record["runtime"]["njoy_sha256"] != expected["njoy_sha256"]
                        or record["runtime"]["endf_parserpy_version"] != expected["endf_parserpy_version"]):
                    raise ValueError(f"Unexpected native XS provenance: {material}")
            observed[material] = dict(dataset_id=str(data.root._v_attrs.dataset_id),
                accepted_samples=count, rejected_duplicates=validation["rejected_duplicates"],
                sha256=digest(path))
    manifest_path = materials / "manifest.json"
    catalogue = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest_path.is_symlink() or set(catalogue) != {"materials"}
            or len(catalogue["materials"]) != len(entries)
            or {entry["material_id"]: entry for entry in catalogue["materials"]} != entries):
        raise ValueError("Private catalogue differs from validated datasets.")
    return dict(datasets=observed, catalogue_sha256=digest(manifest_path))


def generate(workspace, njoy, checkout):
    workspace = workspace_path(workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    receipt = workspace / "fixture.json"
    if receipt.is_symlink():
        raise ValueError("Fixture receipt must not be a symlink.")
    if receipt.exists():
        old = json.loads(receipt.read_text(encoding="utf-8"))
        if old.get("fixture") != "polyatomic-solid" or old.get("schema_version") != 1:
            raise ValueError("Refusing to overwrite an unrelated fixture receipt.")
        receipt.unlink()
    identity = _identity(njoy)
    run = Path(tempfile.mkdtemp(prefix="run-", dir=workspace))
    hashes = _inputs(run, checkout)
    print(f"Generating private PE-H/C in {run}", flush=True)
    _generate(run, njoy)
    observed = _inspect(run, identity, hashes)
    if _identity(njoy) != identity or any(digest(run / "inputs" / n) != h for n, h in hashes.items()):
        raise ValueError("Fixture source or runtime changed during generation.")
    record = dict(schema_version=1, fixture="polyatomic-solid", run=run.name,
                  identity=identity, sources=hashes, **observed)
    with tempfile.NamedTemporaryFile(mode="w", dir=workspace, prefix=".fixture-",
                                     encoding="utf-8", delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(record, stream, indent=2, sort_keys=True)
        stream.write("\n")
    try:
        temporary.replace(receipt)
    finally:
        temporary.unlink(missing_ok=True)
    print(json.dumps(record, indent=2), flush=True)


def verify(workspace, njoy):
    workspace = workspace_path(workspace)
    receipt = workspace / "fixture.json"
    if receipt.is_symlink() or not receipt.is_file():
        raise ValueError("Generate the private polyatomic fixture first.")
    record = json.loads(receipt.read_text(encoding="utf-8"))
    name = record.get("run")
    if (record.get("fixture") != "polyatomic-solid" or record.get("schema_version") != 1
            or not isinstance(name, str) or not name.startswith("run-") or Path(name).name != name):
        raise ValueError("Invalid polyatomic fixture receipt.")
    run = workspace / name
    if run.resolve() != run or not run.is_dir():
        raise ValueError("Fixture run must not traverse symlinks.")
    expected = _identity(njoy)
    hashes = record.get("sources", {})
    if (record.get("identity") != expected or set(hashes) != set(FILES)
            or (run / "inputs").is_symlink() or (run / "definitions").is_symlink()
            or any((run / "inputs" / n).is_symlink() or digest(run / "inputs" / n) != h
                   for n, h in hashes.items())):
        raise ValueError("Stale fixture source or runtime; regenerate.")
    observed = _inspect(run, expected, hashes)
    if any(record.get(k) != v for k, v in observed.items()):
        raise ValueError("Fixture bytes changed after generation.")
    print(f"POLYATOMIC_FIXTURE_VERIFICATION=PASS: {run}", flush=True)
    return run


def qualify(run, njoy):
    """Qualify from disposable HDF5 and neutron-only copies, never the source NCMAT."""
    with tempfile.TemporaryDirectory(prefix="pe-source-free-", dir=run) as directory:
        root = Path(directory)
        (root / "materials").mkdir()
        (root / "inputs").mkdir()
        for material, (_, neutron, _, _) in CASES.items():
            shutil.copyfile(run / "materials" / f"{material}.h5", root / "materials" / f"{material}.h5")
            shutil.copyfile(run / "inputs" / neutron, root / "inputs" / neutron)
        _qualify_native(root, njoy)


def _direct_thermr(evaluations, base, temperature, grid, atom, njoy, scratch):
    """Independent verbose TARA ACE deck through THERMR, not the XS adapter."""
    import numpy as np
    from analyzer.backends.njoy_engine import NjoyEngine
    from analyzer.parsers.njoy_parser import NjoyParser
    from endf_parserpy import EndfParserPy
    from processing.backends.njoy_processor import NjoyProcessor
    from processing.core.config import AceGenerationConfig
    from processing.deck_builders.ace_builder import build_ace_deck
    from processing.deck_builders.njoy_modules import build_moder_module, build_stop_card
    from threadpoolctl import threadpool_limits

    config = AceGenerationConfig.from_endf(base_endf_path=str(base),
        tsl_endf_files={str(i): str(p) for i, p in evaluations.items()},
        temperature=temperature, emax=5.0, nbin=16, tol=.001, mti=221,
        expected_component=atom)
    if config.natom != 1:
        raise ValueError("Direct native control must represent one principal atom.")
    deck = build_ace_deck(base_endf_path=str(base), tsl_endf_path=str(next(iter(evaluations.values()))),
        base_za=config.base_za, base_mat=config.base_mat, tsl_mat=config.tsl_mat,
        temp=config.temperature, icoh=config.icoh, natom=config.natom, emax=config.emax,
        suffix=config.suffix, za1=config.za1, za2=config.za2, za3=config.za3,
        elas_mat=config.elas_mat, ielas=config.ielas, nbin=config.nbin, tol=config.tol,
        mti=config.mti, mte=config.mte)
    if deck.count("\nacer\n") != 1:
        raise ValueError("Unexpected native direct-control ACE deck.")
    deck = deck.split("\nacer\n", 1)[0] + "\n" + build_moder_module(-23, 26) + build_stop_card()
    parser = EndfParserPy()
    processor = NjoyProcessor(njoy_exec=str(njoy), temp_dir=str(scratch))
    rows = []
    with threadpool_limits(limits=1):
        for i, path in evaluations.items():
            with processor.execute(deck, input_tapes={"tape20": str(base), "tape70": str(path)}) as run:
                mf3 = parser.parsefile(str(run.tape_path("tape26")), include=[3])
                mf7 = parser.parsefile(str(path), include=[(7, 2)]).get(7, {})
                engine = NjoyEngine(str(base), temperature, 1., np.empty(0), np.empty(0), {7: mf7}, mf3)
                integ = NjoyParser().parse(i, engine, energy_grid=grid, calc_thermodynamics=False,
                    calc_xs_total=True, calc_xs_inelastic=True, calc_xs_elastic=False).integ
                channels = (integ.xs_total, integ.xs_inelastic)
                if any(c is None or not np.array_equal(c.index.to_numpy(), grid) for c in channels):
                    raise ValueError("Direct native control returned unexpected XS coordinates.")
                rows.append(np.stack([c.to_numpy(dtype=np.float64) for c in channels]))
    return np.stack(rows)


def _qualify_native(run, njoy):
    """Replay stored IDs and compare compact summaries to direct native controls."""
    import numpy as np
    import tables
    from NCrystal import ncmat2endf
    from processing.backends.ncrystal_processor import NcrystalProcessor, prepare_ncrystal_vdos
    from dataset_generation.backends.ncmat import _ncmat_text
    from dataset_generation.backends.tara import _spectrum
    from dataset_generation.persistence.reconstruction import read_parameters
    from dataset_generation.persistence.replay import read_sample
    from tara_samples._shared.replay import restore_reference
    from tara_samples._shared.ensemble_cross_sections import read_optional_ensemble_xs

    for material, (atom, neutron, _, _) in CASES.items():
        with tables.open_file(run / "materials" / f"{material}.h5", mode="r") as data:
            meta = json.loads(data.root._v_attrs.metadata_json)
            count = data.root.case_index[-1]["stop_sample_id"] - 1
            stored = read_optional_ensemble_xs(data, meta, accepted_samples=int(count), required=True)
            parameters = read_parameters(data)["ncrystal"]
            reference = restore_reference(data.root.reference,
                original_starts_at_zero=data.root.reference._v_attrs.original_starts_at_zero,
                normalized=meta["auto_normalize_reference"])
            # Replay first and last accepted IDs of EVERY stored case.
            for row in data.root.case_index:
                for i in {int(row["first_sample_id"]), int(row["stop_sample_id"]) - 1}:
                    spectrum = read_sample(data, i)
                    if not np.isfinite(spectrum.density_values).all():
                        raise ValueError(f"Nonfinite replay for {material} sample {i}.")
            for t, (temperature, selected) in enumerate(zip(stored["temperatures_k"],
                                                             stored["selected_sample_ids"], strict=True)):
                evaluations = {}
                with tempfile.TemporaryDirectory(prefix="pe-native-control-", dir=run) as tmp:
                    root = Path(tmp)
                    for i in (0, *map(int, selected)):
                        spectrum = reference if i == 0 else read_sample(data, i)
                        spectrum = _spectrum(spectrum.energy_grid, spectrum.density_values,
                                             spectrum.original_starts_at_zero)
                        grid, density = prepare_ncrystal_vdos(spectrum)
                        source = root / f"{i}.ncmat"
                        source.write_text(_ncmat_text(parameters, grid, density), encoding="utf-8")
                        processor = NcrystalProcessor(base_ncmat_file=str(source),
                            temperature=float(temperature), temp_dir=str(root))
                        prepared, selected_atom, _, _ = processor.prepare_sample_material(i, spectrum, atom_label=atom)
                        output = root / f"native-{i}"
                        output.mkdir()
                        try:
                            if selected_atom != atom:
                                raise ValueError("Incorrect prepared component.")
                            summary = ncmat2endf.ncmat2endf(
                                ncmat_cfg=f"{prepared};temp={float(temperature)!r}K",
                                material_name=f"control_{i}", elastic_mode="mixed",
                                force=True, outdir=str(output), verbosity=0)
                            files = summary["files"]
                            if len(files) != 2 or {f["component"] for f in files} != {"H", "C"}:
                                raise ValueError("Unexpected native polyethylene component set.")
                            selected_path = output / next(f["file"] for f in files if f["component"] == atom)
                            evaluations[i] = selected_path
                        finally:
                            processor.cleanup_analysis_file(prepared)
                    result = _direct_thermr(evaluations, run / "inputs" / neutron,
                        float(temperature), stored["energy_ev"], atom, njoy, root)
                    if result.shape != (len(evaluations), 2, stored["energy_ev"].size):
                        raise ValueError("Unexpected direct native XS shape.")
                    for channel, matrix in (("total", result[:, 0]), ("inelastic", result[:, 1])):
                        rows = matrix[1:]
                        lo, hi = rows.min(axis=0), rows.max(axis=0)
                        mean, std = rows.mean(axis=0), rows.std(axis=0, ddof=0)
                        mean[lo == hi], std[lo == hi] = lo[lo == hi], 0.0
                        for key, values in dict(reference=matrix[0], mean=mean, std=std, min=lo, max=hi).items():
                            np.testing.assert_array_equal(stored[channel][key][t], values)
                print(f"POLYATOMIC_NATIVE_XS=PASS: {material} {temperature:g} K IDs={list(evaluations)}", flush=True)
    print("POLYATOMIC_DIRECT_NATIVE_CONTROLS=PASS: 8 material-temperature cases", flush=True)
