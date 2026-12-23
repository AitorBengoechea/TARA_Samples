"""Private CAT-00d real CLI and local HTTP qualification for selected PE components."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from threading import Thread
from time import monotonic, sleep
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from unittest.mock import patch
from zipfile import ZipFile

from tools.polyatomic_fixture import CASES, SEED, _direct_thermr
from tools.generate_test_fixture import ROOT, FIXTURE_ENV, digest

TEMPERATURE = 293.6


@contextmanager
def _must_fail():
    try:
        yield
    except (ValueError, RuntimeError, FileExistsError):
        return
    raise AssertionError("Unsupported or inconsistent operation unexpectedly succeeded.")


def _local_bundle(material, base, njoy, root, count):
    """Exercise the actual authenticated local GUI backend, not a mock runner."""
    from tara_samples.local.launch import LocalRequests, LocalServer, run_pipeline

    requests = LocalRequests(root / "requests", lambda request, directory, update:
        run_pipeline(request, directory, update, base_endf=base, njoy_exec=str(njoy),
                     n_jobs=1, seed=SEED, material=material), material=material)
    with LocalServer(0, requests) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        def request(path, value=None):
            headers = {"X-TARA-Session": server.token, "Origin": server.origin}
            body = None if value is None else json.dumps(value).encode()
            if body is not None:
                headers["Content-Type"] = "application/json"
            with urlopen(Request(server.origin + path, data=body, headers=headers), timeout=30) as reply:
                return reply.read()
        try:
            page = request("/").decode()
            assert f'<option value="{material}">' in page
            assert '<option value="graphite">' not in page
            assert b"allowedMaterial" in request("/request-backend.mjs")
            value = {"material": material, "temperature_k": TEMPERATURE, "count": count}
            try:
                request("/api/requests", {**value, "material": "graphite"})
            except HTTPError as error:
                assert error.code == 400
            else:
                raise AssertionError("Request escaped the launch-bound material.")
            identifier = json.loads(request("/api/requests", value))["id"]
            endpoint = f"/api/requests/{identifier}"
            deadline = monotonic() + 1800
            while monotonic() < deadline:
                status = json.loads(request(endpoint))
                if status["state"] in ("failed", "succeeded"):
                    break
                sleep(.25)
            else:
                raise TimeoutError("Local native request did not finish.")
            assert status["state"] == "succeeded", status
            assert status["download_available"] and status["summary"]["selected_component"] == CASES[material][0]
            target = root / "local.zip"
            target.write_bytes(request(endpoint + "/download"))
            return target
        finally:
            requests.join()
            server.shutdown()
            thread.join()


def _mf7(path):
    return [line[:66] for line in path.read_text().splitlines() if line[70:72].strip() == "7"]


def _verify_bundle(archive, root, material, atom, base, njoy, plan, source):
    import numpy as np
    import tables
    from processing.core.config import AceGenerationConfig
    from processing.backends.ncrystal_processor import NcrystalProcessor
    from tara_samples import dataset
    from tara_samples.ensemble import Ensemble

    root.mkdir()
    with ZipFile(archive) as bundle:
        bundle.extractall(root)
    manifest = json.loads((root / "manifest.json").read_text())
    records = [manifest["reference"], *manifest["samples"]]
    ids = [0, *plan["sample_ids"]]
    assert [r["sample_id"] for r in records] == ids
    assert manifest["selection"]["plan_sha256"] == plan["selection_plan_sha256"]
    assert manifest["dataset_sha256"] == digest(source)
    assert manifest["selected_component"] == atom and manifest["xs_basis"] == "selected_principal_atom"
    assert manifest["engine"] == "ncrystal" and manifest["ncrystal"]["sample_writer"] == "native"
    assert manifest["ncrystal"]["elastic_mode"] == "mixed"
    assert manifest["ace_validation"]["sample_id"] == ids[1]
    assert manifest["ace_validation"]["base_endf_sha256"] == digest(base)
    assert len(manifest["ace_validation"]["ace_sha256"]) == 64
    evaluations = {i: root / r["file"] for i, r in zip(ids, records, strict=True)}
    for i, r in zip(ids, records, strict=True):
        assert r["selected_component"] == atom and r["encoded_temperature_k"] == TEMPERATURE
        assert r["sha256"] == digest(evaluations[i])
    config = AceGenerationConfig.from_endf(base_endf_path=str(base),
        tsl_endf_files={str(i): str(p) for i, p in evaluations.items()},
        temperature=TEMPERATURE, expected_component=atom)
    assert config.natom == 1
    provenance = manifest["xs_report"]
    assert provenance["selected_component"] == atom and provenance["xs_basis"] == "selected_principal_atom"
    assert provenance["engine"] == "njoy" and provenance["processing_emax_ev"] == 5.0
    assert provenance["principal_atom_count"] == 1
    assert f"barns per selected {atom} principal atom, not a compound average" in (root / "report.html").read_text()
    with tables.open_file(source, mode="r") as data:
        metadata, _ = dataset._dataset_metadata(data, material, TEMPERATURE, "ncrystal")
        reference = dataset._read_reference(data, metadata)
        spectra = [reference, *(s for _, s in dataset._reconstruct(data, metadata, ids[1:], reference=reference))]
    # Replay with no source catalogue or original material available to the reader.
    with patch.dict(os.environ, {FIXTURE_ENV: str(root / "absent-source-catalogue")}):
        ensemble = Ensemble(root / "ensemble.h5")
        for index, spectrum in enumerate(spectra):
            energy, density = ensemble.vdos(index)
            np.testing.assert_array_equal(energy, spectrum.energy_grid)
            np.testing.assert_array_equal(density, spectrum.density_values)
        ncmats = ensemble.export_ncmat(root / "replayed")
        for index, i in enumerate(ids):
            ncmat = ncmats / f"sample_{index}.ncmat"
            assert digest(ncmat) == records[index]["ncmat_sha256"]
            destination = root / f"replay_{index}.endf"
            processor = NcrystalProcessor(base_ncmat_file=str(ncmat), temperature=TEMPERATURE, temp_dir=str(root))
            processor.generate_sab_tape(str(ncmat), TEMPERATURE, f"sample_{i:06d}",
                str(destination), expected_atom_label=atom)
            # MF7 numeric fields must match, irrespective of header descriptions.
            assert _mf7(destination) and _mf7(destination) == _mf7(evaluations[i])
        grid = np.array([1e-5, .0253, .1, 1.0], dtype=np.float64)
        result = ensemble.cross_sections(grid, base_endf=base, njoy_exec=str(njoy), n_jobs=1)
        direct = _direct_thermr(evaluations, base, TEMPERATURE, grid, atom, njoy, root)
        np.testing.assert_array_equal(result.total_barn, direct[:, 0])
        np.testing.assert_array_equal(result.inelastic_barn, direct[:, 1])
        with _must_fail():
            ensemble.cross_sections(grid, backend="ncrystal", n_jobs=1)
        with _must_fail():
            ensemble.export_ncmat(ncmats)
    return manifest


def qualify(run, njoy):
    """Check selected IDs, exact source-free replay, native MF7/XS and local downloads."""
    from tara_samples.export import hosted_endf, pipeline
    from tara_samples.selection.selection_plan import build_statistical_plan

    with tempfile.TemporaryDirectory(prefix="pe-utilization-", dir=run) as tmp:
        root = Path(tmp)
        materials = root / "materials"
        shutil.copytree(run / "materials", materials)
        inputs = root / "inputs"
        inputs.mkdir()
        for _, neutron, _, _ in CASES.values():
            shutil.copyfile(run / "inputs" / neutron, inputs / neutron)
        with patch.dict(os.environ, {FIXTURE_ENV: str(materials)}):
            for material, (atom, neutron, _, _) in CASES.items():
                work = root / material
                work.mkdir()
                base = inputs / neutron
                source = materials / f"{material}.h5"
                count = 2 if atom == "H" else 1
                plan = build_statistical_plan(material, TEMPERATURE, count, SEED, backend="ncrystal", n_jobs=1)
                archive = work / "cli.zip"
                subprocess.run([sys.executable, "-m", "tara_samples.export.generate_sample_endf",
                    material, str(TEMPERATURE), str(count), str(archive), "--seed", str(SEED),
                    "--base-endf", str(base), "--njoy", str(njoy), "--backend", "ncrystal",
                    "--sample-writer", "native", "--elastic-mode", "mixed", "--n-jobs", "1"],
                    cwd=ROOT, check=True)
                first = _verify_bundle(archive, work / "cli", material, atom, base, njoy, plan, source)
                local_archive = _local_bundle(material, base, njoy, work, count)
                second = _verify_bundle(local_archive, work / "local", material, atom, base, njoy, plan, source)
                assert first["selection"] == second["selection"]
                for a, b in zip([first["reference"], *first["samples"]],
                                [second["reference"], *second["samples"]], strict=True):
                    assert a["ncmat_sha256"] == b["ncmat_sha256"]
                    assert _mf7(work / "cli" / a["file"]) == _mf7(work / "local" / b["file"])
                wrong_base = next(inputs / case[1] for case in CASES.values() if case[0] != atom)
                bad = work / "invalid.zip"
                options = dict(seed=SEED, base_endf=base, njoy_exec=str(njoy), n_jobs=1, backend="ncrystal")
                for invalid in ({"base_endf": wrong_base}, {"sample_writer": "one_pass"}, {"elastic_mode": "scaled"},
                                {"backend": "njoy"}):
                    with _must_fail():
                        pipeline.generate_bundle(material, TEMPERATURE, 1, bad, **{**options, **invalid})
                    assert not bad.exists()
                with _must_fail():
                    hosted_endf.select(material, TEMPERATURE, 1, SEED, statistical=True, n_jobs=1)
                before = digest(archive)
                with _must_fail():
                    pipeline.generate_bundle(material, TEMPERATURE, 1, archive, **options)
                assert digest(archive) == before
                print(f"CAT00D_NATIVE_UTILIZATION=PASS: {material}, IDs={plan['sample_ids']}", flush=True)
