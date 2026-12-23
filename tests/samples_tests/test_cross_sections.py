"""Selected XS API contracts and real generated-fixture native controls."""
from contextlib import ExitStack, contextmanager
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from time import perf_counter
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from tara_samples.execution import performance
from tara_samples.export import cross_sections as xs


class CrossSectionTests(unittest.TestCase):
    def test_explicit_energy_order_and_report_grid(self):
        grid = np.array([3., 1e-5, .1, .1, 5.])
        output = xs._energy_array(grid)
        np.testing.assert_array_equal(output, grid)
        self.assertIsNot(output, grid)
        self.assertEqual(output.dtype, np.float64)
        np.testing.assert_array_equal(xs.report_energy_grid(), np.geomspace(1e-5, 1., 1000))
        xs.report_energy_grid()[0] = 0.
        self.assertEqual(xs.report_energy_grid()[0], 1e-5)

    def test_invalid_energy_arrays(self):
        for value in ([], 1., [[1.]], [0.], [-1.], [np.nan], [np.inf], [5.01], [True],
                      [1 + 2j], ["1"]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                xs._energy_array(value)

    def test_reduced_report_scope(self):
        runtime = {"tara_version": "1.1.17", "tara_commit": xs._GRAPHITE_TARA,
                   "endf_parserpy_version": "0.19.0", "njoy_sha256": xs._GRAPHITE_NJOY}
        args = ("graphite", 293.6, xs._GRAPHITE_BASE, runtime)
        self.assertEqual(xs._report_emax(*args), 1.5)
        for i, replacement in ((0, "water"), (1, 600.), (2, "different")):
            changed = list(args)
            changed[i] = replacement
            self.assertEqual(xs._report_emax(*changed), 5.)
        for key in runtime:
            self.assertEqual(xs._report_emax(*args[:3], {**runtime, key: "other"}), 5.)

    def test_missing_and_invalid_channels(self):
        grid = np.array([.5, .1, .1])
        def data(energy, values):
            return {3: {221: {"xstable": {"E": energy, "xs": values}}}}
        xs._validate_mf3(data([.1, .5, .5, 1.], [1., 2., 3., 4.]), 221, grid)
        for table in ({}, data([.2, 1.], [1., 2.]), data([.1, .4], [1., 2.]),
                      data([.5, .1], [1., 2.]), data([.1, 1.], [1., -2.]),
                      data([.1, 1.], [1., np.nan]), data([.1, 1.], [1.])):
            with self.subTest(table=table), self.assertRaises(ValueError):
                xs._validate_mf3(table, 221, grid)
        with self.assertRaises(ValueError):
            xs._validate_mf3(data([.1, 1.], [1., 2.]), 222, grid)
        xs._validate_rows(np.array([[2., 1., 0.], [1., 1., 0.]]), grid)
        for rows in (np.ones((2, 2)), np.ones((2, 3), dtype=np.float32),
                     np.array([[0., 1., 2.], [1., 1., 1.]]), np.full((2, 3), np.inf)):
            with self.assertRaises(ValueError):
                xs._validate_rows(rows, grid)

    def test_tara_extraction_without_elastic_and_missing_expected_channel(self):
        grid = np.array([.5, .1, .1])
        mf3 = {3: {221: {"xstable": {"E": [.1, 1.], "xs": [1., 2.]}}}}
        def series(values, index=grid):
            return SimpleNamespace(index=SimpleNamespace(to_numpy=lambda: index),
                                   to_numpy=lambda dtype=None: np.asarray(values, dtype=dtype))
        channel = series([2., 1., 1.])
        calls = []
        def parse(sample_id, engine, **kwargs):
            calls.append((sample_id, engine, kwargs))
            return SimpleNamespace(integ=SimpleNamespace(xs_total=channel, xs_inelastic=channel))
        parser = SimpleNamespace(parse=parse)
        modules = {"analyzer.backends.njoy_engine": SimpleNamespace(NjoyEngine=lambda *a: a),
                   "analyzer.parsers.njoy_parser": SimpleNamespace(NjoyParser=lambda: parser)}
        with patch.dict(sys.modules, modules):
            rows = xs._extract_xs(mf3, {}, "base", 293.6, 913, grid, 0)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][0], 913)
            self.assertEqual(calls[0][1][-2], {7: {}})
            self.assertIs(calls[0][2]["energy_grid"], grid)
            self.assertFalse(calls[0][2]["calc_thermodynamics"])
            self.assertFalse(calls[0][2]["calc_xs_elastic"])
            np.testing.assert_array_equal(rows[0], rows[1])
            with self.assertRaisesRegex(ValueError, "MF3 MT222"):
                xs._extract_xs(mf3, {2: {"LTHR": 1}}, "base", 293.6, 913, grid, 222)
            with self.assertRaisesRegex(ValueError, "elastic channel differs"):
                xs._extract_xs(mf3, {}, "base", 293.6, 913, grid, 222)
            channel = series([2., 1., 1.], np.sort(grid))
            with self.assertRaisesRegex(ValueError, "changed incident-energy array"):
                xs._extract_xs(mf3, {}, "base", 293.6, 913, grid, 0)
            channel = None
            with self.assertRaisesRegex(ValueError, "Missing native XS channel"):
                xs._extract_xs(mf3, {}, "base", 293.6, 913, grid, 0)

    def test_exact_deck_adaptation(self):
        deck = ("moder\n70 -75\nmoder\n20 -25\nreconr\nR\nbroadr\nB\n"
                "thermr\n-75 -22 -23 /\n31 625 16 1 2 1 0 1 221 2 /\n293.6\n0.001 5.0\n"
                "acer\nA\nstop\n")
        config = SimpleNamespace(base_za=6000, base_mat=625, tsl_mat=31, temperature=293.6,
                                 icoh=1, natom=1, emax=5., suffix=".01", za1=6000, za2=0, za3=0,
                                 elas_mat=222, ielas=0, nbin=16, tol=.001, mti=221, mte=222)
        modules = {"processing.deck_builders.ace_builder": SimpleNamespace(build_ace_deck=lambda **kw: deck),
                   "processing.deck_builders.njoy_modules": SimpleNamespace(
                       build_moder_module=lambda a, b: f"moder\n{a} {b}\n", build_stop_card=lambda: "stop\n")}
        with patch.dict(sys.modules, modules):
            ref = xs._analysis_deck(config, "base", "sample", quiet=False)
            expected = deck.split("\nacer\n")[0] + "\nmoder\n-23 26\nstop\n"
            self.assertEqual(ref, expected)
            self.assertEqual(xs._analysis_deck(config, "base", "sample"),
                             expected.replace("221 2 /", "221 0 /"))
            modules["processing.deck_builders.ace_builder"].build_ace_deck = lambda **kw: deck.replace("221 2 /", "221 1 /")
            with self.assertRaisesRegex(ValueError, "THERMR control"):
                xs._analysis_deck(config, "base", "sample")

    @contextmanager
    def _controlled_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base, executable, a, b = [root / name for name in ("base", "njoy", "a", "b")]
            for path in (base, executable, a, b):
                path.write_bytes(path.name.encode())
            files = {913: a, 0: b}
            config = SimpleNamespace(mte=222, natom=1)
            modules = {"processing.backends.njoy_executable": SimpleNamespace(resolve_njoy_executable=lambda p: executable),
                       "processing.core.config": SimpleNamespace(AceGenerationConfig=SimpleNamespace(from_endf=lambda **kw: config)),
                       "processing.validators.tsl_temperature": SimpleNamespace(validate_tsl_temperature=lambda *a, **k: None)}
            with (patch.dict(sys.modules, modules), patch.object(xs, "_runtime", return_value={"njoy_sha256": "test"}),
                  patch.object(xs, "_analysis_deck", return_value="deck")):
                yield files, base, executable

    def test_native_solid_component_is_bound_before_processing(self):
        for atom in ("H", "C"):
            with self._controlled_inputs() as (files, base, executable):
                config = SimpleNamespace(natom=1, mte=222)
                factory = sys.modules["processing.core.config"].AceGenerationConfig
                with (patch.object(factory, "from_endf", return_value=config) as pairing,
                      patch.object(xs, "_worker", side_effect=lambda i, *args: (i, np.ones((2, 1))))):
                    result = xs.calculate_cross_sections(files, base, 293.6, [.1],
                        njoy_exec=executable, n_jobs=1, expected_component=atom)
                    self.assertEqual(result.principal_atom_count, 1)
                    self.assertEqual(pairing.call_args.kwargs["expected_component"], atom)
                    self.assertEqual(pairing.call_args.kwargs["emax"], 5.)
                    config.natom = 2
                    with self.assertRaisesRegex(ValueError, "one principal atom"):
                        xs.calculate_cross_sections(files, base, 293.6, [.1],
                            njoy_exec=executable, n_jobs=1, expected_component=atom)

    def test_invalid_input_id_mapping(self):
        with self._controlled_inputs() as (files, base, executable):
            for mapping in ({}, {-1: base}, {True: base}, {0: base, 1: base},
                            {i: base for i in range(1, 1002)}):
                with self.subTest(mapping_size=len(mapping)), self.assertRaises(ValueError):
                    xs._inputs(mapping)
            with self.assertRaisesRegex(ValueError, "distinct"):
                xs.calculate_cross_sections({0: base}, base, 293.6, [.1], njoy_exec=executable, n_jobs=1)

    def test_order_and_arbitrary_energy_serial_dispatch(self):
        workspaces = []
        def worker(sample_id, path, base, temperature, deck, mte, executable, scratch, grid, dedicated):
            workspaces.append(scratch)
            self.assertTrue(scratch.is_dir())
            self.assertFalse(dedicated)
            return sample_id, np.stack((grid + sample_id + 1, grid + sample_id))
        with self._controlled_inputs() as (files, base, executable), patch.object(xs, "_worker", worker):
            grid = np.array([4., .1, .1, 1e-5])
            result = xs.calculate_cross_sections(files, base, 293.6, grid, njoy_exec=executable, n_jobs=1)
            self.assertEqual(result.source_sample_ids, (913, 0))
            self.assertEqual(result.processing_emax_ev, 5.)
            self.assertEqual(result.workers, 1)
            np.testing.assert_array_equal(result.energy_ev, grid)
            np.testing.assert_array_equal(result.total_barn, np.stack((grid + 914, grid + 1)))
            np.testing.assert_array_equal(result.inelastic_barn, np.stack((grid + 913, grid)))
            self.assertEqual(result.endf_sha256, tuple(xs._digest(p) for p in files.values()))
        self.assertTrue(workspaces and all(not p.exists() for p in workspaces))

    def test_out_of_order_results_and_report_default(self):
        def reversed_calls(worker, calls, workers, *, stage):
            self.assertEqual(stage, "xs_native_task")
            for call in reversed(list(calls)):
                self.assertTrue(call[-1])
                yield call[0], np.full((2, call[-2].size), float(call[0]))
        with (self._controlled_inputs() as (files, base, executable),
              patch.object(xs.parallel_tasks, "worker_count", return_value=2),
              patch.object(xs.parallel_tasks, "completed_calls", reversed_calls)):
            result = xs.calculate_report_cross_sections(files, base, 293.6, material="graphite",
                                                         njoy_exec=executable, n_jobs=2)
            self.assertEqual(result.source_sample_ids, (913, 0))
            self.assertEqual(result.processing_emax_ev, 5.)  # Different runtime and source.
            np.testing.assert_array_equal(result.energy_ev, xs.report_energy_grid())
            np.testing.assert_array_equal(result.total_barn[:, 0], [913., 0.])

    def test_failure_cleanup_and_changed_inputs(self):
        workspaces = []
        def failure(*args):
            workspaces.append(args[7])
            raise RuntimeError("native processing failed")
        with self._controlled_inputs() as (files, base, executable), patch.object(xs, "_worker", failure):
            with self.assertRaisesRegex(RuntimeError, "native processing failed"):
                xs.calculate_cross_sections(files, base, 293.6, [.1], njoy_exec=executable, n_jobs=1)
        self.assertTrue(workspaces and all(not p.exists() for p in workspaces))
        def changed(sample_id, path, *args):
            path.write_bytes(b"changed")
            return sample_id, np.ones((2, 1))
        with self._controlled_inputs() as (files, base, executable), patch.object(xs, "_worker", changed):
            with self.assertRaisesRegex(ValueError, "input or runtime changed"):
                xs.calculate_cross_sections(files, base, 293.6, [.1], njoy_exec=executable, n_jobs=1)

    def test_missing_duplicate_unexpected_results(self):
        for emitted, message in (([], "Missing"), ([913, 913], "duplicate"), ([3], "Unexpected")):
            def calls(*a, **k):
                for i in emitted:
                    yield i, np.ones((2, 1))
            with (self._controlled_inputs() as (files, base, executable),
                  patch.object(xs.parallel_tasks, "completed_calls", calls),
                  self.assertRaisesRegex(ValueError, message)):
                xs.calculate_cross_sections(files, base, 293.6, [.1], njoy_exec=executable, n_jobs=1)


@unittest.skipUnless(os.environ.get("TARA_SAMPLES_TEST_MATERIALS"), "Generated native fixture required")
class NativeCrossSectionTests(unittest.TestCase):
    def _reference(self, files, base, executable, grid, scratch):
        """Independent 5 eV original verbose deck + all-MF3 parser control."""
        from analyzer.backends.njoy_engine import NjoyEngine
        from analyzer.parsers.njoy_parser import NjoyParser
        from endf_parserpy import EndfParserPy
        from processing.backends.njoy_processor import NjoyProcessor
        from processing.core.config import AceGenerationConfig
        from processing.deck_builders.ace_builder import build_ace_deck
        from processing.deck_builders.njoy_modules import build_moder_module, build_stop_card

        config = AceGenerationConfig.from_endf(
            base_endf_path=str(base), tsl_endf_files={str(i): str(p) for i, p in files.items()},
            temperature=293.6, emax=5., nbin=16, tol=.001, mti=221)
        deck = build_ace_deck(
            base_endf_path=str(base), tsl_endf_path=str(next(iter(files.values()))),
            base_za=config.base_za, base_mat=config.base_mat, tsl_mat=config.tsl_mat,
            temp=config.temperature, icoh=config.icoh, natom=config.natom, emax=config.emax,
            suffix=config.suffix, za1=config.za1, za2=config.za2, za3=config.za3,
            elas_mat=config.elas_mat, ielas=config.ielas, nbin=config.nbin, tol=config.tol,
            mti=config.mti, mte=config.mte)
        self.assertEqual(deck.count("\nacer\n"), 1)
        deck = deck.split("\nacer\n", 1)[0] + "\n" + build_moder_module(-23, 26) + build_stop_card()
        parser = EndfParserPy()
        processor = NjoyProcessor(njoy_exec=str(executable), temp_dir=str(scratch))
        result = []
        for sample_id, path in files.items():
            with processor.execute(deck, input_tapes={"tape20": str(base), "tape70": str(path)}) as run:
                mf3 = parser.parsefile(str(run.tape_path("tape26")), include=[3])
                mf7 = parser.parsefile(str(path), include=[(7, 2)]).get(7, {})
                engine = NjoyEngine(str(base), 293.6, 1., np.empty(0), np.empty(0), {7: mf7}, mf3)
                integ = NjoyParser().parse(sample_id, engine, energy_grid=grid, calc_thermodynamics=False,
                                           calc_xs_total=True, calc_xs_inelastic=True, calc_xs_elastic=False).integ
                self.assertTrue(np.array_equal(integ.xs_total.index.to_numpy(), grid))
                self.assertTrue(np.array_equal(integ.xs_inelastic.index.to_numpy(), grid))
                result.append(np.stack((integ.xs_total.to_numpy(), integ.xs_inelastic.to_numpy())))
        return np.stack(result)

    def _timed(self, backend, label, n_jobs, call):
        receipt = performance.Report(workers=n_jobs, request={"backend": backend, "test": label})
        with receipt.capture():
            result = call()
        receipt.workers = result.workers
        output = io.StringIO()
        receipt.write(output)
        print("XS_NATIVE_TIMING=" + json.dumps(json.loads(output.getvalue()), sort_keys=True), flush=True)
        return result

    def test_native_njoy_and_parallel_parity(self):
        """Qualify the NJOY-generated bundle and both XS paths."""
        self._check_native_xs(("njoy",))

    def test_native_ncrystal_and_parallel_parity(self):
        """Qualify the NCrystal-generated bundle and both XS paths."""
        self._check_native_xs(("ncrystal",))

    def _check_native_xs(self, backends):
        """Apply the original independent controls to each requested backend."""
        from tara_samples import Ensemble, dataset
        from tara_samples.export import ensemble_xs, neutron_input, pipeline, report_xs
        from dataclasses import replace
        import NCrystal as NC
        from processing.backends.ncrystal_processor import NcrystalProcessor
        import csv
        import tables

        source = dataset._dataset_path("graphite")
        self.assertEqual(source, Path(os.environ["TARA_SAMPLES_TEST_MATERIALS"]) / "graphite.h5")
        source_hash = xs._digest(source)
        executable = Path(os.environ["TARA_NJOY_EXEC"]).resolve(strict=True)
        with tables.open_file(source, "r") as data:
            metadata = json.loads(data.root._v_attrs.metadata_json)
        report_grid = xs.report_energy_grid()
        custom = np.concatenate((report_grid, [4.5, .15, 2.3, .15, 1e-5, 5.]))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with neutron_input.resolve(metadata, parent=root) as resolved:
                base = resolved.path
                for backend in backends:
                    scratch = root / backend
                    scratch.mkdir()
                    bundle = scratch / "request.zip"
                    pipeline.generate_bundle("graphite", 293.6, 2, bundle, seed=42, base_endf=base,
                                             njoy_exec=str(executable), backend=backend, n_jobs=1,
                                             sample_writer="one_pass" if backend == "ncrystal" else "native",
                                             statistical=False)
                    files = {}
                    extracted = scratch / "extracted"
                    (extracted / "samples").mkdir(parents=True)
                    with ZipFile(bundle) as archive:
                        manifest = json.loads(archive.read("manifest.json"))
                        for member in ("ensemble.h5", "manifest.json", "export_ensemble"):
                            (extracted / member).write_bytes(archive.read(member))
                        html = archive.read("report.html").decode("utf-8")
                        self.assertNotIn("report-xs.json", archive.namelist())
                        self.assertEqual(manifest["dataset_sha256"], source_hash)
                        self.assertEqual(manifest["ace_validation"]["base_endf_sha256"], xs._digest(base))
                        records = [manifest["reference"], *manifest["samples"]]
                        self.assertEqual([r["sample_id"] for r in records], [0, 205, 913])
                        for index, record in enumerate(records):
                            name = f"samples/sample_{index}.endf"
                            self.assertEqual(record["file"], name)
                            path = extracted / name
                            path.write_bytes(archive.read(name))
                            if backend == "ncrystal":
                                self.assertEqual(xs._digest(path), record["sha256"])
                            files[record["sample_id"]] = path
                    start = perf_counter()
                    control = self._reference(files, base, executable, custom, scratch)
                    print(f"XS_ORIGINAL_REFERENCE_SECONDS backend={backend} seconds={perf_counter()-start:.9f}", flush=True)
                    self.assertEqual(manifest["xs_endf_set_sha256"], ensemble_xs.endf_set_digest(
                        list(files), [xs._digest(path) for path in files.values()]))
                    ensemble = Ensemble(extracted / "ensemble.h5")

                    def export_explicit():
                        # Record the actual API result while exporting; no duplicate native run.
                        captured = []
                        calculate = ensemble.cross_sections
                        def record(*args, **kwargs):
                            result = calculate(*args, **kwargs)
                            captured.append(result)
                            return result
                        with patch.object(ensemble, "cross_sections", side_effect=record):
                            outputs = ensemble.export_xs(extracted, custom, base_endf=base,
                                                         njoy_exec=executable, n_jobs=2)
                        self.assertEqual(len(captured), 1)
                        result = captured[0]
                        for name, matrix in (("xs_total", result.total_barn),
                                             ("xs_inelastic", result.inelastic_barn)):
                            with outputs[name].open(newline="", encoding="utf-8") as stream:
                                rows = list(csv.reader(stream))
                            self.assertEqual(rows[0], ["energy_ev", "sample_0", "sample_1", "sample_2"])
                            actual = np.array([[float(v) for v in row] for row in rows[1:]], dtype=np.float64)
                            self.assertEqual(actual[:, 0].tobytes(), custom.tobytes())
                            self.assertEqual(actual[:, 1:].T.tobytes(), matrix.tobytes())
                        self.assertIn("bash export_ensemble xs --backend njoy --base-endf", html)
                        self.assertFalse(list(extracted.glob(".tara-export-*")))
                        print(f"XS_CSV_NATIVE_PARITY={backend} PASS", flush=True)
                        return result

                    explicit = self._timed(backend, "explicit_export_parallel", 2, export_explicit)
                    self.assertEqual(explicit.processing_emax_ev, 5.)
                    self.assertEqual(explicit.source_sample_ids, tuple(files))
                    self.assertEqual(explicit.workers, 2)
                    np.testing.assert_array_equal(explicit.energy_ev, custom)
                    self.assertEqual(explicit.total_barn.tobytes(), control[:, 0].tobytes())
                    self.assertEqual(explicit.inelastic_barn.tobytes(), control[:, 1].tobytes())
                    serial = self._timed(backend, "report_serial", 1, lambda: xs.calculate_report_cross_sections(
                        files, base, 293.6, material="graphite", njoy_exec=executable, n_jobs=1))
                    parallel = self._timed(backend, "report_parallel", 2, lambda: xs.calculate_report_cross_sections(
                        files, base, 293.6, material="graphite", njoy_exec=executable, n_jobs=2))
                    self.assertEqual(serial.workers, 1)
                    self.assertEqual(parallel.workers, 2)
                    self.assertEqual(serial.processing_emax_ev, parallel.processing_emax_ev)
                    self.assertEqual(serial.processing_emax_ev, xs._report_emax(
                        "graphite", 293.6, serial.base_endf_sha256, serial.runtime))
                    self.assertEqual(serial.source_sample_ids, tuple(files))
                    self.assertEqual(parallel.source_sample_ids, serial.source_sample_ids)
                    for result in (serial, parallel):
                        self.assertEqual(result.endf_sha256, tuple(xs._digest(p) for p in files.values()))
                        np.testing.assert_array_equal(result.energy_ev, report_grid)
                        for a, b in ((result.total_barn, control[:, 0, :report_grid.size]),
                                     (result.inelastic_barn, control[:, 1, :report_grid.size])):
                            self.assertEqual(a.dtype, b.dtype)
                            self.assertEqual(a.tobytes(), b.tobytes())
                    # The automatic report is a direct model indicator for BOTH
                    # MF7 generation backends. Retain the independent NJOY controls above.
                    self.assertEqual(manifest["xs_report"]["engine"], "ncrystal")
                    model_dir = extracted / "model-xs"
                    model_dir.mkdir()
                    models = ensemble.export_ncmat(extracted / "model-inputs")
                    reference_rows = []
                    for index in range(len(files)):
                        NC.clearCaches()
                        cfg = f"{models / f'sample_{index}.ncmat'};temp=293.6K"
                        mat = NC.load(cfg)
                        inelastic, _, _ = NcrystalProcessor._load_scattering_components(cfg)
                        reference_rows.append(np.stack((mat.scatter.xsect(custom), inelastic.xsect(custom))))
                    model_control = np.stack(reference_rows)
                    model_serial = ensemble.cross_sections(custom, backend="ncrystal", n_jobs=1)
                    captured = []
                    calculate = ensemble.cross_sections
                    def record_model(*args, **kwargs):
                        result = calculate(*args, **kwargs)
                        captured.append(result)
                        return result
                    with patch.object(ensemble, "cross_sections", side_effect=record_model):
                        outputs = ensemble.export_xs(model_dir, custom, backend="ncrystal", n_jobs=2)
                    self.assertEqual(len(captured), 1)
                    model_parallel = captured[0]
                    self.assertEqual(model_serial.workers, 1)
                    self.assertEqual(model_parallel.workers, 2)
                    for model in (model_serial, model_parallel):
                        self.assertEqual(model.runtime["engine"], "ncrystal")
                        self.assertEqual(model.source_sample_ids, tuple(files))
                        np.testing.assert_array_equal(model.energy_ev, custom)
                        self.assertEqual(model.total_barn.tobytes(), model_control[:, 0].tobytes())
                        self.assertEqual(model.inelastic_barn.tobytes(), model_control[:, 1].tobytes())
                        self.assertEqual(model.ncmat_sha256, tuple(xs._digest(models / f"sample_{i}.ncmat")
                                                                  for i in range(len(files))))
                    for name, matrix in (("xs_total", model_parallel.total_barn),
                                         ("xs_inelastic", model_parallel.inelastic_barn)):
                        with outputs[name].open(newline="", encoding="utf-8") as stream:
                            rows = list(csv.reader(stream))
                        self.assertEqual(rows[0], ["energy_ev", "sample_0", "sample_1", "sample_2"])
                        values = np.asarray([[float(v) for v in row] for row in rows[1:]], dtype=np.float64)
                        self.assertEqual(values[:, 0].tobytes(), custom.tobytes())
                        self.assertEqual(values[:, 1:].T.tobytes(), matrix.tobytes())
                    model_report = replace(model_serial, energy_ev=report_grid,
                        total_barn=model_serial.total_barn[:, :report_grid.size],
                        inelastic_barn=model_serial.inelastic_barn[:, :report_grid.size])
                    summary = report_xs.summarize(manifest, model_report,
                        endf_sha256=serial.endf_sha256,
                        njoy_export_runtime=manifest["xs_report"]["njoy_export_runtime"])
                    self.assertEqual(manifest["xs_report"], summary["provenance"])
                    self.assertIn(report_xs.render_section(manifest, summary), html)
                    self.assertIn("not a calculation from the delivered ENDF files", html)
                    self.assertIn("bash export_ensemble xs --backend ncrystal", html)
                    print(f"XS_NCRYSTAL_NATIVE_MODEL_PARITY={backend} PASS", flush=True)
                    self.assertNotIn("data-mode=", html)
                    self.assertNotIn("curves-layer", html)
                    print("XS_NATIVE_PARITY=" + json.dumps({"backend": backend, "source_sample_ids": list(files),
                          "report_emax_ev": serial.processing_emax_ev, "explicit_emax_ev": explicit.processing_emax_ev,
                          "serial_workers": serial.workers, "parallel_workers": parallel.workers,
                          "base_endf_sha256": serial.base_endf_sha256, "endf_sha256": serial.endf_sha256,
                          "runtime": serial.runtime, "exact": True}, sort_keys=True), flush=True)
        self.assertEqual(xs._digest(source), source_hash)


if __name__ == "__main__":
    unittest.main()
