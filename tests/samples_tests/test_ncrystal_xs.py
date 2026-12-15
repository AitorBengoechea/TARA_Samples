"""Engine dispatch, model identity, and worker/API contracts without native engines."""
import copy
from contextlib import contextmanager, redirect_stdout
from dataclasses import replace
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tara_samples.export import cross_sections as xs, ensemble_xs, ncrystal_xs, report_xs
from .test_report_xs import _Fixture


class ModelXSContracts(_Fixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.ids = [0, 7, 42]
        self.manifest["material_state"] = "solid"
        self.runtime = {"engine": "ncrystal", "tara_version": "test", "tara_commit": "test",
                        "ncrystal_version": "test-NC"}
        self.njoy_runtime = {**self.manifest["runtime"], "endf_parserpy_version": "test-parser"}
        self.grid = xs.report_energy_grid()
        self.hashes = tuple("%064x" % (i+1) for i in self.ids)
        self.endf_hashes = tuple(report_xs._digest(self.files[i][0]) for i in self.ids)
        self.model = self.result(self.grid)

    def result(self, grid):
        values = np.stack([grid * (j+1) for j in range(len(self.ids))])
        return xs.CrossSections(tuple(self.ids), grid.copy(), values+1., values,
                                293.6, None, 1, 2, None, (), self.runtime.copy(), self.hashes)

    def model_summary(self):
        return report_xs.summarize(self.manifest, self.model, endf_sha256=self.endf_hashes,
                                   njoy_export_runtime=self.njoy_runtime)

    def test_report_prefers_model_and_never_calls_njoy(self):
        with (patch.object(ncrystal_xs, "calculate_report", return_value=self.model) as model,
              patch.object(xs, "calculate_report_cross_sections") as njoy,
              patch("importlib.metadata.version", return_value="test-parser")):
            summary = report_xs.calculate(self.manifest, self.files, self.base, "fake", self.root,
                                          n_jobs=2, source_dataset=self.root / "source.h5")
        model.assert_called_once_with(self.manifest, self.root / "source.h5", n_jobs=2, scratch_parent=self.root)
        njoy.assert_not_called()
        self.assertEqual(summary, self.model_summary())
        self.assertEqual(summary["provenance"]["engine"], "ncrystal")
        self.assertNotIn("processing_emax_ev", summary["provenance"])
        self.assertNotIn("base_endf_sha256", summary["provenance"])
        html = report_xs.render_section(self.manifest, summary)
        self.assertIn("not a calculation from the delivered ENDF files", html)
        self.assertNotIn("native THERMR principal-scatterer", html)

    def test_report_fallback_only_for_unavailable_model(self):
        native = replace(self.model, runtime={**self.njoy_runtime, "engine": "njoy"},
                         base_endf_sha256=report_xs._digest(self.base), endf_sha256=self.endf_hashes,
                         processing_emax_ev=5., ncmat_sha256=())
        with (patch.object(ncrystal_xs, "calculate_report", return_value=None),
              patch.object(xs, "calculate_report_cross_sections", return_value=native) as njoy):
            summary = report_xs.calculate(self.manifest, self.files, self.base, "fake", self.root, n_jobs=-1)
        self.assertEqual(summary["provenance"]["engine"], "njoy")
        self.assertEqual(njoy.call_args.kwargs["n_jobs"], -1)
        with (patch.object(ncrystal_xs, "calculate_report", side_effect=RuntimeError("native failure")),
              patch.object(xs, "calculate_report_cross_sections") as njoy):
            with self.assertRaisesRegex(RuntimeError, "native failure"):
                report_xs.calculate(self.manifest, self.files, self.base, "fake", self.root, n_jobs=2)
        njoy.assert_not_called()

    def test_model_provenance_and_generation_binding(self):
        summary = self.model_summary()
        report_xs.validate(self.manifest, summary, self.files)
        manifest = copy.deepcopy(self.manifest)
        manifest["engine"] = "ncrystal"
        manifest["ncrystal"] = {"ncrystal_version": "test-NC"}
        for record, digest in zip([manifest["reference"], *manifest["samples"]], self.hashes, strict=True):
            record["ncmat_sha256"] = digest
        report_xs.validate(manifest, summary, self.files)
        for edit in (lambda p: p.update(ncmat_set_sha256="0"*64),
                     lambda p: p.update(base_endf_sha256="false processing claim"),
                     lambda p: p["runtime"].update(tara_commit="other"),
                     lambda p: p["njoy_export_runtime"].update(njoy_sha256="other")):
            bad = copy.deepcopy(summary)
            edit(bad["provenance"])
            with self.assertRaises(ValueError):
                report_xs.validate(manifest, bad, self.files)

    def test_portable_model_export_uses_local_indices_and_archived_model_identity(self):
        self.manifest["xs_report"] = self.model_summary()["provenance"]
        self.manifest["xs_endf_set_sha256"] = ensemble_xs.endf_set_digest(self.ids, self.endf_hashes)
        grid = np.array([4.5, .15, .15, 1e-5, 5.])
        result = self.result(grid)
        with (patch.object(ncrystal_xs, "parameters_for", return_value={"atom_label": "C"}),
              patch.object(ncrystal_xs, "available", return_value=True),
              patch.object(ncrystal_xs, "runtime", return_value=self.runtime),
              patch.object(ncrystal_xs, "calculate", return_value=result) as calculate):
            observed = ensemble_xs.calculate_model("h5", {"state": "solid"}, self.manifest, self.ids, grid, n_jobs=2)
            self.assertIs(observed, result)
            self.assertEqual(calculate.call_args.args[3:5], ([0, 1, 2], self.ids))
            self.assertEqual(calculate.call_args.kwargs["n_jobs"], 2)
            calculate.return_value = replace(result, ncmat_sha256=self.hashes[::-1])
            with self.assertRaisesRegex(ValueError, "archived model"):
                ensemble_xs.calculate_model("h5", {"state": "solid"}, self.manifest, self.ids, grid, n_jobs=2)

    def test_ordered_worker_results_and_exact_energy_coordinates(self):
        grid = np.array([.5, .1, .1, 5.])
        params = {"atom_label": "C"}
        def prepare(spectrum, parameters, section, path):
            path.write_text(str(spectrum), encoding="utf-8")
        def schedule(worker, calls, workers, *, stage):
            self.assertEqual(workers, 2)
            tasks = list(calls)
            self.assertEqual([x[0] for x in tasks], self.ids)
            for i, path, digest, temp, atom, coordinates, dedicated in reversed(tasks):
                self.assertEqual(xs._digest(path), digest)
                self.assertTrue(dedicated)
                np.testing.assert_array_equal(coordinates, grid)
                vals = grid + i
                yield i, np.stack((vals+1., vals))
        with (patch.object(ncrystal_xs, "available", return_value=True),
              patch.object(ncrystal_xs, "runtime", return_value=self.runtime),
              patch.object(ncrystal_xs.published, "_read_reference", return_value="reference"),
              patch.object(ncrystal_xs.published, "_reconstruct", return_value=iter(((1, "one"), (2, "two")))) as replay,
              patch.object(ncrystal_xs.ncrystal_mf7, "_template", return_value="section"),
              patch.object(ncrystal_xs.ncrystal_mf7, "_prepare_ncmat", side_effect=prepare),
              patch.object(ncrystal_xs.parallel_tasks, "worker_count", return_value=2) as allocation,
              patch.object(ncrystal_xs.parallel_tasks, "completed_calls", side_effect=schedule)):
            result = ncrystal_xs.calculate("h5", {}, params, [0, 1, 2], self.ids, 293.6, grid,
                                            n_jobs=-1, scratch_parent=self.root)
        allocation.assert_called_once_with(-1, 3)
        self.assertEqual(replay.call_args.args[2], [1, 2])
        np.testing.assert_array_equal(result.inelastic_barn, np.stack([grid+i for i in self.ids]))
        self.assertEqual(result.source_sample_ids, tuple(self.ids))
        self.assertFalse(list(self.root.glob("tara-ncrystal-xs-*")))

    def test_native_worker_only_requests_xs_and_checks_coordinates(self):
        path = self.root / "test.ncmat"
        path.write_text("model", encoding="utf-8")
        grid = np.array([.5, .1, .1, 5.])
        def series(values, index=grid):
            return SimpleNamespace(index=SimpleNamespace(to_numpy=lambda: index),
                                   to_numpy=lambda dtype=None: np.asarray(values, dtype=dtype))
        parser = SimpleNamespace(parse=lambda *a, **k: SimpleNamespace(integ=SimpleNamespace(
            xs_total=series(grid+1), xs_inelastic=series(grid))))
        modules = {"NCrystal": SimpleNamespace(clearCaches=lambda: None, load=lambda cfg: "material"),
                   "processing.backends.ncrystal_processor": SimpleNamespace(NcrystalProcessor=SimpleNamespace(
                       _load_scattering_components=lambda cfg: ("inelas", "coh", "incoh"))),
                   "analyzer.backends.ncrystal_engine": SimpleNamespace(NCrystalEngine=lambda *a, **k: (a, k)),
                   "analyzer.parsers.ncrystal_parser": SimpleNamespace(NCrystalParser=lambda: parser)}
        with patch.dict(sys.modules, modules), patch.object(parser, "parse", wraps=parser.parse) as parse:
            i, rows = ncrystal_xs._worker(7, path, xs._digest(path), 293.6, "C", grid, False)
        self.assertEqual(i, 7)
        self.assertEqual(parse.call_args.args[0], 7)
        self.assertFalse(parse.call_args.kwargs["calc_thermodynamics"])
        self.assertFalse(parse.call_args.kwargs["calc_xs_elastic"])
        np.testing.assert_array_equal(rows, np.stack((grid+1, grid)))

    def test_cli_explicit_model_needs_no_neutron_input(self):
        from tara_samples import ensemble as api
        fake = SimpleNamespace(path=self.root / "ensemble.h5", export_xs=lambda *a, **k: {})
        with (patch.object(api, "Ensemble", return_value=fake), patch.object(fake, "export_xs", wraps=fake.export_xs) as export,
              redirect_stdout(io.StringIO()) as output):
            self.assertEqual(api.main([str(fake.path), "xs", "--backend", "ncrystal", "--n-jobs", "2"]), 0)
        export.assert_called_once_with(self.root, None, backend="ncrystal", base_endf=None, njoy_exec=None, n_jobs=2)
        self.assertIn("XS backend: ncrystal", output.getvalue())


if __name__ == "__main__":
    unittest.main()
