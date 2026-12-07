"""Reference-only thermodynamics persistence, source mass and acceptance tests."""
import importlib.util
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import tables
from scipy.constants import physical_constants

from dataset_generation.persistence import reference_thermodynamics as rt
from dataset_generation.analysis import physical_thermodynamics as adapter
from tests.generator_tests.fixtures.thermodynamics import fixture, mock_physics, result_fixture


def settings(fmt="ncmat", state="solid"):
    return SimpleNamespace(reference_format=fmt, material_state=state, atom_label="C")




class ReferenceThermodynamicsTests(unittest.TestCase):
    def test_leapr_mass_uses_only_principal_awr(self):
        reconstruction = {"njoy": {"principal_scatterer": {"awr": 11.9},
                                  "secondary_scatterer": {"aws": 1.}},
                          "ncrystal": {"mass": 99.}}
        from dataset_generation.analysis import reference_calculation
        with patch.object(reference_calculation, "_ncmat_mass") as nc:
            mass, source = rt.resolve_reference_mass(settings("leapr"), b"unused", reconstruction)
        nc.assert_not_called()
        self.assertEqual(mass, 11.9 * physical_constants["neutron mass in u"][0])
        self.assertEqual(source, "leapr_principal_scatterer_awr")

    def test_ncmat_mass_uses_selected_atom_native_data(self):
        def atom(label, mass):
            return SimpleNamespace(atomData=SimpleNamespace(displayLabel=lambda: label,
                                                           averageMassAMU=lambda: mass))
        nc = Mock()
        nc.directLoad.return_value = SimpleNamespace(info=SimpleNamespace(dyninfos=[atom("O", 16.), atom("C", 13.)]))
        with patch.dict(sys.modules, {"NCrystal": nc}):
            mass, source = rt.resolve_reference_mass(settings(), b"NCMAT v4\n", {"njoy": {"principal_scatterer": {"awr": 1.}}})
            nc.directLoad.assert_called_once_with("NCMAT v4\n", dtype="ncmat", doInfo=True,
                                                 doScatter=False, doAbsorption=False)
            self.assertEqual((mass, source), (13., "ncmat_resolved_atomdata"))
            nc.directLoad.return_value.info.dyninfos = [atom("O", 16.)]
            with self.assertRaisesRegex(ValueError, "exactly one"):
                rt.resolve_reference_mass(settings(), b"NCMAT v4\n", {})
            nc.directLoad.return_value.info.dyninfos = [atom("C", 12.), atom("C", 13.)]
            with self.assertRaisesRegex(ValueError, "exactly one"):
                rt.resolve_reference_mass(settings(), b"NCMAT v4\n", {})
            nc.directLoad.return_value.info.dyninfos = [atom("C", float("nan"))]
            with self.assertRaisesRegex(ValueError, "finite positive"):
                rt.resolve_reference_mass(settings(), b"NCMAT v4\n", {})

    def test_calculates_once_from_unchanged_reference_and_skips_liquids(self):
        e, d = fixture()
        ref = SimpleNamespace(energy_grid=e, density_values=d)
        expected = result_fixture()
        from dataset_generation.analysis import reference_calculation
        with patch.object(reference_calculation, "resolve_reference_mass", return_value=(12.011, "ncmat_resolved_atomdata")) as mass, \
             patch.object(reference_calculation, "characterize_reference", return_value=expected) as calculate:
            self.assertIsNone(rt.calculate_reference(settings(state="liquid"), ref, b"", {}))
            mass.assert_not_called()
            calculate.assert_not_called()
            result = rt.calculate_reference(settings(), ref, b"", {})
            mass.assert_called_once()
            calculate.assert_called_once()
            self.assertIs(calculate.call_args.args[0], e)
            self.assertIs(calculate.call_args.args[1], d)
            self.assertEqual(calculate.call_args.kwargs, {"mass_amu": 12.011, "atom_label": "C"})
            self.assertEqual(result, expected)

    def test_hdf5_round_trip_and_validation_report(self):
        result = result_fixture()
        energy, density = fixture()
        meta = {"state": "solid", "atom_label": "C", "reference_format": "ncmat",
                "has_reference_thermodynamics": True}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "graphite.h5"
            with tables.open_file(path, "w") as h:
                ref = h.create_group("/", "reference")
                h.create_array(ref, "energy_ev", energy)
                h.create_array(ref, "density_per_ev", density)
                rt.write_reference_thermodynamics(h, result)
            with tables.open_file(path, "r") as h:
                self.assertEqual(set(h.root._v_children), {"reference"})
                self.assertEqual(set(h.root.reference._v_children), {"energy_ev", "density_per_ev", "thermodynamics"})
                group = h.root.reference.thermodynamics
                self.assertEqual(group.temperature_independent.moment_minus_2.shape, ())
                self.assertEqual(group.temperature_dependent.cv.shape, (4,))
                self.assertEqual(group.temperature_dependent.cv._v_attrs.unit, "J/(mol*K)")
                np.testing.assert_array_equal(h.root.reference.energy_ev[:], energy)
                np.testing.assert_array_equal(h.root.reference.density_per_ev[:], density)
                self.assertEqual(rt.read_reference_thermodynamics(h), result)
                lines = []
                rt.validate_stored_reference(h, meta, lines.append)
                self.assertEqual(len(lines), 31)
                self.assertIn("PASSED", lines[0])
                self.assertTrue(any("cv @ 1200 K" in line for line in lines))
                legacy_meta = {key: value for key, value in meta.items()
                               if key != "has_reference_thermodynamics"}
                rt.validate_stored_reference(h, legacy_meta, lambda _: None)
                with self.assertRaisesRegex(ValueError, "does not match"):
                    rt.validate_stored_reference(h, dict(meta, atom_label="O"), lines.append)
            with tables.open_file(path, "a") as h:
                h.root.reference.thermodynamics.temperature_dependent.cv._v_attrs.unit = "incorrect"
                with self.assertRaisesRegex(ValueError, "Invalid reference thermodynamics dataset"):
                    rt.validate_stored_reference(h, meta, lambda _: None)
                h.remove_node("/reference/thermodynamics", recursive=True)
                with self.assertRaisesRegex(ValueError, "Missing required"):
                    rt.validate_stored_reference(h, meta, lambda _: None)
                rt.validate_stored_reference(h, {}, lambda _: None)  # Legacy schema 6.

    def test_existing_manifest_reader_and_acceptance_require_new_group(self):
        import json
        from dataset_generation.persistence.manifest import _dataset_summary
        from dataset_generation.acceptance.scientific import validate_all
        from dataset_generation.backends import tara as tara_backend
        from tests.generator_tests.fixtures.compact import make_file, fake_expected, fake_spectrum, fake_endf

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "graphite.h5"
            reports = root / "reports"
            make_file(path, ("ncrystal",))
            legacy_summary = _dataset_summary(path, "graphite")
            with tables.open_file(path, "a") as h:
                rt.write_reference_thermodynamics(h, result_fixture())
                metadata = json.loads(h.root._v_attrs.metadata_json)
                metadata["has_reference_thermodynamics"] = True
                h.root._v_attrs.metadata_json = json.dumps(metadata)
            self.assertEqual(_dataset_summary(path, "graphite"), legacy_summary)
            with patch("dataset_generation.acceptance.scientific._sample", side_effect=fake_spectrum), \
                 patch.object(tara_backend, "generate_endf", side_effect=lambda **kw: fake_endf(kw["workdir"])) as engine:
                validate_all(root, ["graphite"], 12, fake_expected("graphite"), report_dir=reports)
                self.assertEqual(engine.call_count, 2)
                report = reports / "graphite.txt"
                self.assertIn("Reference thermodynamics PASSED", report.read_text())
                for corrupt in ("unit", "missing"):
                    with self.subTest(corrupt=corrupt):
                        with tables.open_file(path, "a") as h:
                            if corrupt == "unit":
                                h.root.reference.thermodynamics.temperature_dependent.cv._v_attrs.unit = "wrong"
                            else:
                                h.remove_node("/reference/thermodynamics", recursive=True)
                        engine.reset_mock()
                        with self.assertRaisesRegex(RuntimeError, "acceptance failed"):
                            validate_all(root, ["graphite"], 12, fake_expected("graphite"), report_dir=reports)
                        engine.assert_not_called()
                        self.assertIn("Overall acceptance: FAILED", report.read_text())

    @unittest.skipIf(importlib.util.find_spec("NCrystal") is None, "NCrystal is not installed")
    @unittest.skipUnless(
        (Path(__file__).resolve().parents[3] / "source_materials/graphite/tsl_graphite.ncmat").is_file(),
        "Local graphite NCMAT fixture is not installed",
    )
    def test_native_ncmat_mass_from_graphite_and_atomdb_override(self):
        path = Path(__file__).resolve().parents[3] / "source_materials/graphite/tsl_graphite.ncmat"
        text = path.read_text(encoding="utf-8")
        # The supplied graphite fixture has no ATOMDB section; use a native
        # resolved isotope mass override to distinguish it from a lookup by Z.
        mass, _ = rt.resolve_reference_mass(settings(), text.encode(), {})
        self.assertGreater(mass, 11.)
        self.assertLess(mass, 13.)
        if "@ATOMDB" in text:
            self.skipTest("Graphite fixture already contains an ATOMDB section")
        override = text.rstrip() + "\n@ATOMDB\n  C 13.123u 6.65fm 0.001b 0.0035b\n"
        custom_mass, _ = rt.resolve_reference_mass(settings(), override.encode(), {})
        self.assertAlmostEqual(custom_mass, 13.123, places=10)
