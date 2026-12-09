"""Source-independent reconstruction tests using the real TARA readers.

These tests exercise format reconstruction, not NJOY/NCrystal calculations.
The small input fixtures are synthetic and are not evaluated nuclear data.
"""

import json
import sys
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import tables

from dataset_generation.backends import tara as backend
from dataset_generation.persistence.reconstruction import read_parameters, write_parameters

try:
    from input_output.leapr.core import LeaprFile
    from input_output.ncrystal.core import NCrystalFile
    from core.data.input_pdos import PhononSpectra
except ModuleNotFoundError:
    LeaprFile = NCrystalFile = PhononSpectra = None


LEAPR = """leapr
24
'format test'/
1 2 100/
31 132/
11.898 4.73918 1 1 0 0/
0/
3 3 1/
0.01 0.1 1/
0 0.1 1/
293.6/
0.01 5/
0 1 4 2 0/
0 0 1/
0/
stop
"""
NCMAT = """NCMAT v7
# NCRYSTALMATCFG[lcaxis=0,0,1]
@CELL
  lengths 2.464 !! 6.711
  angles 90 90 120
@SPACEGROUP
  194
@ATOMPOSITIONS
  C 0 0 1/4
  C 0 0 3/4
  C 1/3 2/3 1/4
  C 2/3 1/3 3/4
@DYNINFO
  element C
  fraction 1
  type vdos
  vdos_egrid 0.01 0.04
  vdos_density 1 4 2 0
"""


@unittest.skipIf(LeaprFile is None, "TARA input/output modules are not installed")
class TaraBackendTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.leapr = self.root / "original.leapr"
        self.ncmat = self.root / "original.ncmat"
        self.leapr.write_text(LEAPR, encoding="utf-8")
        self.ncmat.write_text(NCMAT, encoding="utf-8")
        self.settings = SimpleNamespace(material_state="solid", atom_label="C",
                                        temperature_k=None, reference_temperature_k=None, reference_format="ncmat",
                                        secondary_label=None)

    def test_validate_reference_loaded_from_both_native_formats(self):
        from dataset_generation.create_dataset import _load_validated_reference
        from dataset_generation.acceptance.scientific import validate_reference

        self.settings.auto_normalize = True
        for fmt, engine, path in (("leapr", "njoy", self.leapr),
                                  ("ncmat", "ncrystal", self.ncmat)):
            with self.subTest(format=fmt):
                self.settings.reference_format = fmt
                self.settings.engine = engine
                original = path.read_bytes()
                reference, label, sampling_temperature = _load_validated_reference(self.settings, path)
                self.assertAlmostEqual(validate_reference(reference.energy_grid, reference.density_values), 1.)
                self.assertIsNone(sampling_temperature)
                self.assertEqual(label, 293.6 if fmt == "leapr" else None)
                self.assertEqual(path.read_bytes(), original)

    def test_native_endf_temperature_reader(self):
        """Read a synthetic first beta table with TARA's actual MF7/MT4 reader."""
        target = self.root / "temperature.endf"
        records = [
            ("6.012000+3", "1.189800+1", 0, 0, 0, 0),  # HEAD
            (0, 0, 0, 0, 6, 0),  # B LIST header
            (0, 0, 0, 0, 0, 0),  # B payload
            (0, 0, 0, 0, 1, 1),  # beta TAB2 header
            (1, 2, 0, 0, 0, 0),  # interpolation
            ("2.936000+2", 0, 0, 0, 1, 2),  # first beta TAB1
            (2, 2, 0, 0, 0, 0),  # interpolation
            (0, 0, 1, 1, 0, 0),  # alpha/value payload
        ]
        target.write_text("".join("".join(f"{field:>11}" for field in record)
                                  + f"{125:4d}{7:2d}{4:3d}{i:5d}\n"
                                  for i, record in enumerate(records, 1)), encoding="ascii")
        backend._validate_endf_temperature(target, 293.6)
        with self.assertRaisesRegex(ValueError, "temperature mismatch"):
            backend._validate_endf_temperature(target, 300.0)

    def test_roundtrip_reconstruction_without_sources(self):
        parameters = backend.extract_parameters(self.settings, {
            ".leapr": self.leapr, ".ncmat": self.ncmat,
        })
        self.assertEqual(set(parameters), {"njoy", "ncrystal"})
        self.assertNotIn("phonon_spectrum", parameters["njoy"]["temperature_block"])
        target = next(section for section in parameters["ncrystal"]["sections"] if section["sampled_vdos"])
        self.assertEqual(target["records"], [["element", "C"], ["fraction", "1"], ["type", "vdos"]])
        raw = json.dumps(parameters, allow_nan=False)
        self.assertNotIn(str(self.root), raw)
        with tables.open_file(self.root / "information.h5", "w") as info:
            write_parameters(info, parameters)
        self.leapr.unlink()
        self.ncmat.unlink()
        del parameters
        with tables.open_file(self.root / "information.h5", "r") as info:
            parameters = read_parameters(info)
        grid = np.arange(6) * 0.01
        density = np.array([0., 1., 3., 6., 2., 0.])
        spectrum = backend._spectrum(grid, density, False)
        self.assertFalse(spectrum.original_starts_at_zero)
        np.testing.assert_array_equal(spectrum.density_values, density)
        module = backend._leapr_module(parameters["njoy"], spectrum, 293.6, self.root)
        output = self.root / "sample.leapr"
        output.write_text(module, encoding="utf-8")
        rebuilt = LeaprFile.from_file(str(output))
        block = rebuilt.temp_blocks[0]
        self.assertEqual(block["ni"], 6)  # TARA extends the upper support.
        self.assertEqual(block["nd"], 0)
        self.assertEqual(rebuilt.principal_scatterer["iel"], 1)
        self.assertEqual(rebuilt.run_control_params["ntempr"], 1)
        expected = density / np.trapezoid(density, grid)
        np.testing.assert_allclose(block["phonon_spectrum"], expected, rtol=1e-5)
        output = self.root / "sample.ncmat"
        output.write_text(backend._ncmat_text(parameters["ncrystal"], grid[1:], density[1:]), encoding="utf-8")
        rebuilt = NCrystalFile.from_file(str(output))
        self.assertEqual(rebuilt.spacegroup, 194)
        self.assertEqual(len(rebuilt.atom_positions), 4)
        np.testing.assert_allclose(rebuilt.pdos_for_atom("C").index, grid[1:])
        np.testing.assert_allclose(rebuilt.pdos_for_atom("C").values, density[1:])
        self.assertIn("NCRYSTALMATCFG[lcaxis=0,0,1]", output.read_text())

    def test_fixed_solid_reference_and_export_at_multiple_temperatures(self):
        from dataset_generation.backends.reference import load_reference
        self.settings.reference_format = "leapr"
        self.settings.engine = "njoy"
        self.settings.auto_normalize = True
        reference, label, sampling_temperature = load_reference(self.settings, self.leapr)
        self.assertEqual(label, 293.6)
        self.assertIsNone(sampling_temperature)
        parameters = backend.extract_parameters(self.settings, {".leapr": self.leapr})["njoy"]
        self.assertEqual(parameters["source_temperature_k"], label)
        self.assertEqual(parameters["temperature_model"], "fixed_vdos")
        original = json.dumps(parameters, sort_keys=True)
        self.leapr.unlink()
        blocks = []
        for temperature in (100., 850.):
            module = backend._leapr_module(parameters, reference, temperature, self.root)
            target = self.root / "sample.leapr"
            target.write_text(module, encoding="utf-8")
            block = LeaprFile.from_file(str(target)).temp_blocks[0]
            self.assertAlmostEqual(block["temp"], temperature)
            blocks.append(block)
        np.testing.assert_array_equal(blocks[0]["phonon_spectrum"], blocks[1]["phonon_spectrum"])
        self.assertEqual(blocks[0]["delta"], blocks[1]["delta"])
        self.assertEqual(json.dumps(parameters, sort_keys=True), original)

    def test_single_source_only_advertises_native_engine(self):
        self.assertEqual(set(backend.extract_parameters(self.settings, {".leapr": self.leapr})), {"njoy"})
        self.assertEqual(set(backend.extract_parameters(self.settings, {".ncmat": self.ncmat})), {"ncrystal"})

    def test_non_target_dynamics_and_incompatible_composition(self):
        self.ncmat.write_text(NCMAT.replace("fraction 1", "fraction 0.5") + """
@DYNINFO
  element H
  fraction 0.5
  type freegas
""", encoding="utf-8")
        parameters = backend.extract_parameters(self.settings, {".ncmat": self.ncmat})["ncrystal"]
        self.assertIn({"tag": "DYNINFO", "records": [["element", "H"], ["fraction", "0.5"], ["type", "freegas"]],
                       "sampled_vdos": False}, parameters["sections"])
        with self.assertRaisesRegex(ValueError, "principal species fractions differ"):
            backend.extract_parameters(self.settings, {".leapr": self.leapr, ".ncmat": self.ncmat})

    def test_discrete_modes_are_not_added_twice(self):
        # Full-vibrational representation: 0.7 continuum + 0.2 oscillator
        # + 0.1 translation. Only the normalized total vibrational shape
        # enters the reconstructed LEAPR spectrum; translation is retained.
        self.settings.material_state = "liquid"
        self.settings.temperature_k = 293.6
        self.settings.reference_format = "leapr"
        self.leapr.write_text(LEAPR.replace("0 0 1/\n0/", "0.1 0.02 0.7/\n1/\n0.02/\n0.2/"), encoding="utf-8")
        parameters = backend.extract_parameters(self.settings, {".leapr": self.leapr})["njoy"]
        self.assertEqual(parameters["source_discrete_modes"]["nd"], 1)
        self.assertEqual(parameters["temperature_block"]["nd"], 0)
        self.assertAlmostEqual(parameters["temperature_block"]["tbeta"], 0.9)
        self.assertAlmostEqual(parameters["temperature_block"]["twt"], 0.1)
        template = LeaprFile.from_file(str(self.leapr))
        spectrum = PhononSpectra(template.pdos)
        self.leapr.unlink()
        module = backend._leapr_module(parameters, spectrum, 293.6, self.root)
        output = self.root / "sample.leapr"
        output.write_text(module, encoding="utf-8")
        block = LeaprFile.from_file(str(output)).temp_blocks[0]
        self.assertEqual(block["nd"], 0)
        self.assertAlmostEqual(block["tbeta"], 0.9)
        self.assertAlmostEqual(block["twt"], 0.1)
