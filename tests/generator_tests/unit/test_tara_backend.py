"""Source-independent reconstruction tests using the real TARA readers.

These tests exercise format reconstruction, not NJOY/NCrystal calculations.
The small input fixtures are synthetic and are not evaluated nuclear data.
"""

import hashlib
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


class EndfTemperatureTests(unittest.TestCase):
    """Exercise the acceptance adapter without native engine calculations."""

    def test_endf_temperature_precision(self):
        reader = Mock()
        modules = {"processing.validators.tsl_temperature":
                   SimpleNamespace(read_tsl_temperatures=reader)}
        with patch.dict(sys.modules, modules):
            for requested, encoded, accepted in (
                (293.6, (293.6,), True),
                (293.61234, (293.6123,), True),
                (293.61235, (293.6124,), True),
                (293.6, (293.6001,), False),
                (293.6, (300.0,), False),
                (293.6, (), False),
                (293.6, (float("nan"),), False),
            ):
                with self.subTest(requested=requested, encoded=encoded):
                    reader.return_value = encoded
                    if accepted:
                        backend._validate_endf_temperature(Path("fixture.endf"), requested)
                    else:
                        with self.assertRaisesRegex(ValueError, "temperature mismatch"):
                            backend._validate_endf_temperature(Path("fixture.endf"), requested)
                    reader.assert_called_with("fixture.endf")

    def test_calculation_temperature_guard_before_engine_calls(self):
        arguments = dict(engine="ncrystal", parameters={}, metadata={"state": "solid"},
                         energy_ev=np.array([0., .01]), density_per_ev=np.array([0., 1.]),
                         original_starts_at_zero=True, workdir=Path("unused"))
        for temperature in (0., -1., float("nan"), float("inf"), True):
            with self.subTest(temperature=temperature), self.assertRaisesRegex(ValueError, "finite and positive"):
                backend.generate_endf(**arguments, temperature_k=temperature)
        arguments["metadata"] = {"state": "liquid", "temperature_k": 300.}
        with self.assertRaisesRegex(ValueError, "Liquid reconstruction requires"):
            backend.generate_endf(**arguments, temperature_k=350.)

    def test_solid_serializer_dispatch_without_sampling_temperature_constraint(self):
        parameters = {name: None for name in backend._LEAPR_FIELDS}
        parameters.update(material_info={"mat": 125}, alpha_grid=[.01, .1], beta_grid=[0., .1],
                          temperature_block={"temp": 293.6, "nd": 0, "ni": 3, "delta": .01},
                          temperature_model="fixed_vdos")
        spectrum = SimpleNamespace(energy_grid=np.array([0., .01, .02]),
                                   density_values=np.array([0., 100., 0.]))
        serializer = Mock(return_value="module")
        modules = {"input_output.leapr.core": SimpleNamespace(LeaprFile=lambda _: SimpleNamespace()),
                   "input_output.leapr.workflows": SimpleNamespace(serialize_leapr_spectrum=serializer)}
        with patch.dict(sys.modules, modules):
            for temperature in (100., 850.):
                self.assertEqual(backend._leapr_module(parameters, spectrum, temperature, Path("unused")), "module")
                template, supplied = serializer.call_args.args
                self.assertIs(supplied, spectrum)
                self.assertEqual(template.temp_blocks[0]["temp"], 293.6)
                self.assertEqual(serializer.call_args.kwargs["temperature"], temperature)
                self.assertEqual(serializer.call_args.kwargs["material_state"], "solid")
                self.assertNotIn("preserve_temperature_parameters", serializer.call_args.kwargs)
            self.assertNotIn("phonon_spectrum", parameters["temperature_block"])
            del parameters["temperature_model"]
            with self.assertRaisesRegex(ValueError, "sampling temperature only"):
                backend._leapr_module(parameters, spectrum, 850., Path("unused"))
            backend._leapr_module(parameters, spectrum, 293.6, Path("unused"))
            self.assertTrue(serializer.call_args.kwargs["preserve_temperature_parameters"])

    def test_both_engines_validate_generated_endf_temperature(self):
        """Check actual adapter dispatch and failure after each engine returns."""
        with tempfile.TemporaryDirectory() as directory:
            workdir = Path(directory)
            njoy_target = workdir / "sample.endf"
            ncrystal_target = workdir / "ncrystal.endf"
            njoy = Mock()
            njoy.njoy_exec = workdir / "njoy"
            njoy.njoy_exec.write_bytes(b"validation executable")
            ncrystal = Mock()
            ncrystal.generate_ensemble_sab_tapes.return_value = {"sample_001": str(ncrystal_target)}
            validator = Mock()
            validator.validate_sab_tape.return_value = True
            reader = Mock()
            modules = {
                "NCrystal": SimpleNamespace(__version__="fixture-version"),
                "processing.validators.endf_validator": SimpleNamespace(EndfValidator=lambda: validator),
                "processing.validators.tsl_temperature": SimpleNamespace(read_tsl_temperatures=reader),
                "processing.backends.njoy_processor": SimpleNamespace(NjoyProcessor=lambda **kw: njoy),
                "processing.deck_builders.leapr_builder": SimpleNamespace(
                    build_leapr_deck_from_module=lambda **kw: "fixture deck"),
                "processing.backends.ncrystal_processor": SimpleNamespace(
                    prepare_ncrystal_vdos=lambda spectrum: ([], [])),
                "processing.orchestrators.ncrystal_batch": SimpleNamespace(
                    NcrystalBatchOrchestrator=lambda **kw: ncrystal),
            }
            with patch.dict(sys.modules, modules), \
                 patch.object(backend, "_spectrum", return_value=object()), \
                 patch.object(backend, "_leapr_module", return_value="fixture module"), \
                 patch.object(backend, "_ncmat_text", return_value="fixture ncmat"):
                for engine, target in (("njoy", njoy_target), ("ncrystal", ncrystal_target)):
                    arguments = dict(engine=engine, parameters={"atom_label": "C"},
                                     metadata={"atom_label": "C"}, energy_ev=np.array([0., .01]),
                                     density_per_ev=np.array([0., 1.]), original_starts_at_zero=True,
                                     temperature_k=293.6, workdir=workdir)
                    with self.subTest(engine=engine):
                        reader.return_value = (293.6,)
                        identities = []
                        self.assertEqual(backend.generate_endf(**arguments, runtime_report=identities.append), target)
                        expected = ({"njoy_sha256": hashlib.sha256(b"validation executable").hexdigest()}
                                    if engine == "njoy" else {"ncrystal_version": "fixture-version"})
                        self.assertEqual(identities, [expected])
                        validator.validate_sab_tape.assert_called_with(str(target))
                        reader.assert_called_with(str(target))
                        reader.return_value = (300.0,)
                        with self.assertRaisesRegex(ValueError, "temperature mismatch"):
                            backend.generate_endf(**arguments, runtime_report=identities.append)
                        self.assertEqual(identities, [expected])
                njoy.execute_leapr.assert_called_with("fixture deck", str(njoy_target))
                self.assertEqual(ncrystal.generate_ensemble_sab_tapes.call_args.kwargs["temperature"], 293.6)
