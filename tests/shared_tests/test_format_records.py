"""Preserve the producer and consumer's schema-6 reconstruction text contracts."""

from copy import deepcopy
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from dataset_generation.backends import leapr, ncmat
from tara_samples.export import ncrystal_mf7, pipeline


_CARD_FIELDS = (
    "module_call_line", "file_units_line", "title", "run_control_params",
    "material_info", "principal_scatterer", "secondary_scatterer", "grid_params",
    "alpha_grid", "beta_grid", "stop_card_found",
)


def _ncmat_parameters():
    return {
        "version": 7, "atom_label": "C", "fractions": {"C": 1}, "liquid": False,
        "material_config": ["lcaxis=0,0,1", "dcutoff=0.5"],
        "sections": [
            {"tag": "CELL", "records": [["lengths", "2.464", "!!", "6.711"],
             ["angles", "90", "90", "120"]], "sampled_vdos": False},
            {"tag": "DYNINFO", "records": [["element", "C"], ["fraction", "1"],
             ["type", "vdos"]], "sampled_vdos": True},
            {"tag": "CUSTOM_TEST", "records": [["extension", "value"]], "sampled_vdos": False},
        ],
    }


class FormatRecordTests(unittest.TestCase):
    def test_leapr_fields_and_consumer_copy_policy(self):
        """Keep the stored card set, assignment order and existing aliasing."""
        self.assertEqual(leapr._LEAPR_FIELDS, _CARD_FIELDS)
        parameters = {name: [name] for name in _CARD_FIELDS}
        parameters["temperature_block"] = {"nd": 0, "ni": 3, "delta": 0.01}
        original = deepcopy(parameters)
        assigned = []

        class Template:
            def __init__(self, path):
                self.path = path

            def __setattr__(self, key, value):
                assigned.append(key)
                object.__setattr__(self, key, value)

        with patch.dict(sys.modules, {"input_output.leapr.core": SimpleNamespace(LeaprFile=Template)}):
            result = pipeline._leapr_template(parameters)
            self.assertEqual(tuple(assigned[1:1 + len(_CARD_FIELDS)]), _CARD_FIELDS)
            for name in _CARD_FIELDS:
                self.assertIs(getattr(result, name), parameters[name])
            self.assertIsNot(result.temp_blocks[0], parameters["temperature_block"])
            np.testing.assert_array_equal(result.first_positive_energy_grid, [0., .01, .02])
            self.assertEqual(parameters, original)
            parameters["source_discrete_modes"] = {"nd": 1}
            with self.assertRaisesRegex(ValueError, "continuous LEAPR"):
                pipeline._leapr_template(parameters)

    def test_generator_leapr_preserves_deepcopy_and_route_specific_cards(self):
        parameters = {name: [name] for name in _CARD_FIELDS}
        parameters.update(material_info={"mat": 125}, alpha_grid=[.01, .1], beta_grid=[0., .1],
                          temperature_block={"temp": 293.6, "nd": 0, "ni": 3, "delta": .01},
                          temperature_model="fixed_vdos")
        original = deepcopy(parameters)
        spectrum = SimpleNamespace(energy_grid=np.array([0., .01, .02]),
                                   density_values=np.array([0., 100., 0.]))
        serializer = Mock(return_value="module")
        modules = {"input_output.leapr.core": SimpleNamespace(LeaprFile=lambda _: SimpleNamespace()),
                   "input_output.leapr.workflows": SimpleNamespace(serialize_leapr_spectrum=serializer)}
        with patch.dict(sys.modules, modules):
            self.assertEqual(leapr._leapr_module(parameters, spectrum, 600., Path("unused")), "module")
        template, supplied = serializer.call_args.args
        self.assertIs(supplied, spectrum)
        self.assertEqual(template.file_units_line, "24\n")
        self.assertEqual(template.module_call_line, "leapr\n")
        self.assertIsNot(template.material_info, parameters["material_info"])
        self.assertIsNot(template.principal_scatterer, parameters["principal_scatterer"])
        self.assertEqual(parameters, original)
        self.assertEqual(serializer.call_args.kwargs["temperature"], 600.)
        self.assertEqual(serializer.call_args.kwargs["material_state"], "solid")

    def test_generator_ncmat_exact_text(self):
        parameters = _ncmat_parameters()
        original = deepcopy(parameters)
        result = ncmat._ncmat_text(parameters, [0.01, 0.07], [1., 2., 3., 4., 5., 6., 7.])
        self.assertEqual(result, "NCMAT v7\n# NCRYSTALMATCFG[lcaxis=0,0,1]\n"
                         "# NCRYSTALMATCFG[dcutoff=0.5]\n@CELL\n  lengths 2.464 !! 6.711\n"
                         "  angles 90 90 120\n@DYNINFO\n  element C\n  fraction 1\n  type vdos\n"
                         "  vdos_egrid 0.01 0.07\n  vdos_density 1 2 3 4 5 6\n    7\n"
                         "@CUSTOM_TEST\n  extension value\n")
        self.assertEqual(parameters, original)
        parameters["sections"][1]["sampled_vdos"] = False
        with self.assertRaisesRegex(ValueError, "exactly one"):
            ncmat._ncmat_text(parameters, [0.01, 0.07], [1., 2.])
        parameters["sections"][0]["sampled_vdos"] = True
        parameters["sections"][1]["sampled_vdos"] = True
        with self.assertRaisesRegex(ValueError, "exactly one"):
            ncmat._ncmat_text(parameters, [0.01, 0.07], [1., 2.])

    def test_consumer_ncmat_exact_text_and_native_formatter(self):
        parameters = _ncmat_parameters()
        original = deepcopy(parameters)
        spectrum = object()
        energy, density = object(), object()
        prepare = Mock(return_value=(energy, density))
        format_vector = Mock(side_effect=lambda name, values: f"  {name} native-format")
        modules = {"NCrystal.ncmat": SimpleNamespace(formatVectorForNCMAT=format_vector),
                   "processing.backends.ncrystal_processor": SimpleNamespace(prepare_ncrystal_vdos=prepare)}
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, modules):
            target = Path(directory) / "sample.ncmat"
            section = ncrystal_mf7._template(parameters)
            ncrystal_mf7._prepare_ncmat(spectrum, parameters, section, target)
            self.assertEqual(target.read_bytes(), b"NCMAT v7\n# NCRYSTALMATCFG[lcaxis=0,0,1;dcutoff=0.5]\n"
                             b"@CELL\n  lengths 2.464 !! 6.711\n  angles 90 90 120\n@DYNINFO\n"
                             b"  element C\n  fraction 1\n  type vdos\n  vdos_egrid native-format\n"
                             b"  vdos_density native-format\n@CUSTOM_TEST\n  extension value\n")
        prepare.assert_called_once_with(spectrum)
        self.assertEqual([call.args for call in format_vector.call_args_list],
                         [("vdos_egrid", energy), ("vdos_density", density)])
        self.assertEqual(parameters, original)
