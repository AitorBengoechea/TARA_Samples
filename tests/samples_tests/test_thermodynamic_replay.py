"""Compare native TARA batch and scalar thermodynamics on stored graphite.

Run with TARA_SAMPLES_NATIVE_THERMO=1 in the pinned scientific environment.
"""

import json
import os
import unittest

from tara_samples.export import generate_sample_endf as export


TEMPERATURES_K = (293.6, 600.0)
PROPERTIES = ("cv", "teff", "entropy", "zero_point_energy")
# The upstream scalar/batch parity tests use these tolerances for quadrature.
RTOL = 1e-12
ATOL = 1e-20


def _assert_batch_density_parity(actual, expected):
    """Require exact support/zeros and at most one float64 ULP per density value."""
    import numpy as np

    np.testing.assert_equal(actual.shape, expected.shape)
    np.testing.assert_equal(actual.dtype, np.dtype("float64"))
    np.testing.assert_equal(expected.dtype, np.dtype("float64"))
    for density in (actual, expected):
        np.testing.assert_equal(bool(np.all(np.isfinite(density) & (density >= 0))), True)
    np.testing.assert_array_equal(actual == 0.0, expected == 0.0)
    np.testing.assert_array_max_ulp(actual, expected, maxulp=1)
    if np.any(actual != expected):
        print(f"Batch-density roundoff (at most one ULP): "
              f"{np.count_nonzero(actual != expected)}/{actual.size} values; "
              f"max absolute delta={np.max(np.abs(actual - expected)):.17g}", flush=True)


class BatchDensityParityTests(unittest.TestCase):
    def test_one_ulp_accepted_and_two_rejected(self):
        import numpy as np

        expected = np.array([[0.0, 2.7811922968138743, 0.0]], dtype=np.float64)
        one = expected.copy()
        one[0, 1] = np.nextafter(expected[0, 1], np.inf)
        _assert_batch_density_parity(expected, expected)
        _assert_batch_density_parity(one, expected)
        _assert_batch_density_parity(expected, one)
        two = one.copy()
        two[0, 1] = np.nextafter(one[0, 1], np.inf)
        with self.assertRaises(AssertionError):
            _assert_batch_density_parity(two, expected)

    def test_invalid_support_and_values_rejected(self):
        import numpy as np

        expected = np.array([[0.0, 2.0, 0.0]], dtype=np.float64)
        for index, value in ((0, np.nextafter(0.0, 1.0)), (1, np.nan),
                             (1, np.inf), (1, -2.0), (1, 0.0)):
            with self.subTest(index=index, value=value):
                changed = expected.copy()
                changed[0, index] = value
                with self.assertRaises(AssertionError):
                    _assert_batch_density_parity(changed, expected)
        for changed in (expected.reshape(3, 1), expected.astype(np.float32)):
            with self.assertRaises(AssertionError):
                _assert_batch_density_parity(changed, expected)


def _scalar_properties(spectrum, temperature_k):
    """Return the four reference features in TARA's native units.

    Parameters
    ----------
    spectrum : PhononSpectra
        Scalar-reconstructed VDOS on its physical support.
    temperature_k : float
        Calculation temperature in kelvin.

    Returns
    -------
    tuple of float
        Native results in ``PROPERTIES`` order.
    """
    from analyzer.physics import thermodynamics as thermo

    density, energy = thermo._with_debye_tail(spectrum.density_values, spectrum.energy_grid)
    return (
        thermo.calc_cv_numba(density, energy, temperature_k),
        thermo.calc_teff_numba(density, energy, temperature_k),
        thermo.calc_entropy_numba(density, energy, temperature_k),
        thermo.calc_zero_point_energy_numba(density, energy),
    )


@unittest.skipUnless(
    os.environ.get("TARA_SAMPLES_NATIVE_THERMO") == "1", "Native thermodynamic replay is opt-in",
)
class NativeThermodynamicReplayTests(unittest.TestCase):
    """Qualify reconstruction and thermodynamic parity on published graphite."""

    def test_graphite_batch_matches_scalar_at_two_temperatures(self):
        """Check the first, middle and last stochastic row in each topology block."""
        import tables
        from core.config import TaraConfig
        from core.sampler.concrete_samplers import TaraSampler

        with tables.open_file(export._dataset_path("graphite"), mode="r") as data:
            self.assertEqual(data.root._v_attrs.schema_version, 6)
            metadata = json.loads(data.root._v_attrs.metadata_json)
            self.assertEqual(metadata["material"], "graphite")
            self.assertEqual(metadata["temperature_model"], "fixed_vdos")
            reference = export._read_reference(data, metadata)
            checked_blocks = 0
            for case in data.root.samples._f_iter_nodes("Group"):
                generation = export._read_json(case.generation_json)
                sampler = TaraSampler(
                    config=TaraConfig(**export._read_json(case.config_json)), spectra=reference,
                    amplitude_method=generation["amplitude_method"],
                    spatial_method=generation["spatial_method"],
                )
                for block in case._f_iter_nodes("Group"):
                    with self.subTest(block=block._v_pathname):
                        self._check_block(data, metadata, reference, sampler, block)
                    checked_blocks += 1
            self.assertGreater(checked_blocks, 0)

    def _check_block(self, data, metadata, reference, sampler, block):
        """Check stored IDs, physical support and feature parity for one block.

        Parameters
        ----------
        data : tables.File
            Read-only schema-6 graphite dataset.
        metadata : dict
            Dataset reconstruction metadata.
        reference : PhononSpectra
            Standardized reference shared by both replay paths.
        sampler : TaraSampler
            Sampler configured for the block's stored case.
        block : tables.Group
            Topology block with positive stochastic IDs and multiplier rows.
        """
        import numba
        import numpy as np
        from analyzer.physics.thermodynamics import ThermodynamicBatchCalculator

        first = int(block._v_attrs.first_sample_id)
        size = int(block._v_attrs.stop_sample_id) - first
        self.assertGreater(first, 0)
        self.assertGreater(size, 0)
        offsets = sorted({0, size // 2, size - 1})
        sample_ids = [first + offset for offset in offsets]
        self.assertEqual([int(block.sample_id[offset]) for offset in offsets], sample_ids)
        spectra = list(export._reconstruct(data, metadata, sample_ids, reference=reference))
        self.assertEqual([sample_id for sample_id, _ in spectra], sample_ids)

        amplitude = getattr(block, "amplitude_multipliers", None)
        replay = {
            "boundaries": block.boundaries_ev.read(),
            "spatial_multipliers": block.spatial_multipliers[offsets, :],
            "amplitude_multipliers": None if amplitude is None else amplitude[offsets, :],
            "mode": str(block._v_parent._v_attrs.evaluation_mode),
        }
        self.assertEqual(replay["mode"], "stochastic")
        batch = sampler.reconstruct_batch(**replay, batch_size=len(sample_ids))
        single = sampler.reconstruct_batch(**replay, batch_size=1)
        np.testing.assert_array_equal(batch.energy_grid, single.energy_grid)
        np.testing.assert_array_equal(batch.sample_lengths, single.sample_lengths)
        _assert_batch_density_parity(batch.density, single.density)

        for row, (sample_id, spectrum) in enumerate(spectra):
            with self.subTest(sample=sample_id):
                end = int(batch.sample_lengths[row])
                self.assertEqual(end, spectrum.energy_grid.size)
                energy, density = batch.energy_grid[:end], batch.density[row, :end]
                np.testing.assert_array_equal(energy, spectrum.energy_grid)
                np.testing.assert_allclose(density, spectrum.density_values, rtol=RTOL, atol=ATOL)
                np.testing.assert_allclose(np.trapezoid(density, energy), 1.0, rtol=RTOL, atol=ATOL)

        results = []
        for temperature_k in TEMPERATURES_K:
            calculator = ThermodynamicBatchCalculator(
                batch.energy_grid, temperature_k, properties=PROPERTIES,
            )
            actual = calculator.evaluate(batch.density, batch.sample_lengths)
            expected = [_scalar_properties(spectrum, temperature_k) for _, spectrum in spectra]
            self.assertTrue(np.isfinite(actual).all(), f"Nonfinite properties at {temperature_k} K")
            context = f"{temperature_k} K, sample IDs {sample_ids}"
            np.testing.assert_allclose(
                actual, expected, rtol=RTOL, atol=ATOL, equal_nan=False,
                err_msg=context,
            )
            separate = calculator.evaluate(single.density, single.sample_lengths)
            self.assertTrue(np.isfinite(separate).all(), context)
            np.testing.assert_allclose(actual, separate, rtol=RTOL, atol=ATOL,
                                       equal_nan=False, err_msg=context + ", batch-size parity")
            threads = numba.get_num_threads()
            if threads > 1:
                # The same integration order must hold at each thread count.
                numba.set_num_threads(1)
                try:
                    sequential = calculator.evaluate(batch.density, batch.sample_lengths)
                finally:
                    numba.set_num_threads(threads)
                np.testing.assert_array_equal(
                    actual, sequential, err_msg=f"{context}, {threads} threads versus one",
                )
            results.append(actual)

        cold, hot = results
        np.testing.assert_array_equal(cold[:, -1], hot[:, -1])
        self.assertTrue(np.all(hot[:, :-1] > cold[:, :-1]))
