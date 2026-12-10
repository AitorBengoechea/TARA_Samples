"""Private nuclear data reconstruction and acceptance adapter for TARA.

The sampled full vibrational spectrum is supplied by the HDF5 dataset. This
module stores only material and format parameters, never the source file or
its path. Calculations are delegated to the installed TARA Processing APIs.
"""

from __future__ import annotations

from pathlib import Path
import math
from dataset_generation.backends.containers import _json_values
from dataset_generation.backends.leapr import (_LEAPR_FIELDS, _select_solid_reference,
    check_solid_temperature_api, _extract_leapr, _leapr_module)
from dataset_generation.backends.ncmat import _target_dyninfo, _extract_ncmat, _ncmat_text


READY = True


def _check_sources(settings, leapr, ncmat):
    """Reject incompatible declared principal/secondary composition.

    The comparison does not assert that the two scattering models or source
    spectra are physically equivalent. Engine-specific parameters are kept.
    """
    npr = int(leapr["principal_scatterer"]["npr"])
    secondary = leapr["secondary_scatterer"]
    mss = int(secondary["mss"]) if secondary["nss"] else 0
    if npr <= 0 or mss < 0:
        raise ValueError("Invalid LEAPR species multiplicities.")
    expected = npr / (npr + mss)
    actual = ncmat["fractions"][settings.atom_label]
    if not math.isclose(actual, expected, abs_tol=1e-6, rel_tol=0):
        raise ValueError("LEAPR and NCMAT principal species fractions differ.")
    if mss and settings.secondary_label not in (None, "secondary"):
        if settings.secondary_label not in ncmat["fractions"]:
            raise ValueError("Configured secondary species is absent from NCMAT.")


def extract_parameters(settings, sources):
    """Extract native reconstruction parameters for each available input.

    Parameters
    ----------
    settings : RunSettings
        Resolved material configuration.
    sources : dict of str to pathlib.Path
        Available inputs keyed by extension including the leading dot.

    Returns
    -------
    dict
        Engine-specific JSON-compatible parameter dictionaries. No missing
        engine's physical parameters are inferred from another format.
    """
    result = {}
    if ".leapr" in sources:
        result["njoy"] = _extract_leapr(settings, sources[".leapr"])
    if ".ncmat" in sources:
        result["ncrystal"] = _extract_ncmat(settings, sources[".ncmat"])
    if len(result) == 2:
        _check_sources(settings, result["njoy"], result["ncrystal"])
    return result


def check_replay_api():
    """Reject installations without the public compact-spectrum replay APIs."""
    try:
        from core.data.input_pdos import PhononSpectra
        from core.sampler.concrete_samplers import TaraSampler
    except ImportError as exc:
        raise RuntimeError(f"TARA reconstruction runtime is unavailable: {exc}") from exc
    if not (callable(getattr(PhononSpectra, "from_standardized", None))
            and callable(getattr(TaraSampler, "reconstruct_sample", None))
            and callable(getattr(TaraSampler, "reconstruct_batch", None))):
        raise RuntimeError(
            "Compact datasets require TARA's public reconstruction API (1.0.1 or compatible)."
        )


def check_generation_api():
    """Require both compact replay and the public vibration streaming API."""
    check_replay_api()
    from core.sampler.concrete_samplers import TaraSampler
    if not callable(getattr(TaraSampler, "stream_ensemble", None)):
        raise RuntimeError("Dataset generation requires TARA's public stream_ensemble API.")


def check_sampling_configuration(settings):
    """Check TARA's effective case settings before dispatcher submission.

    Parameters
    ----------
    settings : RunSettings
        Effective material settings already checked by the generator.
    """
    from dataset_generation.sampling_engine.cases import _sampling_config, origin_settings

    _sampling_config(settings, origin_settings(settings)[0])


def check_environment(suffixes):
    """Check required native and physical thermodynamics capability.

    Parameters
    ----------
    suffixes : iterable of str
        Source suffixes for all materials selected in the compute job.

    Raises
    ------
    RuntimeError
        If a required scientific module or NJOY executable cannot be loaded.
        No ENDF generation is performed by this check.
    """
    check_generation_api()
    try:
        from dataset_generation.analysis.physical_thermodynamics import _tara_thermodynamics
        _tara_thermodynamics()
        from processing.validators.endf_validator import EndfValidator
        from processing.validators.tsl_temperature import read_tsl_temperatures
        if ".leapr" in suffixes:
            from processing.backends.njoy_processor import NjoyProcessor
            from processing.deck_builders.leapr_builder import build_leapr_deck_from_module
            check_solid_temperature_api()
            NjoyProcessor()  # Resolves and checks TARA_NJOY_EXEC / PATH only.
        if ".ncmat" in suffixes:
            from processing.backends.ncrystal_processor import prepare_ncrystal_vdos
            from processing.orchestrators.ncrystal_batch import NcrystalBatchOrchestrator
    except (ImportError, OSError) as exc:
        raise RuntimeError(f"TARA acceptance runtime is unavailable: {exc}") from exc

def _spectrum(energy_ev, density_per_ev, original_starts_at_zero):
    """Rehydrate a stored physical TARA spectrum without changing its origin flag."""
    import pandas as pd
    from core.data.input_pdos import PhononSpectra

    # The stored density is already the sampler's output. Avoid silently
    # renormalizing it here; each output engine owns its representation.
    import warnings
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="PhononSpectra auto_normalize=False:.*")
        spectrum = PhononSpectra(pd.Series(density_per_ev, index=energy_ev), auto_normalize=False)
    spectrum.original_starts_at_zero = bool(original_starts_at_zero)
    return spectrum


def _validate_endf_temperature(path, temperature_k):
    """Require the requested temperature in MF7/MT4 at ENDF field precision."""
    from processing.validators.tsl_temperature import read_tsl_temperatures

    requested = float(temperature_k)
    if not math.isfinite(requested) or requested <= 0.0:
        raise ValueError(f"Invalid requested ENDF temperature: {requested} K.")
    # Standard ENDF numeric fields have 11 columns: seven significant digits
    # for a one-digit exponent and six for a two-digit exponent. Allow only
    # half the last representable decimal place, plus float roundoff.
    exponent = math.floor(math.log10(requested))
    places = 7 - len(str(abs(exponent)))
    tolerance = 0.5 * 10.0 ** (exponent - places) + math.ulp(requested)
    encoded = read_tsl_temperatures(str(path))
    if not any(math.isfinite(value) and math.isclose(value, requested, rel_tol=0.0,
                                                    abs_tol=tolerance)
               for value in encoded):
        raise ValueError(f"ENDF MF7/MT4 temperature mismatch: requested {requested} K, "
                         f"encoded {encoded} K.")


def generate_endf(*, engine, parameters, metadata, energy_ev, density_per_ev,
                  original_starts_at_zero, temperature_k, workdir, runtime_report=None):
    """Reconstruct one input and generate a temporary ENDF MF7 evaluation.

    Parameters
    ----------
    engine : str
        NJOY or NCrystal reconstruction engine.
    parameters, metadata : dict
        Information read exclusively from the staged HDF5 file.
    energy_ev, density_per_ev : numpy.ndarray
        Unpadded physical sample arrays.
    original_starts_at_zero : bool
        Stored origin flag.
    temperature_k : float
        Requested calculation temperature in kelvin; liquids retain their sampling temperature.
    workdir : pathlib.Path
        Private acceptance workspace.
    runtime_report : callable or None
        Optional callback for the successfully exercised validation engine identity.

    Returns
    -------
    pathlib.Path
        A real, parser-validated ENDF file with the requested temperature inside workdir.
    """
    if (isinstance(temperature_k, bool) or not isinstance(temperature_k, (int, float))
            or not math.isfinite(temperature_k) or temperature_k <= 0):
        raise ValueError("Calculation temperature must be finite and positive.")
    if metadata.get("state") == "liquid" and not math.isclose(
            float(metadata["temperature_k"]), temperature_k, abs_tol=1e-5, rel_tol=0):
        raise ValueError("Liquid reconstruction requires the sampling temperature.")
    if (engine == "njoy" and metadata.get("temperature_model") == "fixed_vdos"
            and parameters.get("temperature_model") != "fixed_vdos"):
        raise ValueError("Missing fixed-VDOS LEAPR reconstruction parameters.")
    from processing.validators.endf_validator import EndfValidator
    from tara_samples._shared import runtime_provenance

    identity = None
    identify = None
    spectrum = _spectrum(energy_ev, density_per_ev, original_starts_at_zero)
    target = workdir / "sample.endf"
    if engine == "njoy":
        from processing.backends.njoy_processor import NjoyProcessor
        from processing.deck_builders.leapr_builder import build_leapr_deck_from_module

        module = _leapr_module(parameters, spectrum, temperature_k, workdir)
        deck = build_leapr_deck_from_module(leapr_module_text=module)
        (workdir / "sample.leapr").write_text(deck, encoding="utf-8")
        processor = NjoyProcessor(temp_dir=str(workdir))
        if runtime_report is not None:
            identify = lambda: runtime_provenance.njoy_identity(processor.njoy_exec)
            identity = identify()
        processor.execute_leapr(deck, str(target))
    elif engine == "ncrystal":
        from processing.backends.ncrystal_processor import prepare_ncrystal_vdos
        from processing.orchestrators.ncrystal_batch import NcrystalBatchOrchestrator

        atom = metadata["atom_label"]
        if atom != parameters["atom_label"]:
            raise ValueError("NCMAT reconstruction species differs from dataset metadata.")
        grid, density = prepare_ncrystal_vdos(spectrum)
        source = workdir / "sample.ncmat"
        source.write_text(_ncmat_text(parameters, grid, density), encoding="utf-8")
        # Reuse TARA's own solid and liquid export dispatch; the reconstructed
        # file is sample-specific and no original source is accessible here.
        if runtime_report is not None:
            identify = runtime_provenance.ncrystal_identity
            identity = identify()
        result = NcrystalBatchOrchestrator(n_jobs=1).generate_ensemble_sab_tapes(
            ensemble=[spectrum], output_dir=str(workdir), base_ncmat_file=str(source),
            temperature=temperature_k, atom_label=atom, include_reference=False,
        )
        target = Path(result["sample_001"])
    else:
        raise ValueError(f"Unsupported reconstruction engine: {engine!r}.")
    if not EndfValidator().validate_sab_tape(str(target)):
        raise ValueError(f"{engine} generated no readable MF7/MT4 ENDF evaluation.")
    _validate_endf_temperature(target, temperature_k)
    if runtime_report is not None:
        if identify() != identity:
            raise ValueError(f"{engine} validation runtime changed during execution.")
        runtime_report(identity)
    return target
