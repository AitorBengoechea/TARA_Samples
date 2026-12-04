<div align="center">
  <img src="logo/logo_mod.png" alt="TARA Samples — Precomputed vibrational spectra" width="460">
</div>

# TARA_Samples

Generate ENDF thermal scattering files (MF 7) at a chosen temperature from existing stochastic samples.

## Get an ENDF ZIP

- **On your computer.** Follow the [command-line setup](docs/get-endf.md#on-your-computer), then run the graphite example below from this repository.
- **GitHub Actions — planned.** See the [request and download workflow](docs/get-endf.md#github-actions).

```bash
mkdir -p output
python scripts/generate_sample_endf.py graphite 293.6 10 output/graphite-10.zip \
  --seed 42 --base-endf ../TARA/tests/fixtures/n_6-C-012g.jeff
```

This requests **10 graphite samples at 293.6 K**.

## Material datasets

> **Development data.** The graphite ensemble is available for testing while official datasets are prepared separately.

### Solids

<!-- BEGIN GENERATED SOLIDS -->
| Material | Stochastic samples | Reference library | Sampling basis |
| --- | ---: | --- | --- |
| [Graphite](materials/graphite.h5) | 1,000,000 | JEFF-4.0 | [Default](docs/materials.md#default-sampling) |
<!-- END GENERATED SOLIDS -->

### Liquids

<!-- BEGIN GENERATED LIQUIDS -->
| Material | Temperature (K) | Stochastic samples | Reference library | Sampling basis |
| --- | ---: | ---: | --- | --- |

No liquid datasets are currently listed.
<!-- END GENERATED LIQUIDS -->

[Dataset and sampling notes](docs/materials.md) · [Project documentation and acknowledgments](docs/project.md)
