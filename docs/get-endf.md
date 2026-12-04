# Get ENDF files

Choose a material from the [dataset catalogue](../README.md#material-datasets), a calculation temperature in kelvin, and the number of stochastic samples. The result is a ZIP of ENDF files containing MF 7 data.

## On your computer

1. Clone TARA_Samples so the matching manifest and HDF5 file are available together.
2. Set up Python 3.13 or later with [TARA and its dependencies](https://github.com/AitorBengoechea/TARA), including PyTables. Install [NJOY2016](https://github.com/njoy/NJOY2016) and put the executable on your PATH, or supply its path with `--njoy`.
3. Locate a matching base neutron ENDF evaluation for the ACE validation. The [graphite example](materials.md#graphite) uses the C-12 evaluation in TARA's test fixtures.
4. From the TARA_Samples checkout, run the command below. Adjust the material ID, temperature, count, output filename, and base evaluation for your request.

```bash
mkdir -p output
python scripts/generate_sample_endf.py graphite 293.6 10 output/graphite-10.zip \
  --seed 42 --base-endf ../TARA/tests/fixtures/n_6-C-012g.jeff
```

The output directory must exist and the ZIP filename must be new. The command selects stochastic IDs without replacement. Pass a seed to repeat the selection or omit it to draw a fresh subset. The ZIP contains one ENDF file per selected sample and a manifest recording selection, temperatures, runtime and dataset provenance, and the ACE validation result.

TARA checks each file for MF 7 / MT 4 and its encoded temperature. It then uses NJOY to convert one of the files to ACE. The ACE file is a temporary validation output. The ZIP is published after all checks pass.

## GitHub Actions

**Status — planned.** The current repository workflows run tests and publish the runtime. ENDF generation is available through the command line.

The planned workflow will accept material, calculation temperature in kelvin, and sample count. It will run the same generation and validation command and make the ZIP available as a workflow artifact. For each dataset, the [dataset notes](materials.md) will indicate when the hosted route is available.

Manual workflow dispatch requires repository write access. A public request mechanism is a separate step for users who have read access. When a ZIP is published as an artifact, signed-in readers can download it from the workflow run while the artifact is retained. [Manual dispatch](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/manually-run-a-workflow) · [Artifact downloads](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/download-workflow-artifacts)
