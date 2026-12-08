# NCrystal MF7 export

The command-line workflow also accepts `--backend ncrystal` for solid monoatomic datasets with stored NCrystal reconstruction parameters. It uses TARA to reconstruct the published sample IDs and prepare their VDOS for NCrystal. The command continues to use native NJOY by default. The GitHub Actions pilot uses the existing NJOY route.

## Export graphite

```bash
mkdir -p output
python -m tara_samples.export.generate_sample_endf graphite 293.6 10 output/graphite-ncrystal.zip \
  --backend ncrystal --seed 42 --base-endf ../TARA/tests/fixtures/n_6-C-012g.jeff
```

By default NCrystal writes the ENDF files with its native writer. The archive contains eleven ENDF files under `samples/`: the native reference `sample_0.endf` and ten stochastic files `sample_1.endf` through `sample_10.endf`. At the archive root, `report.html` provides the offline evaluation report and `manifest.json` maps export indices to original dataset sample IDs. As in the NJOY route, one stochastic file must pass TARA’s NJOY ACE conversion before the ZIP is published.

## Experimental one-pass writer

To try the one-pass writer, install **NCrystal 4.4.6** and **endf-parserpy 0.19.0**, choose a new ZIP filename, and add `--sample-writer one_pass` to the NCrystal command. This writer is qualified for the graphite development fixture. The default elastic mode is `mixed`. Use `--elastic-mode` to request `greater` or `scaled`.

The first stochastic sample goes through both writers using the same prepared NCMAT path and converter options. The files must match byte for byte before the remaining samples are written. A separate process installs the private writer hook. NCrystal still calculates the evaluation for each sample. The experimental writer reuses the already formatted MF7 records and replaces the MF1 directory span with the corrected records.

The manifest records the requested and encoded temperatures, selected IDs, reference and sample roles, runtime versions, elastic mode, NCMAT and ENDF digests, and the two control digests. A runtime mismatch, failed comparison, invalid tape, or failed ACE conversion stops the job before the ZIP becomes available. The comparison and extra process startup add overhead, especially for small requests.

## Reproduce the byte comparison

With the qualified dependencies and published graphite dataset available, run:

```bash
TARA_SAMPLES_NATIVE_MF7=1 python -m unittest discover -s tests/samples_tests -t . -p test_ncrystal_mf7.py -v
```

This compares complete stochastic ENDF files generated from identical prepared inputs at 293.6 K and 600 K. Pair files on the same prepared NCMAT path because separate runs can record different input paths in the ENDF description.
