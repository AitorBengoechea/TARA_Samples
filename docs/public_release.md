# Public release and migration checklist

This candidate integrates the validated generator into the existing public repository. The original SHA-1 history is preserved separately in a Git bundle; the public SHA-256 history is preserved in the destination checkout. Do not overwrite or force-push the remote. Before publishing, verify all of the following.

- Run the full tests with the compatible TARA implementation and verify live NJOY/NCrystal acceptance on a small representative material run.
- Coordinate TARA and TARA_Samples releases and verify replay against TARA `main`. Preserve compatibility with supported published datasets. Record the exact TARA implementation used for generation and test and record all resolved dependencies, including the Liquids plugin revision. CI does not execute live ENDF engines.
- The maintainer has adopted Apache-2.0 for the software in `LICENSE`. Confirm applicable copyright notices and the SPDX license declaration in `pyproject.toml`; review third-party software separately.
- Maintain the software citation in the [README](../README.md#citation). Confirm author attribution before the final release and add a DOI only if one is assigned. Do not invent author details, a DOI or ORCID.
- Review all source files, generated datasets, third-party notices and Git history for private paths, credentials, confidential information and redistribution rights. Source inputs may carry library-specific terms. CC BY 4.0 is a possible data license only if all rights holders and upstream terms allow it. Data licensing is independent of software licensing.
- A `.gitignore` does not untrack files or remove history. Use `git ls-files source_materials materials` and inspect earlier commits. If historical content cannot be published, prepare a reviewed clean public history instead of pushing the private one. Do not delete the original private history.
- Ensure the README's development status is updated only after the actual release checks pass. Archive a reviewed dependency snapshot. Publish approved software tags and data assets separately. Record checksums and cite the evaluation sources; register a DOI with a scientific archive when appropriate.

Development material inputs and generated datasets are test data. Review and update them separately before a scientific dataset release. Before making the software repository public, still check that any test files already in Git history are authorized for public redistribution and contain no confidential information.

## Publish the reviewed integration branch

Work in the cloned public `TARA_Samples` repository on branch `v.0.5.0`. Retain the original SHA-1 bundle separately; do not try to fetch its objects into the SHA-256 repository. Review the staged paths and diff before committing, including checks that unreviewed graphite input files and generated datasets are not staged.

```bash
git status
git branch --show-current
git remote -v
git diff --cached --stat
```

After review and local tests, push the integration branch with `git push -u origin v.0.5.0`. Open a pull request into `main`; merge only after the required checks pass. Tag the release after merging. Use the public checkout for future development and pull the approved revision on the HPC. Keep the existing HPC workspace and input files intact until migration is verified.

## Continuous integration

The standalone filter workflow tests only `test_filter_samples.py`. The metadata job installs only the project dependencies and exercises workflow tests; the full replay job installs TARA from `main`, logs the resolved commit and fails on any skipped generation test. No repository variable is needed. Changes in TARA must be coordinated with TARA_Samples; a TARA-only push does not automatically trigger this workflow, so use its manual dispatch to verify such changes. The remote must allow the runner to fetch the upstream repository and its dependencies. Use the full CI job as a required check after it has passed on the actual repository. CI does not prove native-engine acceptance. Public dataset release gates remain separate from software tests. The runtime publication workflow is manual-only until its missing Dockerfile and smoke-test script are restored and independently verified.
