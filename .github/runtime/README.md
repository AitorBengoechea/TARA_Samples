# TARA runtime

The public [TARA runtime image](https://github.com/AitorBengoechea/TARA_Samples/pkgs/container/tara_samples-runtime) bundles Python 3.13, TARA and its Python dependencies, NCrystal with the Liquids plugin, and NJOY2016. The existing `verified` image passed the runtime smoke tests at publication. Compatibility with compact HDF5 reconstruction and ENDF generation from those datasets still needs to be validated.

## Publishing

**Publish TARA runtime** is configured to run at 04:17 UTC on the first day of each month and by manual dispatch. Rebuilding requires restoring `.github/runtime/Dockerfile` and `.github/runtime/smoke-test.sh`, which are missing from the current branch.

The workflow resolves the TARA default branch to one commit. It is designed to build and smoke-test the image, publish a candidate tag, then pull and smoke-test that image by digest before updating `verified`. It records the image digest and TARA revision in the workflow summary.

The historical **Verify pinned TARA runtime** pull request workflow is absent from the current branch. The active pull request check runs the standalone sample-filter tests.
