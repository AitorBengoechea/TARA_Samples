# TARA runtime

The runtime bundles Python 3.13, TARA and its Python dependencies, NCrystal with the Liquids plugin, and NJOY2016. Each publish run resolves the current public TARA default branch to one commit and records it in the image and workflow summary. The Dockerfile controls the Python version and NJOY release.

## Pull requests

Opening, reopening, or updating a pull request targeting `main` runs **Verify pinned TARA runtime**. The job resolves the `verified` GHCR tag to an exact digest and smoke-tests that image without installing dependencies. To check a specific older digest, run the workflow manually with that value.

## Publishing

**Publish TARA runtime** is scheduled for 04:17 UTC on the first day of each month. Maintainers can also run it manually from the Actions tab. It builds and tests the image, pushes a candidate tag, then pulls and tests the candidate by digest. It advances the `verified` tag only after that check passes. The previous verified image stays available if the build or candidate verification fails.

The first successful publish creates the GHCR package. Set its visibility to **Public** so pull requests from forks can pull it without credentials. A maintainer can run the publish workflow manually from `main` to bootstrap the package if needed.
