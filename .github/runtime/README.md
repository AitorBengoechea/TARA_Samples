# ENDF runtime

[Generate ENDF ZIP](../workflows/generate-endf.yml) runs in TARA’s public [CI runtime image](https://github.com/AitorBengoechea/TARA/pkgs/container/tara-ci), pinned by digest. The image provides Python, NJOY and its system libraries, NCrystal, endf-parserpy, and TARA’s scientific dependencies. TARA maintains the [Dockerfile](https://github.com/AitorBengoechea/TARA/blob/main/.github/ci/Dockerfile) and the image publication workflow.

The selection job uses the shared runtime to read the dataset metadata. The generation and validation jobs each check out the same selected TARA commit and install it without resolving scientific dependencies. Validation uses that checkout’s neutron ENDF file for the ACE spot check. The jobs transfer the generated files as a one-day intermediate artifact explicitly marked unvalidated; only the final publication job creates the validated ZIP. Selection and validation records are passed as job outputs. Pip can fetch TARA’s build backend in its temporary build environment. The ZIP manifest records the image digest, TARA commit, and NJOY executable checksum.

## Updating the runtime

The workflow has two independent pins. Update `TARA_REVISION` to change the scientific code. Update the container image digest when a new set of dependencies is needed. Use a digest verified by TARA's runtime publishing workflow so public forks can pull it.

After changing either pin, run the graphite example at 293.6 K and confirm that the uploaded ZIP contains the selected ENDF files and that the ACE spot check passed. The hosted workflow uses the native NJOY path. For the local experimental writer, see the [qualified NCrystal and endf-parserpy versions](../../docs/mf7-export.md#experimental-one-pass-writer).
