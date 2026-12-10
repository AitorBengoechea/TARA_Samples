# ENDF runtime

[Generate ENDF ZIP](../workflows/generate-endf.yml) runs in TARA’s public [CI runtime image](https://github.com/AitorBengoechea/TARA/pkgs/container/tara-ci), pinned by digest. The image provides Python, NJOY and its system libraries, NCrystal, endf-parserpy, and TARA’s scientific dependencies. TARA maintains the [Dockerfile](https://github.com/AitorBengoechea/TARA/blob/main/.github/ci/Dockerfile) and the image publication workflow.

The export uses one runner and one shared runtime container. It checks out current TARA `main` once, installs that exact commit with its declared dependencies, checks package consistency and verifies the installed VCS revision, and uses that same checkout’s neutron ENDF file for the ACE spot check. Selection, generation, validation and packaging run as separate visible steps in the same job. Intermediate files stay in the shared workspace; selection and validation records pass through step outputs. Only the validated final ZIP is uploaded. Pip can fetch TARA’s build backend in its temporary build environment. The ZIP manifest records the image digest, TARA commit, and NJOY executable checksum.

## Updating the runtime

The scientific source follows TARA `main` automatically. The image digest remains independent: update it when the base runtime or native dependencies require it. Use a digest verified by TARA's runtime publishing workflow so public forks can pull it. A run records its exact TARA checkout, not a moving branch name.

When qualifying a changed scientific runtime or container, run the graphite example at 293.6 K and confirm that the uploaded ZIP contains the selected ENDF files and that the ACE spot check passed. The hosted workflow uses the native NJOY path. For the local experimental writer, see the [qualified NCrystal and endf-parserpy versions](../../docs/tara_samples/endf_export.md#experimental-one-pass-writer).
