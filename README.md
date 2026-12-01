<div align="center">
  <img src="logo/logo_2.jpg" alt="TARA logo" width="600">
</div>

# TARA_Samples

TARA_Samples is the companion data repository for [TARA](https://github.com/AitorBengoechea/TARA). Each versioned moderator material dataset pairs thermal scattering law (TSL) templates with precomputed samples. Published bundles will be available through GitHub Releases and TARA’s download selector.

## Materials

| Material | Release status |
| --- | --- |
| Graphite | Pending publication approval |

Published versions will be listed on the [GitHub Releases page][releases].

## Dataset structure

Each material uses the same layout. The source templates live under `materials/<material>/` in Git. Each release provides the paired HDF5 files and a ZIP bundle containing those files and the templates from the release tag.

| File | Contents | Distribution |
| --- | --- | --- |
| `tsl_<material>.leapr` | LEAPR input template | Git and ZIP bundle |
| `tsl_<material>.ncmat` | NCMAT material template | Git and ZIP bundle |
| `samples.h5` | Precomputed samples | Release asset and ZIP bundle |
| `sample_information.h5` | Metadata associated with `samples.h5` | Release asset and ZIP bundle |
| `<material>-v<version>.zip` | Both templates and both HDF5 files | Release asset |
| `SHA256SUMS` | SHA-256 checksums for the ZIP and the individual HDF5 downloads | Release asset |

## Using a release

Download the ZIP for a complete dataset. If you download the HDF5 files individually, use `samples.h5` and `sample_information.h5` from the same release. Use `SHA256SUMS` to verify your downloads.

Record the material and release tag in your analysis so others can retrieve the same dataset. The release notes will document provenance, compatible TARA versions, citation guidance, and applicable reuse terms.

## Acknowledgments and funding

The European Union’s Horizon Europe programme supported TARA through the **APRENDE** project (Grant Agreement No. 101061262). The **Autorité de Sûreté Nucléaire et de Radioprotection (ASNR)** develops TARA within APRENDE’s Task 4.2 (Thermal Neutron Scattering).

<div align="center">
  <img src="logo/aprende_logo.png" alt="APRENDE project logo" width="200">
</div>

[releases]: https://github.com/AitorBengoechea/TARA_Samples/releases

<!--
After publication approval, verify these proposed URLs against the published tag and assets before adding the direct links to the table above.

[Graphite v0.1.0 release]: https://github.com/AitorBengoechea/TARA_Samples/releases/tag/graphite-v0.1.0
[Complete graphite ZIP]: https://github.com/AitorBengoechea/TARA_Samples/releases/download/graphite-v0.1.0/graphite-v0.1.0.zip
[LEAPR template]: https://github.com/AitorBengoechea/TARA_Samples/blob/graphite-v0.1.0/materials/graphite/tsl_graphite.leapr
[NCMAT template]: https://github.com/AitorBengoechea/TARA_Samples/blob/graphite-v0.1.0/materials/graphite/tsl_graphite.ncmat
[Samples HDF5]: https://github.com/AitorBengoechea/TARA_Samples/releases/download/graphite-v0.1.0/samples.h5
[Sample information HDF5]: https://github.com/AitorBengoechea/TARA_Samples/releases/download/graphite-v0.1.0/sample_information.h5
[SHA-256 checksums]: https://github.com/AitorBengoechea/TARA_Samples/releases/download/graphite-v0.1.0/SHA256SUMS
-->
