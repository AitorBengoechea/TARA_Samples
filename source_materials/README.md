# Source inputs

Create a directory per material containing the original `.leapr` and/or `.ncmat` input. Configure each directory in `dataset_parameters.py` using the true nuclear data library and target species. For example, use `graphite/graphite.ncmat` for an NCMAT source. If both formats are present, explicitly select the reference format. A single format provides only its native output engine.

The migration patch does not add evaluated material files. Source inputs are ignored by default to avoid accidental redistribution; already tracked files and historical commits require separate review. Only deliberately track inputs after confirming the applicable license and attribution requirements.
