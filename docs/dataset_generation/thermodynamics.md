# Physical thermodynamics and numerical uniqueness

[← Dataset generation](../generator.md)

## Numerical uniqueness

Before compressing a topology block, the generator compares each standardized candidate with the reference and previously accepted candidates for the same material. All ten thermodynamic descriptors must match within a symmetric relative tolerance of 1e-8 for rejection (thermal calculations at 293.6 K). The MSD descriptor uses the fixed numerical mass of 1 amu; this is not the physical atomic mass. The first accepted member is kept, without replacement draws. Empty cases are omitted, and an entirely empty stochastic ensemble is not published. Accepted IDs are contiguous. The manifest records candidate, accepted and rejected counts and verification criteria; HDF5 also preserves candidate cases and acceptance IDs. The duplicate index and individual descriptors are temporary.

## Reference thermodynamics

New fixed-VDOS solid datasets contain 30 physical values under
`/reference/thermodynamics`, calculated once for reference sample ID 0.
`temperatures_k` is `[293.6, 600, 900, 1200]` in K. Each property and the
temperature array have a `unit` attribute. Temperature-independent values
are scalar float64 datasets; temperature-dependent arrays are float64 with
one entry per temperature in that order.

| Dataset name | Unit | Temperature dependence |
|---|---|---|
| `zero_point_energy` | `meV/atom` | Independent |
| `moment_minus_2` | `meV^-2` | Independent |
| `moment_minus_1` | `meV^-1` | Independent |
| `moment_1` | `meV` | Independent |
| `moment_2` | `meV^2` | Independent |
| `log_moment` | `meV` | Independent |
| `cv` | `J/(mol*K)` | Dependent |
| `entropy` | `J/(mol*K)` | Dependent |
| `internal_energy` | `kJ/mol` | Dependent |
| `msd` | `angstrom^2` | Dependent |
| `free_energy` | `kJ/mol` | Dependent |
| `teff` | `K` | Dependent |

The native TARA batch calculator is used with the unit-normalized,
direction-averaged atomic VDOS under the harmonic fixed-VDOS approximation.
Extensive vibrational quantities refer to three modes per sampled atom;
molar values refer to one mole of sampled atoms, not formula units. The
logarithmic moment is a geometric-mean energy; MSD is one-dimensional.
Heat capacity is at constant volume. The temperatures are calculation
conditions, not claims about material stability. The atomic mass comes
from the selected reference's NCrystal AtomData or LEAPR principal-scatterer
AWR multiplied by the neutron mass in amu, not an auxiliary library.
Positive-origin spectra use TARA's Debye continuation and normalization
for the calculation without altering the stored reference arrays.

The thermodynamics group attributes include `sample_id`, `atom_label`,
`mass_amu`, `mass_source`, `reference_format`, `tara_version`, `model`,
`vdos_basis`, `molar_basis`, `msd_convention`, `debye_continuation_applied`
and `integration_area_before_normalization`. Source file identity remains
in root `metadata_json`. New characterized files set
`has_reference_thermodynamics=true` in that metadata. Readers must allow
older schema-6 files without this group or flag. A file requiring the group
must pass characterization storage checks before publication. Schema 6,
reference arrays, stochastic multipliers and replay conventions are unchanged.
Individual stochastic thermodynamic properties are not persisted.

## Ensemble thermodynamics

For fixed-VDOS solid production, the same 30 physical quantities and units
listed above are evaluated for all accepted stochastic samples. The population
excludes reference ID 0 and rejected duplicates, and each accepted row has
equal weight. Values are accumulated in accepted sample-ID order. For
zero-origin normalized rows, the existing ten duplicate-detection descriptors
are reused with the physical unit conversions and actual sampled species mass;
free energy and effective temperature at 293.6 K are derived from the
corresponding physical quantities. Remaining temperatures use TARA native
batch calculations. Positive-origin rows use the full native calculation after
the same Debye continuation and normalization as reference characterization.
The duplicate-detection tolerance and selection policy are unchanged.

For each property and temperature, the persisted population statistics are
mean, standard deviation, variance (ddof=0), skewness, excess kurtosis,
minimum, maximum, median and empirical percentiles. Percentiles use NumPy's
linear interpolation (Hyndman–Fan type 7), at levels
`0.1, 1, 2.5, 5, 16, 25, 50, 75, 84, 95, 97.5, 99, 99.9` percent.
Constant populations (including a singleton) have zero variance and standard
deviation and undefined skewness and excess kurtosis. The latter are stored
as NaN with a `defined=false` attribute, not as zero.

For finite, nonconstant populations with a positive standard deviation, its
square can correctly round to zero at float64 precision. Such populations
retain their defined moments and nondegenerate histogram. Overflow and
nonfinite results remain errors.

Relative percentage deviations use `100 * (sample - reference) / abs(reference)`.
When the reference is exactly zero, no relative distribution is defined;
no relative statistics or relative histogram edges are stored. No nonzero
reference is thresholded to zero. Nonfinite observations are rejected, not
silently dropped. Statistics and edges use float64; histogram counts use int64.

Each nonconstant population has 200 equally spaced physical bins spanning
its observed minimum to maximum. Bins are left-closed and right-open except
for the final bin, which includes the maximum. Relative edges are obtained
by transforming the physical edges; the counts are shared. Constant
populations are stored as a point mass (one count and two identical edges),
not as a finite-width density. Counts sum to the accepted sample count.

The group `/ensemble/thermodynamics` stores `accepted_samples` and the
population, weighting, statistical, histogram, relative-deviation and
precision conventions as attributes. The `temperatures_k` and `percentiles`
arrays define the temperature and percentile grids. Property names are the
same as in the reference table. Independent properties have a direct property
group; dependent properties have `t_0000` through `t_0003` child groups with
a `temperature_k` attribute matching the grid order. Each such property group
has `unit` and `relative_available` attributes and contains:

```text
physical/
  mean, std, variance, skewness, excess_kurtosis
  minimum, maximum, median
  percentile_values
relative/                         # same statistics, only if reference != 0
histogram/
  counts                          # int64
  physical_bin_edges              # float64
  relative_bin_edges              # float64, only if reference != 0
  @degenerate
  @n_bins
```

All statistic arrays except `percentile_values` are scalars. Each array has a
`unit` attribute: variance uses the square of the corresponding unit,
standardized moments and counts are dimensionless (`1`), and relative
statistics use percent (or squared percent for variance). The reference value
is read from `/reference/thermodynamics`, rather than duplicated in every
ensemble group. New solid datasets set `has_ensemble_thermodynamics=true`
in root `metadata_json`. Older schema-6 files may omit the group and flag;
new solid production requires both. Individual property rows are temporary
and are not published. Bivariate visualization and nonlinear dependence
characterization are not currently supplied.

## Thermodynamic coverage selection for XS characterization

The generator's temporary accepted-property matrix can be passed directly to
`dataset_generation.analysis.kennard_stone.select_xs_sample_ids`. The selector
returns increasing, unique original stochastic IDs per characterization
temperature, in the existing temperature order (293.6, 600, 900, 1200 K).
Row zero of the matrix corresponds to sample ID 1; the independent reference
is not included. When the requested count exceeds the accepted population,
all accepted IDs are returned.

At each temperature, the six independent and six applicable dependent
properties are standardized using the complete accepted population
(population standard deviation, ddof=0). Constant columns contribute zero
distance. The initial point is farthest from the standardized centroid,
and the second is farthest from that point. This deterministic initialization
approximates the globally farthest pair. Subsequent steps maximize the minimum
squared Euclidean distance to the selected set, with exact ties resolved by
the lowest original ID.

This coverage-oriented selection intentionally does not preserve probability
density; it cannot establish the complete ensemble's XS distribution or
guarantee that its extrema are captured. Auxiliary memory scales linearly
with the accepted population: one temperature-specific standardized matrix,
two one-dimensional distance arrays and one-column standardization
temporaries. No all-pairs distance matrix is constructed.

XS-D01 provides only the selector. Native XS calculation and persistence are
introduced separately; no generation output or existing HDF5 contract is
changed by this step.
