"""User guide and settings for generating perturbed phonon spectra.

This is a user-editable configuration file; no Python development experience
is required. The same sampling settings apply to every selected material.
Choose materials, source evaluations and reference temperatures separately
in dataset_parameters.py.

How to use this file
--------------------
1. Choose the perturbation limits and the number of samples (Section 1).
2. Choose how energy domains are defined and perturbed (Sections 2-4).
3. Keep the advanced settings unchanged unless there is a specific reason
   to adjust numerical methods, memory use or storage (Sections 5-7).
4. Save the file, activate the TARA environment and submit from the project
   directory with: bash cluster_sampling/dispatch_manual.sh

Edit only the values to the right of '='. Keep quotation marks around text
options. Python uses True, False and None (case sensitive). The underscore
in a number is only a readability separator: 1_000 means 1000.

The values supplied here are the project's starting configuration, not
recommended physical uncertainty bounds for every material. Select limits
appropriate to your scientific study. Increasing the sample count or
perturbation limits does not automatically improve physical validity.
"""

# =====================================================================
# 1. Sampling size and perturbation limits (main settings)
# =====================================================================

# Maximum energy displacement of each active domain, in millielectronvolts.
# 5.0 means that requested shifts range from -5 to +5 meV (0.005 eV).
# Set to 0.0 to disable energy shifts and study amplitude changes alone.
# The final peak positions also depend on the spatial deformation operator.
MAX_ENERGY_SHIFT_MEV = 5.0

# Maximum relative change in phonon density amplitude, in percent.
# 5.0 means requested changes between -5% and +5%, not a factor of 5.
# Set to 0.0 to disable amplitude changes and study energy shifts alone.
# The final normalized spectrum need not differ pointwise by at most 5%:
# spatial deformation, smooth transitions and normalization affect it.
# At least one of the two perturbation limits must be strictly positive.
MAX_AMPLITUDE_SHIFT_PCT = 5.0

# Total number of STOCHASTIC candidates PER MATERIAL, across all sampling cases.
# The unperturbed reference is stored separately and is not included here.
# For example, 1_000 with 3 selected materials requests 3_000 candidates
# plus 3 references. Duplicate rejection may reduce the retained count.
# More cases share this same total;
# the workflow does not generate N_SAMPLES for each case.
# Use a positive integer. Start with a small pilot before a large HPC run.
# Each selected case needs at least one sample, so an excessively small
# value may be rejected when many partitions/origin settings are selected.
N_SAMPLES = 1000000

# None for official production.
# An independent 32-bit seed is generated for each material.
# The effective seed is stored in HDF5 metadata.
# Use an integer only for validation or retrospective reproduction.
RANDOM_SEED = None

# How the perturbation parameters are sampled within the specified limits:
#   "latin_hypercube" : stratifies each active parameter's range within each
#                       topology block; useful for space-filling coverage.
#   "monte_carlo"     : ordinary uniform random draws; coverage can be less
#                       even in a small ensemble.
# Neither option defines a measured physical uncertainty distribution.
SAMPLING_METHOD = "latin_hypercube"

# =====================================================================
# 2. Definition of energy domains (where perturbations are applied)
# =====================================================================

# An energy domain is an interval of the reference spectrum assigned its
# own perturbation parameters (or shared parameters in correlated modes).
#   "automatic" : TARA detects significant valleys between spectral peaks
#                 and uses them as boundaries across the reference support.
#   "manual"    : use only the energy intervals supplied below.
GRID_PARTITION_METHOD = "automatic"

# Required only with GRID_PARTITION_METHOD = "manual".
# Supply a list of (lower_energy, upper_energy) pairs in eV, NOT meV.
# Example (illustrative, not a recommended graphite partition):
# MANUAL_ENERGY_RANGES = [(0.0, 0.025), (0.045, 0.080)]
# Choose ordered, non-overlapping intervals within the reference energy
# range, with nonnegative lower bounds and upper bounds above lower bounds.
# Gaps need not be assigned their own perturbation; smooth transitions and
# normalization can still affect the final spectrum there.
# Leave as None for automatic partitioning.
MANUAL_ENERGY_RANGES = None

# Minimum valley prominence for AUTOMATIC partitioning, as a percentage of
# the maximum reference phonon density. A valley is accepted only if its
# prominence in the inverted spectrum reaches this threshold.
#   Smaller values: more sensitive to shallow valleys, usually more domains.
#   Larger values : ignore less prominent valleys, usually fewer domains.
# Valid range: greater than 0 and at most 100. TARA's default is 1.0%.
# This is not a percentage of the energy range or an amplitude perturbation.
# Manual ranges do not use this threshold, but TARA still validates its value.
AUTOMATIC_PARTITION_PROMINENCE_PCT = 1.0

# How the domain partition changes between samples. If P is the number of
# automatically detected domains, TARA's Top-K procedure ranks the original
# domains by integrated phonon density and merges intervals using the
# selected boundaries. It does not randomly choose individual valleys.
#
#   "systematic"    : project default. Include the full partition (P) and
#                     each coarser Top-K partition with K = 2, ..., P-1.
#                     Each is a separate sampling case. Divide N_SAMPLES
#                     using a 50/50 hybrid of equal allocation and allocation
#                     proportional to independent domain variables. Other
#                     correlation modes use equal allocation.
#   "fixed"         : use the full original partition for every sample.
#   "deterministic" : TARA's native sweep through coarser Top-K partitions
#                     (K = 2, ..., P-1) within one sampling case per origin
#                     setting. Unlike systematic, it excludes the full
#                     partition when P > 2.
#   "random"        : TARA randomly selects K between 2 and P for each
#                     consecutive block of samples; repeats are possible.
#                     It does not guarantee coverage of every K.
#
# Example: P = 5 gives systematic cases with 5, 2, 3 and 4 domains.
# For P <= 2 there is no coarser sweep and the original partition is used.
# With manual ranges, TARA keeps the supplied intervals; changing the
# splitting strategy does not merge them into new partitions. Prefer fixed
# when using manual ranges to avoid redundant topology blocks.
DOMAIN_SPLITTING_STRATEGY = "systematic"

# =====================================================================
# 3. Relationships between perturbations
# =====================================================================

# Correlation BETWEEN energy domains, for each type of perturbation:
#   "independent"  : each domain receives its own stochastic multiplier.
#   "random_group" : one stochastic multiplier is shared by ALL domains
#                    of the same sample, not several randomly formed groups.
# The choice controls the assigned perturbations, not the measured
# correlation of final peak heights or positions.
CORRELATION_STRATEGY = "independent"

# Relationship BETWEEN energy shifts and amplitude changes:
#   "independent" : draw separate stochastic multipliers for the two types.
#   "coupled"     : reuse the energy multiplier for the amplitude change.
# Example: a coupled multiplier of +0.5 with limits of 5 meV and 5% gives
# a requested +2.5 meV energy shift and +2.5% amplitude change.
# Coupling is separate from the correlation between different domains.
VARIABLE_COUPLING = "independent"

# =====================================================================
# 4. Low-energy behavior
# =====================================================================

# Whether spatial deformation is anchored at the zero-energy origin.
#   True          : keep the acoustic origin fixed during energy shifts.
#   False         : allow the low-energy region to deform without that
#                   additional anchor. Output spectra still start at zero.
#   (True, False) : generate separate cases for both choices, for every
#                   selected partition. N_SAMPLES is still the total per
#                   material, so each case receives fewer samples.
# For example, four systematic partitions with both choices give eight cases.
# When paired cases have equal sample counts, they share the same random
# design to facilitate comparison of the effect of origin freezing.
FREEZE_ORIGIN = True

# =====================================================================
# 5. Numerical perturbation methods (advanced scientific settings)
# =====================================================================

# How the amplitude of the spectrum is modified before spatial deformation:
#   "fast"    : direct scaling within each domain with smooth boundary
#               transitions. Suitable for large ensembles.
#   "precise" : constrained B-spline fitting and coefficient perturbation.
#               Uses a different numerical representation and can require
#               substantially more initialization/computation time.
# These methods are not interchangeable performance switches: they can
# produce different spectra from identical assigned perturbations.
AMPLITUDE_METHOD = "fast"

# How the energy coordinates of the spectrum are deformed:
#   "diffeomorphic" : smooth coordinate warping to displace spectral features.
#   "crossfade"     : valley-aware segment translation and blending.
# Both are existing TARA methods. Choose the operator appropriate to the
# scientific study; changing it changes the mathematical sampling model.
SPATIAL_METHOD = "diffeomorphic"

# Normalize the reference phonon density to unit integrated area when it
# is constructed directly by this workflow's reference reader.
# Keep True for physical dataset generation. False skips that normalization
# and can produce an inappropriate reference for nuclear data calculations.
# This setting is not a switch for normalization of stochastic samples:
# TARA's current stochastic generation always normalizes each sample.
# LEAPR liquid references use the material adapter's normalization instead.
AUTO_NORMALIZE = True

# =====================================================================
# 6. HPC memory and storage performance (advanced operational settings)
# =====================================================================

# Number of spectra evaluated together in TARA's numerical batches.
# Use a positive integer. Smaller batches reduce temporary work-array
# memory but may reduce throughput. Larger batches may improve vectorized
# performance if sufficient memory is available. TARA streams these batches
# without assembling the full case density matrix.
# Batch size controls numerical evaluation, not the intended random design.
BATCH_SIZE = 512

# Number of sample rows per HDF5 storage chunk (positive integer).
# HDF5 uses lossless compression in this workflow. Larger chunks can help
# sequential reads/writes; smaller chunks can reduce work for random access
# to individual samples. This setting does not change sampling physics.
HDF5_CHUNK_ROWS = 64

# Safety limit on the estimated float64 density matrix for ONE numerical batch,
# in MiB (1 MiB = 1,048,576 bytes). 1024 MiB = 1 GiB.
# The job rejects batches exceeding this estimate before generating the case.
# This is NOT a total RAM limit: temporary arrays, mathematical operators,
# complete topology-level random designs, input reconstruction and HDF5
# buffers also require memory. Ensemble characterization additionally uses
# a temporary disk-backed matrix and per-property aggregation work arrays.
# Reserve 8 * effective N_SAMPLES * 30 bytes on the staging filesystem
# per material (240 MB for 1,000,000 candidates), plus HDF5 storage.
# Use a positive value, or None to disable the check (not recommended).
# If exceeded, reduce BATCH_SIZE or increase the limit only after confirming
# that the Slurm memory allocation can accommodate the entire calculation.
MAX_BATCH_MATRIX_MIB = 1024

# =====================================================================
# 7. Compatibility and output layout (normally leave unchanged)
# =====================================================================

# Legacy TARA compatibility flag recorded in sampling metadata. It does not
# select an alternative numerical grid layout in the current sampler.
SHARED_GRID_STRUCTURE = True

# Legacy TARA amplitude flag. The actual amplitude operator is selected
# by AMPLITUDE_METHOD above, not by this Boolean. Keep the existing value.
FAST_AMPLITUDE_CONFIG = True

# Published datasets contain one compact HDF5 file per material, named
# generated_materials/<material_id>.h5. There are no configurable output filenames.
# The reference, stochastic parameters, reconstruction metadata and physical
# reference/ensemble thermodynamic summaries are stored permanently.
# Individual spectra and per-sample thermodynamic values are not persisted.
# TARA reconstructs individual spectra when needed. Generation streams
# numerical batches; complete topology-level multipliers are still held in RAM.
# Existing v0.3.x material directories are not modified or migrated.
