"""Native TARA thermodynamic result contract, not a physical-unit converter.

The caller prepares the eV grid, inverse-eV density rows, physical support
lengths, ordered properties, temperature and mass and owns calculator lifetime.
TARA evaluates the supplied scale unchanged. The caller binds result rows to
sample IDs/accepted indices and, only for publication, converts physical units.
"""


def checked_native_values(values, shape, *, invalid, nonfinite=None):
    """Require exact row/column shape, real numeric input and finite float64 output."""
    import numpy as np

    values = np.asarray(values)
    if values.shape != shape or values.dtype.kind not in "fiu":
        raise ValueError(invalid)
    with np.errstate(over="ignore"):
        values = values.astype(np.float64, copy=False)
    if not np.isfinite(values).all():
        raise ValueError(invalid if nonfinite is None else nonfinite)
    return values
