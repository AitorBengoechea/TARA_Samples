"""Command-line entry point for the standalone dataset generator."""
import sys
from dataset_generation.workflow import production as _implementation

if __name__ == "__main__":
    _implementation.main()
else:
    # Preserve the existing import interface without a duplicate implementation.
    sys.modules[__name__] = _implementation
