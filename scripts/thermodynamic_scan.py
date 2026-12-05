"""Compatibility entry point for thermodynamic_scan."""

if __package__:
    from ._entrypoint import forward
else:
    from _entrypoint import forward

forward(__name__, "tara_samples.selection.thermodynamic_scan", entry="main")
