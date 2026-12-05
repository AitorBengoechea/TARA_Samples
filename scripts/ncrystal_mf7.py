"""Compatibility entry point for ncrystal_mf7."""

if __package__:
    from ._entrypoint import forward
else:
    from _entrypoint import forward

forward(__name__, "tara_samples.export.ncrystal_mf7", entry="main")
