"""Compatibility entry point for generate_sample_endf."""

if __package__:
    from ._entrypoint import forward
else:
    from _entrypoint import forward

forward(__name__, "tara_samples.export.generate_sample_endf", entry="main")
