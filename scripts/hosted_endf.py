"""Compatibility entry point for hosted_endf."""

if __package__:
    from ._entrypoint import forward
else:
    from _entrypoint import forward

forward(__name__, "tara_samples.export.hosted_endf", entry="main")
