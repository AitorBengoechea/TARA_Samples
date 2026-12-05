"""Compatibility entry point for launch."""

if __package__:
    from ._entrypoint import forward
else:
    from _entrypoint import forward

forward(__name__, "tara_samples.local.launch", entry="main")
