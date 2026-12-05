"""Compatibility entry point for setup_local."""

if __package__:
    from ._entrypoint import forward
else:
    from _entrypoint import forward

forward(__name__, "tara_samples.local.setup_local", entry="main")
