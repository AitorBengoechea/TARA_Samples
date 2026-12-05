"""Compatibility entry point for application_window."""

if __package__:
    from ._entrypoint import forward
else:
    from _entrypoint import forward

forward(__name__, "tara_samples.local.application_window")
