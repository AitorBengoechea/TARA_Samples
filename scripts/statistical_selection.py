"""Compatibility entry point for statistical_selection."""

if __package__:
    from ._entrypoint import forward
else:
    from _entrypoint import forward

forward(__name__, "tara_samples.selection.statistical_selection", entry="main")
