"""Compatibility entry point for selection_plan."""

if __package__:
    from ._entrypoint import forward
else:
    from _entrypoint import forward

forward(__name__, "tara_samples.selection.selection_plan")
