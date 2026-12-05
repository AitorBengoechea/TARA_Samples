"""Compatibility entry point for parallel_tasks."""

if __package__:
    from ._entrypoint import forward
else:
    from _entrypoint import forward

forward(__name__, "tara_samples.execution.parallel_tasks")
