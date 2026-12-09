"""Local TARA Samples application modules."""


def __getattr__(name):
    """Load the portable API lazily; bootstrap needs only the standard library."""
    if name == "Ensemble":
        from .ensemble import Ensemble
        return Ensemble
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
