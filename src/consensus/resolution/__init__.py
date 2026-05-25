"""Quote resolution via dimensional confinement."""

def __getattr__(name: str):
    if name == "QuoteResolver":
        from consensus.resolution.quote_resolver import QuoteResolver
        return QuoteResolver
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = ["QuoteResolver"]
