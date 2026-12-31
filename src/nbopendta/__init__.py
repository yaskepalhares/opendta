"""Jupyter kernel for OpenDTA."""

from importlib.metadata import PackageNotFoundError, version


def _version(*names: str) -> str:
    for name in names:
        try:
            return version(name)
        except PackageNotFoundError:
            continue
    return "unknown"


# Inside the OpenDTA repository the kernel ships in the ``opendta``
# distribution; a standalone ``nbopendta`` install has its own metadata.
__version__ = _version("nbopendta", "opendta")
