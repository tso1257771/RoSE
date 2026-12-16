"""RoSE, the Romanian SEismic dataset in SeisBench format, and the published pickers."""

from importlib import import_module
from importlib.metadata import PackageNotFoundError, version as _pkg_version

try:
    __version__ = _pkg_version("rose-seismic")
except PackageNotFoundError:  # run from a checkout that is not installed
    __version__ = "0.7.0"     # keep equal to the version in pyproject.toml

# Resolved on first use, so that `rose.qc` and `rose.splits` import without
# SeisBench, ObsPy and h5py.
_LAZY = {
    "RoSE": ".dataset",
    "convert_year": ".convert",
    "convert_all": ".convert",
    "load_eqt_rose": ".pickers",
    "load_phasenet_rose": ".pickers",
    "load_redpan_tf60": ".pickers",
    "qc": None,
    "splits": None,
}

__all__ = [
    "RoSE",
    "convert_year",
    "convert_all",
    "load_eqt_rose",
    "load_phasenet_rose",
    "load_redpan_tf60",
    "qc",
    "splits",
    "__version__",
]


def __getattr__(name):
    if name not in _LAZY:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    where = _LAZY[name]
    try:
        if where is None:                       # a submodule of its own
            value = import_module(f".{name}", __name__)
        else:
            value = getattr(import_module(where, __name__), name)
    except ImportError as exc:
        # Only the dataset and picker names need SeisBench, ObsPy and h5py.
        if where is None:
            raise
        missing = getattr(exc, "name", None) or "a dependency"
        raise ImportError(
            f"rose.{name} needs {missing}, which is not installed. Install the "
            "package with its dependencies as described under Install in README.md."
        ) from exc
    globals()[name] = value                     # resolve once
    return value


def __dir__():
    return sorted(__all__)
