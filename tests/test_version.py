"""The version a checkout reports without installed metadata is the one in pyproject.toml."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_version_fallback_matches_pyproject():
    project = re.search(r'^version = "([^"]+)"', (ROOT / "pyproject.toml").read_text(), re.M).group(1)
    fallback = re.search(r'except PackageNotFoundError:.*\n\s+__version__ = "([^"]+)"',
                         (ROOT / "rose" / "__init__.py").read_text()).group(1)
    assert fallback == project
