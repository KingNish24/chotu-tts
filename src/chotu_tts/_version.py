"""Single source of truth for the package version.

``pyproject.toml`` reads this file through hatchling, and the release
workflow bumps it automatically, so do not duplicate the version anywhere else.
"""

__version__ = "0.3.3"
