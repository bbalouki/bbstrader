"""
Simplified Investment & Trading Toolkit with Python & C++

"""

__author__ = "Bertin Balouki SIMYELI"
__copyright__ = "2023-2027 Bertin Balouki SIMYELI"
__email__ = "bbsimyeli@gmail.com"
__license__ = "MIT"

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("bbstrader")
except PackageNotFoundError:
    __version__ = "unknown"


from bbstrader import (
    btengine,  # noqa: F401
    compat,  # noqa: F401
    core,  # noqa: F401
    metatrader,  # noqa: F401
    models,  # noqa: F401
    trading,  # noqa: F401
)
from bbstrader.config import config_logger  # noqa: F401

version = __version__
