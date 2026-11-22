"""Backward-compatible import path.

The implementation now lives in :mod:`stellarSpecModel.grid` so that the
package attribute ``stellarSpecModel.SpecGrid`` can be the class itself.
"""

from .grid import SpecGrid

__all__ = ['SpecGrid']
