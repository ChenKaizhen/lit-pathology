"""Step 2: estimate an additive surface from outside-tissue samples only.

This is the V6 masked smooth surface, not a Gaussian tissue-gain field.
No rolling-ball subtraction is applied in the V8 workflow.
"""
from .common.background import subtract_background_pair, subtract_smooth_surface

__all__ = ['subtract_background_pair', 'subtract_smooth_surface']
