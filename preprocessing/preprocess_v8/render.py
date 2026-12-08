"""Step 7: Beer-Lambert rendering with the calibrated V8 defaults."""
from .common.normalize_he import render_pseudo_he as _render
from .config import PseudoHEV8Config


def render_pseudo_he(pair, windows=None, cfg=None, *, already_normalized=False):
    """Use V8 calibration even when the caller omits an explicit configuration."""
    return _render(pair, windows=windows, cfg=cfg if cfg is not None else PseudoHEV8Config(),
                   already_normalized=already_normalized)

__all__ = ['render_pseudo_he']
