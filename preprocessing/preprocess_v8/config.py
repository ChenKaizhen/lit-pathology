"""V8 settings. Seam, outside background, alignment, normalization and H&E reuse preprocess_v6 unchanged.

Stage order: seam -> outside background -> optional C1 constant (disabled) -> distance
correction -> peak alignment -> normalization -> pseudo-H&E. No rolling ball in the workflow.
"""
from dataclasses import dataclass, field, asdict
from pathlib import Path
from .common.config import (SeamConfig, BackgroundConfig, ContourGainConfig, DomainAlignConfig,
                                  NormalizeConfig, PseudoHEConfig)

PACKAGE_ROOT = Path(__file__).resolve().parent



@dataclass
class HazeConstantConfig:
    enabled: bool = False
    # c = this percentile of C1 over labelled tissue on the working grid, after the outside surface.
    # Empirical ablation only: a tissue percentile is not an observed physical background.
    percentile: float = 10.0


@dataclass
class ContourGainV8Config(ContourGainConfig):
    dim_strength: float = 1.0
    # Shared geometry, independently estimated channel amplitudes.
    max_channel_delta_diff: float | None = None
    # A supported near-edge peak activates dimming continuously across these ratios.
    peak_activation_start_ratio: float = 1.05
    peak_activation_full_ratio: float = 1.20
    peak_min_width_um: float = 20.0
    # Isotropic smoothing of the rim-dimming field only (deep brightening keeps gain_spatial_smooth_um = 25).
    dim_spatial_smooth_um: float = 10.0


@dataclass
class PseudoHEV8Config(PseudoHEConfig):
    # Calibrated V8 rendering coefficients; keep fixed during preprocessing comparisons.
    ke: float = 3.961
    kh: float = 14.979
    c1_baseline: float = 0.0


@dataclass
class PipelineConfigV8:
    seam: SeamConfig = field(default_factory=SeamConfig)
    background: BackgroundConfig = field(default_factory=BackgroundConfig)
    c1_haze: HazeConstantConfig = field(default_factory=HazeConstantConfig)
    contour_gain: ContourGainV8Config = field(default_factory=ContourGainV8Config)
    domain_align: DomainAlignConfig = field(default_factory=DomainAlignConfig)
    normalize: NormalizeConfig = field(default_factory=NormalizeConfig)
    pseudo_he: PseudoHEV8Config = field(default_factory=PseudoHEV8Config)

    def to_dict(self):
        return asdict(self)
