"""Editable parameters for the six-stage, single-layer workflow."""
from dataclasses import dataclass, field, asdict
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
REFERENCE_DIR = PACKAGE_ROOT / 'assets'
# Reference files are named by preparation key: settings changes never overwrite an older reference.
REFERENCE_PREFIX = 'reference_21592F_v6_fitted_peak'
DEFAULT_REFERENCE_STACK_PATH = r'D:\Exp\006Pathology\reference_data\26BX21592F_2nd_1-1_520_638_5um_StitchResult_Sub_1\multiview_0'
DEFAULT_CASE = r'D:\Exp\006Pathology\22143I_StitchResult_Sub_1\multiview_0'

@dataclass
class SeamConfig:
    enabled: bool = True
    estimator: str = 'local'  # 'local' re-estimates each layer; 'review' uses saved gains.
    band_um: tuple = (20.0, 120.0)
    ramp_um: float = 80.0
    along_window_um: float = 300.0
    max_gain: float = 1.5
    strength: float = 1.0
    offset_percentile: float = 5.0
    min_samples: int = 16
    strip_rows: int = 192

@dataclass
class BackgroundConfig:
    sigma_um: float = 800.0
    robust_iterations: int = 2
    dilate_um: float = 60.0
    working_size: int = 1024
    min_bg_pixels: int = 32
    clip: bool = True
    strip_rows: int = 192
    enabled: bool = True

@dataclass
class C1HazeConfig:
    enabled: bool = True
    radius_um: float = 500.0
    downsample: int | None = None
    height: float | None = None
    clip: bool = True
    strip_rows: int = 192

@dataclass
class ContourGainConfig:
    working_size: int = 1024
    min_region_area_mm2: float = 0.02
    bin_width_um: float = 10.0
    min_bin_samples: int = 32
    min_segment_bin_samples: int = 16
    profile_smooth_um: float = 10.0
    fit_min_distance_um: float = 10.0  # skip only the first 0-10 um partial-volume bin
    peak_search_max_um: float = 150.0  # rim peak is searched only near the edge
    segment_length_um: float = 600.0  # perimeter segment length (~0.6 mm)
    segment_smooth_sigma: float = 0.5  # cyclic Gaussian smoothing across segments
    ref_min_distance_um: float = 350.0  # depth threshold for local core reference
    ref_max_distance_um: float = 700.0  # upper bound for local core reference band
    min_ref_samples: int = 64
    gain_spatial_smooth_um: float = 25.0  # in-region spatial smoothing of log-gain
    strength: float = 0.7
    dim_strength: float = 0.90
    dim_max_distance_um: float = 450.0  # no dimming deeper than this
    dim_taper_um: float = 80.0
    max_channel_delta_diff: float = 0.12  # cap |dim_log_gain(C1) - dim_log_gain(C0)|
    min_gain: float = 0.25
    max_gain: float = 2.0
    outside_taper_um: float = 40.0
    strip_rows: int = 192
    enabled: bool = True

@dataclass
class E6Config:
    working_size: int = 512
    scale: float = 0.045
    bins: int = 128
    min_gain: float = 0.04
    max_gain: float = 8.0
    log_output_span: float = 1.4
    output_gain: float = 1.0
    strip_rows: int = 192
    foreground_method: str = 'original'

@dataclass
class DomainAlignConfig:
    c1_anchor: str = 'rightmost_fitted_peak'
    peak_prominence_fraction: float = 0.05
    peak_min_mass_fraction: float = 0.01
    peak_min_samples: int = 64
    c1_percentile: float = 95.0
    bins: int = 400
    smooth_sigma_bins: float = 3.0
    max_samples_per_layer: int = 200000
    seed: int = 20261202
    hist_log10_range: tuple = (-1.0, 5.0)
    hist_bins: int = 300
    ratio_log10_range: tuple = (-2.0, 3.0)

@dataclass
class NormalizeConfig:
    # Window comes from the preprocessed reference foreground, not from each target layer.
    low_percentile: float = 0.01
    high_percentile: float = 99.9
    clip: bool = True

@dataclass
class PseudoHEConfig:
    ke: float = 3.864
    kh: float = 8.853
    strength: float = 0.70
    # Render-only non-nuclear C1 baseline (normalized units): nucleus = max(C1n - c1_baseline, 0).
    c1_baseline: float = 0.0
    clip_normalized: bool = False

@dataclass
class PipelineConfig:
    seam: SeamConfig = field(default_factory=SeamConfig)
    background: BackgroundConfig = field(default_factory=BackgroundConfig)
    contour_gain: ContourGainConfig = field(default_factory=ContourGainConfig)
    c1_haze: C1HazeConfig = field(default_factory=C1HazeConfig)
    domain_align: DomainAlignConfig = field(default_factory=DomainAlignConfig)
    normalize: NormalizeConfig = field(default_factory=NormalizeConfig)
    pseudo_he: PseudoHEConfig = field(default_factory=PseudoHEConfig)
    correction_method: str = 'contour'
    e6: E6Config = field(default_factory=E6Config)
    def to_dict(self):
        return asdict(self)
