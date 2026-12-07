"""Two-dimensional E6 clipped local histogram correction."""

from itertools import product

import numpy as np
from scipy import ndimage

from ..config.litscan_preprocess_config import E6Config
from .litscan_preprocess_distance_map_e6 import (
	_fit_histograms, _histogram_values, _resample_slab, _resize, _working_image,
)
from .litscan_preprocess_foreground import _background, _foreground


def correct_e6_channel(image, pixel_um, cfg=None, *, mask=None, background=None,
					   reference_signal=None, noise_sigma=None):
	"""Correct a 2D channel and return its original dtype and diagnostics.

	``pixel_um`` is a positive scalar or a (Y, X) spacing tuple. ``mask``,
	``background``, ``reference_signal`` and ``noise_sigma`` may be supplied
	independently; omitted calibration values are estimated on the working grid.
	Automatic empty, constant or insufficient-foreground inputs are returned
	unchanged. Invalid explicit inputs raise ValueError.

	This experimental CLAHE-inspired mapping can change local gray relationships
	and amplify noise. It is not OpenCV CLAHE or quantitative signal recovery.
	"""
	cfg = cfg or E6Config()
	image = np.asarray(image)
	if image.ndim != 2 or min(image.shape) < 3:
		raise ValueError('E6 requires a 2D image with both axes >= 3')
	if image.dtype.kind not in 'uif' or (image.dtype.kind in 'ui' and image.dtype.itemsize > 4):
		raise ValueError('E6 requires real floating point or at most 32-bit integer intensities')
	if not np.isfinite(image).all() or np.any(image < 0) or np.max(image) > np.finfo(np.float32).max:
		raise ValueError('E6 requires finite, nonnegative intensities within the float32 range')

	spacing = np.asarray(pixel_um, dtype=float)
	if spacing.ndim == 0:
		spacing = np.repeat(spacing, 2)
	if spacing.shape != (2,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
		raise ValueError('pixel_um must be a positive finite scalar or (Y, X) pair')
	if (not np.isfinite([cfg.scale, cfg.min_gain, cfg.max_gain, cfg.log_output_span,
						 cfg.output_gain]).all()
			or not 0 < cfg.scale < .3 or not 0 < cfg.min_gain <= 1 <= cfg.max_gain
			or not 0 < cfg.log_output_span <= 12 or cfg.output_gain <= 0
			or not isinstance(cfg.working_size, (int, np.integer)) or cfg.working_size < 32
			or not isinstance(cfg.bins, (int, np.integer)) or cfg.bins < 16
			or not isinstance(cfg.strip_rows, (int, np.integer)) or cfg.strip_rows < 1):
		raise ValueError('Invalid E6 configuration')
	if cfg.foreground_method not in ('original', 'contour_rules'):
		raise ValueError('E6 foreground_method must be original or contour_rules')
	for name, value in (('background', background), ('reference_signal', reference_signal),
						('noise_sigma', noise_sigma)):
		if value is not None and (not np.isscalar(value) or not np.isfinite(value)
								  or (value < 0 if name == 'background' else value <= 0)):
			raise ValueError(f'{name} must be finite and {"nonnegative" if name == "background" else "positive"}')

	explicit_mask = mask is not None
	calibration_sources = dict(mask='explicit' if explicit_mask else 'estimated',
							   background='explicit' if background is not None else 'estimated',
							   reference_signal='explicit' if reference_signal is not None else 'estimated',
							   noise_sigma='explicit' if noise_sigma is not None else 'estimated')
	if explicit_mask:
		mask = np.asarray(mask)
		if mask.shape != image.shape or mask.dtype.kind not in 'buif' or not np.isfinite(mask).all() or not np.any(mask):
			raise ValueError('mask must be finite, nonempty, and match the image shape')
		mask = mask != 0

	work, unit_spacing = _working_image(image, 1., cfg)
	work_spacing = tuple(float(step * factor) for step, factor in zip(spacing, unit_spacing))
	fully_automatic = not explicit_mask and background is None and reference_signal is None and noise_sigma is None
	if fully_automatic:
		positive = work[work > 0]
		if not positive.size:
			return image.copy(), dict(status='skipped', reason='empty_work_grid')
		if np.ptp(np.log(np.maximum(positive, np.finfo(np.float32).tiny))) < 1e-5:
			return image.copy(), dict(status='skipped', reason='constant_positive_work_grid')

	inside = _resize(mask.astype(np.uint8), work.shape, order=0) > 0 if explicit_mask else None
	notes = []
	if background is None or noise_sigma is None:
		try:
			estimated_background, estimated_noise = _background(work, inside, background, notes)
		except ValueError:
			if fully_automatic:
				return image.copy(), dict(status='skipped', reason='background_estimation_failed')
			raise
		if background is None:
			background = estimated_background
		if noise_sigma is None:
			noise_sigma = estimated_noise
	background, noise_sigma = float(background), float(noise_sigma)
	if inside is None:
		try:
			if cfg.foreground_method == 'contour_rules':
				inside, _ = _foreground(work, None, 0., noise_sigma, tight=True)
			else:
				inside, _ = _foreground(work, None, background, noise_sigma)
		except ValueError:
			if fully_automatic:
				return image.copy(), dict(status='skipped', reason='insufficient_foreground')
			raise
		mask = np.empty(image.shape, dtype=bool)
		work_mask = inside.astype(np.uint8)
		for start in range(0, image.shape[0], cfg.strip_rows):
			stop = min(start + cfg.strip_rows, image.shape[0])
			mask[start:stop] = _resample_slab(work_mask, image.shape, start, stop, order=0) > 0
		inside = _resize(mask.astype(np.uint8), work.shape, order=0) > 0

	reliable = inside & (work > background + noise_sigma)
	if np.count_nonzero(inside) < 32 or np.count_nonzero(reliable) < 32:
		if fully_automatic:
			return image.copy(), dict(status='skipped', reason='insufficient_reliable_foreground')
		raise ValueError('E6 requires at least 32 foreground and reliable working pixels')
	if reference_signal is None:
		reference = float(np.percentile(work[reliable] - background, 70))
	else:
		reference = float(reference_signal)

	signal = np.maximum(work - background, noise_sigma).astype(np.float32)
	logs = np.log(signal)
	low, high = np.percentile(logs[inside], [.2, 99.8])
	if high - low < 1e-5:
		field = (np.log(reference) - logs).astype(np.float32)
		if not inside.all():
			nearest = ndimage.distance_transform_edt(~inside, return_distances=False, return_indices=True)
			field = field[tuple(nearest)]
		tables = None
		parameters = dict(constant_signal=True)
	else:
		tables, parameters = _fit_histograms(logs, inside, work_spacing, low, high, cfg)
		mapped = _histogram_values(tables, signal, work.shape, 0, low, high, cfg.log_output_span)
		normalizer = reference / float(np.percentile(mapped[inside], 70))
		parameters.update(log_range=[float(low), float(high)], normalizer=normalizer)
	parameters.update(log_output_span=float(cfg.log_output_span), output_gain=float(cfg.output_gain))

	output = np.empty_like(image)
	gain_limits = np.log([cfg.min_gain, cfg.max_gain])
	limit = np.iinfo(image.dtype).max if image.dtype.kind in 'ui' else None
	limited_nodes = np.zeros(work.shape, dtype=bool)
	limited_count, minimum_cap, headroom = 0, 0., None
	for attempt in range(2):
		for start in range(0, image.shape[0], cfg.strip_rows):
			stop = min(start + cfg.strip_rows, image.shape[0])
			block = image[start:stop].astype(np.float64)
			native_signal = np.maximum(block - background, 1e-12)
			if tables is None:
				proposed = native_signal * np.exp(_resample_slab(field, image.shape, start, stop, order=1))
			else:
				proposed = _histogram_values(tables, native_signal, image.shape, start, low, high,
											 cfg.log_output_span) * normalizer
			proposed *= cfg.output_gain
			confidence = np.clip(native_signal / (4 * noise_sigma), 0, 1)
			log_gain = np.clip(np.log(np.maximum(proposed, 1e-12) / native_signal), *gain_limits)
			proposed = native_signal * np.exp(log_gain * confidence)
			if headroom is not None:
				proposed *= np.exp(_resample_slab(headroom, image.shape, start, stop, order=1))
			eligible = mask[start:stop] & (block > background)
			if not np.isfinite(proposed[eligible]).all():
				raise OverflowError('E6 produced a nonfinite output')
			values = np.where(eligible, proposed + background, block)
			if limit is not None:
				limited = eligible & (values > limit - .5)
				if limited.any():
					if attempt:
						raise RuntimeError('E6 headroom envelope failed to prevent native saturation')
					limited_count += int(limited.sum())
					coordinates = list(np.nonzero(limited))
					coordinates[0] += start
					lower = [np.floor(axis * (new - 1) / (old - 1)).astype(np.intp)
							 for axis, new, old in zip(coordinates, work.shape, image.shape)]
					upper = [np.minimum(axis + 1, size - 1) for axis, size in zip(lower, work.shape)]
					for corner in product((False, True), repeat=2):
						limited_nodes[tuple(upper[axis] if corner[axis] else lower[axis]
											for axis in range(2))] = True
					caps = np.log((limit - 1. - background) / proposed[limited])
					minimum_cap = min(minimum_cap, float(caps.min()))
				values = np.clip(np.rint(values), 0, limit)
			elif np.any(values[eligible] > np.finfo(image.dtype).max):
				raise OverflowError('E6 output exceeds the floating point dtype range')
			output[start:stop] = values
		if limited_count == 0 or attempt:
			break
		headroom = np.minimum(0, minimum_cap + .1 * ndimage.distance_transform_edt(~limited_nodes))

	diagnostics = dict(status='applied', method='e6_v1', mode='histogram' if tables is not None else 'field',
					   foreground_method='explicit' if explicit_mask else cfg.foreground_method,
					   foreground_pixels=int(np.count_nonzero(inside)),
					   reliable_pixels=int(np.count_nonzero(reliable)), background=background,
					   noise_sigma=noise_sigma, reference_signal=reference,
					   spacing=[float(value) for value in spacing], working_shape=list(work.shape),
					   working_spacing=list(work_spacing), output_dtype=str(image.dtype),
					   parameters=parameters, calibration_sources=calibration_sources,
					   headroom_limited_pixels=limited_count, notes=notes)
	return output, diagnostics


def correct_e6_pair(pair, pixel_um, cfg=None):
	"""Apply independent E6 v1 models to two channels on a shared grid."""
	if len(pair) != 2 or np.shape(pair[0]) != np.shape(pair[1]):
		raise ValueError('E6 v1 requires two channels with matching image shapes')
	outputs, channels = zip(*(correct_e6_channel(image, pixel_um, cfg) for image in pair))
	return list(outputs), dict(enabled=True, method='e6_v1', channels=list(channels))
