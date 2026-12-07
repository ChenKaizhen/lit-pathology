"""CPU E6 clipped local histogram mapping for native-resolution fluorescence."""
from itertools import product
import warnings

import numpy as np
from scipy import ndimage as ndi

from .litscan_preprocess_foreground import _background, _foreground
from ..config.litscan_preprocess_config import E6Config


def _resize(array, shape, order=1):
	if array.shape == shape:
		return array.copy()
	return ndi.zoom(array, tuple(new / old for old, new in zip(array.shape, shape)),
					order=order, mode='nearest', prefilter=False)


def _working_image(image, pixel_um, cfg):
	scale = min(1., cfg.working_size / max(image.shape), np.sqrt(800000 / image.size))
	shape = tuple(max(3, round(size * scale)) for size in image.shape)
	stride_y, stride_x = (max(1, size // target) for size, target in zip(image.shape, shape))
	height, width = image.shape[0] // stride_y, image.shape[1] // stride_x
	pooled = np.empty((height, width), np.float64)
	rows = max(1, 4000000 // (width * stride_y * stride_x))
	for start in range(0, height, rows):
		stop = min(height, start + rows)
		block = image[start * stride_y:stop * stride_y, :width * stride_x]
		pooled[start:stop] = block.reshape(stop - start, stride_y, width, stride_x).mean((1, 3), dtype=np.float64)
	spacing = tuple(pixel_um * (size - 1) / (target - 1) for size, target in zip(image.shape, shape))
	return _resize(pooled, shape).astype(np.float32), spacing


def _resample_slab(array, shape, start, stop, order):
	scale = np.array([(old - 1) / (new - 1) for old, new in zip(array.shape, shape)])
	with warnings.catch_warnings():
		warnings.filterwarnings('ignore', message='The behavior of affine_transform with a 1-D array supplied.*',
								category=UserWarning)
		return ndi.affine_transform(array, scale, offset=(start * scale[0], 0.),
									output_shape=(stop - start, shape[1]), order=order,
									mode='nearest', prefilter=False)


def _fit_histograms(logs, inside, spacing, low, high, cfg):
	extent = max(step * (size - 1) for step, size in zip(spacing, logs.shape))
	radius = tuple(max(2, round(2 * cfg.scale * extent / step)) for step in spacing)
	grid = tuple(max(2, min(16, int(np.ceil(size / reach)) + 1)) for size, reach in zip(logs.shape, radius))
	centers = [np.linspace(0, size - 1, count) for size, count in zip(logs.shape, grid)]
	tables = np.empty((*grid, cfg.bins), np.float32)
	samples = logs[inside]
	borrowed = 0
	for index in product(*(range(count) for count in grid)):
		window = tuple(slice(max(0, round(axis[node]) - reach), min(size, round(axis[node]) + reach + 1))
					   for axis, node, reach, size in zip(centers, index, radius, logs.shape))
		local = logs[window][inside[window]]
		if local.size < 32:
			local = samples
			borrowed += 1
		histogram = np.histogram(local, bins=cfg.bins, range=(low, high))[0].astype(float)
		limit = max(1., 4 * histogram.sum() / cfg.bins)
		excess = np.maximum(histogram - limit, 0).sum()
		histogram = np.minimum(histogram, limit) + excess / cfg.bins + 1e-3
		tables[index] = (np.cumsum(histogram) - .5 * histogram) / histogram.sum()
	return tables, dict(radius=list(radius), bins=cfg.bins, borrowed_low_support_cells=borrowed)


def _histogram_values(tables, signal, shape, start, low, high, span):
	rows = np.arange(start, start + signal.shape[0], dtype=np.float32) * ((tables.shape[0] - 1) / (shape[0] - 1))
	cols = np.arange(shape[1], dtype=np.float32) * ((tables.shape[1] - 1) / (shape[1] - 1))
	intensity = np.clip((np.log(np.maximum(signal, 1e-6)) - low) / (high - low), 0, 1)
	intensity *= tables.shape[-1] - 1
	coordinates = np.stack(np.broadcast_arrays(rows[:, None], cols[None, :], intensity))
	cdf = ndi.map_coordinates(tables, coordinates, order=1, mode='nearest', prefilter=False)
	return np.exp(span * (cdf - .7)).astype(np.float32)


def correct_e6_channel(image, pixel_um, cfg=None):
	"""Map one 2D channel. Return float32 pixels and JSON-serializable diagnostics."""
	cfg = cfg or E6Config()
	if (not np.isfinite([pixel_um, cfg.scale, cfg.min_gain, cfg.max_gain,
						 cfg.log_output_span, cfg.output_gain]).all()
			or pixel_um <= 0 or not 0 < cfg.scale < .3 or not 0 < cfg.min_gain <= 1 <= cfg.max_gain
			or not 0 < cfg.log_output_span <= 12 or cfg.output_gain <= 0
			or cfg.working_size < 32 or cfg.bins < 16 or cfg.strip_rows < 1):
		raise ValueError('Invalid E6 configuration or pixel spacing')
	if cfg.foreground_method not in ('original', 'contour_rules'):
		raise ValueError('E6 foreground_method must be original or contour_rules')
	image = np.asarray(image, dtype=np.float32)
	if image.ndim != 2 or min(image.shape) < 3 or not np.isfinite(image).all() or np.any(image < 0):
		raise ValueError('E6 requires a finite, nonnegative 2D image with both axes >= 3')
	work, spacing = _working_image(image, pixel_um, cfg)
	positive = work[work > 0]
	if not positive.size:
		return image.copy(), dict(status='skipped', reason='empty_work_grid', foreground_method=cfg.foreground_method)
	if np.ptp(np.log(np.maximum(positive, np.finfo(np.float32).tiny))) < 1e-5:
		return image.copy(), dict(status='skipped', reason='constant_positive_work_grid', foreground_method=cfg.foreground_method)
	notes = []
	offset, noise = _background(work, None, None, notes)
	try:
		if cfg.foreground_method == 'contour_rules':
			foreground, _ = _foreground(work, None, 0., noise, tight=True)
		else:
			foreground, _ = _foreground(work, None, offset, noise)
	except ValueError as error:
		if str(error) != 'automatic foreground is empty or too small; provide a mask':
			raise
		return image.copy(), dict(status='skipped', reason='insufficient_foreground', foreground_method=cfg.foreground_method)
	reliable = foreground & (work > offset + noise)
	foreground_pixels = int(np.count_nonzero(foreground))
	reliable_pixels = int(np.count_nonzero(reliable))
	foreground = foreground.astype(np.uint8)
	mask = np.empty(image.shape, bool)
	for start in range(0, image.shape[0], 192):
		stop = min(start + 192, image.shape[0])
		mask[start:stop] = _resample_slab(foreground, image.shape, start, stop, order=0)
	inside = _resize(mask.astype(np.uint8), work.shape, order=0) > 0
	if not reliable.any() or np.count_nonzero(inside & (work > offset + noise)) < 32:
		return image.copy(), dict(status='skipped', reason='insufficient_reliable_foreground',
								  foreground_method=cfg.foreground_method, foreground_pixels=foreground_pixels,
								  reliable_pixels=reliable_pixels)

	reference = float(np.percentile(work[reliable] - offset, 70))
	signal = np.maximum(work - offset, noise).astype(np.float32)
	logs = np.log(signal)
	low, high = np.percentile(logs[inside], [.2, 99.8])
	if high - low < 1e-5:
		field = (np.log(reference) - logs).astype(np.float32)
		if not inside.all():
			nearest = ndi.distance_transform_edt(~inside, return_distances=False, return_indices=True)
			field = field[tuple(nearest)]
		tables = None
		parameters = dict(constant_signal=True)
	else:
		tables, parameters = _fit_histograms(logs, inside, spacing, low, high, cfg)
		mapped = _histogram_values(tables, signal, work.shape, 0, low, high, cfg.log_output_span)
		normalizer = reference / float(np.percentile(mapped[inside], 70))
		parameters.update(log_range=[float(low), float(high)], normalizer=normalizer)

	output = np.empty_like(image)
	gain_limits = np.log([cfg.min_gain, cfg.max_gain])
	for start in range(0, image.shape[0], cfg.strip_rows):
		stop = min(start + cfg.strip_rows, image.shape[0])
		block = image[start:stop].astype(np.float64)
		signal = np.maximum(block - offset, 1e-12)
		if tables is None:
			proposed = signal * np.exp(_resample_slab(field, image.shape, start, stop, order=1))
		else:
			proposed = _histogram_values(tables, signal, image.shape, start, low, high, cfg.log_output_span) * normalizer
		proposed *= cfg.output_gain
		confidence = np.clip(signal / (4 * noise), 0, 1)
		log_gain = np.clip(np.log(np.maximum(proposed, 1e-12) / signal), *gain_limits)
		eligible = mask[start:stop] & (block > offset)
		values = np.where(eligible, signal * np.exp(log_gain * confidence) + offset, block)
		if not np.isfinite(values).all() or np.max(values) > np.finfo(np.float32).max:
			raise ValueError('E6 output exceeds the finite float32 range')
		output[start:stop] = values
	return output, dict(status='applied', mode='histogram' if tables is not None else 'field',
						foreground_method=cfg.foreground_method, foreground_pixels=foreground_pixels,
						reliable_pixels=reliable_pixels,
						background=offset, noise_sigma=noise, reference_signal=reference,
						working_shape=list(work.shape), parameters=parameters)


def correct_e6_pair(pair, pixel_um, cfg=None):
	"""Apply independent E6 models to the two channels on a shared native grid."""
	if len(pair) != 2 or np.shape(pair[0]) != np.shape(pair[1]):
		raise ValueError('E6 requires two channels with matching image shapes')
	outputs, channels = zip(*(correct_e6_channel(image, pixel_um, cfg) for image in pair))
	return list(outputs), dict(enabled=True, method='e6', channels=list(channels))
