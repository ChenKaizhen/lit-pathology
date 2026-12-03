"""Review a single stack's seam and save a pipeline-compatible decision."""

import argparse
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu

from ..core.litscan_preprocess_seam import correct_seam_pair
from ..io.litscan_preprocess_io import StitchedVolume

DEFAULT_INPUT = Path(r"D:\Exp\006Pathology\reference_data\26BX21592F_2nd_1-1_520_638_5um_StitchResult_Sub_1\multiview_0\26BX21592F_2nd_1-1_520_638_5um_StitchResult_t_0_p_0.tiff")
DEFAULT_OUTPUT = Path(r"D:\LitCode\lit-pathology\preprocess\result")

def fit_tissue_mask(pair, coverage, pixel_um, *, smooth_um=8.0, threshold_factor=0.70):
	if len(pair) != 2 or pixel_um <= 0:
		raise ValueError('Expected two channels and positive pixel_um.')
	valid = np.asarray(coverage, dtype=bool)
	if valid.shape != np.shape(pair[0]) or np.shape(pair[0]) != np.shape(pair[1]):
		raise ValueError('Coverage and both channels must have matching shapes.')
	score = np.zeros(valid.shape, dtype=np.float32)
	for channel in pair:
		smooth = ndi.gaussian_filter(np.asarray(channel, dtype=np.float32), max(0.5, smooth_um / pixel_um))
		positive = smooth[valid & (smooth > 0)]
		if positive.size:
			score = np.maximum(score, np.clip(smooth / max(float(np.quantile(positive, 0.99)), 1e-6), 0, 1))
	values = score[valid]
	if not values.size:
		raise ValueError('No covered pixels available for tissue-mask statistics.')
	threshold = float(threshold_otsu(values)) * threshold_factor if np.ptp(values) else 0.0
	mask = (score > threshold) & valid
	if not np.any(mask):
		raise ValueError('Tissue statistics mask is empty.')
	return mask


def choose_plane(volume):
	candidates = sorted(set(int(round((volume.n_z - 1) * fraction)) for fraction in (.25, .5, .75)))
	stride = max(1, int(np.ceil(max(volume.shape_yx) / 1400)))
	best = None
	for z in candidates:
		pair = []
		for channel in (0, 1):
			raw = volume.read(z, channel)
			pair.append(raw[::stride, ::stride].copy())
			del raw
		cover = (pair[0] > 0) | (pair[1] > 0)
		mask = fit_tissue_mask(pair, cover, volume.pixel_um * stride) if cover.any() else np.zeros(cover.shape, bool)
		area = int(mask.sum())
		if best is None or area > best[0]:
			best = (area, z, pair, stride)
	if best[0] == 0:
		raise ValueError('No tissue detected in the three representative candidates')
	return best[1:]


def line_geometry(vertices, shape, pixel_um):
	points = np.asarray(vertices, float)
	if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2 or not np.isfinite(points).all():
		raise ValueError('Draw one seam with at least two finite vertices.')
	center = points.mean(0)
	_, singular, vh = np.linalg.svd(points - center, full_matrices=False)
	if singular[0] <= 1e-8 or np.linalg.norm(points[-1] - points[0]) <= 1e-8:
		raise ValueError('Seam endpoints must differ.')
	direction = vh[0]
	if np.dot(direction, points[-1] - points[0]) < 0:
		direction = -direction
	normal = np.array([-direction[1], direction[0]])
	projected = (points - center) @ direction
	low, high = projected.min(), projected.max()
	endpoints = center + np.array([low, high])[:, None] * direction
	rows, columns = np.mgrid[:shape[0], :shape[1]]
	dx, dy = columns - center[0], rows - center[1]
	along = dx * direction[0] + dy * direction[1]
	distance = (dx * normal[0] + dy * normal[1]) * pixel_um
	return distance, (along >= low) & (along <= high), dict(
		method='single_straight_global_v1', user_vertices=points.tolist(), refined_points=endpoints.tolist(),
		fitted_line_preview=endpoints.tolist(), center_preview=center.tolist(), direction=direction.tolist(),
		normal=normal.tolist(), max_user_vertex_distance_um=float(np.max(np.abs((points - center) @ normal)) * pixel_um),
		explanation='Straight line fitted only to user vertices; no image-based refinement. Gain line extends to image edges.')


def fit_seam(pair, vertices, pixel_um, band=(100., 400.), ramp=300., cap=1.5):
	distance, span, geometry = line_geometry(vertices, pair[0].shape, pixel_um)
	gains, details = [], []
	for image in pair:
		regions = [span & (distance <= -band[0]) & (distance > -band[1]),
				   span & (distance >= band[0]) & (distance < band[1])]
		samples = [image[mask & np.isfinite(image) & (image > 0)] for mask in regions]
		if any(len(sample) == 0 for sample in samples):
			raise ValueError('No positive seam-side samples; redraw or skip')
		medians = [float(np.median(sample)) for sample in samples]
		sign = -1 if np.argmin(medians) == 0 else 1
		gain = min(max(medians) / min(medians), cap)
		gains.append((1 + (gain - 1) * np.clip(sign * distance / ramp + .5, 0, 1)).astype('float32'))
		details.append(dict(medians=medians, gain=gain, dark_sign=sign))
	return gains, dict(geometry=geometry, channels=details, band_um=band, ramp_um=ramp, max_gain=cap,
					   sampling='finite positive pixels in seam-side bands; anatomical differences can bias gain')


def build_preview(volume, z, pair, stride, vertices):
	gains, metadata = fit_seam(pair, vertices, volume.pixel_um * stride)
	decision = dict(stride=stride, decision=dict(enabled=True, vertices=list(vertices), metadata=metadata))
	native = [volume.read(z, channel) for channel in (0, 1)]
	corrected, details = correct_seam_pair(native, volume.pixel_um, decision=decision)
	legacy = [pair[channel] * gains[channel] for channel in (0, 1)]
	pipeline = [image[::stride, ::stride].copy() for image in corrected]
	return decision['decision'], legacy, pipeline, details


def review(volume, z, pair, stride, title):
	import matplotlib
	matplotlib.use('TkAgg', force=True)
	import matplotlib.pyplot as plt
	from matplotlib.widgets import Button

	fig, axes = plt.subplots(2, 3, figsize=(18, 9))
	fig.subplots_adjust(bottom=.16)
	fig.suptitle(title + ' | Click seam points, Preview, then Apply')
	images, lines = [], []
	for channel in (0, 1):
		positive = pair[channel][pair[channel] > 0]
		window = float(np.percentile(positive, 99)) if positive.size else 1.
		row_images = []
		for column, label in enumerate(('Input', 'Legacy review', 'Pipeline')):
			image = axes[channel, column].imshow(pair[channel], cmap='gray', vmin=0, vmax=window)
			axes[channel, column].set_title(f'C{channel} | {label}')
			line, = axes[channel, column].plot([], [], 'r.-')
			row_images.append(image)
			lines.append(line)
		images.append(row_images)
	points, candidate, result = [], {}, {}

	def restore_images():
		for channel in (0, 1):
			for column in (1, 2):
				images[channel][column].set_data(pair[channel])

	def click(event):
		if event.inaxes not in axes[:, 0] or event.button != 1 or event.xdata is None or event.ydata is None:
			return
		points.append([float(event.xdata), float(event.ydata)])
		candidate.clear()
		restore_images()
		for line in lines:
			line.set_data(np.asarray(points).T)
		fig.canvas.draw_idle()

	def preview(event):
		candidate.clear()
		restore_images()
		try:
			decision, legacy, pipeline, details = build_preview(volume, z, pair, stride, points)
			candidate.update(decision=decision, pipeline_details=details)
			for channel in (0, 1):
				images[channel][1].set_data(legacy[channel])
				images[channel][2].set_data(pipeline[channel])
			fig.suptitle(title + ' | Preview ready. Apply, Reset or Skip.')
		except ValueError as error:
			fig.suptitle(str(error))
		fig.canvas.draw_idle()

	def reset(event):
		points.clear()
		candidate.clear()
		restore_images()
		for line in lines:
			line.set_data([], [])
		fig.suptitle(title + ' | Click seam points, Preview, then Apply')
		fig.canvas.draw_idle()

	def finish(decision, details=None):
		image = io.BytesIO()
		fig.savefig(image, format='png', dpi=130)
		result.update(decision=decision, pipeline_details=details, png=image.getvalue())
		plt.close(fig)

	def apply(event):
		if not candidate:
			fig.suptitle('Click Preview before Apply')
			fig.canvas.draw_idle()
			return
		finish(candidate['decision'], candidate['pipeline_details'])

	def skip(event):
		restore_images()
		for line in lines:
			line.set_data([], [])
		fig.suptitle(title + ' | Seam correction skipped')
		finish(dict(enabled=False))

	buttons = []
	for index, (name, callback) in enumerate((('Skip seam', skip), ('Reset', reset), ('Preview', preview), ('Apply', apply))):
		button = Button(fig.add_axes([.12 + index * .2, .04, .17, .06]), name)
		button.on_clicked(callback)
		buttons.append(button)
	fig.canvas.mpl_connect('button_press_event', click)
	plt.show(block=True)
	if not result:
		raise RuntimeError('Review window closed without a decision; no decision was saved.')
	return result


def save_review(folder, volume, z, pair, stride, result):
	folder = Path(folder)
	folder.mkdir(parents=True, exist_ok=True)
	destinations = [folder / 'review.png', folder / 'decision.json']
	if any(path.exists() for path in destinations):
		raise FileExistsError('Review output already exists; choose a different output directory.')
	signature = [dict(path=str(path), size=path.stat().st_size, mtime_ns=path.stat().st_mtime_ns)
				 for path in volume.files]
	record = dict(input_path=str(volume.path), volume=volume.summary(), z=int(z), stride=int(stride),
				  input_signature=signature, preview_shape=list(pair[0].shape), decision=result['decision'],
				  pipeline_preview=result['pipeline_details'],
				  application='Fixed geometry; pipeline estimates gains per layer and uses review gains as fallback.')
	with TemporaryDirectory(prefix='.seam_review_', dir=folder) as temp:
		temporary = [Path(temp) / path.name for path in destinations]
		temporary[0].write_bytes(result['png'])
		temporary[1].write_text(json.dumps(record, indent=2, allow_nan=False), encoding='utf-8')
		os.link(temporary[0], destinations[0])
		try:
			os.link(temporary[1], destinations[1])
		except OSError:
			destinations[0].unlink()
			raise
	return destinations[1]


def main(argv=None):
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument('--input', type=Path, default=DEFAULT_INPUT, help='TIFF file or grouped TIFF directory')
	parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT, help='Directory for decision.json and review.png')
	parser.add_argument('--z', type=int, help='Zero-based review Z; otherwise choose a representative layer')
	args = parser.parse_args(argv)
	if any((args.output_dir / name).exists() for name in ('decision.json', 'review.png')):
		parser.error('Review output already exists; choose a different output directory.')
	volume = StitchedVolume(args.input)
	if args.z is None:
		z, pair, stride = choose_plane(volume)
	else:
		z = args.z
		stride = max(1, int(np.ceil(max(volume.shape_yx) / 1400)))
		pair = [volume.read(z, channel)[::stride, ::stride].copy() for channel in (0, 1)]
	print(f'Review {volume.path}, Z={z}, stride={stride}', flush=True)
	try:
		result = review(volume, z, pair, stride, f'{volume.path.name} | Z={z}')
	except ImportError as error:
		raise RuntimeError('A working TkAgg desktop environment is required for seam review.') from error
	path = save_review(args.output_dir, volume, z, pair, stride, result)
	print('Decision:', path.resolve(), flush=True)


if __name__ == '__main__':
	main()
