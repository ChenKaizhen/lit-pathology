"""Read single- or multi-file, two-channel stitched TIFF volumes by native Z."""

from __future__ import annotations

import json
import re
from bisect import bisect_right
from itertools import accumulate
from pathlib import Path
from typing import Any

import numpy as np
import tifffile

from common.data.litscan_tiff_pages import iter_tiff_pages

from ..core.litscan_preprocess_foreground import region_geometry

CHANNELS = {"cytoplasm": 0, "nucleus": 1}
UNIT_TO_UM = {1: 1.0, 2: 25400.0, 3: 10000.0}
PAGE_ORDERS = ("AUTO", "CZ", "ZC", "GLOBAL_CZ", "GLOBAL_ZC")


def _tiff_pixel_um(page: tifffile.TiffPage) -> float | None:
    xres = page.tags.get("XResolution")
    unit = page.tags.get("ResolutionUnit")
    if xres is None or not xres.value[0]:
        return None
    denominator = int(unit.value) if unit is not None else 1
    scale = UNIT_TO_UM.get(denominator)
    if scale is None:
        return None
    numerator, divisor = xres.value
    return float(divisor / numerator * scale)


def _read_description(page: tifffile.TiffPage) -> dict[str, Any]:
    try:
        value = json.loads(page.description or "{}")
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _metadata_declarations(tf: tifffile.TiffFile) -> set[tuple[str, int]]:
    declarations: set[tuple[str, int]] = set()
    candidates = [(series.axes, series.shape) for series in tf.series]
    header = _read_description(tf.pages[0])
    axes, shape = header.get("axes"), header.get("shape")
    if isinstance(axes, str) and isinstance(shape, (list, tuple)):
        candidates.append((axes, shape))
    for axes, shape in candidates:
        if len(axes) != len(shape) or not axes.endswith("YX"):
            continue
        if any(axis not in "CZ" and size != 1 for axis, size in zip(axes[:-2], shape[:-2])):
            continue
        dims = dict(zip(axes, shape))
        if dims.get("C") != 2:
            continue
        depth = int(dims.get("Z", 1))
        order = "".join(axis for axis in axes if axis in "CZ")
        declarations.add(("CZ" if depth == 1 else order, depth))
    return declarations


class StitchedVolume:
    """Access C0 (cytoplasm), C1 (nucleus) by global zero-based Z."""

    def __init__(
        self,
        path: str | Path,
        pattern: str = "*.tif*",
        page_order: str = "AUTO",
        pixel_um: float | None = None,
    ) -> None:
        self.path = Path(path)
        if page_order not in PAGE_ORDERS:
            raise ValueError(f"page_order must be one of {PAGE_ORDERS}, got {page_order!r}")

        if self.path.is_file():
            if self.path.suffix.lower() not in {".tif", ".tiff"}:
                raise ValueError(f"Expected TIFF input, got {self.path}")
            self.group_ids: tuple[int | None, ...] = (None,)
            self.files = (self.path,)
        else:
            groups = []
            single_files = []
            for candidate in self.path.glob(pattern):
                if candidate.suffix.lower() not in {".tif", ".tiff"} or not candidate.is_file():
                    continue
                match = re.fullmatch(r"(.*)_p_(\d+)_g_(\d+)", candidate.stem, re.IGNORECASE)
                if match and int(match[2]) == 0:
                    groups.append((int(match[3]), match[1], candidate))
                elif re.fullmatch(r".+_p_\d+", candidate.stem, re.IGNORECASE):
                    single_files.append(candidate)
            if groups and single_files:
                raise ValueError(f"Mixed grouped and single-file TIFFs in {self.path}; select one acquisition.")
            if groups:
                if len({item[1] for item in groups}) != 1 or len({item[0] for item in groups}) != len(groups):
                    raise ValueError("Select exactly one p_0 acquisition using the configured path/pattern.")
                ordered = sorted(groups)
                self.group_ids = tuple(item[0] for item in ordered)
                self.files = tuple(item[2] for item in ordered)
            elif len(single_files) == 1:
                self.group_ids = (None,)
                self.files = (single_files[0],)
            elif single_files:
                raise ValueError(f"Multiple single-file TIFFs in {self.path}; pass a specific TIFF path.")
            else:
                raise FileNotFoundError(
                    f"No TIFFs named *_p_0_g_<number> or *_p_<number> matched {self.path / pattern}"
                )

        page_counts: list[int] = []
        declarations: list[set[tuple[str, int]]] = []
        shape_yx: tuple[int, int] | None = None
        dtype: np.dtype[Any] | None = None
        tiff_px: float | None = None
        for file in self.files:
            with tifffile.TiffFile(file) as tf:
                if not tf.pages or tf.pages[0].ndim != 2:
                    raise ValueError(f"{file.name}: expected a nonempty grayscale TIFF page stream.")
                page_counts.append(len(tf.pages))
                declarations.append(_metadata_declarations(tf))
                if shape_yx is None:
                    shape_yx = tuple(tf.pages[0].shape[:2])
                    dtype = np.dtype(tf.pages[0].dtype)
                    tiff_px = _tiff_pixel_um(tf.pages[0])
                elif tuple(tf.pages[0].shape[:2]) != shape_yx:
                    raise ValueError(f"{file.name}: group dimensions differ from the first TIFF.")

        self.shape_yx = shape_yx
        self.dtype = dtype
        self.page_counts = page_counts
        self.page_ends = list(accumulate(page_counts))
        total_pages = self.page_ends[-1]
        if total_pages % 2:
            raise ValueError(f"Expected an even page count for two channels; got {total_pages}.")
        self.n_z = total_pages // 2
        local_orders = [
            {order for order, depth in declared if depth * 2 == count}
            for declared, count in zip(declarations, page_counts)
        ]
        global_orders = {
            order for declared in declarations for order, depth in declared if depth == self.n_z
        }

        if page_order == "AUTO":
            if all(len(orders) == 1 for orders in local_orders):
                self.mode = "LOCAL"
                self.layouts = [next(iter(orders)) for orders in local_orders]
            elif len(global_orders) == 1 and not any(local_orders):
                self.mode = f"GLOBAL_{next(iter(global_orders))}"
                self.layouts = [self.mode] * len(page_counts)
            else:
                raise ValueError(
                    "TIFF page order is ambiguous. "
                    f"Per-file page counts={page_counts}, axes={declarations}; "
                    "set page_order to CZ, ZC, GLOBAL_CZ, or GLOBAL_ZC after checking channel pairing."
                )
        elif page_order.startswith("GLOBAL_"):
            self.mode = page_order
            self.layouts = [page_order] * len(page_counts)
        else:
            if any(count % 2 for count in page_counts):
                raise ValueError(f"Local {page_order} requires even page counts per TIFF group.")
            if any(count > 2 and orders and page_order not in orders
                   for count, orders in zip(page_counts, local_orders)):
                raise ValueError(f"Configured {page_order} conflicts with TIFF axes.")
            self.mode = "LOCAL"
            self.layouts = [page_order] * len(page_counts)

        self.group_depths = [count // 2 for count in page_counts] if self.mode == "LOCAL" else None
        self.group_depth_ends = list(accumulate(self.group_depths)) if self.group_depths else None
        self._mda = self._load_mda()
        self.tiff_pixel_um = tiff_px
        mda_pixel_um = self._mda.get("PixelSize(um)")
        self.pixel_um = float(pixel_um if pixel_um is not None else
                              (mda_pixel_um if mda_pixel_um else tiff_px or np.nan))
        if not np.isfinite(self.pixel_um) or self.pixel_um <= 0:
            raise ValueError("Pixel size is missing or invalid; specify pixel_um explicitly.")
        self.pixel_um_source = (
            "config" if pixel_um is not None else ("mda" if mda_pixel_um else "tiff")
        )
        self.z_step_um = self._mda.get("Z-Step(um)")
        if self.dtype is None or self.dtype != np.dtype("uint16"):
            raise ValueError(f"Expected uint16 single-channel TIFF pages, got {self.dtype}.")

    def _load_mda(self) -> dict[str, Any]:
        folder = self.path if self.path.is_dir() else self.path.parent
        summary_path = folder / "mda_summary.json"
        if not summary_path.is_file():
            return {}
        return json.loads(summary_path.read_text(encoding="utf-8", errors="ignore"))

    def locate(self, z: int, channel: int) -> tuple[int, int]:
        if not 0 <= z < self.n_z:
            raise IndexError(f"Z={z} outside [0, {self.n_z - 1}].")
        if channel not in (0, 1):
            raise IndexError(f"Channel must be C0 or C1 (0 or 1), got {channel}.")
        if self.mode != "LOCAL":
            stream_page = 2 * z + channel if self.mode == "GLOBAL_ZC" else channel * self.n_z + z
            group = bisect_right(self.page_ends, stream_page)
            page = stream_page - (self.page_ends[group - 1] if group else 0)
            return group, page
        assert self.group_depth_ends is not None and self.group_depths is not None
        group = bisect_right(self.group_depth_ends, z)
        local_z = z - (self.group_depth_ends[group - 1] if group else 0)
        page = (channel * self.group_depths[group] + local_z
                if self.layouts[group] == "CZ" else 2 * local_z + channel)
        return group, page

    def read(self, z: int, channel: int) -> np.ndarray:
        group, page = self.locate(z, channel)
        with tifffile.TiffFile(self.files[group]) as tf:
            image = tf.pages[page].asarray()
        return self._validate_page(image, z, channel)

    def _validate_page(self, image: np.ndarray, z: int, channel: int) -> np.ndarray:
        if tuple(image.shape) != self.shape_yx:
            raise ValueError(f"Unexpected page shape at Z={z}, C{channel}: {image.shape}.")
        return image

    def read_pair(self, z: int) -> tuple[np.ndarray, np.ndarray]:
        locations = (self.locate(z, 0), self.locate(z, 1))
        images = dict(iter_tiff_pages((self.files[group], page) for group, page in locations))
        return self._validate_page(images[0], z, 0), self._validate_page(images[1], z, 1)

    def summary(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "files": [str(file) for file in self.files],
            "group_ids": self.group_ids,
            "page_order": self.mode,
            "group_layouts": self.layouts,
            "n_z": self.n_z,
            "channels": {"C0": "cytoplasm", "C1": "nucleus"},
            "shape_yx": self.shape_yx,
            "dtype": str(self.dtype),
            "pixel_um": self.pixel_um,
            "pixel_um_source": self.pixel_um_source,
            "tiff_pixel_um": self.tiff_pixel_um,
            "z_step_um": self.z_step_um,
        }


def select_layer(volume,cfg):
    """Same central candidate fractions as V4; largest reliable foreground area, near-center tie break."""
    candidates=sorted({round(f*(volume.n_z-1)) for f in (.35,.425,.5,.575,.65)})
    rows=[]; stride=max(1,int(np.ceil(max(volume.shape_yx)/1000)))
    from dataclasses import replace
    for z in candidates:
        row=dict(z=z,eligible=False)
        try:
            pair=[]
            for c in (0,1):
                native=volume.read(z,c)
                cover=native[::stride,::stride]
                if not np.isfinite(cover).all(): raise ValueError('Nonfinite acquisition')
                if np.issubdtype(cover.dtype,np.integer) and np.any(cover>0):
                    if np.mean(cover[cover>0]==np.iinfo(cover.dtype).max)>.05: raise ValueError('Excess saturation')
                pair.append(cover.copy()); del cover,native
            maps=region_geometry(pair,volume.pixel_um*stride,replace(cfg.contour_gain,working_size=1000),post_background=False)
            area=float(np.sum(maps['labels']>0)*(volume.pixel_um*stride*maps['stride'])**2/1e6)
            if area<.001: raise ValueError('Empty/insufficient foreground')
            row.update(eligible=True,area_mm2=area)
            del pair,maps
        except (ValueError,OSError,IndexError) as error: row['reason']=str(error)
        rows.append(row)
        print('SELECT',row,flush=True)
    good=[r for r in rows if r['eligible']]
    if not good: raise ValueError('No informative central candidate layer')
    maximum=max(r['area_mm2'] for r in good)
    chosen=min([r for r in good if r['area_mm2']>=.95*maximum],key=lambda r:(abs(r['z']-(volume.n_z-1)/2),r['z']))['z']
    return chosen,dict(selected_z=chosen,candidates=rows,rule='central 35–65%; >=95% best area, nearest center')
