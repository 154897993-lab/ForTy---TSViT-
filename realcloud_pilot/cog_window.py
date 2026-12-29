# -*- coding: utf-8 -*-
"""Lightweight HTTP-Range Cloud-Optimized GeoTIFF (COG) window reader.

Reads only the TIFF header and the 1-4 compressed tiles intersecting a 1.28 km
square window centered at (lat, lon) without downloading full 100 MB scenes.
Uses only standard library + requests + tifffile + pyproj + numpy + scipy.
"""
from __future__ import annotations

import io
import math
import time
from typing import Optional, Tuple

import numpy as np
import requests
import tifffile
from pyproj import Transformer
from scipy.ndimage import zoom


class HttpRangeFile(io.RawIOBase):
    """Seekable read-only file-like object backed by HTTP Range requests with block cache."""

    def __init__(self, url: str, session: Optional[requests.Session] = None,
                 block_size: int = 65536, timeout: int = 12, retries: int = 2):
        self.url = url
        self.session = session or requests.Session()
        self.block_size = block_size
        self.timeout = timeout
        self.retries = retries
        self._pos = 0
        self._size: Optional[int] = None
        self._cache: dict[int, bytes] = {}
        self._init_size()

    def _request_range(self, start: int, end: int) -> Tuple[bytes, Optional[int]]:
        headers = {"Range": f"bytes={start}-{end}"}
        last_err = None
        for attempt in range(self.retries):
            try:
                r = self.session.get(self.url, headers=headers, timeout=self.timeout)
                if r.status_code in (200, 206):
                    total = None
                    cr = r.headers.get("Content-Range", "")
                    if "/" in cr:
                        try:
                            total = int(cr.split("/")[-1])
                        except ValueError:
                            total = None
                    elif r.status_code == 200:
                        total = len(r.content)
                    return r.content, total
                if r.status_code in (429, 500, 502, 503, 504):
                    time.sleep(0.5 * (2 ** attempt))
                    continue
                r.raise_for_status()
            except Exception as exc:
                last_err = exc
                time.sleep(0.5 * (2 ** attempt))
        raise RuntimeError(f"HTTP Range failed for {self.url} [{start}-{end}]: {last_err}")

    def _init_size(self) -> None:
        data, total = self._request_range(0, self.block_size - 1)
        self._cache[0] = data
        self._size = total if total is not None else len(data)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self._pos = max(0, offset)
        elif whence == io.SEEK_CUR:
            self._pos = max(0, self._pos + offset)
        elif whence == io.SEEK_END:
            self._pos = max(0, (self._size or 0) + offset)
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        return self._pos

    def tell(self) -> int:
        return self._pos

    def read(self, size: int = -1) -> bytes:
        if self._size is None:
            return b""
        if size is None or size < 0:
            size = self._size - self._pos
        if size <= 0 or self._pos >= self._size:
            return b""
        end = min(self._size, self._pos + size)
        out = bytearray()
        cur = self._pos
        while cur < end:
            blk = cur // self.block_size
            blk_start = blk * self.block_size
            if blk not in self._cache:
                blk_end = min(self._size - 1, blk_start + self.block_size - 1)
                chunk, _ = self._request_range(blk_start, blk_end)
                self._cache[blk] = chunk
            data = self._cache[blk]
            off = cur - blk_start
            take = min(end - cur, len(data) - off)
            if take <= 0:
                break
            out.extend(data[off : off + take])
            cur += take
        self._pos = cur
        return bytes(out)

    def read_range_direct(self, offset: int, size: int) -> bytes:
        """Fetch an exact byte span in a single HTTP Range request (avoids 64KB chunking)."""
        if size <= 0:
            return b""
        if self._size is not None:
            size = min(size, max(0, self._size - offset))
            if size <= 0:
                return b""
        # Serve from cache if fully inside block 0 (already fetched in _init_size)
        if offset + size <= len(self._cache.get(0, b"")):
            return self._cache[0][offset : offset + size]
        data, _ = self._request_range(offset, offset + size - 1)
        return data


_TRANSFORMER_CACHE: dict[int, Transformer] = {}


def _get_transformer(epsg: int) -> Transformer:
    if epsg not in _TRANSFORMER_CACHE:
        _TRANSFORMER_CACHE[epsg] = Transformer.from_crs(
            "EPSG:4326", f"EPSG:{epsg}", always_xy=True
        )
    return _TRANSFORMER_CACHE[epsg]


def _extract_geotransform(tif: tifffile.TiffFile) -> Tuple[int, float, float, float, float]:
    """Return (epsg, origin_x, origin_y, pixel_w, pixel_h) from GeoTIFF tags."""
    page = tif.pages[0]
    meta = tif.geotiff_metadata or {}
    epsg = meta.get("ProjectedCSTypeGeoKey")
    if epsg is None:
        raise ValueError("Missing ProjectedCSTypeGeoKey in GeoTIFF")
    scale = page.tags.get("ModelPixelScaleTag")
    tie = page.tags.get("ModelTiepointTag")
    if scale is None or tie is None:
        raise ValueError("Missing ModelPixelScaleTag / ModelTiepointTag in GeoTIFF")
    sx, sy = float(scale.value[0]), float(scale.value[1])
    # tiepoint: (i, j, k, x, y, z)
    ti, tj, _, tx, ty, _ = [float(v) for v in tie.value[:6]]
    origin_x = tx - ti * sx
    origin_y = ty + tj * sy
    return int(epsg), origin_x, origin_y, sx, sy


def read_cog_window(
    url: str,
    lat: float,
    lon: float,
    window_m: float = 1280.0,
    target_pixels: Optional[int] = None,
    resample: str = "nearest",
    session: Optional[requests.Session] = None,
) -> Tuple[np.ndarray, dict]:
    """Read a centered square window (default 1280m x 1280m) from a remote COG.

    Returns:
        arr: 2D numpy array of shape (H, W) (native size or resized to target_pixels).
        info: dict with epsg, native_res_m, native_shape, row0, col0, in_bounds_frac.
    """
    with HttpRangeFile(url, session=session) as hf:
        with tifffile.TiffFile(hf) as tif:
            page = tif.pages[0]
            epsg, ox, oy, sx, sy = _extract_geotransform(tif)
            tr = _get_transformer(epsg)
            ux, uy = tr.transform(lon, lat)

            cx = (ux - ox) / sx
            cy = (oy - uy) / sy
            win_px = int(round(window_m / sx))
            half = win_px / 2.0
            c0 = int(math.floor(cx - half))
            r0 = int(math.floor(cy - half))
            c1 = c0 + win_px
            r1 = r0 + win_px

            img_h, img_w = page.shape[:2]
            out = np.zeros((win_px, win_px), dtype=page.dtype)

            # Compute valid intersection with raster
            ir0, ir1 = max(0, r0), min(img_h, r1)
            ic0, ic1 = max(0, c0), min(img_w, c1)
            if ir0 >= ir1 or ic0 >= ic1:
                info = {
                    "epsg": epsg,
                    "native_res_m": sx,
                    "native_shape": (win_px, win_px),
                    "row0": r0,
                    "col0": c0,
                    "in_bounds_frac": 0.0,
                }
                if target_pixels and target_pixels != win_px:
                    out = np.zeros((target_pixels, target_pixels), dtype=page.dtype)
                return out, info

            tw = page.tilewidth
            th = page.tilelength
            if not page.is_tiled or tw is None or th is None:
                raise RuntimeError(f"Expected tiled COG, got untiled TIFF: {url}")

            tiles_across = (img_w + tw - 1) // tw
            t_r0 = ir0 // th
            t_r1 = (ir1 - 1) // th
            t_c0 = ic0 // tw
            t_c1 = (ic1 - 1) // tw

            fh = tif.filehandle
            for tr_idx in range(t_r0, t_r1 + 1):
                for tc_idx in range(t_c0, t_c1 + 1):
                    tile_index = tr_idx * tiles_across + tc_idx
                    offset = page.dataoffsets[tile_index]
                    bytecount = page.databytecounts[tile_index]
                    if bytecount == 0:
                        continue
                    raw_tile = hf.read_range_direct(offset, bytecount)
                    decoded, _, _ = page.decode(raw_tile, tile_index)
                    tile_arr = np.squeeze(decoded)
                    if tile_arr.ndim != 2:
                        tile_arr = tile_arr.reshape(th, tw)

                    tile_y0 = tr_idx * th
                    tile_x0 = tc_idx * tw
                    y_a = max(ir0, tile_y0)
                    y_b = min(ir1, tile_y0 + th)
                    x_a = max(ic0, tile_x0)
                    x_b = min(ic1, tile_x0 + tw)

                    out[y_a - r0 : y_b - r0, x_a - c0 : x_b - c0] = tile_arr[
                        y_a - tile_y0 : y_b - tile_y0,
                        x_a - tile_x0 : x_b - tile_x0,
                    ]

            in_bounds_frac = float((ir1 - ir0) * (ic1 - ic0)) / float(win_px * win_px)

    if target_pixels and target_pixels != win_px:
        scale_factor = float(target_pixels) / float(win_px)
        order = 1 if resample == "bilinear" else 0
        if order == 1:
            out = zoom(out.astype(np.float32), scale_factor, order=1)
        else:
            out = zoom(out, scale_factor, order=0)

    info = {
        "epsg": epsg,
        "native_res_m": sx,
        "native_shape": (win_px, win_px),
        "row0": r0,
        "col0": c0,
        "in_bounds_frac": round(in_bounds_frac, 6),
    }
    return out, info
