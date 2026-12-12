# SPDX-License-Identifier: AGPL-3.0-or-later
"""Scene base class for JungleKit's procedural audio-reactive visuals.

A scene either renders an RGB float32 image of shape (2*h, w, 3) into `px`
(kind = "pixels") that Canvas converts into ASCII or half-block art, followed by
an optional `draw_overlay(cv, telem)` pass, OR draws cells directly into the
Canvas (kind = "chars") via `draw_chars(cv, telem)`.
"""

import numpy as np

from ..telemetry import Telemetry


class Scene:
    key = "base"
    title = "UNTITLED"
    subtitle = ""
    default_genre = "jungle"
    kind = "pixels"            # "pixels" or "chars"
    ramp = "classic"
    bgfill = 0.14
    gamma = 0.95
    floor = 0.04               # ascii black point (see Canvas.blit_pixels)
    edges = False              # bool or float Sobel edge threshold
    variants = ("default",)
    variant_labels = ()

    def __init__(self, app=None, seed=None):
        self.app = app
        self.rng = np.random.default_rng(seed)
        self.t = 0.0
        self.w = 0
        self.h = 0
        self.variant = 0
        self._img = None
        self._events = []
        self._grid_key = None
        self._gy = None
        self._gx = None
        self._ngrid_key = None
        self._ny = None
        self._nx = None

    # -- lifecycle ---------------------------------------------------------
    def ensure_size(self, w, h):
        if w != self.w or h != self.h:
            w, h = max(1, int(w)), max(1, int(h))
            if w != self.w or h != self.h:
                self.w, self.h = w, h
                self.resize(w, h)

    def resize(self, w, h):
        pass

    def on_enter(self):
        pass

    def on_exit(self):
        pass

    def update(self, dt: float, telem: Telemetry | None = None):
        self.t += float(dt)

    # -- variants ----------------------------------------------------------
    def next_variant(self, step=1):
        n = max(1, len(self.variants))
        self.variant = (self.variant + int(step)) % n
        self.on_variant()

    def set_variant(self, idx):
        n = max(1, len(self.variants))
        if isinstance(idx, str):
            q = idx.strip().lower()
            names = [v.lower() for v in self.variants]
            labels = [v.lower() for v in self.variant_labels]
            if q in names:
                self.variant = names.index(q)
            elif q in labels:
                self.variant = labels.index(q)
            elif q.isdigit():
                self.variant = (int(q) - 1) % n
        else:
            self.variant = int(idx) % n
        self.on_variant()

    def on_variant(self):
        pass

    @property
    def variant_name(self):
        if self.variant_labels and 0 <= self.variant < len(self.variant_labels):
            return self.variant_labels[self.variant]
        if self.variants and 0 <= self.variant < len(self.variants):
            return self.variants[self.variant]
        return "default"

    # -- audio events & layout protection ----------------------------------
    def emit(self, event, **kw):
        """Queue a scene-originated audio event for App to drain and dispatch."""
        self._events.append((event, kw))

    def drain_events(self):
        """Return and clear pending scene events as list[(event_name, kwargs)]."""
        if not self._events:
            return []
        ev = self._events
        self._events = []
        return ev

    def keep_clear(self) -> tuple[int, int, int, int] | None:
        """Optional (x, y, w, h) cell rectangle overlays should try not to cover."""
        return None

    # -- rendering ----------------------------------------------------------
    def image(self):
        """Reusable float32 pixel buffer of shape (2*h, w, 3)."""
        shape = (max(2, self.h * 2), max(1, self.w), 3)
        if self._img is None or self._img.shape != shape:
            self._img = np.zeros(shape, np.float32)
        return self._img

    def render(self, cv, mode="ascii", telem: Telemetry | None = None):
        if telem is None:
            telem = Telemetry.synthetic(self.t, self.default_genre)
        self.ensure_size(cv.w, cv.h)
        if self.kind == "pixels":
            px = self.image()
            px.fill(0.0)
            res = self.draw_pixels(px, telem)
            if res is not None:
                px = res
            cv.blit_pixels(px, mode=mode, ramp=self.ramp, bgfill=self.bgfill,
                           gamma=self.gamma, floor=self.floor, edges=self.edges)
            self.draw_overlay(cv, telem)
        else:
            self.draw_chars(cv, telem)

    def draw_pixels(self, px: np.ndarray, telem: Telemetry):
        return px

    def draw_overlay(self, cv, telem: Telemetry):
        pass

    def draw_chars(self, cv, telem: Telemetry):
        cv.clear()

    # -- coordinate helpers -------------------------------------------------
    def grid(self):
        """Cached pixel coordinate grids (ys, xs) of shape (2*h, w) float32."""
        H, W = max(2, self.h * 2), max(1, self.w)
        key = (H, W)
        if self._grid_key != key:
            self._grid_key = key
            y = np.arange(H, dtype=np.float32)[:, None]
            x = np.arange(W, dtype=np.float32)[None, :]
            self._gy = np.broadcast_to(y, (H, W)).copy()
            self._gx = np.broadcast_to(x, (H, W)).copy()
        return self._gy, self._gx

    def norm_grid(self):
        """Cached normalized pixel grids (ny, nx) with ny in [-1, 1] and aspect-correct nx."""
        H, W = max(2, self.h * 2), max(1, self.w)
        key = (H, W)
        if self._ngrid_key != key:
            self._ngrid_key = key
            y = np.linspace(-1.0, 1.0, H, dtype=np.float32)
            aspect = W / float(max(1, H))
            x = np.linspace(-aspect, aspect, W, dtype=np.float32)
            self._ny, self._nx = np.meshgrid(y, x, indexing="ij")
        return self._ny, self._nx
