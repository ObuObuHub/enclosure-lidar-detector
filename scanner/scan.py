"""A scan from request to result: works piece by piece, keeps every finished piece on disk and continues from there."""
import functools
import json
import math
import os
import threading
import time

import numpy as np

from . import own, pictures, record, shaded
from .detector import DITCH, SHAPES
from .relief import MARGIN, Area
from .steps import follow
from .tiles import DownloadError

PIECE = 5000        # m: larger areas are scanned in parts of at most this size
CONTENT = 1         # what a finished piece holds; pieces kept from an earlier version of the scanner are scanned again
STEPS = {"terrain": 0.4, "search": 0.6}         # steps of the work on a piece and their share of the bar
KINDS = *SHAPES, DITCH
LEVELS = ("strong", 1 / 10), ("medium", 1 / 3), ("weak", 1.0)       # at most so many signals like it to a km2 of ordinary ground


def box_around(lat, lon, km):
    """Square of `km` km centred on a point, in Stereo 70 (even metres)."""
    e, n = pictures.from_wgs.transform(lon, lat)
    if not (np.isfinite(e) and np.isfinite(n)):
        raise ValueError(f"not a position: {lat}, {lon}")
    half = round(km * 250) * 2
    e, n = 2 * round(e / 2), 2 * round(n / 2)
    return e - half, n - half, e + half, n + half


def beside(box, others):
    """The square moved by at most a quarter of its side, so that it meets the edges of those that were scanned before."""
    box, most = list(box), (box[2] - box[0]) / 4
    for low in (0, 1):                              # west and east, then south and north
        high, across = low + 2, 1 - low
        near = [o for o in others if o[across] - most <= box[across + 2] and o[across + 2] + most >= box[across]]
        move = min((a - b for o in near for a in (o[low], o[high]) for b in (box[low], box[high]) if abs(a - b) <= most), key=abs, default=0)
        box[low], box[high] = box[low] + move, box[high] + move
    return tuple(box)


def box_of(commune):
    """Rectangle of even metres around a commune."""
    (w, s), (e, n) = np.vstack(commune.rings).min(0), np.vstack(commune.rings).max(0)
    return 2 * int(w // 2), 2 * int(s // 2), 2 * int(-(-e // 2)), 2 * int(-(-n // 2))


def pieces(box, commune=None):
    """The rectangle, cut into equal parts, row by row from the north-west; of a commune, only what holds a part of it."""
    west, south, east, north = box
    cut = lambda a, b, n: [a + 2 * round((b - a) * i / n / 2) for i in range(n + 1)]
    xs, ys = cut(west, east, math.ceil((east - west) / PIECE)), cut(south, north, math.ceil((north - south) / PIECE))
    whole = [(a, c, b, d) for c, d in reversed(list(zip(ys, ys[1:]))) for a, b in zip(xs, xs[1:])]
    return [part for part in (record.part_in(commune.rings, *p) for p in whole) if part] if commune else whole


def outline(box, commune=None):
    """Borders of the scanned ground, for the map: rings of [lat, lon]."""
    return pictures.rings(commune.rings) if commune else [pictures.outline(*box)]


def km2(parts):
    return round(sum((e - w) * (n - s) for w, s, e, n in parts) / 1e6, 1)


def read(piece, tiles, report=lambda share: None):
    return follow(reading(piece, tiles, report), tiles.answer)


def reading(piece, tiles, report=lambda share: None):
    """Terrain of one piece and the state of its square kilometres: heights where they are published, elsewhere the relief worked back
    from pictures. Both are asked for with `yield`.

    A square is [north km, east km, state, measured share, km2 inside the piece, resolution of the terrain model in m], where state is
    "scanned", "outside" (there is no terrain there) or "failed" (there is, but it could not be fetched).
    """
    west, south, east, north = piece
    loaded, failed = yield "tiles", Area.tiles_needed(*piece), report
    area, squares, lost = Area(loaded, *piece), [], False
    if tiles.pictures:
        beyond = area.beyond(lambda n, e: tiles.exists(n, e) and not shaded.bare(n, e))
        if beyond.any():
            try:
                z, _, layer = yield from tiles.pictures.steps(*area.extent, report)
                area.complete(z, layer, beyond)
            except DownloadError as e:
                print(e, flush=True)
                lost = True
    for n in range(south // 1000, (north - 1) // 1000 + 1):
        for e in range(west // 1000, (east - 1) // 1000 + 1):
            box = max(west, e * 1000), max(south, n * 1000), min(east, e * 1000 + 1000), min(north, n * 1000 + 1000)
            share = float(np.isfinite(area.z[area.part(*box)]).mean())
            empty = (n, e) not in loaded or shaded.bare(n, e)
            state = "failed" if (n, e) in failed or lost and empty else "scanned" if (n, e) in loaded or share else "outside"
            squares.append([n, e, state, round(share, 3), (box[2] - box[0]) * (box[3] - box[1]) / 1e6, _lidar(area, *box)])
    return area, squares


def _lidar(area, west, south, east, north):
    """Resolution of the terrain model that a rectangle was read from."""
    source = area.source(west, south, east, north)
    return shaded.HEIGHTS if source < 0 else shaded.LAYERS[source].lidar


class Stopped(Exception):
    """The scan was asked to stop."""


class Scan:
    """One rectangle (west, south, east, north; whole even metres, Stereo 70), a commune inside it or a terrain model of the user's own
    (`mine`: its own.json, with its id), scanned into a folder."""

    def __init__(self, box, folder, tiles, detector, commune=None, name="", mine=None):
        self.box = tuple(int(v) for v in box)
        if any(v % 2 for v in self.box) or self.box[0] >= self.box[2] or self.box[1] >= self.box[3]:
            raise ValueError(f"not a rectangle in even metres: {self.box}")
        self.folder, self.tiles, self.detector = folder, tiles, detector
        self.pieces, self.commune, self.mine = pieces(self.box, commune), commune, mine
        self._theirs = mine and own.coordinates(mine)                # Stereo 70 -> the system of the user's files
        self.results = {}
        self.step, self.share, self.state, self.error = "terrain", 0.0, "waiting", None
        self._stop, self._lock, self.thread = threading.Event(), threading.Lock(), None
        self._piece, self._fresh, self._clock = None, set(), 0.0      # piece being scanned; pieces finished in this run
        self._pace = {step: [0.0, 0.0] for step in STEPS}             # seconds spent in each step, km2 they covered
        os.makedirs(folder, exist_ok=True)
        request = {"box": list(self.box), "model": detector.version, "commune": commune and commune.siruta, "own": mine and mine["id"]}
        if (kept(folder, "scan.json") or request) != request:
            raise ValueError(f"{folder} holds a different scan; choose another folder")
        self._keep("scan.json", request)
        for piece in self.pieces:
            result = kept(folder, self._name(piece) + ".json")
            if result and result["content"] == CONTENT:
                self.results[piece] = result
        self.pace = None                                              # seconds a km2 takes, once a piece was scanned in this run
        self.name, self.sites = kept(folder, "name.json") or "", kept(folder, "register.json")      # registered sites, once asked
        if name and name != self.name:
            self.name = name
            self._keep("name.json", name)

    @staticmethod
    def _name(piece):
        return "_".join(map(str, piece))

    def _keep(self, name, content):
        keep(self.folder, name, content)

    # ── the work ─────────────────────────────────────────────────────────────────────────────────────────────────
    def run(self):
        return follow(self.work(), self._answer)

    def _answer(self, name, *about):
        """What the work asks for: terrain, registered sites, or what a network says."""
        if name in ("tiles", "pictures"):
            return self.tiles.answer(name, *about)
        return record.fetch(name, *about) if name == "register" else self.detector.answer(name, *about)

    def work(self):
        """Scan what is not finished yet, in steps. Returns True when everything is done, False when stopped."""
        self.state, self.error = "running", None
        self._piece, self._fresh = None, set()
        try:
            for piece in self.pieces:
                if self._finished(piece):
                    continue
                if self._stop.is_set():
                    self.state = "stopped"
                    return False
                with self._lock:
                    self._piece, self.step, self.share, self._clock = piece, "terrain", 0.0, time.time()
                result = yield from self._scan(piece)
                self._note("search", 1)
                with self._lock:
                    self.results[piece], self._piece = result, None
                    self._fresh.add(piece)
                    if result["relief"]:
                        self.pace = round(sum(seconds / km2 for seconds, km2 in self._pace.values()), 3)
            if self.sites is None:
                yield from self._ask_register()
            self.state = "done"
            return True
        except Stopped:
            self.state, self._piece = "stopped", None
            return False
        except Exception as e:
            self.state, self.error = "error", f"{type(e).__name__}: {e}"
            raise

    def start(self):
        """Run in the background."""
        self._stop.clear()
        if self.thread and self.thread.is_alive():
            return
        self.state = "running"
        self.thread = threading.Thread(target=self._quiet, daemon=True)
        self.thread.start()

    def _quiet(self):
        try:
            self.run()
        except Exception:
            import traceback
            traceback.print_exc()

    def stop(self):
        self._stop.set()

    def settle(self):
        """The state of a scan taken from its folder."""
        self.state = "done" if all(self._finished(p) for p in self.pieces) else "stopped"

    def _finished(self, piece):
        """Nothing left to do for this piece in this run; squares that could not be fetched are tried again once per run."""
        old = self.results.get(piece)
        return piece in self._fresh or old is not None and not any(s[2] == "failed" for s in old["squares"])

    def _report(self, step, share):
        """Called along the way: `share` of this step is done."""
        if self._stop.is_set():
            raise Stopped
        self._note(step, share)

    def _note(self, step, share):
        """The time since the last call went into the step before."""
        now = time.time()
        with self._lock:
            pace = self._pace[self.step]
            pace[0] += now - self._clock
            pace[1] += ((share if step == self.step else 1) - self.share) * _terrain(self._piece)
            self.step, self.share, self._clock = step, share, now

    def _scan(self, piece):
        area, squares = yield from reading(piece, self.tiles, lambda share: self._report("terrain", share))
        self._report("search", 0)
        result = {"content": CONTENT, "when": round(time.time()), "signals": [], "squares": squares, "relief": None, "heights": None}
        measured = np.isfinite(area.z)
        if any(s[3] for s in squares):
            z, (west, south, east, north) = np.where(measured, area.z, np.nanmedian(area.z)), piece
            found = yield from self.detector.steps(z, measured, (area.x0, area.y1), lambda share: self._report("search", 0.97 * share))
            for x, y, radius, shape, score in found:
                e, n, rate = area.x0 + x, area.y1 - y, self.detector.rate(shape, score, self.control)
                if rate <= LEVELS[-1][1] and west <= e < east and south <= n < north:
                    height = area.z[area.part(2 * int(e // 2), 2 * int(n // 2), 2 * int(e // 2) + 2, 2 * int(n // 2) + 2)][0, 0]
                    result["signals"].append({"e": round(e), "n": round(n), "radius": round(radius), "shape": shape, "score": round(score, 3), "rate": rate,
                                              "altitude": None if np.isnan(height) else round(float(height), 1),
                                              "lidar": None if self.mine else _lidar(area, *(2 * int(v // 2) for v in (e - 20, n - 20, e + 20, n + 20)))})
            image, result["relief"] = pictures.overlay(area)
            packed, result["heights"] = pictures.heights(area)
            self._keep(self._name(piece) + ".webp", image)
            self._keep(self._name(piece) + ".z", packed)
        self._keep(self._name(piece) + ".json", result)
        return result

    def _ask_register(self):
        """The registered sites of the scanned ground and a little around it; kept only when the register answered."""
        w, s, e, n = self.box
        try:
            self.sites = (yield from record.asking(w - record.NEAR, s - record.NEAR, e + record.NEAR, n + record.NEAR)) if self.romania else []
            self._keep("register.json", self.sites)
        except record.RegisterError as error:
            print(f"the register of archaeological sites did not answer: {error}", flush=True)

    # ── what is known so far ─────────────────────────────────────────────────────────────────────────────────────
    def places(self):
        """Places found so far, the strongest first. Signals of several shapes at one place are one place, named after the strongest; if one of its
        strongest is a circle of ditch, that gives its middle and its size."""
        with self._lock:
            found = [s for piece in self.pieces if piece in self.results for s in self.results[piece]["signals"]]
        if self.commune:
            found = [s for s in found if record.inside(self.commune.rings, s["e"], s["n"])]
        level = lambda s: next(i for i, (_, most) in enumerate(LEVELS) if s["rate"] <= most)
        near = lambda a, b: math.hypot(a["e"] - b["e"], a["n"] - b["n"]) < max(a["radius"], b["radius"]) + 30
        places = []                                     # lists of signals; those as strong as the first one tell how far the place reaches
        for s in sorted(found, key=lambda s: (level(s), s["rate"], KINDS.index(s["shape"]), -s["score"], s["e"], s["n"])):
            place = next((p for p in places if any(near(s, t) for t in p if level(t) == level(p[0]))), None)
            if place:
                place.append(s)
            else:
                places.append([s])
        return [self._known(self._one(place, level), i) for i, place in enumerate(places, 1)]

    @staticmethod
    def _one(place, level):
        first = place[0]
        strongest = {s["shape"]: s for s in reversed(place) if level(s) == level(first)}
        shape = "ring" if first["shape"] == "semicircle" and {"ring", DITCH} <= strongest.keys() else first["shape"]       # a whole circle of ditch: the line closes
        middle = strongest.get(DITCH, first)
        also = list(dict.fromkeys(s["shape"] for s in place if level(s) <= level(first) + 1 and s["shape"] != shape))
        return {**first, **{k: middle[k] for k in ("e", "n", "radius", "altitude", "lidar")}, "shape": shape, "also": also, "level": LEVELS[level(first)][0]}

    def _known(self, p, i):
        """A place with its number, its position on other maps, its commune and the registered site at it or near it."""
        lon, lat = pictures.to_wgs.transform(p["e"], p["n"])
        x, y = self._theirs(p["e"], p["n"]) if self._theirs else (p["e"], p["n"])
        where, site = record.commune_at(p["e"], p["n"]), self.sites and record.nearest(self.sites, p["e"], p["n"])
        return dict(p, id=i, lat=round(lat, 6), lon=round(lon, 6), x=round(x), y=round(y), crs=self.system or "Stereo 70", commune=where and where.name,
                    county=where and where.county, siruta=where and where.siruta, site=site or None)

    def ground(self):
        """km2 asked for, scanned, without terrain data and not downloaded; the resolution of the terrain model in m, that of the largest part
        first; and the squares that were not scanned."""
        with self._lock:
            squares = [(piece, *s) for piece, r in self.results.items() for s in r["squares"]]
        km = {"asked": self.mine["km2"] if self.mine else km2(self.pieces), "scanned": 0.0, "nodata": 0.0, "failed": 0.0}
        missing, lidar = [], {}
        for (w, s, a, b), n, e, state, share, size, cell in squares:
            lidar[cell] = lidar.get(cell, 0) + share * size
            km["failed" if state == "failed" else "scanned"] += size if state == "failed" else share * size
            km["nodata"] += 0 if state == "failed" else (1 - share) * size
            if share < 0.02:
                corners = max(w, e * 1000), max(s, n * 1000), min(a, e * 1000 + 1000), min(b, n * 1000 + 1000)
                missing.append({"state": state, "outline": pictures.outline(*corners)})
        if self.mine:                                   # around files that are not in Stereo 70 the squares are never full
            km, missing, lidar = {**km, "nodata": 0.0}, [], {}
        return {**{k: round(v, 2) for k, v in km.items()}, "lidar": [cell for cell, v in sorted(lidar.items(), key=lambda p: -p[1]) if v >= 0.02], "missing": missing}

    def progress(self):
        """How far the scan is: 0-1, the current step and the seconds left at the pace of this scan (None while unknown)."""
        with self._lock:
            whole, rest = sum(map(_terrain, self.pieces)), sum(_terrain(p) for p in self.pieces if not self._finished(p))
            here, now = _terrain(self._piece) if self._piece else 0, list(STEPS).index(self.step)
            done = {step: here * (1 if i < now else self.share if i == now else 0) for i, step in enumerate(STEPS)}
            share, left = 1 - (rest - sum(STEPS[step] * done[step] for step in STEPS)) / whole, None
            if self.state == "running" and self._pace["search"][1] > 0.1 * here:
                left = round(sum(seconds / km2 * (rest - done[step]) for step, (seconds, km2) in self._pace.items() if km2))
            return {"state": self.state, "step": self.step, "share": round(share, 3), "left": left, "error": self.error}

    def parts(self, but=()):
        """The finished pieces that have terrain, but for those named: (name, bounds of the relief picture, the picture, how to read the
        heights, the heights)."""
        with self._lock:
            ready = [(self._name(p), r) for p, r in self.results.items() if r["relief"] and self._name(p) not in but]
        for name, r in ready:
            with open(os.path.join(self.folder, name + ".webp"), "rb") as image, open(os.path.join(self.folder, name + ".z"), "rb") as packed:
                yield name, r["relief"], image.read(), r["heights"], packed.read()

    @property
    def when(self):
        """The time the last piece was scanned."""
        return max((r.get("when", 0) for r in self.results.values()), default=0) or os.path.getmtime(os.path.join(self.folder, "scan.json"))

    def outline(self):
        return self.mine["outline"] if self.mine else outline(self.box, self.commune)

    @property
    def system(self):
        """Name of the coordinates given besides latitude and longitude: those of the user's files, or Stereo 70."""
        return self.mine["system"] if self._theirs else "Stereo 70" if self.romania else None

    @property
    def control(self):
        """The ground whose false alarms the signals are compared with."""
        return "romania" if self.romania else "elsewhere"

    @functools.cached_property
    def romania(self):
        """Does any of it lie in Romania, where communes, registered sites and the old map are known?"""
        return in_romania(self.box)


def in_romania(box):
    w, s, e, n = box
    return any(record.commune_at(x, y) for x in np.linspace(w, e, 5) for y in np.linspace(s, n, 5))


def keep(folder, name, content):
    """Write a whole file or nothing."""
    path = os.path.join(folder, name)
    with open(path + ".part", "wb") as f:
        f.write(content if isinstance(content, bytes) else json.dumps(content, ensure_ascii=False).encode())
    os.replace(path + ".part", path)


def kept(folder, name):
    """What was noted in a folder; None if nothing."""
    path = os.path.join(folder, name)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)


def _terrain(piece):
    """km2 read for a piece, with the margin around it: the work grows with them."""
    west, south, east, north = piece
    return (east - west + 2 * MARGIN) * (north - south + 2 * MARGIN) / 1e6
