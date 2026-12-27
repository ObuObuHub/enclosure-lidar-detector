"""The two pages of the scanner, choosing the ground and the map of what was found, and what answers them: a small server on this
computer, or a Colab notebook."""
import base64
import collections
import glob
import hashlib
import itertools
import json
import os
import re
import shutil
import threading
import time

import numpy as np

from . import export, own, pictures, record, scan, shaded
from .tiles import Tiles

HERE = os.path.dirname(os.path.abspath(__file__))
SIZES = [1, 2, 3, 5, 10]
PART = 3 << 20              # bytes of a page handed over at a time: a notebook passes little more in one answer
PACE = {"cuda": 0.25, "mps": 0.6, "cpu": 10.0}     # seconds a km2 of terrain takes, its margin included; "cpu" on the two cores of a free notebook
CALLS = "area locate bring cut earlier start again look stop page".split()


def _html(name, **parts):
    """A page with its scripts and data put in place of the marks /*NAME*/."""
    with open(os.path.join(HERE, name), encoding="utf-8") as f:
        html = f.read()
    for mark, part in parts.items():
        if part.endswith((".js", ".css")):
            with open(os.path.join(HERE, part), encoding="utf-8") as f:
                part = f.read()
        html = html.replace(f"/*{mark.upper()}*/", part)
    return html


def _json(data):
    return json.dumps(data, ensure_ascii=False).replace("</", "<\\/")


def start_page(setup):
    return _html("start.html", leaflet="leaflet.js", style="leaflet.css", setup=_json(setup))


def map_page(done):
    """What was found, as one HTML file that opens anywhere without the scanner: the relief, the heights, the places and the tables."""
    places, parts = done.places(), []
    for bounds, image, reading, packed in done.parts():
        parts.append({"bounds": bounds, "relief": pictures.text(image), "heights": {**reading, "data": pictures.text(packed)}})
    data = {**heading(done), "when": time.time(), "places": places, "ground": done.ground(), "parts": parts, "projection": pictures.projection(done.box),
            "whole": done.state == "done", "register": done.sites is not None, "control": done.detector.ground[done.control], "files": {kind: pictures.text(content) for kind, content in export.made(places).items()}}
    return _html("map.html", leaflet="leaflet.js", style="leaflet.css", ground="ground.js", data=_json(data))


def heading(s):
    """The size, the name and the borders of a scan."""
    west, south, east, north = s.box
    return {"name": s.name, "km": None if s.commune or s.mine else (east - west) / 1000, "km2": s.mine["km2"] if s.mine else scan.km2(s.pieces), "own": bool(s.mine),
            "outline": s.outline(), "romania": s.romania, "system": s.system}


class App:
    """Answers the pages. One scan runs at a time."""

    def __init__(self, detector, cache, folder):
        self.detector, self.tiles, self.folder = detector, Tiles(cache), os.path.expanduser(folder)
        self.scans, self.cutting, self.pages = {}, {}, {}
        self._lock = threading.Lock()
        for f in glob.glob(os.path.join(self.folder, "terrain", "new_*")):       # handed over in part, then left
            shutil.rmtree(f, ignore_errors=True)

    def setup(self, mode):
        return {"mode": mode, "sizes": SIZES, "slow": self.detector.device == "cpu"}

    def answer(self, name, args):
        try:
            if name not in CALLS:
                raise KeyError(name)
            with self._lock:
                return getattr(self, name)(**args)
        except Exception as e:
            import traceback
            traceback.print_exc()
            return {"error": f"{type(e).__name__}: {e}"}

    # ── choosing ─────────────────────────────────────────────────────────────────────────────────────────────────
    def _asked(self, lat, lon, km):
        """The ground asked for: (id, rectangle, commune, name of the place); None where there is no terrain."""
        lat, lon = float(lat), float(lon)
        here = record.commune_at(*pictures.from_wgs.transform(lon, lat))
        if km == "commune":
            if not here:
                return None
            id, box = f"c{here.siruta}", scan.box_of(here)
        else:
            box = scan.box_around(lat, lon, min(float(km), max(SIZES)))
            id = "_".join(map(str, box))
        return (id, box, here if km == "commune" else None, here.title if here else "") if scan.in_romania(box) else None

    def _lidar(self, box, commune):
        """Resolution of the terrain model in a rectangle or a commune, that of the largest part first."""
        west, south, east, north = box
        seen = collections.Counter()
        for e, n in itertools.product(np.linspace(west, east, 9)[1:-1], np.linspace(south, north, 9)[1:-1]):
            if not commune or record.inside(commune.rings, e, n):
                lon, lat = pictures.to_wgs.transform(e, n)
                square = int(n // 1000), int(e // 1000)
                seen[shaded.HEIGHTS if self.tiles.exists(*square) and not shaded.bare(*square) else shaded.zone(lat, lon)] += 1
        return [cell for cell, _ in seen.most_common() if cell]

    def _minutes(self, parts):
        return sum(map(scan._terrain, parts)) * PACE[self.detector.device] / 60

    def area(self, lat, lon, km):
        """What a scan here would cover, and how long it would take."""
        asked = self._asked(lat, lon, km)
        if not asked:
            return {"error": "outside"}
        _, box, commune, name = asked
        parts = scan.pieces(box, commune)
        return {"name": name, "km2": scan.km2(parts), "minutes": self._minutes(parts), "outline": scan.outline(box, commune), "lidar": self._lidar(box, commune)}

    def locate(self, east, north):
        """Stereo 70 -> latitude, longitude. Surveyors write the north first, so when only one order falls in Romania it is taken."""
        orders = [(float(east), float(north)), (float(north), float(east))]
        e, n = next(((e, n) for e, n in orders if record.commune_at(e, n)), orders[0])
        lon, lat = pictures.to_wgs.transform(e, n)
        return {"lat": lat, "lon": lon}

    # ── a terrain model of the user's own ────────────────────────────────────────────────────────────────────────
    def _terrain(self, id):
        if not re.fullmatch(r"\w+", id):
            raise ValueError(f"not a terrain model: {id}")
        return os.path.join(self.folder, "terrain", id)

    def bring(self, key, name, at, data):
        """A part of a file, handed over by the page."""
        folder = self._terrain("new_" + key)
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, os.path.basename(name)), "r+b" if at else "wb") as f:
            f.seek(at)
            f.write(base64.b64decode(data))
        return {}

    def cut(self, key):
        """Makes tiles of the files brought, in the background; answers with what there is to scan, or why it cannot be."""
        if key not in self.cutting:
            state = self.cutting[key] = {"wait": True, "share": 0.0}
            threading.Thread(target=self._cut, args=(self._terrain("new_" + key), state), daemon=True).start()
        state = self.cutting[key]
        return dict(state) if state["wait"] else self.cutting.pop(key)["answer"]

    def _cut(self, folder, state):
        try:
            paths = sorted(f.path for f in os.scandir(folder))
            sums = [hashlib.sha1() for _ in paths]
            for path, h in zip(paths, sums):
                with open(path, "rb") as f:
                    while part := f.read(1 << 20):
                        h.update(part)
            id = "own_" + hashlib.sha1("".join(h.hexdigest() for h in sums).encode()).hexdigest()[:12]      # the same files are the same terrain
            about = own.cut(paths, self._terrain(id), lambda share: state.update(share=round(share, 3)))
            answer = {"id": id, "name": about["name"], "km2": about["km2"], "minutes": self._minutes(scan.pieces(about["box"])), "outline": about["outline"], "guessed": about["guessed"]}
        except own.TerrainError as e:
            answer = {"error": str(e)}
        except Exception as e:
            import traceback
            traceback.print_exc()
            answer = {"error": f"{type(e).__name__}: {e}"}
        shutil.rmtree(folder, ignore_errors=True)       # the tiles are enough
        state.update(answer=answer, wait=False)

    # ── scanning ─────────────────────────────────────────────────────────────────────────────────────────────────
    def _open(self, id, box, commune=None, name="", mine=None):
        if id not in self.scans:
            tiles = Tiles(self.tiles.cache, self._terrain(mine["id"])) if mine else self.tiles
            self.scans[id] = scan.Scan(box, self._kept(id), tiles, self.detector, commune, name, mine)

    def _run(self, id):
        """One scan at a time."""
        self.halt()
        self.pages.pop(id, None)
        self.scans[id].start()
        return {"id": id, **heading(self.scans[id])}

    def halt(self):
        for s in self.scans.values():
            s.stop()

    def _known(self, id):
        """A scan of this run or made before."""
        if not re.fullmatch(r"\w+", id) or not self.reopen(id):
            raise ValueError(f"not a scan: {id}")
        return self.scans[id]

    def _kept(self, id):
        """The folder of a scan."""
        return os.path.join(self.folder, f"{id}_model{self.detector.version}")

    def reopen(self, id):
        """Is there such a scan, of this run or made before? One made before is taken from its folder."""
        asked = id not in self.scans and scan.kept(self._kept(id), "scan.json")
        if asked and (not asked["own"] or (about := scan.kept(self._terrain(asked["own"]), "own.json"))):
            mine = asked["own"] and {"id": asked["own"], **about}
            self._open(id, asked["box"], asked["commune"] and record.commune(asked["commune"]), "", mine)
            self.scans[id].settle()
        return id in self.scans

    def start(self, lat=0, lon=0, km=0, name="", own=None):
        """Scan a square, a commune or a terrain of the user's own."""
        if own:
            mine = {"id": own, **scan.kept(self._terrain(own), "own.json")}
            self._open(own, mine["box"], None, mine["name"], mine)
            return self._run(own)
        asked = self._asked(lat, lon, km)
        if not asked:
            return {"error": "outside"}
        id, box, commune, here = asked
        self._open(id, box, commune, here if commune else name or here)
        return self._run(id)

    def earlier(self):
        """Scans made before with this model, the latest first."""
        ending, out = f"_model{self.detector.version}", []
        for f in os.scandir(self.folder) if os.path.isdir(self.folder) else ():
            asked = f.name.endswith(ending) and scan.kept(f.path, "scan.json")
            if asked and not (asked["own"] and not scan.kept(self._terrain(asked["own"]), "own.json")):
                west, _, east, _ = asked["box"]
                out.append({"id": f.name.removesuffix(ending), "name": scan.kept(f.path, "name.json") or "", "km": None if asked["commune"] or asked["own"] else (east - west) / 1000,
                            "own": bool(asked["own"]), "when": os.path.getmtime(os.path.join(f.path, "scan.json"))})
        return sorted(out, key=lambda s: -s["when"])[:20]

    def again(self, id):
        """Go on with a scan that was stopped, also one made before."""
        self._known(id)
        return self._run(id)

    def stop(self, id):
        self._known(id).stop()
        return {}

    def look(self, id):
        """Progress, and how many places of each strength were found so far."""
        s = self._known(id)
        return {"progress": s.progress(), "found": collections.Counter(p["level"] for p in s.places()), "ground": s.ground()}

    def map(self, id):
        """The map of a scan; None where there is no such scan."""
        with self._lock:
            known = self.reopen(id)
        return map_page(self.scans[id]) if known else None

    def page(self, id, start=0):
        """The map of what was found, in parts; the first part makes it."""
        if not start or id not in self.pages:
            self.pages[id] = map_page(self._known(id)).encode()
        content = self.pages[id]
        return {"data": base64.b64encode(content[start:start + PART]).decode(), "size": len(content), "next": start + PART}


def serve(app, port=8765, show=True):
    """Run the pages on this computer only."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        def send(self, status, kind, body):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/":
                return self.send(200, "text/html; charset=utf-8", start_page(app.setup("server")).encode())
            asked = re.fullmatch(r"/map/(\w+)", path)
            page = asked and app.map(asked[1])
            if page:
                return self.send(200, "text/html; charset=utf-8", page.encode())
            self.send(404, "text/plain", b"not found")

        def do_POST(self):
            if self.headers.get("X-Scanner") != "1":          # other web pages cannot send this header here
                return self.send(403, "text/plain", b"refused")
            args = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or "{}")
            self.send(200, "application/json", json.dumps(app.answer(self.path.removeprefix("/api/"), args)).encode())

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    address = f"http://127.0.0.1:{port}/"
    print(f"The scanner is open at {address}\nPress Ctrl+C to close it.", flush=True)
    if show:
        import webbrowser
        threading.Timer(0.5, webbrowser.open, [address]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


def colab(folder="/content"):
    """Show the first page under the notebook cell; the map opens in a tab of its own."""
    import __main__
    from google.colab import output
    from IPython.display import HTML, JSON, clear_output, display

    from .detector import Detector

    earlier = getattr(__main__, "_scanner", None)
    if earlier:         # the cell was run again: a scan that is still going would slow down the next one
        earlier.halt()
    app = __main__._scanner = App(Detector(), os.path.join(folder, "tiles"), os.path.join(folder, "scans"))
    output.register_callback("scanner", lambda name, args: JSON(json.loads(json.dumps(app.answer(name, args)))))
    clear_output(wait=True)         # what was written while it was starting
    display(HTML(start_page(app.setup("colab"))))
