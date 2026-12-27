"""The detector: from heights in cells of 2 m to signals, places whose relief looks like an earthwork enclosure.

Two networks work one after the other. The first is small: it sees the ground as height above the surroundings and searches it
with cells of several sizes. The second, a ResNet18 that started from ordinary photographs, looks at every place the first one
proposes, in the coloured relief, twice as fine. Circular ditches are searched apart, by the curvature of the ground along the
radius, and judged by a third, very small network.
"""
import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.pt")
CELL = 2.0                      # m, cells of the heights given to the detector
CELLS = 2.0, 3.0, 4.5, 6.75, 10.125     # m, cells the first network searches with
SHAPES = "ring", "semicircle", "promontory"
DITCH = "ditch"
SEE = 96                        # cells across that the first network sees
EDGE = 31                       # cells around them that its input is worked out from
STEP = 8                        # cells between two neighbouring windows
EFFORT = 0.38, 0.25, 0.19, 0.12, 0.06   # share of the first network's work that each size of cell takes
CLOSER, AROUND = 192, 47        # the same two for the second network
CUT = 336                       # cells cut out for the second network
UNIT = 0.005                    # m, heights cut out are rounded to this


def device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def _mean(z, k):
    """Mean over k x k cells; the picture loses k - 1 cells across."""
    return F.avg_pool2d(F.avg_pool2d(z, (k, 1), 1), (1, k), 1)


def _inner(x, k):
    return x[:, :, k:x.shape[2] - k, k:x.shape[3] - k]


def raised(z):
    """N x 1 x H x W heights -> N x 3 x (H - 62) x (W - 62): how far each cell stands above the mean of the 11, 21 and 31 cells
    around it, divided by how uneven the ground is there, so that a bank of 20 cm in a field looks like one of 2 m on a hill."""
    z = _mean(z, 3)
    above = torch.cat([_inner(z, 15) - _inner(_mean(z, 2 * r + 1), 15 - r) for r in (5, 10, 15)], 1)
    return (_inner(above, 15) / (_mean(above * above, 31) + 0.03 ** 2).sqrt()).clamp(-4, 4) * 0.5


def coloured(z):
    """N x 1 x H x W heights -> N x 3 x (H - 94) x (W - 94): the relief in colours, 0-1. Orange stands above the ground around,
    blue lies below it; the light comes from the north-west."""
    z = _mean(z, 3)
    above = _inner(z, 15) - _mean(z, 31)
    east, south = _inner((z[:, :, 1:-1, 2:] - z[:, :, 1:-1, :-2]) / 2, 14), _inner((z[:, :, 2:, 1:-1] - z[:, :, :-2, 1:-1]) / 2, 14)
    usual = (_mean(above * above, 63) + 0.03 ** 2).sqrt() * 2.2
    steep = (_mean(east * east + south * south, 63) + 0.03 ** 2).sqrt() * 2.2
    c = (_inner(above, 31) / usual).clamp(-1, 1)
    light = (0.62 + (_inner(east, 31) + _inner(south, 31)) * 0.7 * 1.6 * 0.45 / steep).clamp(0.15, 1)
    up, down = c.clamp(0, 1), (-c).clamp(0, 1)
    return torch.cat([(200 * (1 - up - down) + a * up + b * down) * light * 1.25 / 255 for a, b in ((235, 80), (110, 120), (70, 215))], 1).clamp(0, 1)


class FirstNet(nn.Module):
    """Five layers, 191 thousand numbers. Three answers, one for each shape; the fourth, a piece of rampart, only helped to train."""

    def __init__(self, answers=4):
        super().__init__()
        layers, a = [], 3
        for b in (16, 32, 64, 96, 128):
            layers += [nn.Conv2d(a, b, 3, 2, 0, bias=False), nn.BatchNorm2d(b), nn.ReLU()]
            a = b
        self.c, self.f = nn.Sequential(*layers), nn.Linear(a, answers)

    def forward(self, x):
        return self.f(self.c(x).mean((2, 3)))[:, :3]

    def everywhere(self, x):
        """The answers for every window of 96 x 96 cells, 8 cells apart."""
        rows, cols = (x.shape[2] - SEE) // STEP + 1, (x.shape[3] - SEE) // STEP + 1
        out = torch.empty(3, rows, cols, device=x.device)
        for a in range(4):
            for b in range(4):
                part = out[:, a::4, b::4]
                if part.numel():
                    g = F.avg_pool2d(self.c(x[:, :, STEP * a:, STEP * b:]), 2, 1)[0]
                    part.copy_((torch.einsum("chw,kc->khw", g, self.f.weight[:3]) + self.f.bias[:3, None, None])[:, :part.shape[1], :part.shape[2]])
        return out


class SecondNet(nn.Module):
    """ResNet18, with an answer for each shape."""

    def __init__(self):
        from torchvision.models import resnet18
        super().__init__()
        self.n, self.f = resnet18(), nn.Linear(512, 3)
        self.n.fc = nn.Identity()
        self.register_buffer("m", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None], persistent=False)
        self.register_buffer("s", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None], persistent=False)

    def forward(self, x):
        return self.f(self.n((x - self.m) / self.s))


class DitchNet(nn.Module):
    """Looks at the ground around a circle, unrolled: 64 directions by 32 distances from the middle."""

    def __init__(self, a=16, b=32):
        super().__init__()
        self.c = nn.ModuleList([nn.Conv2d(3, a, (5, 3), padding=(0, 1), bias=False), nn.Conv2d(a, b, (5, 3), stride=(2, 1), padding=(0, 1), bias=False),
                                nn.Conv2d(b, b, (5, 3), stride=(2, 1), padding=(0, 1), bias=False)])
        self.n, self.f = nn.ModuleList([nn.BatchNorm2d(a), nn.BatchNorm2d(b), nn.BatchNorm2d(b)]), nn.Linear(3 * b * 8, 1)

    def forward(self, x):
        for i, (conv, norm) in enumerate(zip(self.c, self.n)):
            x = F.relu(norm(conv(F.pad(x, (0, 0, 2, 2), mode="circular"))))
            if i < 2:
                x = F.max_pool2d(x, (1, 2))
        order = x.sort(2)[0]           # all directions, the weakest quarter of them and the strongest
        return self.f(torch.cat([x.mean(2), order[:, :, :4].mean(2), order[:, :, -4:].mean(2)], 1).flatten(1)).squeeze(1)


def _in_cells(z, cell):
    """Heights in cells of 2 m -> cells of `cell` m, each the mean of what it covers."""
    if abs(cell - CELL) < 1e-6:
        return z
    h, w = z.shape
    return F.interpolate(torch.from_numpy(np.ascontiguousarray(z, np.float32))[None, None], size=(round(h * CELL / cell), round(w * CELL / cell)),
                         mode="bilinear", antialias=True, align_corners=False)[0, 0].numpy()


def _on_lines(shape, corner, apart):
    """The part of a grid whose borders lie on lines of the map `apart` m from each other, and how far its corner is from that of the grid."""
    if corner is None:
        return (slice(None), slice(None)), 0, 0
    (h, w), (east, north) = shape, corner
    right, down = -east % apart, north % apart
    size = lambda cells, off: max(0, (cells * 2 - off) // apart * apart // 2)
    return (slice(down // 2, down // 2 + size(h, down)), slice(right // 2, right // 2 + size(w, right))), right, down


def _ready(net, numbers, where):
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in numbers.items()})
    return net.to(where).eval()


def _turned(z, k, mirrored):
    return torch.rot90(z.flip(3) if mirrored else z, k, (2, 3))


class Detector:
    """Everything the model has learned, and the search with it. Positions are in m from the north-western corner: x to the east, y to the south."""

    def __init__(self, path=MODEL, where=None):
        self.device, data = where or device(), torch.load(path, map_location="cpu", weights_only=True)
        self.version, self.recipe = data["version"], data["recipe"]
        self.control = {where: {kind: np.array(table) for kind, table in tables.items() if kind != "km2"} for where, tables in data["control"].items()}
        self.ground = {where: tables["km2"] for where, tables in data["control"].items()}        # km2 of ground without known sites on which false alarms were counted
        self.first = [_ready(FirstNet(), s, self.device) for s in data["first"]]
        self.second = [_ready(SecondNet(), s, self.device) for s in data["second"]]
        self.third = [_ready(DitchNet(), s, "cpu") for s in data["third"]]

    def scan(self, z, measured, corner=None, report=lambda share: None):
        """Heights without gaps in cells of 2 m, and which of them were measured -> signals [(x, y, radius in m, shape, score)]. The radius of a
        ditch is that of its circle; of the others, an eighth of the window in which the networks saw the place.

        `corner` is the position of the north-western corner on the map (east, north, whole even metres). With it the windows keep to fixed
        lines of the map, so a place is judged alike whatever the borders of the scan."""
        found = self._propose(z, measured, corner, lambda share: report(0.65 * share))
        found = self._look(z, found, lambda share: report(0.65 + 0.05 * share))
        ditches = self._ditches(z, measured, corner, lambda share: report(0.7 + 0.3 * share))
        report(1.0)
        return [(x, y, SEE / 8 * cell, SHAPES[k], score) for k, places in enumerate(found) for x, y, cell, score in places] + ditches

    def rate(self, shape, score, where="romania"):
        """How often a signal at least this strong turns up on ordinary ground: signals to a km2 on ground without known sites, 1,120 km2 of
        Romania or, `where` = "elsewhere", 762 km2 of Wales and Brandenburg."""
        scores, rates = self.control[where][shape].T
        i = np.searchsorted(-scores, -score)                    # the tables run from the strongest signal down
        return 0.0 if i == 0 and score > scores[0] else float(rates[i]) if i < len(rates) else math.inf

    # ── the first network ────────────────────────────────────────────────────────────────────────────────────────
    @torch.no_grad()
    def _propose(self, z, measured, corner, report):
        """For each shape the places above its floor, as [x, y, cell, score]."""
        found = [[], [], []]
        for step, cell in enumerate(CELLS):
            part, right, down = _on_lines(z.shape, corner, int(STEP * cell * (1 if STEP * cell % 2 == 0 else 2)))
            before = sum(EFFORT[:step])
            for k, places in enumerate(self._search(_in_cells(z[part], cell), _in_cells(measured[part].astype(np.float32), cell), cell,
                                                    lambda share: report(before + EFFORT[step] * share))):
                found[k] += [(x + right, y + down, cell, score) for x, y, cell, score in places]
            report(before + EFFORT[step])
        out = []
        for places, floor in zip(found, self.recipe["floor"]):
            kept = []                                            # seen at several sizes or from several windows: only the best
            for x, y, cell, score in sorted(places, key=lambda p: -p[3]):
                if all(math.hypot(x - a, y - b) >= max(100, 12 * c) for a, b, c, _ in kept):
                    kept.append((x, y, cell, score))
            out.append([[round(x), round(y), cell, round(score, 3)] for x, y, cell, score in kept if round(score, 3) >= floor])
        return out

    def _search(self, z, measured, cell, report):
        h, w = z.shape
        if min(h, w) < SEE:
            return [], [], []
        ground = F.pad(torch.from_numpy(np.ascontiguousarray(z - np.median(z), np.float32)).to(self.device)[None, None], (EDGE,) * 4, mode="replicate")
        x = raised(ground)
        score = 0.0
        for n, net in enumerate(self.first):
            score = score + net.everywhere(x)
            report((n + 1) / len(self.first) / 3)
        score = (score / len(self.first)).cpu().numpy()
        rows, cols = score.shape[1:]
        score[:, F.avg_pool2d(torch.from_numpy(np.ascontiguousarray(measured))[None, None], SEE, STEP)[0, 0].numpy()[:rows, :cols] < 0.9] = -99
        most = max(6, int(4 * (rows * STEP * cell) * (cols * STEP * cell) / 1e6))
        peak = F.max_pool2d(torch.from_numpy(score)[None], 5, 1, 2)[0].numpy()
        windows = {}
        for k in range(3):
            i, j = np.nonzero((score[k] == peak[k]) & (score[k] > -6))
            for n in np.argsort(-score[k][i, j], kind="stable")[:most]:
                windows.setdefault((int(i[n]), int(j[n])), set()).add(k)
        if not windows:
            return [], [], []
        order = sorted(windows)
        r, c = STEP * np.array([a for a, _ in order]), STEP * np.array([b for _, b in order])
        cut = lambda rr, cc: torch.stack([ground[0, 0, a:a + SEE + 2 * EDGE, b:b + SEE + 2 * EDGE] for a, b in zip(rr.tolist(), cc.tolist())])[:, None]
        best, br, bc = np.full((len(order), 3), -99.0), np.repeat(r[:, None], 3, 1), np.repeat(c[:, None], 3, 1)
        for n, (a, b) in enumerate([(0, 0), (-4, 0), (4, 0), (0, -4), (0, 4)]):     # the middle may lie between two windows
            rr, cc = np.clip(r + a, 0, h - SEE), np.clip(c + b, 0, w - SEE)
            v = self._judge(cut(rr, cc), 1, lambda share: report(1 / 3 + 2 / 3 * (n + share) / 13))
            t = v > best
            best[t], br[t], bc[t] = v[t], np.repeat(rr[:, None], 3, 1)[t], np.repeat(cc[:, None], 3, 1)[t]
        spots = [sorted({(int(br[n, k]), int(bc[n, k])) for n, key in enumerate(order) if k in windows[key]}) for k in range(3)]
        every = sorted(set().union(*spots))
        v = dict(zip(every, self._judge(cut(np.array([a for a, _ in every]), np.array([b for _, b in every])), 8, lambda share: report(1 / 3 + 2 / 3 * (5 + 8 * share) / 13))))
        return [[((b + SEE // 2) * cell, (a + SEE // 2) * cell, cell, float(v[a, b][k])) for a, b in spots[k]] for k in range(3)]

    def _judge(self, windows, turns, report):
        """Mean answer of the first networks in 1 or 8 positions of each window."""
        out = []
        for i in range(0, len(windows), 192):
            part, total = windows[i:i + 192], 0.0
            for q in range(turns):
                x = raised(_turned(part, q % 4, q >= 4))
                total = total + sum(net(x) for net in self.first)
                report(min(1.0, (i + len(part) * (q + 1) / turns) / len(windows)))
            out.append(total / (len(self.first) * turns))
        return torch.cat(out).cpu().numpy()

    # ── the second network ───────────────────────────────────────────────────────────────────────────────────────
    @torch.no_grad()
    def _look(self, z, found, report):
        """The same places, with the scores of the two networks put together."""
        spots = sorted({(x, y, cell) for places in found for x, y, cell, _ in places})
        ground, (h, w), scores, side = torch.from_numpy(np.ascontiguousarray(z, np.float32))[None, None], z.shape, {}, CLOSER + 2 * AROUND
        line, edge = torch.arange(CUT) - CUT / 2 + 0.5, (CUT - side) // 2
        for i in range(0, len(spots), 48):
            cuts = []
            for x, y, cell in spots[i:i + 48]:
                u = line * (cell / 2)
                across, down = ((x + u) / CELL) / w * 2 - 1, ((y + u) / CELL) / h * 2 - 1
                net = torch.stack(torch.meshgrid(down, across, indexing="ij")[::-1], -1)[None].float()
                q = F.grid_sample(ground, net, padding_mode="border", align_corners=False)[0, 0].numpy()
                cuts.append(np.clip(np.round((q - np.median(q)) / UNIT), -32767, 32767).astype(np.int16)[edge:edge + side, edge:edge + side])
            v, total = torch.from_numpy(np.stack(cuts)).to(self.device).float()[:, None] * UNIT, 0.0
            for q in range(4):
                x = coloured(_turned(v, q, q % 2 == 1))
                total = total + sum(net(x) for net in self.second)
            scores.update(zip(spots[i:i + 48], (total / (4 * len(self.second))).cpu().numpy()))
            report(min(1.0, (i + 48) / len(spots)))
        return [[[x, y, cell, a + b * score + c * float(scores[x, y, cell][k])] for x, y, cell, score in places]
                for k, (places, (a, b, c)) in enumerate(zip(found, self.recipe["join"]))]

    # ── circular ditches ─────────────────────────────────────────────────────────────────────────────────────────
    def _ditches(self, z, measured, corner, report):
        part, right, down = _on_lines(z.shape, corner, 8)
        circles = _circles(z[part], measured[part], self.device, report)
        if not len(circles):
            return []
        circles[:, :2] += right, down
        pictures, place = _unrolled_from(z, circles)
        with torch.no_grad():
            seen = np.concatenate([(sum(net(_unroll(pictures[i:i + 512], place[i:i + 512])) for net in self.third) / len(self.third)).numpy() for i in range(0, len(pictures), 512)])
        upside = _smoothed(-z)
        ratio = np.array([_platform(upside, x, y, r) for x, y, r, _ in circles])
        a, b, c, d = self.recipe["ditch"]
        return [(float(x), float(y), float(r), DITCH, float(v)) for (x, y, r, _), v in zip(circles, a + b * circles[:, 3] + c * seen + d * ratio)]


# ── the search for circles: for every middle and radius, in how many directions a ditch runs across the radius at that distance ──
RADII, WIDTHS, WAYS = 30 * 1.1 ** np.arange(23), (4.0, 8.0, 16.0), 24      # m, m, directions


def _curvature(z, report):
    """For each width, the curvature of the ground (xx, xy, yy), divided by what is usual around."""
    out = []
    for n, width in enumerate(WIDTHS):
        s = width / 2
        h = int(math.ceil(3.5 * s))
        x = torch.arange(-h, h + 1, dtype=torch.float32)
        g = torch.exp(-x * x / 2 / s / s)
        g /= g.sum()
        once, twice = -x / s / s * g, (x * x / s ** 4 - 1 / s / s) * g
        blur = lambda a, b: s * s * F.conv2d(F.conv2d(F.pad(z, (h,) * 4, mode="replicate"), a.view(1, 1, 1, -1).to(z.device)), b.view(1, 1, -1, 1).to(z.device))
        a, b, c = blur(twice, g), blur(once, once), blur(g, twice)
        e, w = (3 * a * a + 3 * c * c + 2 * a * c + 4 * b * b) / 8, int(min(121, 8 * 2 * s * 2 + 1)) // 2 * 2 + 1
        e = F.avg_pool2d(F.avg_pool2d(F.pad(e, (w // 2,) * 4, mode="replicate"), (w, 1), 1), (1, w), 1)
        out.append(torch.cat([a, b, c], 1)[0] / (e[0].sqrt() + 0.012))
        report(sum(WIDTHS[:n + 1]) / sum(WIDTHS))
    return out


@torch.no_grad()
def _circles(z, measured, where, report, per_km2=15, floor=0.9, step=4):
    """Circles of ditch, the clearest first: [x, y, radius, score], in m."""
    h, w = z.shape
    if min(h, w) < SEE:
        return np.zeros((0, 4))
    maps = _curvature(torch.from_numpy(np.ascontiguousarray(z - np.median(z), np.float32)).to(where)[None, None], lambda share: report(0.6 * share))
    reach = int(max(RADII) * 1.07 / 2 + 2.3 * max(WIDTHS) / 2) + 2
    rows, cols = torch.arange(step // 2, h, step, device=where), torch.arange(step // 2, w, step, device=where)
    known = F.avg_pool2d(F.pad(torch.from_numpy(measured.astype(np.float32)).to(where)[None, None], (30,) * 4), 61, 1)[0, 0][rows][:, cols] > 0.8
    nh, nw, ph, pw = len(rows), len(cols), -(h + 2 * reach) % step + step, -(w + 2 * reach) % step + step
    total = {}
    for n, u in enumerate(np.arange(WAYS) * 2 * math.pi / WAYS):
        report(0.6 + 0.4 * n / WAYS)
        cos, sin = math.cos(u), math.sin(u)
        for i, width in enumerate(WIDTHS):
            xx, xy, yy = maps[i]
            along = -(cos * cos * xx - 2 * cos * sin * xy + sin * sin * yy)
            along = F.pixel_unshuffle(F.pad(along[None, None], (reach, reach + pw, reach, reach + ph), mode="replicate"), step)[0]

            def at(d):
                y, x = reach + step // 2 - round(d * sin / 2), reach + step // 2 + round(d * cos / 2)
                return along[(y % step) * step + x % step, y // step:y // step + nh, x // step:x // step + nw]
            for j, r in enumerate(RADII):
                if width > r / 5:
                    continue
                lowest = -torch.minimum(torch.minimum(at(r * 0.93), at(r)), at(r * 1.07))
                foot = (-at(max(0.0, r - 2.3 * width))).clamp(0, 1) + (-at(r + 2.3 * width)).clamp(0, 1)      # the ground has to turn back on both sides
                v = lowest.clamp(-0.5, 1.5) - 0.5 * foot
                total[j, i] = total[j, i] + v if (j, i) in total else v.clone()
    best = [torch.stack([total[j, i] / WAYS for i in range(len(WIDTHS)) if (j, i) in total]).amax(0) for j in range(len(RADII))]
    a = torch.stack([torch.where(known, v, torch.full_like(v, -9)) for v in best])
    k, i, j = torch.nonzero((a == F.max_pool3d(a[None, None], 5, 1, 2)[0, 0]) & (a > 0.6), as_tuple=True)
    t = np.c_[(j.cpu().numpy() * step + step // 2 + 0.5) * 2, (i.cpu().numpy() * step + step // 2 + 0.5) * 2, RADII[k.cpu().numpy()], a[k, i, j].cpu().numpy()]
    kept, most = [], max(8, int(per_km2 * h * w * 4 / 1e6))
    for q in t[np.argsort(-t[:, 3], kind="stable")]:            # one circle seen with neighbouring radii or middles stays one
        if q[3] < floor or len(kept) >= most:
            break
        if not any(math.hypot(q[0] - p[0], q[1] - p[1]) < 0.5 * max(q[2], p[2]) and 0.6 < q[2] / p[2] < 1.67 for p in kept):
            kept.append(q)
    return np.array(kept).reshape(-1, 4)


_SIZES = 2 * 1.2 ** np.arange(11)       # m, cells for the pictures of circles: 24 of them to the diameter


def _unrolled_from(z, circles):
    """What lies lower than the ground around each circle (3 x 96 x 96), and where the circle is in it: middle and radius, in cells."""
    pictures, place, grids = np.zeros((len(circles), 3, 96, 96), np.float32), np.zeros((len(circles), 3), np.float32), {}
    for n, (x, y, r, _) in enumerate(circles):
        cell = float(_SIZES[np.abs(np.log(_SIZES / max(2.0, r / 12))).argmin()])
        if cell not in grids:
            grids[cell] = np.pad(_in_cells(-z, cell), 100, mode="edge")
        row, col = int(round(y / cell)), int(round(x / cell))
        w = grids[cell][row + 21:row + 179, col + 21:col + 179]
        place[n] = x / cell - col, y / cell - row, r / cell
        pictures[n] = np.clip(np.rint(raised(torch.from_numpy(np.ascontiguousarray(w - np.median(w), np.float32))[None, None])[0].numpy() * 63), 0, 127)
    return pictures, place


def _unroll(pictures, place, ways=64, rings=32):
    far, turn = torch.tensor(np.exp(np.linspace(math.log(0.3), math.log(2.4), rings)), dtype=torch.float32), torch.arange(ways) * 2 * math.pi / ways
    x, y, r = (torch.tensor(place[:, k], dtype=torch.float32)[:, None, None] for k in range(3))
    d = r * far[None, None]
    col, row = 47.5 + x + d * torch.cos(turn)[None, :, None], 47.5 + y - d * torch.sin(turn)[None, :, None]
    return F.grid_sample(torch.from_numpy(pictures) / 63, torch.stack([(col + 0.5) / 48 - 1, (row + 0.5) / 48 - 1], -1), padding_mode="border", align_corners=False)


def _smoothed(z):
    p = np.pad(z, 1, mode="edge")
    return sum(p[i:i + z.shape[0], j:j + z.shape[1]] for i in range(3) for j in range(3)) / 9


def _platform(z, x, y, r):
    """How far the ground inside a circle stands from the ground outside it, against the depth of the ditch. `z` is the relief upside down."""
    ways = np.arange(64) * 2 * np.pi / 64
    cos, sin = np.cos(ways)[:, None], np.sin(ways)[:, None]
    m = int(2.6 * r / 2) + 8
    x0, y0 = max(0, int(x / 2) - m), max(0, int(y / 2) - m)
    z, x, y = z[y0:int(y / 2) + m, x0:int(x / 2) + m], x - 2 * x0, y - 2 * y0
    far = np.arange(max(2.0, 0.3 * r), 2.2 * r, max(2.0, r / 24))
    col, row = np.clip((x + far * cos) / 2 - 0.5, 0, z.shape[1] - 1.001), np.clip((y - far * sin) / 2 - 0.5, 0, z.shape[0] - 1.001)
    i, j = row.astype(int), col.astype(int)
    a, b = row - i, col - j
    line = z[i, j] * (1 - a) * (1 - b) + z[i + 1, j] * a * (1 - b) + z[i, j + 1] * (1 - a) * b + z[i + 1, j + 1] * a * b
    k, n = int(round(float(np.clip(0.3 * r, 8, 24)) / (far[1] - far[0]))), len(far)
    rise = line - (line[:, np.maximum(np.arange(n) - k, 0)] + line[:, np.minimum(np.arange(n) + k, n - 1)]) / 2
    near = (far >= 0.7 * r) & (far <= 1.4 * r)
    weighed = np.full_like(line, -99.0)
    weighed[:, near] = rise[:, near] - 0.3 * np.abs(far[near] / r - 1) * np.abs(rise[:, near])
    top, every = weighed.argmax(1), np.arange(64)
    d = far[top]
    slope, *_ = np.linalg.lstsq(np.c_[d * cos[:, 0], d * sin[:, 0], np.ones(64)], line[every, top], rcond=None)
    level = line - (far * cos * slope[0] + far * sin * slope[1] + slope[2])
    inside, outside = np.float32(np.median(level[:, far < 0.65 * r]) - np.median(level[:, far > 1.6 * r])), np.float32(np.median(rise[every, top]))
    return np.clip(-inside / (max(outside, 0) + 0.05), -4, 4)
