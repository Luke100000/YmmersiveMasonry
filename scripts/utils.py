from pathlib import Path

import numpy as np
from PIL import Image

def median_hex_color(tex: np.ndarray) -> str:
    med = np.median(tex, axis=(0, 1))
    r, g, b, a = np.clip(med * 255, 0, 255).astype(np.uint8)
    return f"#{r:02x}{g:02x}{b:02x}"


def offset_rotate_image(source: np.ndarray, offset: np.ndarray) -> np.ndarray:
    H, W = source.shape[:2]
    off = np.rint(offset[..., :2]).astype(int)
    rot = np.rint(offset[..., 2] * 3.499).astype(int)

    ys, xs = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    xs = (xs + off[..., 0]) % W
    ys = (ys + off[..., 1]) % H

    result = source.copy()
    for k in range(1, 4):
        mask = rot == k
        result[mask] = np.rot90(source, k=k)[mask]

    result = result[ys, xs]

    return result


def soft_light(base: np.ndarray, blend: np.ndarray) -> np.ndarray:
    result = base.copy()

    B = base[..., :3]
    S = blend[..., np.newaxis]

    D = np.where(B <= 0.25, ((16 * B - 12) * B + 4) * B, np.sqrt(B))
    R = np.where(S <= 0.5, B - (1 - 2 * S) * B * (1 - B), B + (2 * S - 1) * (D - B))

    result[..., :3] = R

    return result


def get_gaussian_kernel(sigma: float, r: int | None = None):
    r = r or int(3 * sigma)
    y, x = np.mgrid[-r : r + 1, -r : r + 1]
    k = np.exp(-(x * x + y * y) / (2 * sigma * sigma))
    return k / k.sum()


def to_light_kernel(k: np.ndarray, light=(1.0, 1.0)):
    y, x = np.mgrid[
        -(k.shape[0] // 2) : (k.shape[0] // 2) + 1,
        -(k.shape[1] // 2) : (k.shape[1] // 2) + 1,
    ]
    n = np.sqrt(x * x + y * y)
    n[n == 0] = 1
    ox, oy = x / n, y / n

    lx, ly = np.array(light) / np.linalg.norm(light)
    d = ox * lx + oy * ly

    lk = k * d
    lk /= np.abs(lk).sum()
    return lk


def generate_light(colors: np.ndarray, light_kernel: np.ndarray) -> np.ndarray:
    pad = light_kernel.shape[0] // 2
    out = np.zeros(colors.shape[:2])

    for c in np.unique(colors.reshape(-1, 4), axis=0):
        mask = np.all(colors == c, axis=-1)
        values = mask.astype(float)

        p = np.pad(values, pad, mode="wrap")
        acc = np.zeros_like(values)

        for j in range(light_kernel.shape[0]):
            for i in range(light_kernel.shape[1]):
                w = light_kernel[j, i]
                if w == 0:
                    continue
                acc += w * p[j : j + mask.shape[0], i : i + mask.shape[1]]

        out[mask] += acc[mask]

    out /= np.abs(out).max()

    return out * 0.5 + 0.5


def get_random_height_shading(colors: np.ndarray) -> np.ndarray:
    flat = colors.reshape(-1, 4)
    unique_colors, inv = np.unique(flat, axis=0, return_inverse=True)
    index_map = inv.reshape(colors.shape[:2])

    neighbours = {}

    def add(_a, _b):
        if _a != _b:
            neighbours.setdefault(_a, {}).setdefault(_b, 0)
            neighbours[_a][_b] += 1

    for dx, dy in [(1, 0), (0, 1)]:
        rolled = np.roll(index_map, shift=(-dx, -dy), axis=(0, 1))
        a = index_map.ravel()
        b = rolled.ravel()
        mask = a != b
        for i, j in zip(a[mask], b[mask]):
            add(int(i), int(j))
            add(int(j), int(i))

    n = len(unique_colors)

    assignments = {}
    used = set()

    # start from most connected node
    start = max(neighbours, key=lambda _i: sum(neighbours[_i].values()))
    assignments[start] = 0
    used.add(start)

    while len(assignments) < n:
        # pick unassigned node most connected to assigned ones
        u = max(
            (i for i in range(n) if i not in used),
            key=lambda _i: sum(neighbours.get(_i, {}).get(_j, 0) for _j in used),
        )

        # try all free positions, pick best
        best_pos, best_score = None, -1
        for pos in range(n):
            if pos in assignments.values():
                continue
            score = sum(
                abs(pos - assignments[j]) * neighbours.get(u, {}).get(j, 0)
                for j in used
            )
            if score > best_score:
                best_score, best_pos = score, pos

        assignments[u] = best_pos
        used.add(u)

    # lookup values per color index
    vals = np.empty(len(unique_colors), dtype=np.int32)
    for k, v in assignments.items():
        vals[k] = v

    value_map = vals[index_map]
    return value_map / (n - 1)


def load_np(path: Path, default: float | None = None) -> np.ndarray | None:
    if not path.exists():
        if default is None:
            return None
        return np.full((32, 32, 4), default, dtype=np.float32)
    return np.array(Image.open(path).convert("RGBA")).astype(np.float32) / 255.0
