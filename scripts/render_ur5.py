import sys
from pathlib import Path

import numpy as np
import trimesh
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

ROOT = Path(sys.argv[1])
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parents[1] / "paper/figures/ur5_render.png"

KIN = [((0, 0, 0.089159), (0, 0, 0)),
       ((0, 0, 0), (np.pi / 2, 0, 0)),
       ((-0.425, 0, 0), (0, 0, 0)),
       ((-0.39225, 0, 0.10915), (0, 0, 0)),
       ((0, -0.09465, 0), (np.pi / 2, 0, 0)),
       ((0, 0.0823, 0), (np.pi / 2, np.pi, np.pi))]
MESH = [("base", (0, 0, 0), (0, 0, np.pi)),
        ("shoulder", (0, 0, 0), (0, 0, np.pi)),
        ("upperarm", (0, 0, 0.13585), (np.pi / 2, 0, -np.pi / 2)),
        ("forearm", (0, 0, 0.0165), (np.pi / 2, 0, -np.pi / 2)),
        ("wrist1", (0, 0, -0.093), (np.pi / 2, 0, 0)),
        ("wrist2", (0, 0, -0.095), (0, 0, 0)),
        ("wrist3", (0, 0, -0.0818), (np.pi / 2, 0, 0))]
Q = [0.35, -1.15, 1.45, -1.9, -1.5708, 0.0]


def tf(xyz, rpy):
    r, p, y = rpy
    Rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    Ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    Rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3] = Rz @ Ry @ Rx
    T[:3, 3] = xyz
    return T


def rz(q):
    return tf((0, 0, 0), (0, 0, q))


def recolour(c):
    r, g, b = c[:3] / 255
    if b - r > 0.08:
        return np.array([0.55, 0.74, 0.88])
    v = (r + g + b) / 3
    if v < 0.07:
        return np.array([0.22, 0.22, 0.24])
    if v < 0.25:
        return np.array([0.86, 0.87, 0.88])
    return np.array([0.74, 0.75, 0.77])


def main():
    links = [tf((0, 0, 0), (0, 0, np.pi))]
    T = links[0]
    for (xyz, rpy), q in zip(KIN, Q):
        T = T @ tf(xyz, rpy) @ rz(q)
        links.append(T)
    tris, cols = [], []
    for Tl, (name, xyz, rpy) in zip(links, MESH):
        sc = trimesh.load(ROOT / f"meshes/ur5/visual/{name}.dae", force="scene")
        for node in sc.graph.nodes_geometry:
            Tn, gname = sc.graph[node]
            m = sc.geometry[gname]
            M = Tl @ tf(xyz, rpy) @ Tn
            v = trimesh.transform_points(m.vertices, M)
            tris.append(v[m.faces])
            cols.append(np.repeat(recolour(m.visual.material.main_color)[None], len(m.faces), 0))
    tris, cols = np.concatenate(tris), np.concatenate(cols)
    az, el = np.radians(-35), np.radians(18)
    Rv = tf((0, 0, 0), (0, 0, az))[:3, :3]
    Re = tf((0, 0, 0), (-(np.pi / 2 - el), 0, 0))[:3, :3]
    P = tris @ Rv @ Re.T
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    n[n[:, 2] < 0] *= -1
    light = np.array([-0.45, 0.6, 0.66]); light /= np.linalg.norm(light)
    shade = 0.38 + 0.62 * np.clip(n @ light, 0, 1)
    spec = np.clip(n @ (light + [0, 0, 1]) / np.linalg.norm(light + [0, 0, 1]), 0, 1) ** 30
    rgb = np.clip(cols * shade[:, None] + 0.25 * spec[:, None], 0, 1)
    order = np.argsort(P[:, :, 2].mean(1))
    fig = plt.figure(figsize=(3, 3.6), dpi=600)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.add_collection(PolyCollection(P[order][:, :, :2], facecolors=rgb[order], edgecolors=rgb[order], lw=0.05))
    xy = P[:, :, :2].reshape(-1, 2)
    lo, hi = xy.min(0), xy.max(0)
    pad = 0.02
    ax.set_xlim(lo[0] - pad, hi[0] + pad)
    ax.set_ylim(lo[1] - pad, hi[1] + pad)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(OUT, transparent=True, bbox_inches="tight", pad_inches=0)
    pts = np.array([L[:3, 3] for L in links[1:]]) @ Rv @ Re.T
    print("wrote", OUT, "joint xy:", np.round(pts[:, :2], 3).tolist(), "lims", lo.round(3), hi.round(3))


if __name__ == "__main__":
    main()
