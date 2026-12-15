import sys
from pathlib import Path

import numpy as np
import trimesh
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

PI = np.pi


def tf(xyz, rpy):
    r, p, y = rpy
    Rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    Ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    Rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3] = Rz @ Ry @ Rx
    T[:3, 3] = xyz
    return T


def rot(axis, q):
    T = np.eye(4)
    T[:3, :3] = trimesh.transformations.rotation_matrix(q, axis)[:3, :3]
    return T


def ur5_colour(c):
    r, g, b = c[:3] / 255
    if b - r > 0.08:
        return (0.55, 0.74, 0.88)
    v = (r + g + b) / 3
    if v < 0.07:
        return (0.22, 0.22, 0.24)
    if v < 0.25:
        return (0.86, 0.87, 0.88)
    return (0.74, 0.75, 0.77)


def kr16_colour(c):
    v = c[:3].mean() / 255
    return (0.30, 0.31, 0.33) if v < 0.05 else (0.80, 0.81, 0.83)


ROBOTS = {
    "ur5": dict(
        sub="meshes/ur5/visual", root_T=tf((0, 0, 0), (0, 0, PI)),
        joints=[((0, 0, 0.089159), (0, 0, 0)), ((0, 0, 0), (PI / 2, 0, 0)), ((-0.425, 0, 0), (0, 0, 0)),
                ((-0.39225, 0, 0.10915), (0, 0, 0)), ((0, -0.09465, 0), (PI / 2, 0, 0)),
                ((0, 0.0823, 0), (PI / 2, PI, PI))],
        axes=[(0, 0, 1)] * 6,
        meshes=[("base", (0, 0, 0), (0, 0, PI)), ("shoulder", (0, 0, 0), (0, 0, PI)),
                ("upperarm", (0, 0, 0.13585), (PI / 2, 0, -PI / 2)), ("forearm", (0, 0, 0.0165), (PI / 2, 0, -PI / 2)),
                ("wrist1", (0, 0, -0.093), (PI / 2, 0, 0)), ("wrist2", (0, 0, -0.095), (0, 0, 0)),
                ("wrist3", (0, 0, -0.0818), (PI / 2, 0, 0))],
        q=[0.35, -1.15, 1.45, -1.9, -1.5708, 0.0], colour=ur5_colour, view=(-35, 18)),
    "kr16": dict(
        sub="kuka_kr16_support/meshes/kr16_2/visual", root_T=np.eye(4),
        joints=[((0, 0, 0.675), (0, 0, 0)), ((0.26, 0, 0), (0, 0, 0)), ((0.68, 0, 0), (0, 0, 0)),
                ((0.67, 0, -0.035), (0, 0, 0)), ((0, 0, 0), (0, 0, 0)), ((0, 0, 0), (0, 0, 0))],
        axes=[(0, 0, -1), (0, 1, 0), (0, 1, 0), (-1, 0, 0), (0, 1, 0), (-1, 0, 0)],
        meshes=[(f"link_{i}" if i else "base_link", (0, 0, 0), (0, 0, 0)) for i in range(7)],
        q=[0.45, -1.15, 1.05, 0.0, 0.85, 0.0], colour=kr16_colour, view=(-70, 14)),
}


def render(name, root, out):
    R = ROBOTS[name]
    links = [R["root_T"]]
    T = links[0]
    for (xyz, rpy), ax_, q in zip(R["joints"], R["axes"], R["q"]):
        T = T @ tf(xyz, rpy) @ rot(ax_, q)
        links.append(T)
    tris, cols = [], []
    for Tl, (mname, xyz, rpy) in zip(links, R["meshes"]):
        sc = trimesh.load(root / R["sub"] / f"{mname}.dae", force="scene")
        for node in sc.graph.nodes_geometry:
            Tn, g = sc.graph[node]
            m = sc.geometry[g]
            v = trimesh.transform_points(m.vertices, Tl @ tf(xyz, rpy) @ Tn)
            tris.append(v[m.faces])
            cols.append(np.repeat(np.array(R["colour"](m.visual.material.main_color))[None], len(m.faces), 0))
    tris, cols = np.concatenate(tris), np.concatenate(cols)
    az, el = np.radians(R["view"][0]), np.radians(R["view"][1])
    Rv = tf((0, 0, 0), (0, 0, az))[:3, :3]
    Re = tf((0, 0, 0), (-(PI / 2 - el), 0, 0))[:3, :3]
    P = tris @ Rv @ Re.T
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    n[n[:, 2] < 0] *= -1
    light = np.array([-0.45, 0.6, 0.66]); light /= np.linalg.norm(light)
    half = (light + [0, 0, 1]) / np.linalg.norm(light + [0, 0, 1])
    shade = 0.38 + 0.62 * np.clip(n @ light, 0, 1)
    rgb = np.clip(cols * shade[:, None] + 0.25 * np.clip(n @ half, 0, 1)[:, None] ** 30, 0, 1)
    order = np.argsort(P[:, :, 2].mean(1))
    fig = plt.figure(figsize=(3, 3.6), dpi=600)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.add_collection(PolyCollection(P[order][:, :, :2], facecolors=rgb[order], edgecolors=rgb[order], lw=0.05))
    xy = P[:, :, :2].reshape(-1, 2)
    lo, hi = xy.min(0), xy.max(0)
    ax.set_xlim(lo[0] - 0.02, hi[0] + 0.02)
    ax.set_ylim(lo[1] - 0.02, hi[1] + 0.02)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(out, transparent=True, bbox_inches="tight", pad_inches=0)
    print("wrote", out)


if __name__ == "__main__":
    name, root = sys.argv[1], Path(sys.argv[2])
    out = Path(sys.argv[3]) if len(sys.argv) > 3 else \
        Path(__file__).resolve().parents[1] / f"paper/figures/{name}_render.png"
    render(name, root, out)
