"""Synthetic PointCloud builder shared by noise/ground tests."""
import numpy as np, laspy
from forestcloud.cloud import PointCloud


def make_pc(x, y, z, cls):
    hdr = laspy.LasHeader(point_format=6, version="1.4")
    hdr.scales = [0.001] * 3
    hdr.offsets = [0.0, 0.0, 0.0]
    las = laspy.LasData(hdr)
    las.x, las.y, las.z = x, y, z
    las.classification = np.asarray(cls, np.uint8)
    return PointCloud(rec=las.points.array.copy(), header=las.header)


def terrain(x, y):
    return 0.15 * x + 1.5 * np.sin(x / 9.0) + 1.0 * np.cos(y / 7.0)   # clearly not a plane


def forest_scene(seed=0, size=60.0, n_ground=6000, n_tree=4):
    rng = np.random.default_rng(seed)
    gx, gy = rng.uniform(0, size, n_ground), rng.uniform(0, size, n_ground)
    X, Y, Z, C = [gx], [gy], [terrain(gx, gy)], [np.full(n_ground, 2)]
    tops = []
    for t in range(n_tree):
        cx, cy = rng.uniform(10, size - 10, 2)
        h = rng.uniform(18, 25)
        m = 2500
        zz = rng.uniform(0.0, 1.0, m) ** 0.7 * h
        rad = 0.15 * (h - zz) + 0.05
        ang = rng.uniform(0, 2 * np.pi, m)
        px, py = cx + rad * np.cos(ang), cy + rad * np.sin(ang)
        X.append(px); Y.append(py); Z.append(terrain(px, py) + zz); C.append(np.full(m, 1))
        # single canopy-top return (thin treetop)
        X.append([cx]); Y.append([cy]); Z.append([terrain(cx, cy) + h + 0.5]); C.append([1])
        tops.append((cx, cy, terrain(cx, cy) + h + 0.5))
    return (np.concatenate(X), np.concatenate(Y), np.concatenate(Z), np.concatenate(C).astype(np.uint8)), tops
