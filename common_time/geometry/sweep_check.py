"""Independent geometry checks for a shared-time margin on translating rectangles."""
import argparse
import csv
import ctypes as ct
import hashlib
import math
import os
from pathlib import Path
import subprocess
import tempfile

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

TOL = 1e-9                      # metres
OUT = Path(__file__).resolve().parent
HALF = np.array([2.30, 0.90, 2.20, 0.95])
RADIAL = (0, 0.5, 15, 30, 45, 60, 89.5, 90)
CROSS = (15, 30, 60, 90, 120, 150)


def unit(theta):
    return np.stack((np.cos(theta), np.sin(theta)), axis=-1)


def perp(v):
    return np.stack((-v[..., 1], v[..., 0]), axis=-1)


def axes(yaw):
    first, second = unit(yaw[:, 0]), unit(yaw[:, 1])
    return np.stack((first, perp(first), second, perp(second)), axis=1)


def directed_lines(d, r, yaw, half):
    """Eight oriented affine lower bounds a + b*t for each query, -1 <= t <= 1."""
    basis = axes(yaw)
    n = np.concatenate((basis, -basis), axis=1)
    h = np.einsum("bij,bj->bi", np.abs(n @ basis.transpose(0, 2, 1)), half)
    a = np.einsum("bij,bj->bi", n, d) - h
    b = np.einsum("bij,bj->bi", n, r)
    return a, b


def common_dual(a, b):
    """M and C. For each axis, orient one line uphill and its opposite downhill."""
    m = np.max(a - np.abs(b), axis=1)
    up = np.where(b[:, :4] >= 0, a[:, :4], a[:, 4:])
    down = np.where(b[:, :4] >= 0, a[:, 4:], a[:, :4])
    s = np.abs(b[:, :4])
    p, q = s[:, :, None], s[:, None, :]
    mix = np.full((len(m), 4, 4), -np.inf)
    np.divide(p * down[:, None, :] + q * up[:, :, None], p + q,
              out=mix, where=(p > 0) & (q > 0))
    return m, np.maximum(m, mix.max(axis=(1, 2)))


def common_primal(a, b):
    """Minimize the upper envelope at endpoints and all in-domain intersections."""
    i, j = np.triu_indices(8, 1)
    den = b[:, i] - b[:, j]
    # Parallel pairs contribute t=0, a harmless extra feasible point.
    t = np.divide(a[:, j] - a[:, i], den, out=np.zeros_like(den), where=den != 0)
    t = np.column_stack((-np.ones(len(a)), t.clip(-1, 1), np.ones(len(a))))
    return (a[:, None, :] + t[:, :, None] * b[:, None, :]).max(axis=2).min(axis=1)


def scores(d, r, yaw, half):
    """Return four arrays (G, M, C, Q), each in metres.

    d, r and yaw have shape (N, 2). yaw lists the headings in radians.
    half has shape (N, 4) in length, width, length, width order.
    The relative centre is d + t*r on the normalized interval [-1, 1].
    """
    a, b = directed_lines(d, r, yaw, half)
    m, c = common_dual(a, b)
    length = np.hypot(r[:, 0], r[:, 1])
    n = perp(r) / np.where(length == 0, 1., length)[:, None]
    h = (np.abs(np.einsum("bij,bj->bi", axes(yaw), n)) * half).sum(axis=1)
    fifth = np.abs((d * n).sum(axis=1)) - h
    q = np.where(length > 0, np.maximum(m, fifth), m)
    return a.max(axis=1), m, c, q


# Separate vertex construction, convex hull and point-to-edge distance oracle.
# It has no calls to the support function, the test axes or the margin code.
def corner_sums(yaw, half):
    def corners(k):
        angle = yaw[:, k, None]
        u = half[:, 2*k, None] * np.array([1., -1., -1., 1.])
        v = half[:, 2*k+1, None] * np.array([1., 1., -1., -1.])
        x = u * np.cos(angle) - v * np.sin(angle)
        y = u * np.sin(angle) + v * np.cos(angle)
        return np.stack((x, y), axis=-1)

    return (corners(0)[:, :, None, :] - corners(1)[:, None, :, :]).reshape(-1, 16, 2)


def signed_hull_distance(points, x, y):
    """Euclidean distance to a monotone-chain hull, negative inside."""
    def chain(seq):
        path = []
        for pt in seq:
            while len(path) >= 2:
                u, v = path[-2], path[-1]
                if ((v[0]-u[0])*(pt[1]-u[1]) > (v[1]-u[1])*(pt[0]-u[0])):
                    break
                path.pop()
            path.append(pt)
        return path[:-1]

    verts = sorted(points)
    hull = chain(verts) + chain(reversed(verts))
    best = math.inf
    inside = False
    x0, y0 = hull[-1]
    for x1, y1 in hull:
        dx, dy = x1-x0, y1-y0
        if (y0 > y) != (y1 > y) and x < x0 + dx*(y-y0)/dy:
            inside = not inside
        frac = max(0., min(1., ((x-x0)*dx+(y-y0)*dy)/(dx*dx+dy*dy)))
        best = min(best, math.hypot(x-x0-frac*dx, y-y0-frac*dy))
        x0, y0 = x1, y1
    return -best if inside else best


def oracle(d, r, yaw, half):
    pts = corner_sums(yaw, half)
    cloud = np.concatenate((pts-r[:, None, :], pts+r[:, None, :]), axis=1)
    return np.array([signed_hull_distance(p, x, y)
                     for p, (x, y) in zip(cloud.tolist(), d.tolist())])


def load_kernel(header):
    """Optionally check the actual C++ function supplied with the planner."""
    source = header.read_bytes()
    print("C++ header SHA-256", hashlib.sha256(source).hexdigest(), flush=True)
    wrapper = """
    extern "C" void check_batch(int n, const double *p, const double *h,
                                 const double *b, double *out) {
        for (int i = 0; i < n; ++i)
            out[i] = interval_test(p+4*i,h+4*i,b+4*i);
    }
    """
    with tempfile.TemporaryDirectory(dir=OUT) as build:
        path = Path(build) / "check.so"
        local = Path(build) / "common_time.h"
        local.write_bytes(source)
        subprocess.run(["g++", "-std=c++17", "-shared", "-fPIC", "-O3", "-include",
                        str(local), "-x", "c++", "-", "-o", str(path)],
                       env=dict(os.environ, TMPDIR=build), input=wrapper.encode(), check=True)
        lib = ct.CDLL(str(path))
        arr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        lib.check_batch.argtypes = [ct.c_int, arr, arr, arr, arr]
        lib.check_batch.restype = None

    def run(d, r, yaw, half):
        basis = axes(yaw)
        p = (basis * d[:, None, :]).sum(axis=2)
        h = (np.abs(basis @ basis.transpose(0, 2, 1)) * half[:, None, :]).sum(axis=2)
        b = (basis * r[:, None, :]).sum(axis=2)
        out = np.empty(len(d))
        lib.check_batch(len(d), p, h, b, out)
        return out
    return run


def examples(kernel):
    # Two axis-aligned unit squares sum to [-1,1]^2.
    cases = [((1.2, -1.2), (.4, .4), (-.2, .2, math.sqrt(2)*.2, math.sqrt(2)*.2)),
             ((0., 0.), (.6, .6), (-1.6, -1., -math.sqrt(2), -math.sqrt(2))),
             ((2., 2.), (.4, .4), (.6, .6, .6, math.sqrt(2)*.6)),
             ((1., -1.), (.4, .4), (-.4, 0., 0., 0.)),
             ((1.2, -1.2), (0., 0.), (.2, .2, .2, math.sqrt(2)*.2)),
             ((0., 0.), (0., 0.), (-1., -1., -1., -1.)),
             ((1.5, 0.), (.5, 0.), (0., 0., 0., 0.))]
    d, r, expected = map(np.array, zip(*cases))
    batch = (d, r, np.zeros_like(d), np.full((len(d), 4), .5))
    _, m, c, q = scores(*batch)
    np.testing.assert_allclose(np.column_stack((m, c, q, oracle(*batch))),
                               expected, rtol=0, atol=1e-13)
    np.testing.assert_allclose(c, common_primal(*directed_lines(*batch)),
                               atol=1e-13, rtol=0)
    if kernel:
        np.testing.assert_allclose(c, kernel(*batch), atol=1e-13, rtol=0)


def radial():
    rng = np.random.Generator(np.random.PCG64(314159))
    for angle in RADIAL:
        n = 2048
        y = rng.uniform(-np.pi, np.pi, n)
        yaw = np.column_stack((y, y + np.deg2rad(angle)))
        half = np.tile(HALF, (n, 1))
        ray = unit(rng.uniform(-np.pi, np.pi, n))
        basis = axes(yaw)
        support = np.abs(basis @ basis.transpose(0, 2, 1)) @ HALF
        projection = np.abs((basis * ray[:, None, :]).sum(axis=2))
        rho = (support / np.maximum(projection, 1e-15)).min(axis=1)
        d = ray * (rho + rng.uniform(-.6, .6, n))[:, None]
        r = unit(rng.uniform(-np.pi, np.pi, n)) * rng.uniform(0, 2, (n, 1))
        yield angle, (d, r, yaw, half)


def tangent():
    rng = np.random.Generator(np.random.PCG64(314160))
    n = 2048
    yaw = rng.uniform(-np.pi, np.pi, (n, 2))
    half = np.tile(HALF, (n, 1))
    normal = unit(rng.uniform(-np.pi, np.pi, n))
    r = perp(normal) * rng.uniform(.2, 2, (n, 1))
    pts = corner_sums(yaw, half)
    idx = np.argmax((pts * normal[:, None, :]).sum(axis=2), axis=1)
    d = pts[np.arange(n), idx] + r * rng.uniform(-.8, .8, (n, 1))
    for off in (-1e-5, 0., 1e-5):
        yield off, (d + normal*off, r, yaw, half)


def paths():
    rng = np.random.Generator(np.random.PCG64(314161))
    t = np.arange(36) * .1
    accel = np.linspace(-2., 2., 17)
    for angle in CROSS:
        theta = np.deg2rad(angle) * rng.choice([-1., 1.], 60)
        v, w = rng.uniform(12., 22., (2, 60))
        tau = rng.uniform(1.3, 2.7, 60)
        lag = rng.uniform(-1., 1., 60)
        # Both routes pass the origin. tau is the ego arrival with a=0.
        other = w[:, None] * (t[None, :] - (tau + lag)[:, None])
        ego = (v[:, None, None] * (t[None, None, :] - tau[:, None, None])
               + .5 * accel[None, :, None] * t[None, None, :]**2)
        rel = other[:, None, :, None]*unit(theta)[:, None, None, :]
        delta = rel - ego[..., None]*np.array([1., 0.])
        d = .5 * (delta[:, :, 1:] + delta[:, :, :-1])
        r = .5 * np.diff(delta, axis=2)
        yaw = np.repeat(np.column_stack((np.zeros(60), theta)), 17*35, axis=0)
        yield angle, (d.reshape(-1, 2), r.reshape(-1, 2), yaw, np.tile(HALF, (len(yaw), 1)))


def sign(x):
    return (x > TOL).astype(int) - (x < -TOL).astype(int)


def check(batch, kernel):
    chunks = []
    for start in range(0, len(batch[0]), 2048):
        data = tuple(x[start:start+2048] for x in batch)
        g, m, c, q = scores(*data)
        ref = oracle(*data)
        direct = common_primal(*directed_lines(*data))
        if not np.isfinite([g, m, c, q, ref, direct]).all():
            raise ArithmeticError("Nonfinite geometry result")
        err = np.abs(direct-c)
        cpp_error = np.zeros_like(c)
        if kernel:
            cpp = kernel(*data)
            np.testing.assert_allclose(cpp, direct, rtol=0., atol=1e-11)
            np.testing.assert_array_equal(sign(cpp), sign(ref))
            cpp_error = np.abs(cpp - direct)
        if (np.any(err > 1e-11) or np.any(m > c+TOL) or np.any(c > g+TOL)
                or np.any(m > q+TOL) or np.any(q > np.maximum(ref, 0.)+TOL)
                or np.any((q < c-TOL) & (c > 0))
                or np.any((q > c+TOL) & (c < 0))
                or np.any(np.sqrt(2.)*c[ref > 0]+TOL < ref[ref > 0])
                or np.any(sign(c) != sign(ref)) or np.any(sign(q) != sign(ref))
                or np.any((m > TOL) & (ref <= TOL))):
            raise ArithmeticError("The margin and the independent checks disagree")
        chunks.append(np.column_stack((m, c, q, ref, err, cpp_error)))
    return np.concatenate(chunks)


def counts(suite, group, values):
    m, c, q, ref = values[:, :4].T
    hit = ref <= TOL
    row = dict(suite=suite, group=group, n=len(m), separate=int((~hit).sum()),
               tangent=int((sign(ref)==0).sum()), overlap=int((sign(ref)<0).sum()))
    for key, score in zip(("M", "C", "Q"), (m, c, q)):
        row[key+"_FP"] = int(((score <= TOL) & ~hit).sum())
        row[key+"_FN"] = int(((score > TOL) & hit).sum())
    row["C_gt_M"] = int((c > m+TOL).sum())
    row["Q_gt_C"] = int((q > c+TOL).sum())
    row["Q_lt_C"] = int((q < c-TOL).sum())
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--header", type=Path, help="also check a trusted common_time.h using g++")
    header = parser.parse_args().header
    kernel = load_kernel(header) if header else None
    examples(kernel)
    rows = []
    worst, cpp_error, total = 0., 0., 0
    for name, batches in (("radial", radial()), ("tangent", tangent()), ("path", paths())):
        groups = []
        for group, batch in batches:
            values = check(batch, kernel)
            total += len(values)
            worst = max(worst, values[:, 4].max())
            cpp_error = max(cpp_error, values[:, 5].max())
            if name == "path":
                values = values.reshape(-1, 35, 6).min(axis=1)
            groups.append(values)
            rows.append(counts(name, group, values))
        rows.append(counts(name, "all", np.concatenate(groups)))
        print(rows[-1], flush=True)
    print(f"Verified {total} intervals and seven examples. Largest dual/primal gap {worst:.4g} m.")
    if kernel:
        print(f"Largest C++/primal gap {cpp_error:.4g} m.")
    with (OUT / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


if __name__ == "__main__":
    main()
