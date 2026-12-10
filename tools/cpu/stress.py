import sys, time, numpy as np
import os; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
import paths
from ref_solver import grid_cloth
from host import Host, S
flat = paths.flat_weights()
r1, f1 = grid_cloth(13, 0.3, 0.13)
r2, f2 = grid_cloth(13, 0.3, 0.138)
c, s_ = np.cos(0.3), np.sin(0.3)
r2 = r2 @ np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]]).T
rest = np.concatenate([r1, r2]); faces = np.concatenate([f1, f2 + len(r1)])
gpu = Host(rest, faces, flat, iterations=15, self_collision=True, cap_vt=int(sys.argv[2]), cap_ee=int(sys.argv[3]), density=0.4, tri_ke=20.0, tri_ka=40.0, edge_ke=0.003)
ident = [1,0,0, 0,1,0, 0,0,1]
gpu.set_colliders([(1, [0.08, 0, 0], [0, 0, 0], [ident + [0, 0, 0]] * 2), (0, [0,0,0], [0,0,0], [ident + [0, -0.2, 0]] * 2)])

def intersections(x, faces, edges):
    """Count edge-triangle crossings between non-adjacent primitives (Moller-Trumbore, vectorized)."""
    tri = x[faces]
    count = 0
    for a, b in edges:
        p, d = x[a], x[b] - x[a]
        e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
        h = np.cross(d, e2); det = (e1 * h).sum(1)
        ok = np.abs(det) > 1e-14
        inv = np.where(ok, 1.0 / np.where(ok, det, 1), 0)
        s = p - tri[:, 0]; u = (s * h).sum(1) * inv
        q = np.cross(s, e1); v = (d * q).sum(1) * inv; t = (e2 * q).sum(1) * inv
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0) & (t < 1)
        shared = (faces == a).any(1) | (faces == b).any(1)
        count += int((hit & ~shared).sum())
    return count

edges = np.array(sorted({(min(p, q), max(p, q)) for f in faces for p, q in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0]))}))
t0 = time.time()
for f in range(int(sys.argv[1])):
    gpu.frame()
    if f % 25 == 0 or f == int(sys.argv[1]) - 1:
        x = gpu.get3("X")
        layer_gap = np.abs(x[:len(r1)] - x[len(r1):]).max()
        vt = int(gpu.D[gpu.off["VTCNT"]:gpu.off["VTCNT"] + gpu.n].sum()); ee = int(gpu.D[gpu.off["EECNT"]:gpu.off["EECNT"] + gpu.E].sum())
        print(f"frame {f:3d} y[min,max]=({x[:,1].min():.3f},{x[:,1].max():.3f}) intersections={intersections(x, faces, edges)} pairs=({vt},{ee}) overflow(vt,ee)=({gpu.D[S['OVFVT']]},{gpu.D[S['OVFEE']]}) finite={np.isfinite(x).all()} {time.time()-t0:.0f}s", flush=True)
