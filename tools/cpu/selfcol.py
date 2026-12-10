import sys, time, numpy as np
import os; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
import paths
from load_pt import load
from ref_solver import Cloth, Solver, grid_cloth
from host import Host, f2u, S
w = paths.network_weights()
flat = paths.flat_weights()
r1, f1 = grid_cloth(9, 0.3, 0.13)
r2, f2 = grid_cloth(9, 0.3, 0.138)
c, s_ = np.cos(0.3), np.sin(0.3)
r2 = r2 @ np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]]).T
rest = np.concatenate([r1, r2]); faces = np.concatenate([f1, f2 + len(r1)])
mat = dict(density=0.4, tri_ke=20.0, tri_ka=40.0, edge_ke=0.003)
iters = 10
ref = Solver(Cloth(rest, faces, **mat), w, iterations=iters, self_collision=True)
gpu = Host(rest, faces, flat, iterations=iters, self_collision=True, **mat)
ident = [1,0,0, 0,1,0, 0,0,1]
gpu.set_colliders([(1, [0.08, 0, 0], [0, 0, 0], [ident + [0, 0, 0]] * 2)])
bodies = [{"type": "sphere", "center": [0, 0, 0], "radius": 0.08}]
def pairs(h):
    vt = h.D[h.off["VTCNT"]:h.off["VTCNT"] + h.n].sum(); ee = h.D[h.off["EECNT"]:h.off["EECNT"] + h.E].sum()
    return int(vt), int(ee)
for f in range(int(sys.argv[1])):
    t = time.time(); ref.step(bodies); tr = time.time() - t
    gpu.frame()
    xg = gpu.get3("X")
    gap = np.abs(xg[len(r1):, 1].min() - 0)  # just for reference
    print(f"frame {f:2d} max|x_gpu-x_ref|={np.abs(xg - ref.x).max():.2e} pairs ref(vt,ee)=({len(ref.vt)},{len(ref.ee)}) cpu-kernels={pairs(gpu)} overflow(vt,ee)=({gpu.D[S['OVFVT']]},{gpu.D[S['OVFEE']]}) t_ref={tr:.0f}s", flush=True)
