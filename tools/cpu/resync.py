import sys, numpy as np
import os; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
import paths
from load_pt import load
from ref_solver import Cloth, Solver, grid_cloth
from host import Host, f2u, S
w = paths.network_weights()
flat = paths.flat_weights()
rest, faces = grid_cloth(13, 0.5, 0.25)
mat = dict(density=0.4, tri_ke=20.0, tri_ka=40.0, edge_ke=0.003)
ref = Solver(Cloth(rest, faces, **mat), w, iterations=15, self_collision=False)
gpu = Host(rest, faces, flat, iterations=15, self_collision=False, **mat)
ident = [1,0,0, 0,1,0, 0,0,1]
gpu.set_colliders([(1, [0.12, 0, 0], [0, 0, 0], [ident + [0, 0, 0]] * 2), (0, [0, 0, 0], [0, 0, 0], [ident + [0, -0.3, 0]] * 2)])
bodies = [{"type": "sphere", "center": [0, 0, 0], "radius": 0.12}, {"type": "plane", "normal": [0, 1, 0], "point": [0, -0.3, 0]}]
for f in range(int(sys.argv[1])):
    ref.step(bodies)
def put(r, a):
    o = gpu.off[r]; gpu.D[o:o + a.size] = f2u(a.ravel())
for f in range(5):
    put("X", ref.x); put("V", ref.v); put("PV", ref.prev_v); put("LGRAD", ref.last_grad); put("LUPD", ref.last_update)
    gpu.D[S["LS"]:S["LS"] + 3] = f2u(ref.log_scale)
    x0 = ref.x.copy()
    ref.step(bodies); gpu.frame()
    step = np.abs(ref.x - x0).max()
    print(f"resync step at frame {f}: max|dx_gpu - dx_ref| = {np.abs(gpu.get3('X') - ref.x).max():.2e}  (step size {step:.2e}, contacts {(np.linalg.norm(ref.x,axis=1) < 0.1225).sum()} verts near sphere)")
