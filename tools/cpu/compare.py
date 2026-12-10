import sys, time, numpy as np
import os; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
import paths
from load_pt import load
from ref_solver import Cloth, Solver, grid_cloth
from host import Host
w = paths.network_weights()
flat = paths.flat_weights()
iters, frames, selfc = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3] == "1"
rest, faces = grid_cloth(13, 0.5, 0.25)
mat = dict(density=0.4, tri_ke=20.0, tri_ka=40.0, edge_ke=0.003)
ref = Solver(Cloth(rest, faces, **mat), w, iterations=iters, self_collision=selfc)
gpu = Host(rest, faces, flat, iterations=iters, self_collision=selfc, **mat)
ident = [1,0,0, 0,1,0, 0,0,1]
gpu.set_colliders([(1, [0.12, 0, 0], [0, 0, 0], [ident + [0, 0, 0]] * 2),
                   (0, [0, 0, 0], [0, 0, 0], [ident + [0, -0.3, 0]] * 2)])
bodies = [{"type": "sphere", "center": [0, 0, 0], "radius": 0.12}, {"type": "plane", "normal": [0, 1, 0], "point": [0, -0.3, 0]}]
for f in range(frames):
    t = time.time(); ref.step(bodies); tr = time.time() - t
    t = time.time(); gpu.frame(); tg = time.time() - t
    xg = gpu.get3("X")
    err = np.abs(xg - ref.x).max()
    disp = np.abs(ref.x - rest).max()
    if f < 3 or f % 10 == 0 or f == frames - 1:
        print(f"frame {f:3d} max|x_gpu-x_ref|={err:.3e} (max displacement {disp:.3e}) logscale gpu={np.round(gpu.getf(65,3),3)} ref={np.round(ref.log_scale,3)}  t_ref={tr:.1f}s t_cpu={tg:.1f}s", flush=True)
