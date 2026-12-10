# NeDO for Godot

GPU cloth simulation for Godot 4.7 using the **Neural Deformable Optimizer (NeDO)**. NeDO is a small learned solver (about 113K parameters) from NVIDIA and Dalian University of Technology. It iteratively minimizes the implicit-Euler energy and stays penetration-free. This addon ports its solver to Godot compute shaders. It's a plain GDScript plugin with no native binaries and nothing to compile.

> Port of [zhojyu/nedo](https://github.com/zhojyu/nedo) (Apache-2.0). Paper and videos: [project page](https://zhoujingyu.com/nedo/).

## Install

1. Copy `addons/nedo` into your project (or install it from the Asset Library).
2. Enable **NeDO Cloth** under *Project Settings → Plugins*.
3. Use the **Forward+** or **Mobile** renderer. Compatibility has no compute shaders.

To try the demo, open this repository's folder in Godot and press Play. A cloth drops onto a ball, and a pinned curtain is pushed by a swinging capsule. Press Space to reset or S to toggle self-collision.

## Use

1. Add a **NeDOCloth** node (it's a `MeshInstance3D`) and give it a triangle mesh, for example a `PlaneMesh` with 30–40 subdivisions. Set a material with *Cull Mode: Disabled* so both sides show.
2. Add **NeDOCollider** nodes (plane, sphere, capsule or box) wherever the cloth should collide. Move them however you like (animation, script, attached to a bone); the cloth gets their motion and friction.
3. Optionally pin vertices: *Pin Mode* can pin one edge of the mesh (e.g. `EDGE_POS_Y` for a curtain), use vertex colors (red > 0.5), or take explicit vertex indices. Pinned vertices follow the cloth node's transform.

```gdscript
var cloth := NeDOCloth.new()
var plane := PlaneMesh.new()
plane.size = Vector2(1, 1)
plane.subdivide_width = 31
plane.subdivide_depth = 31
cloth.mesh = plane
cloth.pin_mode = NeDOCloth.PinMode.EDGE_NEG_Z
add_child(cloth)
```

The simulation runs in world space. The node shows each result one physics frame after it was computed, because the CPU never waits on the GPU. `reset_simulation()` puts the cloth back in its rest pose, and `restart()` rebuilds everything after you change the mesh, pins or material.

### Settings that matter

| Property | Default | Notes |
|---|---|---|
| `substeps` | 5 | NeDO was trained at a 1/300 s step. At 60 Hz physics, 5 substeps match that. |
| `iterations` | 15 | Optimizer iterations per step. NeDO's examples use 15–30. Too few becomes unstable. |
| `self_collision` | on | Penetration-free cloth-cloth contact. It's the most expensive part; turn it off for single-layer cloth that can't fold onto itself. |
| `stretch_stiffness`, `area_stiffness`, `bending_stiffness`, `density` | 10, 20, 0.001, 0.2 | NeDO's material model (N/m, kg/m²). The bundled network generalizes across materials. |
| `query_radius` | 0.02 m | Self-contact search radius. It also caps how far a vertex moves per iteration. |

Units are meters and kilograms. Gravity is the project's default 3D gravity magnitude (times `gravity_scale`), pointing down −Y.

## How it works

Each physics frame, the addon records every substep and iteration into one compute list and submits it to a local `RenderingDevice`. Per iteration it:

1. computes the energy gradient: inertia, gravity, stretching, bending, collider contact and friction, and self-contact;
2. runs the graph network (9 input features → 96-wide encoder → mean-aggregation block → direction head, plus a global step-size head);
3. proposes a step and truncates it with **Divide and Truncate (DAT)**, so no vertex crosses a separating plane;
4. rebuilds contact pairs with a GPU spatial hash only when a vertex leaves its safe region.

The result is written straight into the mesh's vertex buffer, normals included.

All kernels are in [`tools/nedo_kernels.glsl`](tools/nedo_kernels.glsl). `tools/build_kernels.py` embeds them in the addon.

## Limitations (v0.1)

- One mesh surface per cloth, triangles only. Seams are welded by position. Tangents aren't updated, so normal-mapped materials shade as if flat.
- Colliders are analytic shapes (up to 8 per cloth). Animated mesh colliders such as NeDO's SMPL bodies aren't supported yet.
- Cloth only. NeDO's volumetric (tetrahedral) bodies, stitching and tearing aren't ported.
- GPU cost grows with vertex count × substeps × iterations. A few thousand vertices with self-collision is a sensible budget on a mid-range GPU.
- NeDO isn't unconditionally stable. In a deliberate stress test (two coarse 2.5 cm layers squeezed around an 8 cm sphere), it briefly blows up locally, and the reference implementation does the same from the same state. Finer meshes and more iterations help.

## How it was verified

The addon hasn't been run inside Godot yet. The kernels were compiled as C++ and checked against a NumPy port of NeDO's solver:

- From the same state, one solver step agrees to about 1 µm, including body contact.
- Spatial-hash contact detection finds exactly the same pairs as brute force.
- Over 200 steps of two cloth layers landing on a sphere, contact never crossed between layers.

Shader compilation and the Godot-side code (`nedo_solver.gd`, `nedo_cloth.gd`) still need a first run in the editor.

## Verifying changes

`tools/` holds the test bench used to build the port. It doesn't need Godot, a GPU or PyTorch:

- `load_pt.py` and `export_weights.py` convert a NeDO checkpoint into `addons/nedo/weights/*.tres`.
- `ref_solver.py` is a NumPy reference of NeDO's solver, ported from the original Python/Warp code.
- `cpu/` compiles the exact GLSL kernels as C++ (`glsl_shim.h`) and runs them with `host.py`, which mirrors `nedo_solver.gd`. Then `compare.py`, `resync.py`, `selfcol.py` and `stress.py` check them against the reference and test penetration.

```sh
cd tools/cpu && python3 gen.py && g++ -std=c++20 -O2 -fPIC -shared -w -pthread kernels.cpp -o libnedo_kernels.so
python3 compare.py 15 60 0   # kernels vs reference, 15 iterations, 60 steps, no self-collision
```

## License

Apache-2.0, like NeDO. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
