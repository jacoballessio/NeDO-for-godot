"""Python host for the NeDO kernels (CPU via libnedo_kernels.so). Mirrors nedo_solver.gd."""
import ctypes, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from kernel_ids import KERNELS

LIB = ctypes.CDLL(os.path.join(HERE, "libnedo_kernels.so"))
LIB.dispatch.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint]
KID = {k: i for i, k in enumerate(KERNELS)}

REGIONS = ["W", "MASS", "PINNED", "NBRPTR", "NBRIDX", "FACES", "EDGES", "HINGES", "DM", "AREA", "HW", "VFPTR",
           "VFIDX", "VHPTR", "VHIDX", "RMAP", "RESTL", "X", "V", "PV", "INERT", "TARGET", "CAND", "REF", "GRAD",
           "LGRAD", "LUPD", "DIR", "DISP", "FRAC", "BPT", "BMOT", "BN", "FG", "HG", "HA", "HH", "POOLP", "VTCNT",
           "VTLIST", "EECNT", "EELIST", "HEADF", "NEXTF", "CELLF", "HEADE", "NEXTE", "CELLE", "FN", "OUT", "COL", "PINX"]
S = dict(SUMSQ=64, LS=65, SCALE=68, REFRESH=71, MAXRAD=72, OVFEE=73, OVFVT=74, PREPDONE=75, BOUNDS=76)
C = dict(N=96, F=97, E=98, H=99, NR=100, NCOL=101, SELF=102, HSIZE=103, CAPVT=104, CAPEE=105, GROUPS=106,
         FREECOUNT=107, STRIDE=108, NOFF=109, POSOFF=110, NSIGN=111, DT=112, GRAV=113, MU=114, BULK=115, SLOPE=116, BODYR=117,
         BODYK=118, CLOTHR=119, CLOTHK=120, FRIC=121, CFRIC=122, FEPS=123, EDGEEPS=124, QR=125, GAMMA=126, DATR=127,
         MAXLS=128, DAMP=129, NODEXF=130, NODEINV=142, NTSTRIDE=154)
HEADER = 160
MAX_COLLIDERS, MAX_SUB, COL_STRIDE = 8, 16, 212
PREP_ROUNDS = 2


def f2u(a):
    return np.asarray(a, np.float32).view(np.uint32)


def topology(rest, faces):
    n = len(rest)
    adj = {}
    for fid, (a, b, c) in enumerate(faces):
        for p, q in ((a, b), (b, c), (c, a)):
            adj.setdefault((min(p, q), max(p, q)), []).append(fid)
    edges = np.array(sorted(adj), np.int64).reshape(-1, 2)
    hinges = []
    for (p, q), fs in sorted(adj.items()):
        if len(fs) == 2:
            o = [int(v) for f in fs for v in faces[f] if v != p and v != q]
            hinges.append((o[0], o[1], p, q))
    hinges = np.array(hinges, np.int64).reshape(-1, 4)
    nbrs = [[i] for i in range(n)]
    for p, q in edges:
        nbrs[q].append(p)
        nbrs[p].append(q)
    return edges, hinges, nbrs


def csr(lists):
    ptr = np.cumsum([0] + [len(x) for x in lists]).astype(np.uint32)
    idx = np.array([v for x in lists for v in x], np.uint32)
    return ptr, idx


class Host:
    def __init__(self, rest, faces, weights, *, pinned=None, density=0.2, tri_ke=10.0, tri_ka=20.0, edge_ke=1e-3,
                 friction=0.6, cloth_friction=None, dt=1 / 300, gravity=9.81, iterations=30, substeps=1,
                 query_radius=0.02, gamma=0.85, body_radius=0.002, body_k=1000.0, cloth_radius=0.002,
                 cloth_k=1000.0, friction_eps=0.01, edge_eps=1e-5, self_collision=True, cap_vt=32, cap_ee=32):
        rest = np.asarray(rest, np.float64)
        faces = np.asarray(faces, np.int64)
        n, F = len(rest), len(faces)
        edges, hinges, nbrs = topology(rest, faces)
        E, H = len(edges), len(hinges)
        tri = rest[faces]
        e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
        cr = np.cross(e1, e2)
        area = 0.5 * np.linalg.norm(cr, axis=1)
        b0 = e1 / np.linalg.norm(e1, axis=1, keepdims=True)
        b1 = np.cross(cr / np.linalg.norm(cr, axis=1, keepdims=True), b0)
        b1 /= np.linalg.norm(b1, axis=1, keepdims=True)
        dm = np.stack([np.stack([(b0 * e1).sum(1), (b0 * e2).sum(1)], -1),
                       np.stack([(b1 * e1).sum(1), (b1 * e2).sum(1)], -1)], 1)
        dm_inv = np.linalg.inv(dm)  # stored as dm00, dm10, dm01, dm11
        dm_flat = np.stack([dm_inv[:, 0, 0], dm_inv[:, 1, 0], dm_inv[:, 0, 1], dm_inv[:, 1, 1]], 1)
        varea = np.zeros(n)
        for c in range(3):
            np.add.at(varea, faces[:, c], area / 3)
        hw = edge_ke * np.linalg.norm(rest[hinges[:, 3]] - rest[hinges[:, 2]], axis=1) if H else np.zeros(0)
        vf = [[] for _ in range(n)]
        for f in range(F):
            for c in range(3):
                vf[faces[f, c]].append(f * 3 + c)
        vh = [[] for _ in range(n)]
        for h in range(H):
            for c in range(4):
                vh[hinges[h, c]].append(h * 4 + c)
        nptr, nidx = csr(nbrs)
        vfptr, vfidx = csr(vf)
        vhptr, vhidx = csr(vh)
        pinned = np.zeros(n, bool) if pinned is None else np.asarray(pinned, bool)
        groups = (n + 63) // 64
        hsize = 1 << max(12, int(math.ceil(math.log2(max(2 * max(F, E), 1)))))
        # Godot layout: all positions (3 words each), then all oct normals (1 word each).
        self.stride, self.posoff, self.noff, self.ntstride = 3, 0, 3 * n, 1
        sizes = dict(W=len(weights), MASS=n, PINNED=n, NBRPTR=n + 1, NBRIDX=len(nidx), FACES=3 * F, EDGES=2 * E,
                     HINGES=4 * H, DM=4 * F, AREA=F, HW=H, VFPTR=n + 1, VFIDX=len(vfidx), VHPTR=n + 1,
                     VHIDX=len(vhidx), RMAP=n, RESTL=3 * n, X=3 * n, V=3 * n, PV=3 * n, INERT=3 * n, TARGET=3 * n,
                     CAND=3 * n, REF=3 * n, GRAD=3 * n, LGRAD=3 * n, LUPD=3 * n, DIR=3 * n, DISP=3 * n, FRAC=n,
                     BPT=3 * n * MAX_COLLIDERS, BMOT=3 * n * MAX_COLLIDERS, BN=3 * n * MAX_COLLIDERS, FG=9 * F,
                     HG=12 * H, HA=96 * n, HH=96 * n, POOLP=96 * groups, VTCNT=n, VTLIST=n * cap_vt, EECNT=E,
                     EELIST=E * cap_ee, HEADF=hsize, NEXTF=F, CELLF=3 * F, HEADE=hsize, NEXTE=E, CELLE=3 * E,
                     FN=3 * F, OUT=4 * n, COL=MAX_COLLIDERS * COL_STRIDE, PINX=12 * (MAX_SUB + 1))
        off, at = {}, HEADER
        for r in REGIONS:
            off[r] = at
            at += max(sizes[r], 1)
        D = np.zeros(at, np.uint32)
        for i, r in enumerate(REGIONS):
            D[i] = off[r]
        self.D, self.off, self.n, self.F, self.E, self.H = D, off, n, F, E, H
        self.groups = groups

        def put(r, arr, as_float):
            a = np.asarray(arr).ravel()
            D[off[r]:off[r] + a.size] = f2u(a) if as_float else a.astype(np.uint32)

        put("W", weights, True)
        put("MASS", varea * density, True)
        put("PINNED", pinned, False)
        put("NBRPTR", nptr, False)
        put("NBRIDX", nidx, False)
        put("FACES", faces, False)
        put("EDGES", edges, False)
        put("HINGES", hinges, False)
        put("DM", dm_flat, True)
        put("AREA", area, True)
        put("HW", hw, True)
        put("VFPTR", vfptr, False)
        put("VFIDX", vfidx, False)
        put("VHPTR", vhptr, False)
        put("VHIDX", vhidx, False)
        put("RMAP", np.arange(n), False)
        put("RESTL", rest, True)
        put("X", rest, True)
        bulk = tri_ka + tri_ke
        cfg_u = dict(N=n, F=F, E=E, H=H, NR=n, NCOL=0, SELF=int(self_collision), HSIZE=hsize, CAPVT=cap_vt,
                     CAPEE=cap_ee, GROUPS=groups, FREECOUNT=int((~pinned).sum()), STRIDE=self.stride,
                     NOFF=self.noff, POSOFF=self.posoff, NTSTRIDE=self.ntstride)
        cfg_f = dict(DT=dt, GRAV=gravity, MU=tri_ke, BULK=bulk, SLOPE=(bulk * (1e-10 - 1) - tri_ke) / 2e-10,
                     BODYR=body_radius, BODYK=body_k, CLOTHR=cloth_radius, CLOTHK=cloth_k, FRIC=friction,
                     CFRIC=friction if cloth_friction is None else cloth_friction, FEPS=friction_eps * dt,
                     EDGEEPS=edge_eps, QR=query_radius, GAMMA=gamma, DATR=gamma * query_radius * 0.5,
                     MAXLS=math.log(0.5 * gamma * query_radius), DAMP=1.0, NSIGN=1.0)
        for k, v in cfg_u.items():
            D[C[k]] = v
        for k, v in cfg_f.items():
            D[C[k]] = f2u(v)
        ident = [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]
        D[C["NODEXF"]:C["NODEXF"] + 12] = f2u(ident)
        D[C["NODEINV"]:C["NODEINV"] + 12] = f2u(ident)
        D[S["LS"]:S["LS"] + 3] = f2u([math.log(1e-4)] * 3)
        D[S["REFRESH"]] = 1
        for k in range(MAX_SUB + 1):
            D[off["PINX"] + 12 * k:off["PINX"] + 12 * k + 12] = f2u(ident)
        self.iterations, self.substeps, self.self_collision = iterations, substeps, self_collision
        self.dispatch_count = 0

    # ------------------------------------------------------------------ accessors
    def get3(self, r):
        o = self.off[r]
        return self.D[o:o + 3 * self.n].view(np.float32).reshape(-1, 3).astype(np.float64)

    def getf(self, k, count=1):
        return self.D[k:k + count].view(np.float32).astype(np.float64)

    def set_colliders(self, colliders):
        """colliders: list of (type, params(3), extents(3), [xform_k for k in 0..substeps]) with 12-float xforms."""
        D, off = self.D, self.off
        D[C["NCOL"]] = len(colliders)
        for c, (typ, params, ext, xforms) in enumerate(colliders):
            base = off["COL"] + c * COL_STRIDE
            D[base] = typ
            D[base + 1:base + 4] = f2u(params)
            D[base + 4:base + 7] = f2u(ext)
            for k, xf in enumerate(xforms):
                D[base + 8 + 12 * k:base + 20 + 12 * k] = f2u(xf)

    # ------------------------------------------------------------------ dispatch
    def run(self, name, count, mode=0, substep=0, round_=0):
        groups = (count + 63) // 64
        LIB.dispatch(self.D.ctypes.data, KID[name], groups, count, mode, substep, round_)
        self.dispatch_count += 1

    def detect_chain(self, substep):
        n, F, E = self.n, self.F, self.E
        hsize = int(self.D[C["HSIZE"]])
        self.run("DET_CLEAR", max(hsize, n), substep=substep)
        self.run("DET_RADIUS", max(F, E), substep=substep)
        self.run("DET_INSERT", max(F, E), substep=substep)
        self.run("DET_QUERY", max(n, E), substep=substep)

    def frame(self):
        n, F, E, H = self.n, self.F, self.E, self.H
        for s in range(self.substeps):
            self.run("PREDICT", n, substep=s)
            if self.self_collision:
                self.detect_chain(s)
                for r in range(PREP_ROUNDS):
                    self.run("PREP_CTRL", 1, substep=s, round_=r)
                    self.run("PREP_DISP", n, substep=s)
                    self.run("DAT", max(n, E), mode=0, substep=s)
                    self.run("APPLY", n, mode=0, substep=s)
                    self.detect_chain(s)
            for _ in range(self.iterations):
                self.run("ELASTIC", max(F, H, 1), substep=s)
                self.run("GATHER", n, substep=s)
                if self.self_collision:
                    self.run("CONTACT", max(n, E), substep=s)
                self.run("SUMSQ", n, substep=s)
                self.run("ENCODE", n, substep=s)
                self.run("BLOCK", n, substep=s)
                self.run("SCALE", 64, substep=s)
                self.run("PROPOSE", n, substep=s)
                if self.self_collision:
                    self.run("DAT", max(n, E), mode=1, substep=s)
                self.run("APPLY", n, mode=1, substep=s)
                if self.self_collision:
                    self.detect_chain(s)
            self.run("FINISH", n, substep=s)
        self.run("FNORMAL", F)
        self.run("OUTPUT", n)
