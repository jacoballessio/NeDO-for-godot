"""NumPy reference of the NeDO cloth solver (inference only), ported from zhojyu/nedo.

Used to validate the algorithm and the Godot compute shaders. Single cloth, analytic
body colliders (planes/spheres), pins, self-contact with DAT. Slow but faithful.
"""
import math
import numpy as np

F32 = np.float32
FP32_EPS = 1.1920929e-7
SEP_EPS = 1.0e-6
MIN_LOG_SCALE = -20.0


# ----------------------------------------------------------------------------- network
def layer_norm(x, w, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


def silu(x):
    return x / (1.0 + np.exp(-x))


def gelu(x):
    from math import erf
    v = np.vectorize(erf)
    return 0.5 * x * (1.0 + v(x / math.sqrt(2.0)))


def soft_clip(v):
    return 10.0 * np.tanh(v / 10.0)


class Network:
    def __init__(self, w):
        self.w = {k: v.astype(np.float64) for k, v in w.items()}

    def lin(self, name, x):
        return x @ self.w[name + ".weight"].T + self.w[name + ".bias"]

    def ln(self, name, x):
        return layer_norm(x, self.w[name + ".weight"], self.w[name + ".bias"])

    def __call__(self, features, nbr_ptr, nbr_idx, prev_log_scale):
        h = self.lin("input_encoder.2", silu(self.lin("input_encoder.0", features)))
        a = self.ln("blocks.0.norm1", h)
        mean = np.stack([a[nbr_idx[nbr_ptr[i]:nbr_ptr[i + 1]]].mean(0) for i in range(len(h))])
        h = h + self.lin("blocks.0.projection", mean)
        h = h + self.lin("blocks.0.mlp.2", gelu(self.lin("blocks.0.mlp.0", self.ln("blocks.0.norm2", h))))
        n = self.ln("output_norm", h)
        direction = np.tanh(self.lin("direction_head.2", silu(self.lin("direction_head.0", n))))
        pooled = n.mean(0)
        z = self.lin("scale_head.2", silu(self.lin("scale_head.0", pooled)))
        controller = 2.0 * np.tanh(z / 2.0) - 1.0
        log_scale = np.maximum(prev_log_scale + controller, MIN_LOG_SCALE)
        return direction, log_scale


# ----------------------------------------------------------------------------- geometry
def tri_closest(a, b, c, p):
    ab, ac = b - a, c - a
    n = np.cross(ab, ac)
    area_sq = n @ n
    if area_sq > 0.0:
        v = np.cross(p - a, ac) @ n / area_sq
        w = np.cross(ab, p - a) @ n / area_sq
        u = 1.0 - v - w
        if min(u, v, w) >= 0.0:
            return a + v * ab + w * ac, np.array([u, v, w])
    verts = (a, b, c)
    closest, bary, best = a, np.array([1.0, 0, 0]), (p - a) @ (p - a)
    for i in range(3):
        j = (i + 1) % 3
        e = verts[j] - verts[i]
        l2 = e @ e
        if l2 > 0.0:
            t = np.clip((p - verts[i]) @ e / l2, 0.0, 1.0)
            q = verts[i] + t * e
            d = (p - q) @ (p - q)
            if d < best:
                best, closest = d, q
                bary = np.zeros(3)
                bary[i], bary[j] = 1.0 - t, t
    return closest, bary


def closest_edge_edge(p1, q1, p2, q2, eps):
    """warp.closest_point_edge_edge (Ericson)."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    if a <= eps and e <= eps:
        return 0.0, 0.0
    if a <= eps:
        return 0.0, float(np.clip(f / e, 0.0, 1.0))
    c = d1 @ r
    if e <= eps:
        return float(np.clip(-c / a, 0.0, 1.0)), 0.0
    b = d1 @ d2
    denom = a * e - b * b
    s = float(np.clip((b * f - c * e) / denom, 0.0, 1.0)) if denom != 0.0 else 0.0
    t = (b * s + f) / e
    if t < 0.0:
        t, s = 0.0, float(np.clip(-c / a, 0.0, 1.0))
    elif t > 1.0:
        t, s = 1.0, float(np.clip((b - c) / a, 0.0, 1.0))
    return s, t


def separation_eps(scale):
    return max(SEP_EPS, 4.0 * FP32_EPS * scale)


# ----------------------------------------------------------------------------- energies
def contact_potential(distance, radius, k):
    pen = max(radius - distance, 0.0)
    load = k * (pen / radius) * pen
    return load * pen / 3.0, load


def friction_grad(relative, normal, load, eps):
    tangent = relative - (relative @ normal) * normal
    dist = np.linalg.norm(tangent)
    ratio = min(dist / eps, 1.0)
    deriv = load * ratio * (2.0 - ratio) if dist < eps else load
    if dist > 0.0:
        g = deriv * tangent / dist
        return g - (g @ normal) * normal
    return np.zeros(3)


def stretching_grad(a, b, dm, area, mu, bulk, slope):
    f0 = a * dm[0, 0] + b * dm[1, 0]
    f1 = a * dm[0, 1] + b * dm[1, 1]
    cr = np.cross(f0, f1)
    det = cr @ cr
    ratio = math.sqrt(max(det, 1e-20))
    deriv = slope if det < 1e-20 else (bulk * (ratio - 1.0) - mu) / (2.0 * ratio)
    p0 = area * (mu * f0 + 2.0 * deriv * np.cross(f1, cr))
    p1 = area * (mu * f1 + 2.0 * deriv * np.cross(cr, f0))
    return p0 * dm[0, 0] + p1 * dm[0, 1], p0 * dm[1, 0] + p1 * dm[1, 1]


def nderiv(n, length, g):
    return (g - n * (n @ g)) / length


def bending_grad(x0, x1, x2, x3, weight):
    a, b, c, d = x2 - x0, x3 - x0, x3 - x1, x2 - x1
    first, second, edge = np.cross(a, b), np.cross(c, d), x3 - x2
    al, bl, el = np.linalg.norm(first), np.linalg.norm(second), np.linalg.norm(edge)
    z = np.zeros(3)
    if al < 1e-6 or bl < 1e-6 or el < 1e-6:
        return z, z, z, z
    n1, n2, t = first / al, second / bl, edge / el
    cr = np.cross(n1, n2)
    cos, sin = n1 @ n2, t @ cr
    angle = math.atan2(sin, cos)
    scale = weight * angle / (cos * cos + sin * sin)
    dc, ds = -sin * scale, cos * scale
    g1 = nderiv(n1, al, dc * n2 + ds * np.cross(n2, t))
    g2 = nderiv(n2, bl, dc * n1 + ds * np.cross(t, n1))
    ge = nderiv(t, el, ds * cr)
    ga, gb, gc, gd = np.cross(b, g1), np.cross(g1, a), np.cross(d, g2), np.cross(g2, c)
    return -ga - gb, -gc - gd, ga + gd - ge, gb + gc + ge


# ----------------------------------------------------------------------------- DAT separators
def certify(raw_n, pos, neg):
    length = np.linalg.norm(raw_n)
    if length <= 1e-9:
        return False, np.zeros(3), neg[0], 0.0
    n = raw_n / length
    origin = neg[0]
    pos_min = min(n @ (p - origin) for p in pos)
    support, neg_max = neg[0], 0.0
    for v in neg[1:]:
        pr = n @ (v - origin)
        if pr > neg_max:
            neg_max, support = pr, v
    gap = pos_min - neg_max
    return gap > 0.0, n, support, gap


def certify_un(axis, pos, neg):
    r = certify(axis, pos, neg)
    return r if r[0] else certify(-axis, pos, neg)


def feature_cross(u, v):
    u2, v2 = u @ u, v @ v
    if u2 <= 1e-18 or v2 <= 1e-18:
        return np.zeros(3)
    c = np.cross(u, v)
    c2 = c @ c
    if c2 <= 1e-8 * u2 * v2:
        return np.zeros(3)
    return c / math.sqrt(c2)


def closest_on_segment(p, a, b):
    d = b - a
    d2 = d @ d
    if d2 <= 1e-18:
        return a
    if (p - a) @ (p - a) <= (p - b) @ (p - b):
        return a + np.clip((p - a) @ d / d2, 0, 1) * d
    return b - np.clip((p - b) @ (-d) / d2, 0, 1) * d


def vt_separator(v, a, b, c, eps):
    closest, _ = tri_closest(a, b, c, v)
    valid, bn, bs, bg = certify_un(v - closest, [v], [a, b, c])
    if valid and bg >= 2 * eps:
        return bn, bs, bg
    if not valid:
        bn, bs, bg = np.zeros(3), a, 0.0
    fn = feature_cross(b - a, c - a)
    for axis in (fn, np.cross(fn, b - a), np.cross(fn, c - a), np.cross(fn, c - b)):
        valid, n, s, g = certify_un(axis, [v], [a, b, c])
        if valid and g > bg:
            bn, bs, bg = n, s, g
    return bn, bs, bg


def ee_separator(a0, a1, b0, b1, eps):
    da, db = a1 - a0, b1 - b0
    s, t = closest_edge_edge(a0, a1, b0, b1, 1e-18)
    axis0 = a0 + s * da - b0 - t * db
    valid, bn, bs, bg = certify_un(axis0, [a0, a1], [b0, b1])
    if valid and bg >= 2 * eps:
        return bn, bs, bg
    if not valid:
        bg = 0.0
    da2, db2 = da @ da, db @ db
    axes = [feature_cross(db, da),
            a0 - closest_on_segment(a0, b0, b1), a1 - closest_on_segment(a1, b0, b1),
            closest_on_segment(b0, a0, a1) - b0, closest_on_segment(b1, a0, a1) - b1,
            axis0 - (axis0 @ da) / da2 * da if da2 > 1e-18 else np.zeros(3),
            axis0 - (axis0 @ db) / db2 * db if db2 > 1e-18 else np.zeros(3)]
    for axis in axes:
        valid, n, s_, g = certify_un(axis, [a0, a1], [b0, b1])
        if valid and g > bg:
            bn, bs, bg = n, s_, g
    return bn, bs, bg


def division_plane(n, support, gap, pos_app, neg_app, eps):
    ratio = 0.5
    if gap >= 2 * eps:
        total = pos_app + neg_app
        if total > 0:
            ratio = neg_app / total
        lo = max(0.05, eps / gap)
        ratio = min(max(ratio, lo), 1 - lo)
    return support + ratio * gap * n


def plane_t(v, dv, n, d, gamma, min_dist):
    s0 = n @ (v - d) - min_dist
    s1 = s0 + n @ dv
    if s0 < 0:
        return 1.0 if s1 >= s0 else 0.0
    if s1 >= 0:
        return 1.0
    return float(np.clip(s0 / (s0 - s1) * gamma, 0, 1))


def pair_eps(*pts):
    return separation_eps(max(1.0, max(np.abs(p).max() for p in pts)))


# ----------------------------------------------------------------------------- solver
class Cloth:
    def __init__(self, rest, faces, pinned=None, *, density=0.2, tri_ke=10.0, tri_ka=20.0, edge_ke=1e-3,
                 friction=0.6):
        self.rest = rest.astype(np.float64)
        self.faces = faces.astype(np.int64)
        n = len(rest)
        tri = self.rest[self.faces]
        e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
        cr = np.cross(e1, e2)
        self.area = 0.5 * np.linalg.norm(cr, axis=1)
        b0 = e1 / np.linalg.norm(e1, axis=1, keepdims=True)
        b1 = np.cross(cr / np.linalg.norm(cr, axis=1, keepdims=True), b0)
        b1 /= np.linalg.norm(b1, axis=1, keepdims=True)
        dm = np.stack([np.stack([(b0 * e1).sum(1), (b0 * e2).sum(1)], -1),
                       np.stack([(b1 * e1).sum(1), (b1 * e2).sum(1)], -1)], 1)  # rows=basis, cols=edges
        self.dm_inv = np.linalg.inv(dm)
        varea = np.zeros(n)
        for c in range(3):
            np.add.at(varea, self.faces[:, c], self.area / 3)
        self.mass = varea * density
        adj = {}
        for fid, (a, b, c) in enumerate(self.faces):
            for p, q in ((a, b), (b, c), (c, a)):
                adj.setdefault((min(p, q), max(p, q)), []).append(fid)
        self.edges = np.array(sorted(adj), dtype=np.int64)
        hinges, hw = [], []
        for (p, q), fs in sorted(adj.items()):
            if len(fs) == 2:
                o = [int(v) for f in fs for v in self.faces[f] if v != p and v != q]
                hinges.append((o[0], o[1], p, q))
                hw.append(edge_ke * np.linalg.norm(self.rest[q] - self.rest[p]))
        self.hinges = np.array(hinges, dtype=np.int64).reshape(-1, 4)
        self.hinge_w = np.array(hw)
        self.pinned = np.zeros(n, bool) if pinned is None else pinned.astype(bool)
        self.mu = tri_ke
        self.bulk = tri_ka + tri_ke
        self.slope = (self.bulk * (1e-10 - 1) - tri_ke) / 2e-10
        self.friction = friction
        # graph = edges both ways + self loops, grouped by destination
        nbrs = [[i] for i in range(n)]
        for p, q in self.edges:
            nbrs[q].append(p)
            nbrs[p].append(q)
        self.nbr_ptr = np.cumsum([0] + [len(x) for x in nbrs])
        self.nbr_idx = np.concatenate([np.array(x) for x in nbrs])
        self.ring = [set(x) for x in nbrs]  # 1-ring incl. self (filter_rings=2)


class Solver:
    def __init__(self, cloth, weights, *, dt=1 / 300, gravity=9.81, iterations=30, query_radius=0.02,
                 gamma=0.85, body_radius=0.002, body_k=1000.0, cloth_radius=0.002, cloth_k=1000.0,
                 friction_eps=0.01, edge_eps=1e-5, self_collision=True):
        self.c = cloth
        self.net = Network(weights)
        self.dt, self.g, self.iters = dt, gravity, iterations
        self.qr, self.gamma = query_radius, gamma
        self.dat_r = gamma * query_radius * 0.5
        self.max_log_scale = math.log(0.5 * gamma * query_radius)
        self.body_r, self.body_k = body_radius, body_k
        self.cloth_r, self.cloth_k = cloth_radius, cloth_k
        self.feps = friction_eps * dt
        self.edge_eps = edge_eps
        self.self_collision = self_collision
        n = len(cloth.rest)
        self.x = cloth.rest.copy()
        self.v = np.zeros((n, 3))
        self.prev_v = None
        self.last_grad = np.zeros((n, 3))
        self.last_update = np.zeros((n, 3))
        self.log_scale = np.full(3, math.log(1e-4))
        self.reference = None
        self.vt, self.ee = [], []

    # --- contact detection (brute force; GPU uses a spatial hash)
    def detect(self, x):
        c = self.c
        self.reference = x.copy()
        self.vt, self.ee = [], []
        if not self.self_collision:
            return
        for v in range(len(x)):
            for f, (a, b, cc) in enumerate(c.faces):
                if a in c.ring[v] or b in c.ring[v] or cc in c.ring[v]:
                    continue
                q, _ = tri_closest(x[a], x[b], x[cc], x[v])
                if np.linalg.norm(x[v] - q) < self.qr:
                    self.vt.append((v, f))
        for i, (a0, a1) in enumerate(c.edges):
            for j in range(i + 1, len(c.edges)):
                b0, b1 = c.edges[j]
                if b0 in c.ring[a0] or b0 in c.ring[a1] or b1 in c.ring[a0] or b1 in c.ring[a1]:
                    continue
                s, t = closest_edge_edge(x[a0], x[a1], x[b0], x[b1], self.edge_eps)
                d = x[a0] + s * (x[a1] - x[a0]) - x[b0] - t * (x[b1] - x[b0])
                if np.linalg.norm(d) < self.qr:
                    self.ee.append((i, j))

    # --- divide and truncate
    def project(self, proposed, current):
        c = self.c
        disp = proposed - current
        frac = np.ones(len(current))

        def clip(vid, pos, d, n, plane, eps):
            t = plane_t(pos, d, n, plane, self.gamma, eps)
            if t < 1.0:
                frac[vid] = min(frac[vid], t)

        for v, f in self.vt:
            ids = (v, *c.faces[f])
            if all(not disp[i].any() for i in ids):
                continue
            p = [current[i] for i in ids]
            d = [disp[i] for i in ids]
            eps = pair_eps(*p)
            n, sup, gap = vt_separator(p[0], p[1], p[2], p[3], eps)
            if gap <= 0:
                continue
            va = max(-(n @ d[0]), 0.0)
            ta = max(n @ d[1], n @ d[2], n @ d[3], 0.0)
            plane = division_plane(n, sup, gap, va, ta, eps)
            clip(ids[0], p[0], d[0], n, plane, eps)
            for k in (1, 2, 3):
                clip(ids[k], p[k], d[k], -n, plane, eps)
        for i, j in self.ee:
            ids = (*c.edges[i], *c.edges[j])
            if all(not disp[k].any() for k in ids):
                continue
            p = [current[k] for k in ids]
            d = [disp[k] for k in ids]
            eps = pair_eps(*p)
            n, sup, gap = ee_separator(p[0], p[1], p[2], p[3], eps)
            if gap <= 0:
                continue
            aa = max(-(n @ d[0]), -(n @ d[1]), 0.0)
            ba = max(n @ d[2], n @ d[3], 0.0)
            plane = division_plane(n, sup, gap, aa, ba, eps)
            clip(ids[0], p[0], d[0], n, plane, eps)
            clip(ids[1], p[1], d[1], n, plane, eps)
            clip(ids[2], p[2], d[2], -n, plane, eps)
            clip(ids[3], p[3], d[3], -n, plane, eps)
        out = np.empty_like(current)
        refresh = False
        r = self.dat_r
        for i in range(len(current)):
            direction = disp[i] * frac[i]
            offset = current[i] - self.reference[i]
            a, b, cc = direction @ direction, 2 * offset @ direction, offset @ offset - r * r
            budget = 1.0
            if np.linalg.norm(offset + direction) > r and a > 0:
                disc = math.sqrt(max(b * b - 4 * a * cc, 0.0))
                root = -2 * cc / max(b + disc, 1e-30) if b >= 0 else (-b + disc) / max(2 * a, 1e-30)
                budget = min(max(root, 0.0), 1.0)
            out[i] = current[i] + direction * budget
            if budget < 1.0 or np.linalg.norm(out[i] - self.reference[i]) >= r * (1 - 1e-6):
                refresh = True
        return out, refresh

    def truncate(self, proposed, current):
        out, refresh = self.project(proposed, current)
        if refresh:
            self.detect(out)
        return out

    # --- bodies: list of dicts {type: 'plane'|'sphere', ...} with current/next params
    def body_planes(self, bodies):
        planes = []
        for b in bodies:
            if b["type"] == "plane":
                n = np.asarray(b["normal"], float)
                p = np.asarray(b["point"], float)
                pts = self.x - ((self.x - p) @ n)[:, None] * n
                planes.append((pts, np.zeros_like(self.x), np.broadcast_to(n, self.x.shape)))
            else:
                cn, cc = np.asarray(b["center"], float), np.asarray(b.get("center_prev", b["center"]), float)
                rel = self.x - cn
                ln = np.linalg.norm(rel, axis=1, keepdims=True)
                n = rel / np.maximum(ln, 1e-12)
                pts = cn + n * b["radius"]
                planes.append((pts, np.broadcast_to(cn - cc, self.x.shape), n))
        return planes

    def gradient(self, x, inertial, current, planes):
        c, dt = self.c, self.dt
        g = c.mass[:, None] * (x - inertial) / (dt * dt)
        g[:, 1] += self.g * c.mass
        for pts, motion, nrm in planes:
            for i in range(len(x)):
                gap = (x[i] - pts[i]) @ nrm[i]
                _, load = contact_potential(gap, self.body_r, self.body_k)
                if load > 0:
                    g[i] -= load * nrm[i]
                    rel = x[i] - current[i] - motion[i]
                    g[i] += friction_grad(rel, nrm[i], c.friction * load, self.feps)
        for f, (i, j, k) in enumerate(c.faces):
            g1, g2 = stretching_grad(x[j] - x[i], x[k] - x[i], c.dm_inv[f], c.area[f], c.mu, c.bulk, c.slope)
            g[i] += -g1 - g2
            g[j] += g1
            g[k] += g2
        for h, (i, j, k, l) in enumerate(c.hinges):
            for vid, gv in zip((i, j, k, l), bending_grad(x[i], x[j], x[k], x[l], c.hinge_w[h])):
                g[vid] += gv
        if self.cloth_k:
            self._cloth_contact(x, current, g)
        return g

    def _cloth_contact(self, x, current, g):
        c = self.c
        def apply(ids, weights, sep):
            dist = np.linalg.norm(sep)
            if dist >= self.cloth_r or not np.isfinite(dist):
                return
            _, load = contact_potential(dist, self.cloth_r, self.cloth_k)
            n = sep / dist if dist > 0 else np.zeros(3)
            if dist <= 0:
                load = 0.0
            rel = sum(w * (x[i] - current[i]) for i, w in zip(ids, weights))
            force = -load * n + friction_grad(rel, n, c.friction * load, self.feps)
            for i, w in zip(ids, weights):
                g[i] += w * force
        for v, f in self.vt:
            ids = (v, *c.faces[f])
            q, bary = tri_closest(x[ids[1]], x[ids[2]], x[ids[3]], x[v])
            apply(ids, (1.0, -bary[0], -bary[1], -bary[2]), x[v] - q)
        for i, j in self.ee:
            ids = (*c.edges[i], *c.edges[j])
            s, t = closest_edge_edge(x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]], self.edge_eps)
            sep = x[ids[0]] + s * (x[ids[1]] - x[ids[0]]) - x[ids[2]] - t * (x[ids[3]] - x[ids[2]])
            apply(ids, (1 - s, s, t - 1, -t), sep)

    def features(self, grad):
        free = ~self.c.pinned
        raw = np.where(free[:, None], grad, 0.0)
        peak = np.abs(raw).max()
        scaled = raw / (peak if peak > 0 else 1.0)
        count = max(free.sum() * 3, 1)
        rms = max(peak * math.sqrt(max((scaled ** 2).sum() / count, 1e-38)), 1e-38)
        us = np.maximum(np.exp(self.log_scale), 1e-38)
        lg = np.where(free[:, None], self.last_grad, 0.0)
        lu = np.where(free[:, None], self.last_update, 0.0)
        return np.concatenate([soft_clip(raw / rms), soft_clip(lg / rms), soft_clip(lu / us)], 1), raw

    def step(self, bodies=(), pin_targets=None):
        c, dt = self.c, self.dt
        if self.prev_v is None:
            self.prev_v = self.v.copy()
        planes = self.body_planes(bodies)
        inertial = self.x + dt * self.v
        dy = np.clip((self.prev_v[:, 1] - self.v[:, 1]) * dt, 0.0, self.g * dt * dt)
        target = inertial.copy()
        target[:, 1] -= dy
        if pin_targets is not None:
            inertial[c.pinned] = pin_targets
            target[c.pinned] = pin_targets
        if self.reference is None:
            self.detect(self.x)
        cand = self.x.copy()
        for _ in range(8):
            cand, refresh = self.project(target, cand)
            if not refresh:
                break
            self.detect(cand)
        for _ in range(self.iters):
            grad = self.gradient(cand, inertial, self.x, planes)
            feats, raw = self.features(grad)
            direction, log_scale = self.net(feats, c.nbr_ptr, c.nbr_idx, self.log_scale)
            proposal = cand + np.exp(log_scale) * direction
            if pin_targets is not None:
                proposal[c.pinned] = pin_targets
            new = self.truncate(proposal, cand)
            self.last_grad = raw
            self.last_update = new - cand
            self.log_scale = np.minimum(log_scale, self.max_log_scale)
            cand = new
        self.prev_v = self.v
        self.v = (cand - self.x) / dt
        self.x = cand


def grid_cloth(res, side, height):
    xs = np.linspace(-side / 2, side / 2, res)
    X, Z = np.meshgrid(xs, xs, indexing="ij")
    rest = np.stack([X.ravel(), np.full(res * res, height), Z.ravel()], 1)
    faces = []
    for i in range(res - 1):
        for j in range(res - 1):
            a, b, c, d = i * res + j, i * res + j + 1, (i + 1) * res + j, (i + 1) * res + j + 1
            faces += [(a, c, b), (b, c, d)]
    return rest, np.array(faces)
