// NeDO for Godot: compute kernels.
// Port of the Neural Deformable Optimizer (https://github.com/zhojyu/nedo, Apache-2.0).
//
// Every kernel shares one storage buffer of 32-bit words (binding 0). The first words
// are a header holding region offsets, solver scalars and configuration (see H_* below,
// mirrored in nedo_solver.gd). Floats are stored as raw bits. The host prepends
// "#version 450" and one "#define K_<NAME>" to select the kernel.
//
// This file is also compiled as C++ (tools/glsl_shim.h) to test the kernels on the CPU,
// so it sticks to a plain subset of GLSL: no swizzles beyond .x/.y/.z, no matrices.

#ifndef NEDO_CPU
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0, std430) buffer DataBuffer { uint D[]; };
layout(push_constant, std430) uniform PushConstants {
	uint count;
	uint mode;
	uint substep;
	uint round_;
} pc;
#define GID gl_GlobalInvocationID.x
#define LID gl_LocalInvocationID.x
#define WID gl_WorkGroupID.x
#endif

// ---------------------------------------------------------------- header layout
// Region offsets (word index of each array).
#define O_W 0u
#define O_MASS 1u
#define O_PINNED 2u
#define O_NBRPTR 3u
#define O_NBRIDX 4u
#define O_FACES 5u
#define O_EDGES 6u
#define O_HINGES 7u
#define O_DM 8u
#define O_AREA 9u
#define O_HW 10u
#define O_VFPTR 11u
#define O_VFIDX 12u
#define O_VHPTR 13u
#define O_VHIDX 14u
#define O_RMAP 15u
#define O_RESTL 16u
#define O_X 17u
#define O_V 18u
#define O_PV 19u
#define O_INERT 20u
#define O_TARGET 21u
#define O_CAND 22u
#define O_REF 23u
#define O_GRAD 24u
#define O_LGRAD 25u
#define O_LUPD 26u
#define O_DIR 27u
#define O_DISP 28u
#define O_FRAC 29u
#define O_BPT 30u
#define O_BMOT 31u
#define O_BN 32u
#define O_FG 33u
#define O_HG 34u
#define O_HA 35u
#define O_HH 36u
#define O_POOLP 37u
#define O_VTCNT 38u
#define O_VTLIST 39u
#define O_EECNT 40u
#define O_EELIST 41u
#define O_HEADF 42u
#define O_NEXTF 43u
#define O_CELLF 44u
#define O_HEADE 45u
#define O_NEXTE 46u
#define O_CELLE 47u
#define O_FN 48u
#define O_OUT 49u
#define O_COL 50u
#define O_PINX 51u

// Solver scalars written by kernels.
#define S_SUMSQ 64u
#define S_LS 65u        // 3 words: log step scale history
#define S_SCALE 68u     // 3 words: exp(new log scale) for the current proposal
#define S_REFRESH 71u
#define S_MAXRAD 72u
#define S_OVFEE 73u     // largest edge-edge pair count seen beyond capacity
#define S_OVFVT 74u     // largest vertex-triangle pair count seen beyond capacity
#define S_PREPDONE 75u
#define S_BOUNDS 76u    // 6 words: order-preserving min xyz, max xyz

// Configuration written by the host.
#define C_N 96u
#define C_F 97u
#define C_E 98u
#define C_H 99u
#define C_NR 100u
#define C_NCOL 101u
#define C_SELF 102u
#define C_HSIZE 103u
#define C_CAPVT 104u
#define C_CAPEE 105u
#define C_GROUPS 106u
#define C_FREECOUNT 107u
#define C_STRIDE 108u   // position stream stride (words)
#define C_NOFF 109u     // first normal (words from the start of the vertex buffer)
#define C_POSOFF 110u   // first position (words)
#define C_NSIGN 111u    // +1/-1: makes face normals agree with the source mesh's winding
#define C_DT 112u
#define C_GRAV 113u
#define C_MU 114u
#define C_BULK 115u
#define C_SLOPE 116u
#define C_BODYR 117u
#define C_BODYK 118u
#define C_CLOTHR 119u
#define C_CLOTHK 120u
#define C_FRIC 121u
#define C_CFRIC 122u
#define C_FEPS 123u
#define C_EDGEEPS 124u
#define C_QR 125u
#define C_GAMMA 126u
#define C_DATR 127u
#define C_MAXLS 128u
#define C_DAMP 129u
#define C_NODEXF 130u   // 12 floats: node basis columns x, y, z then origin
#define C_NODEINV 142u  // 12 floats: inverse node transform
#define C_NTSTRIDE 154u // normal/tangent stream stride (words); Godot stores it after all positions

#define MAX_COLLIDERS 8u
#define COL_STRIDE 212u // 8 shape words + 17 transforms of 12 floats
#define NONE 0xffffffffu
#define WIDTH 96u
#define HIDDEN 384u

// Weight offsets (see tools/export_weights.py).
#define W_E0 0u
#define B_E0 864u
#define W_E1 960u
#define B_E1 10176u
#define N1_W 10272u
#define N1_B 10368u
#define W_P 10464u
#define B_P 19680u
#define N2_W 19776u
#define N2_B 19872u
#define W_M0 19968u
#define B_M0 56832u
#define W_M1T 57216u
#define B_M1 94080u
#define NO_W 94176u
#define NO_B 94272u
#define W_D0 94368u
#define B_D0 103584u
#define W_D1 103680u
#define B_D1 103968u
#define W_S0 103971u
#define B_S0 113187u
#define W_S1 113283u
#define B_S1 113571u

// ---------------------------------------------------------------- buffer helpers
uint O(uint k) { return D[k]; }
uint U(uint i) { return D[i]; }
float F(uint i) { return uintBitsToFloat(D[i]); }
void SF(uint i, float v) { D[i] = floatBitsToUint(v); }
vec3 L3(uint region, uint i) {
	uint j = O(region) + 3u * i;
	return vec3(F(j), F(j + 1u), F(j + 2u));
}
void S3(uint region, uint i, vec3 v) {
	uint j = O(region) + 3u * i;
	SF(j, v.x);
	SF(j + 1u, v.y);
	SF(j + 2u, v.z);
}
float CF(uint k) { return F(k); }
uint CU(uint k) { return D[k]; }
float WT(uint i) { return F(O(O_W) + i); }

void atomic_add_float(uint idx, float v) {
	if (v == 0.0) {
		return;
	}
	uint old_bits = D[idx];
	for (int k = 0; k < 256; k++) {
		uint assumed = old_bits;
		old_bits = atomicCompSwap(D[idx], assumed, floatBitsToUint(uintBitsToFloat(assumed) + v));
		if (old_bits == assumed) {
			break;
		}
	}
}

void atomic_add3(uint region, uint i, vec3 v) {
	uint j = O(region) + 3u * i;
	atomic_add_float(j, v.x);
	atomic_add_float(j + 1u, v.y);
	atomic_add_float(j + 2u, v.z);
}

// Monotonic float <-> uint mapping so atomicMin/atomicMax work on signed floats.
uint ordered(float f) {
	uint b = floatBitsToUint(f);
	return (b & 0x80000000u) != 0u ? ~b : (b | 0x80000000u);
}

bool is_pinned(uint i) { return D[O(O_PINNED) + i] != 0u; }

float safe_tanh(float x) {
	float c = clamp(x, -15.0, 15.0);
	float e = exp(2.0 * c);
	return (e - 1.0) / (e + 1.0);
}

float silu(float x) { return x / (1.0 + exp(-clamp(x, -80.0, 80.0))); }

// erf via Abramowitz & Stegun 7.1.26 (|error| < 1.5e-7); PyTorch's GELU is the exact erf form.
float erf_approx(float x) {
	float s = x < 0.0 ? -1.0 : 1.0;
	float a = abs(x);
	float t = 1.0 / (1.0 + 0.3275911 * a);
	float y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-a * a);
	return s * y;
}

float gelu(float x) { return 0.5 * x * (1.0 + erf_approx(x * 0.70710678118654752)); }

float soft_clip(float v) { return 10.0 * safe_tanh(v / 10.0); }

float max3(vec3 v) { return max(v.x, max(v.y, v.z)); }
vec3 vabs(vec3 v) { return vec3(abs(v.x), abs(v.y), abs(v.z)); }
vec3 vmin(vec3 a, vec3 b) { return vec3(min(a.x, b.x), min(a.y, b.y), min(a.z, b.z)); }
vec3 vmax(vec3 a, vec3 b) { return vec3(max(a.x, b.x), max(a.y, b.y), max(a.z, b.z)); }
float len2(vec3 v) { return dot(v, v); }

// ---------------------------------------------------------------- geometry
// Closest point on triangle; returns barycentric weights (u, v, w) of a, b, c in `bary`.
vec3 triangle_closest_point(vec3 a, vec3 b, vec3 c, vec3 p, out vec3 bary) {
	vec3 ab = b - a;
	vec3 ac = c - a;
	vec3 n = cross(ab, ac);
	float area_sq = dot(n, n);
	if (area_sq > 0.0) {
		float v = dot(cross(p - a, ac), n) / area_sq;
		float w = dot(cross(ab, p - a), n) / area_sq;
		float u = 1.0 - v - w;
		if (min(u, min(v, w)) >= 0.0) {
			bary = vec3(u, v, w);
			return a + v * ab + w * ac;
		}
	}
	vec3 closest = a;
	bary = vec3(1.0, 0.0, 0.0);
	float best = len2(p - a);
	for (int i = 0; i < 3; i++) {
		vec3 vi = i == 0 ? a : (i == 1 ? b : c);
		vec3 vj = i == 0 ? b : (i == 1 ? c : a);
		vec3 e = vj - vi;
		float l2 = dot(e, e);
		if (l2 > 0.0) {
			float t = clamp(dot(p - vi, e) / l2, 0.0, 1.0);
			vec3 q = vi + t * e;
			float d = len2(p - q);
			if (d < best) {
				best = d;
				closest = q;
				bary = vec3(0.0);
				if (i == 0) {
					bary = vec3(1.0 - t, t, 0.0);
				} else if (i == 1) {
					bary = vec3(0.0, 1.0 - t, t);
				} else {
					bary = vec3(t, 0.0, 1.0 - t);
				}
			}
		}
	}
	return closest;
}

// warp.closest_point_edge_edge: parameters (s, t) of the closest points.
void closest_edge_edge(vec3 p1, vec3 q1, vec3 p2, vec3 q2, float eps, out float s, out float t) {
	vec3 d1 = q1 - p1;
	vec3 d2 = q2 - p2;
	vec3 r = p1 - p2;
	float a = dot(d1, d1);
	float e = dot(d2, d2);
	float f = dot(d2, r);
	s = 0.0;
	t = 0.0;
	if (a <= eps && e <= eps) {
		return;
	}
	if (a <= eps) {
		t = clamp(f / e, 0.0, 1.0);
		return;
	}
	float c = dot(d1, r);
	if (e <= eps) {
		s = clamp(-c / a, 0.0, 1.0);
		return;
	}
	float b = dot(d1, d2);
	float denom = a * e - b * b;
	s = denom != 0.0 ? clamp((b * f - c * e) / denom, 0.0, 1.0) : 0.0;
	t = (b * s + f) / e;
	if (t < 0.0) {
		t = 0.0;
		s = clamp(-c / a, 0.0, 1.0);
	} else if (t > 1.0) {
		t = 1.0;
		s = clamp((b - c) / a, 0.0, 1.0);
	}
}

float separation_eps(float scale) { return max(1.0e-6, 4.0 * 1.1920929e-7 * scale); }

// ---------------------------------------------------------------- energies
void contact_potential(float distance, float radius, float stiffness, out float load) {
	float pen = max(radius - distance, 0.0);
	load = stiffness * (pen / radius) * pen;
}

vec3 friction_gradient(vec3 relative, vec3 normal, float load, float eps) {
	vec3 tangent = relative - dot(relative, normal) * normal;
	float dist = length(tangent);
	float ratio = min(dist / eps, 1.0);
	float deriv = dist < eps ? load * ratio * (2.0 - ratio) : load;
	if (dist > 0.0) {
		vec3 g = deriv * (tangent / dist);
		return g - dot(g, normal) * normal;
	}
	return vec3(0.0);
}

void stretching_gradient(vec3 a, vec3 b, float dm00, float dm10, float dm01, float dm11, float area,
		out vec3 g1, out vec3 g2) {
	float mu = CF(C_MU);
	float bulk = CF(C_BULK);
	vec3 f0 = a * dm00 + b * dm10;
	vec3 f1 = a * dm01 + b * dm11;
	vec3 cr = cross(f0, f1);
	float det = dot(cr, cr);
	float ratio = sqrt(max(det, 1.0e-20));
	float deriv = det < 1.0e-20 ? CF(C_SLOPE) : (bulk * (ratio - 1.0) - mu) / (2.0 * ratio);
	vec3 p0 = area * (mu * f0 + 2.0 * deriv * cross(f1, cr));
	vec3 p1 = area * (mu * f1 + 2.0 * deriv * cross(cr, f0));
	g1 = p0 * dm00 + p1 * dm01;
	g2 = p0 * dm10 + p1 * dm11;
}

vec3 normal_derivative(vec3 n, float len, vec3 g) { return (g - n * dot(n, g)) / len; }

void bending_gradient(vec3 x0, vec3 x1, vec3 x2, vec3 x3, float weight,
		out vec3 gi, out vec3 gj, out vec3 gk, out vec3 gl) {
	vec3 a = x2 - x0;
	vec3 b = x3 - x0;
	vec3 c = x3 - x1;
	vec3 d = x2 - x1;
	vec3 first = cross(a, b);
	vec3 second = cross(c, d);
	vec3 edge = x3 - x2;
	float al = length(first);
	float bl = length(second);
	float el = length(edge);
	gi = vec3(0.0);
	gj = vec3(0.0);
	gk = vec3(0.0);
	gl = vec3(0.0);
	if (al < 1.0e-6 || bl < 1.0e-6 || el < 1.0e-6) {
		return;
	}
	vec3 n1 = first / al;
	vec3 n2 = second / bl;
	vec3 tangent = edge / el;
	vec3 cr = cross(n1, n2);
	float cosine = dot(n1, n2);
	float sine = dot(tangent, cr);
	float angle = atan(sine, cosine);
	float scale = weight * angle / (cosine * cosine + sine * sine);
	float dc = -sine * scale;
	float ds = cosine * scale;
	vec3 g1 = normal_derivative(n1, al, dc * n2 + ds * cross(n2, tangent));
	vec3 g2 = normal_derivative(n2, bl, dc * n1 + ds * cross(tangent, n1));
	vec3 ge = normal_derivative(tangent, el, ds * cr);
	vec3 ga = cross(b, g1);
	vec3 gb = cross(g1, a);
	vec3 gc = cross(d, g2);
	vec3 gd = cross(g2, c);
	gi = -ga - gb;
	gj = -gc - gd;
	gk = ga + gd - ge;
	gl = gb + gc + ge;
}

// ---------------------------------------------------------------- transforms
// A transform is 12 floats: basis columns x, y, z, then origin.
vec3 xf_apply(uint base, vec3 p) {
	vec3 bx = vec3(F(base), F(base + 1u), F(base + 2u));
	vec3 by = vec3(F(base + 3u), F(base + 4u), F(base + 5u));
	vec3 bz = vec3(F(base + 6u), F(base + 7u), F(base + 8u));
	vec3 o = vec3(F(base + 9u), F(base + 10u), F(base + 11u));
	return bx * p.x + by * p.y + bz * p.z + o;
}

vec3 xf_basis(uint base, vec3 p) {
	vec3 bx = vec3(F(base), F(base + 1u), F(base + 2u));
	vec3 by = vec3(F(base + 3u), F(base + 4u), F(base + 5u));
	vec3 bz = vec3(F(base + 6u), F(base + 7u), F(base + 8u));
	return bx * p.x + by * p.y + bz * p.z;
}

// Inverse of a rigid transform (orthonormal basis).
vec3 xf_rigid_inverse(uint base, vec3 p) {
	vec3 bx = vec3(F(base), F(base + 1u), F(base + 2u));
	vec3 by = vec3(F(base + 3u), F(base + 4u), F(base + 5u));
	vec3 bz = vec3(F(base + 6u), F(base + 7u), F(base + 8u));
	vec3 r = p - vec3(F(base + 9u), F(base + 10u), F(base + 11u));
	return vec3(dot(bx, r), dot(by, r), dot(bz, r));
}

// Closest surface point and outward normal of a collider in its local frame.
// type 0 plane (local +Y up), 1 sphere, 2 capsule (axis Y), 3 box.
vec3 collider_local_closest(uint type, vec3 p, vec3 params, vec3 extents, out vec3 normal) {
	if (type == 0u) {
		normal = vec3(0.0, 1.0, 0.0);
		return vec3(p.x, 0.0, p.z);
	}
	if (type == 1u || type == 2u) {
		float radius = params.x;
		vec3 center = vec3(0.0);
		if (type == 2u) {
			center = vec3(0.0, clamp(p.y, -params.y, params.y), 0.0);
		}
		vec3 r = p - center;
		float l = length(r);
		normal = l > 1.0e-12 ? r / l : vec3(0.0, 1.0, 0.0);
		return center + normal * radius;
	}
	// Box: outside -> clamp; inside -> push to the nearest face.
	vec3 q = vec3(clamp(p.x, -extents.x, extents.x), clamp(p.y, -extents.y, extents.y), clamp(p.z, -extents.z, extents.z));
	vec3 r = p - q;
	float l = length(r);
	if (l > 1.0e-12) {
		normal = r / l;
		return q;
	}
	vec3 d = extents - vabs(p);
	normal = vec3(0.0);
	if (d.x <= d.y && d.x <= d.z) {
		normal.x = p.x < 0.0 ? -1.0 : 1.0;
		q.x = normal.x * extents.x;
	} else if (d.y <= d.z) {
		normal.y = p.y < 0.0 ? -1.0 : 1.0;
		q.y = normal.y * extents.y;
	} else {
		normal.z = p.z < 0.0 ? -1.0 : 1.0;
		q.z = normal.z * extents.z;
	}
	return q;
}

// ---------------------------------------------------------------- topology / hashing
bool in_ring(uint v, uint u) {
	if (u == v) {
		return true;
	}
	uint end = U(O(O_NBRPTR) + v + 1u);
	for (uint k = U(O(O_NBRPTR) + v); k < end; k++) {
		if (U(O(O_NBRIDX) + k) == u) {
			return true;
		}
	}
	return false;
}

uint face_vertex(uint f, uint c) { return U(O(O_FACES) + 3u * f + c); }
uint edge_vertex(uint e, uint c) { return U(O(O_EDGES) + 2u * e + c); }

ivec3 cell_of(vec3 p, float cell) { return ivec3(int(floor(p.x / cell)), int(floor(p.y / cell)), int(floor(p.z / cell))); }

uint cell_hash(ivec3 c) {
	uint h = (uint(c.x) * 73856093u) ^ (uint(c.y) * 19349663u) ^ (uint(c.z) * 83492791u);
	return h & (CU(C_HSIZE) - 1u);
}

float hash_cell_size() { return CF(C_QR) + 2.0 * F(S_MAXRAD) + 1.0e-6; }

// ---------------------------------------------------------------- DAT separators
// Certifies `axis` as a separating direction between point sets; returns gap (>0 when valid).
bool certify(vec3 raw_n, vec3 p0, vec3 p1, uint pos_n, vec3 q0, vec3 q1, vec3 q2, uint neg_n,
		out vec3 n, out vec3 support, out float gap) {
	float length_n = length(raw_n);
	n = vec3(0.0);
	support = q0;
	gap = 0.0;
	if (length_n <= 1.0e-9) {
		return false;
	}
	n = raw_n / length_n;
	vec3 origin = q0;
	float pos_min = dot(n, p0 - origin);
	if (pos_n > 1u) {
		pos_min = min(pos_min, dot(n, p1 - origin));
	}
	float neg_max = 0.0;
	float pr = dot(n, q1 - origin);
	if (pr > neg_max) {
		neg_max = pr;
		support = q1;
	}
	if (neg_n > 2u) {
		pr = dot(n, q2 - origin);
		if (pr > neg_max) {
			neg_max = pr;
			support = q2;
		}
	}
	gap = pos_min - neg_max;
	return gap > 0.0;
}

bool certify_unoriented(vec3 axis, vec3 p0, vec3 p1, uint pos_n, vec3 q0, vec3 q1, vec3 q2, uint neg_n,
		out vec3 n, out vec3 support, out float gap) {
	if (certify(axis, p0, p1, pos_n, q0, q1, q2, neg_n, n, support, gap)) {
		return true;
	}
	return certify(-axis, p0, p1, pos_n, q0, q1, q2, neg_n, n, support, gap);
}

vec3 feature_cross(vec3 u, vec3 v) {
	float u2 = dot(u, u);
	float v2 = dot(v, v);
	if (u2 <= 1.0e-18 || v2 <= 1.0e-18) {
		return vec3(0.0);
	}
	vec3 c = cross(u, v);
	float c2 = dot(c, c);
	if (c2 <= 1.0e-8 * u2 * v2) {
		return vec3(0.0);
	}
	return c / sqrt(c2);
}

vec3 closest_on_segment(vec3 p, vec3 a, vec3 b) {
	vec3 d = b - a;
	float d2 = dot(d, d);
	if (d2 <= 1.0e-18) {
		return a;
	}
	if (len2(p - a) <= len2(p - b)) {
		return a + clamp(dot(p - a, d) / d2, 0.0, 1.0) * d;
	}
	return b - clamp(dot(p - b, -d) / d2, 0.0, 1.0) * d;
}

void vt_separator(vec3 v, vec3 a, vec3 b, vec3 c, float eps, out vec3 best_n, out vec3 best_support, out float best_gap) {
	vec3 bary;
	vec3 closest = triangle_closest_point(a, b, c, v, bary);
	vec3 n;
	vec3 support;
	float gap;
	bool valid = certify_unoriented(v - closest, v, v, 1u, a, b, c, 3u, n, support, gap);
	best_n = n;
	best_support = support;
	best_gap = gap;
	if (valid && gap >= 2.0 * eps) {
		return;
	}
	if (!valid) {
		best_n = vec3(0.0);
		best_support = a;
		best_gap = 0.0;
	}
	vec3 face_n = feature_cross(b - a, c - a);
	for (int i = 0; i < 4; i++) {
		vec3 axis = face_n;
		if (i == 1) {
			axis = cross(face_n, b - a);
		} else if (i == 2) {
			axis = cross(face_n, c - a);
		} else if (i == 3) {
			axis = cross(face_n, c - b);
		}
		if (certify_unoriented(axis, v, v, 1u, a, b, c, 3u, n, support, gap) && gap > best_gap) {
			best_n = n;
			best_support = support;
			best_gap = gap;
		}
	}
}

void ee_separator(vec3 a0, vec3 a1, vec3 b0, vec3 b1, float eps, out vec3 best_n, out vec3 best_support, out float best_gap) {
	vec3 da = a1 - a0;
	vec3 db = b1 - b0;
	float s;
	float t;
	closest_edge_edge(a0, a1, b0, b1, 1.0e-18, s, t);
	vec3 axis0 = a0 + s * da - b0 - t * db;
	vec3 n;
	vec3 support;
	float gap;
	bool valid = certify_unoriented(axis0, a0, a1, 2u, b0, b1, b1, 2u, n, support, gap);
	best_n = n;
	best_support = support;
	best_gap = gap;
	if (valid && gap >= 2.0 * eps) {
		return;
	}
	if (!valid) {
		best_gap = 0.0;
	}
	float da2 = dot(da, da);
	float db2 = dot(db, db);
	for (int i = 1; i < 8; i++) {
		vec3 axis = feature_cross(db, da);
		if (i == 2) {
			axis = a0 - closest_on_segment(a0, b0, b1);
		} else if (i == 3) {
			axis = a1 - closest_on_segment(a1, b0, b1);
		} else if (i == 4) {
			axis = closest_on_segment(b0, a0, a1) - b0;
		} else if (i == 5) {
			axis = closest_on_segment(b1, a0, a1) - b1;
		} else if (i == 6) {
			axis = da2 > 1.0e-18 ? axis0 - dot(axis0, da) / da2 * da : vec3(0.0);
		} else if (i == 7) {
			axis = db2 > 1.0e-18 ? axis0 - dot(axis0, db) / db2 * db : vec3(0.0);
		}
		if (certify_unoriented(axis, a0, a1, 2u, b0, b1, b1, 2u, n, support, gap) && gap > best_gap) {
			best_n = n;
			best_support = support;
			best_gap = gap;
		}
	}
}

vec3 division_plane(vec3 n, vec3 support, float gap, float pos_approach, float neg_approach, float eps) {
	float ratio = 0.5;
	if (gap >= 2.0 * eps) {
		float total = pos_approach + neg_approach;
		if (total > 0.0) {
			ratio = neg_approach / total;
		}
		float lo = max(0.05, eps / gap);
		ratio = clamp(ratio, lo, 1.0 - lo);
	}
	return support + (ratio * gap) * n;
}

void clip_vertex(uint vid, vec3 pos, vec3 delta, vec3 n, vec3 plane, float eps) {
	float s0 = dot(n, pos - plane) - eps;
	float s1 = s0 + dot(n, delta);
	float t = 1.0;
	if (s0 < 0.0) {
		t = s1 >= s0 ? 1.0 : 0.0;
	} else if (s1 < 0.0) {
		t = clamp(s0 / (s0 - s1) * CF(C_GAMMA), 0.0, 1.0);
	}
	if (t < 1.0) {
		atomicMin(D[O(O_FRAC) + vid], floatBitsToUint(t));
	}
}

float pair_eps(vec3 a, vec3 b, vec3 c, vec3 d) {
	float m = max(max3(vabs(a)), max(max3(vabs(b)), max(max3(vabs(c)), max3(vabs(d)))));
	return separation_eps(max(1.0, m));
}

// ---------------------------------------------------------------- shared reduction
#if defined(K_SUMSQ) || defined(K_BLOCK)
shared float red[64];
float reduce_sum(float v) {
	red[LID] = v;
	barrier();
	for (uint s = 32u; s > 0u; s >>= 1u) {
		if (LID < s) {
			red[LID] += red[LID + s];
		}
		barrier();
	}
	float r = red[0];
	barrier();
	return r;
}
#endif

// ================================================================= kernels

#ifdef K_PREDICT
// Per vertex: inertial prediction, adaptive initial target, pins, body contact planes.
void main() {
	uint i = GID;
	if (i >= pc.count) {
		return;
	}
	float dt = CF(C_DT);
	vec3 x = L3(O_X, i);
	vec3 v = L3(O_V, i);
	vec3 pv = L3(O_PV, i);
	vec3 inert = x + (dt * CF(C_DAMP)) * v;
	vec3 target = inert;
	float gstep = CF(C_GRAV) * dt * dt;
	if (gstep != 0.0) {
		target.y -= clamp((pv.y - v.y) * dt, 0.0, gstep);
	}
	if (is_pinned(i)) {
		vec3 pin = xf_apply(O(O_PINX) + 12u * (pc.substep + 1u), L3(O_RESTL, i));
		inert = pin;
		target = pin;
	}
	S3(O_INERT, i, inert);
	S3(O_TARGET, i, target);
	S3(O_CAND, i, CU(C_SELF) != 0u ? x : target);

	uint ncol = CU(C_NCOL);
	for (uint c = 0u; c < ncol; c++) {
		uint base = O(O_COL) + c * COL_STRIDE;
		uint type = U(base);
		vec3 params = vec3(F(base + 1u), F(base + 2u), F(base + 3u));
		vec3 extents = vec3(F(base + 4u), F(base + 5u), F(base + 6u));
		uint cur = base + 8u + 12u * pc.substep;
		uint nxt = cur + 12u;
		vec3 local_p = xf_rigid_inverse(nxt, x);
		vec3 local_n;
		vec3 q = collider_local_closest(type, local_p, params, extents, local_n);
		vec3 point_next = xf_apply(nxt, q);
		vec3 point_cur = xf_apply(cur, q);
		uint slot = i * MAX_COLLIDERS + c;
		S3(O_BPT, slot, point_next);
		S3(O_BMOT, slot, point_next - point_cur);
		S3(O_BN, slot, normalize(xf_basis(nxt, local_n)));
	}
}
#endif

#ifdef K_PREP_CTRL
// Single invocation: bookkeeping between the bounded projection rounds of `prepare`.
void main() {
	if (GID >= pc.count) {
		return;
	}
	if (pc.round_ == 0u) {
		D[S_PREPDONE] = 0u;
	} else if (D[S_REFRESH] == 0u) {
		D[S_PREPDONE] = 1u;
	}
	D[S_REFRESH] = 0u;
}
#endif

#ifdef K_PREP_DISP
void main() {
	uint i = GID;
	if (i >= pc.count || D[S_PREPDONE] != 0u) {
		return;
	}
	S3(O_DISP, i, L3(O_TARGET, i) - L3(O_CAND, i));
	SF(O(O_FRAC) + i, 1.0);
}
#endif

#ifdef K_DAT
// Divide and Truncate: per contact pair, clip each vertex's step at a separating plane.
void main() {
	uint gid = GID;
	if (gid >= pc.count || (pc.mode == 0u && D[S_PREPDONE] != 0u)) {
		return;
	}
	if (gid < CU(C_N)) {
		uint v = gid;
		uint cnt = min(U(O(O_VTCNT) + v), CU(C_CAPVT));
		for (uint k = 0u; k < cnt; k++) {
			uint f = U(O(O_VTLIST) + v * CU(C_CAPVT) + k);
			uint t0 = face_vertex(f, 0u);
			uint t1 = face_vertex(f, 1u);
			uint t2 = face_vertex(f, 2u);
			vec3 dv = L3(O_DISP, v);
			vec3 d0 = L3(O_DISP, t0);
			vec3 d1 = L3(O_DISP, t1);
			vec3 d2 = L3(O_DISP, t2);
			if (len2(dv) == 0.0 && len2(d0) == 0.0 && len2(d1) == 0.0 && len2(d2) == 0.0) {
				continue;
			}
			vec3 pv = L3(O_CAND, v);
			vec3 p0 = L3(O_CAND, t0);
			vec3 p1 = L3(O_CAND, t1);
			vec3 p2 = L3(O_CAND, t2);
			float eps = pair_eps(pv, p0, p1, p2);
			vec3 n;
			vec3 support;
			float gap;
			vt_separator(pv, p0, p1, p2, eps, n, support, gap);
			if (gap <= 0.0) {
				continue;
			}
			float v_app = max(-dot(n, dv), 0.0);
			float t_app = max(max(dot(n, d0), dot(n, d1)), max(dot(n, d2), 0.0));
			vec3 plane = division_plane(n, support, gap, v_app, t_app, eps);
			clip_vertex(v, pv, dv, n, plane, eps);
			clip_vertex(t0, p0, d0, -n, plane, eps);
			clip_vertex(t1, p1, d1, -n, plane, eps);
			clip_vertex(t2, p2, d2, -n, plane, eps);
		}
	}
	if (gid < CU(C_E)) {
		uint ea = gid;
		uint cnt = min(U(O(O_EECNT) + ea), CU(C_CAPEE));
		for (uint k = 0u; k < cnt; k++) {
			uint eb = U(O(O_EELIST) + ea * CU(C_CAPEE) + k);
			uint a0 = edge_vertex(ea, 0u);
			uint a1 = edge_vertex(ea, 1u);
			uint b0 = edge_vertex(eb, 0u);
			uint b1 = edge_vertex(eb, 1u);
			vec3 da0 = L3(O_DISP, a0);
			vec3 da1 = L3(O_DISP, a1);
			vec3 db0 = L3(O_DISP, b0);
			vec3 db1 = L3(O_DISP, b1);
			if (len2(da0) == 0.0 && len2(da1) == 0.0 && len2(db0) == 0.0 && len2(db1) == 0.0) {
				continue;
			}
			vec3 pa0 = L3(O_CAND, a0);
			vec3 pa1 = L3(O_CAND, a1);
			vec3 pb0 = L3(O_CAND, b0);
			vec3 pb1 = L3(O_CAND, b1);
			float eps = pair_eps(pa0, pa1, pb0, pb1);
			vec3 n;
			vec3 support;
			float gap;
			ee_separator(pa0, pa1, pb0, pb1, eps, n, support, gap);
			if (gap <= 0.0) {
				continue;
			}
			float a_app = max(max(-dot(n, da0), -dot(n, da1)), 0.0);
			float b_app = max(max(dot(n, db0), dot(n, db1)), 0.0);
			vec3 plane = division_plane(n, support, gap, a_app, b_app, eps);
			clip_vertex(a0, pa0, da0, n, plane, eps);
			clip_vertex(a1, pa1, da1, n, plane, eps);
			clip_vertex(b0, pb0, db0, -n, plane, eps);
			clip_vertex(b1, pb1, db1, -n, plane, eps);
		}
	}
}
#endif

#ifdef K_APPLY
// Applies the truncated step, keeps every vertex inside the DAT ball around the contact
// snapshot, flags a refresh, and (mode 1) records optimizer history.
void main() {
	uint i = GID;
	if (i >= pc.count || (pc.mode == 0u && D[S_PREPDONE] != 0u)) {
		return;
	}
	vec3 cur = L3(O_CAND, i);
	vec3 dir = L3(O_DISP, i);
	vec3 pos = cur + dir;
	if (CU(C_SELF) != 0u) {
		dir = dir * F(O(O_FRAC) + i);
		vec3 offset = cur - L3(O_REF, i);
		float r = CF(C_DATR);
		float a = dot(dir, dir);
		float b = 2.0 * dot(offset, dir);
		float c = dot(offset, offset) - r * r;
		float budget = 1.0;
		if (length(offset + dir) > r && a > 0.0) {
			float disc = sqrt(max(b * b - 4.0 * a * c, 0.0));
			float root = b >= 0.0 ? -2.0 * c / max(b + disc, 1.0e-30) : (-b + disc) / max(2.0 * a, 1.0e-30);
			budget = clamp(root, 0.0, 1.0);
		}
		pos = cur + dir * budget;
		if (budget < 1.0 || length(pos - L3(O_REF, i)) >= r * (1.0 - 1.0e-6)) {
			atomicMax(D[S_REFRESH], 1u);
		}
	}
	if (pc.mode == 1u) {
		bool pinned = is_pinned(i);
		S3(O_LUPD, i, pos - cur);
		S3(O_LGRAD, i, pinned ? vec3(0.0) : L3(O_GRAD, i));
	}
	S3(O_CAND, i, pos);
}
#endif

#ifdef K_DET_CLEAR
// Contact detection (runs only when S_REFRESH is set): reset hash heads and snapshot.
void main() {
	uint gid = GID;
	if (gid >= pc.count || D[S_REFRESH] == 0u) {
		return;
	}
	if (gid < CU(C_HSIZE)) {
		D[O(O_HEADF) + gid] = NONE;
		D[O(O_HEADE) + gid] = NONE;
	}
	if (gid < CU(C_N)) {
		S3(O_REF, gid, L3(O_CAND, gid));
	}
	if (gid == 0u) {
		D[S_MAXRAD] = 0u;
	}
}
#endif

#ifdef K_DET_RADIUS
void main() {
	uint gid = GID;
	if (gid >= pc.count || D[S_REFRESH] == 0u) {
		return;
	}
	if (gid < CU(C_F)) {
		vec3 a = L3(O_CAND, face_vertex(gid, 0u));
		vec3 b = L3(O_CAND, face_vertex(gid, 1u));
		vec3 c = L3(O_CAND, face_vertex(gid, 2u));
		vec3 center = 0.5 * (vmin(a, vmin(b, c)) + vmax(a, vmax(b, c)));
		float r = sqrt(max(len2(a - center), max(len2(b - center), len2(c - center))));
		atomicMax(D[S_MAXRAD], floatBitsToUint(r));
	}
	if (gid < CU(C_E)) {
		vec3 a = L3(O_CAND, edge_vertex(gid, 0u));
		vec3 b = L3(O_CAND, edge_vertex(gid, 1u));
		atomicMax(D[S_MAXRAD], floatBitsToUint(0.5 * length(b - a)));
	}
}
#endif

#ifdef K_DET_INSERT
void main() {
	uint gid = GID;
	if (gid >= pc.count || D[S_REFRESH] == 0u) {
		return;
	}
	float cell = hash_cell_size();
	if (gid < CU(C_F)) {
		vec3 a = L3(O_CAND, face_vertex(gid, 0u));
		vec3 b = L3(O_CAND, face_vertex(gid, 1u));
		vec3 c = L3(O_CAND, face_vertex(gid, 2u));
		ivec3 cc = cell_of(0.5 * (vmin(a, vmin(b, c)) + vmax(a, vmax(b, c))), cell);
		uint base = O(O_CELLF) + 3u * gid;
		D[base] = uint(cc.x);
		D[base + 1u] = uint(cc.y);
		D[base + 2u] = uint(cc.z);
		D[O(O_NEXTF) + gid] = atomicExchange(D[O(O_HEADF) + cell_hash(cc)], gid);
	}
	if (gid < CU(C_E)) {
		vec3 a = L3(O_CAND, edge_vertex(gid, 0u));
		vec3 b = L3(O_CAND, edge_vertex(gid, 1u));
		ivec3 cc = cell_of(0.5 * (a + b), cell);
		uint base = O(O_CELLE) + 3u * gid;
		D[base] = uint(cc.x);
		D[base + 1u] = uint(cc.y);
		D[base + 2u] = uint(cc.z);
		D[O(O_NEXTE) + gid] = atomicExchange(D[O(O_HEADE) + cell_hash(cc)], gid);
	}
}
#endif

#ifdef K_DET_QUERY
void main() {
	uint gid = GID;
	if (gid >= pc.count || D[S_REFRESH] == 0u) {
		return;
	}
	float cell = hash_cell_size();
	float qr = CF(C_QR);
	if (gid < CU(C_N)) {
		uint v = gid;
		vec3 p = L3(O_CAND, v);
		ivec3 cv = cell_of(p, cell);
		uint cap = CU(C_CAPVT);
		uint cnt = 0u;
		for (int dz = -1; dz <= 1; dz++) {
			for (int dy = -1; dy <= 1; dy++) {
				for (int dx = -1; dx <= 1; dx++) {
					ivec3 cc = ivec3(cv.x + dx, cv.y + dy, cv.z + dz);
					uint f = U(O(O_HEADF) + cell_hash(cc));
					for (int guard = 0; guard < 65536 && f != NONE; guard++) {
						uint cb = O(O_CELLF) + 3u * f;
						if (D[cb] == uint(cc.x) && D[cb + 1u] == uint(cc.y) && D[cb + 2u] == uint(cc.z)) {
							uint t0 = face_vertex(f, 0u);
							uint t1 = face_vertex(f, 1u);
							uint t2 = face_vertex(f, 2u);
							if (!in_ring(v, t0) && !in_ring(v, t1) && !in_ring(v, t2)) {
								vec3 bary;
								vec3 q = triangle_closest_point(L3(O_CAND, t0), L3(O_CAND, t1), L3(O_CAND, t2), p, bary);
								if (length(p - q) < qr) {
									if (cnt < cap) {
										D[O(O_VTLIST) + v * cap + cnt] = f;
									}
									cnt++;
								}
							}
						}
						f = U(O(O_NEXTF) + f);
					}
				}
			}
		}
		if (cnt > cap) {
			atomicMax(D[S_OVFVT], cnt);
		}
		D[O(O_VTCNT) + v] = min(cnt, cap);
	}
	if (gid < CU(C_E)) {
		uint ea = gid;
		uint a0 = edge_vertex(ea, 0u);
		uint a1 = edge_vertex(ea, 1u);
		vec3 pa0 = L3(O_CAND, a0);
		vec3 pa1 = L3(O_CAND, a1);
		ivec3 ce = cell_of(0.5 * (pa0 + pa1), cell);
		uint cap = CU(C_CAPEE);
		uint cnt = 0u;
		float eps = CF(C_EDGEEPS);
		for (int dz = -1; dz <= 1; dz++) {
			for (int dy = -1; dy <= 1; dy++) {
				for (int dx = -1; dx <= 1; dx++) {
					ivec3 cc = ivec3(ce.x + dx, ce.y + dy, ce.z + dz);
					uint eb = U(O(O_HEADE) + cell_hash(cc));
					for (int guard = 0; guard < 65536 && eb != NONE; guard++) {
						uint cb = O(O_CELLE) + 3u * eb;
						if (eb > ea && D[cb] == uint(cc.x) && D[cb + 1u] == uint(cc.y) && D[cb + 2u] == uint(cc.z)) {
							uint b0 = edge_vertex(eb, 0u);
							uint b1 = edge_vertex(eb, 1u);
							if (!in_ring(a0, b0) && !in_ring(a0, b1) && !in_ring(a1, b0) && !in_ring(a1, b1)) {
								vec3 pb0 = L3(O_CAND, b0);
								vec3 pb1 = L3(O_CAND, b1);
								float s;
								float t;
								closest_edge_edge(pa0, pa1, pb0, pb1, eps, s, t);
								vec3 sep = pa0 + s * (pa1 - pa0) - pb0 - t * (pb1 - pb0);
								if (length(sep) < qr) {
									if (cnt < cap) {
										D[O(O_EELIST) + ea * cap + cnt] = eb;
									}
									cnt++;
								}
							}
						}
						eb = U(O(O_NEXTE) + eb);
					}
				}
			}
		}
		if (cnt > cap) {
			atomicMax(D[S_OVFEE], cnt);
		}
		D[O(O_EECNT) + ea] = min(cnt, cap);
	}
}
#endif

#ifdef K_ELASTIC
// Per face stretching and per hinge bending gradients (gathered per vertex in K_GATHER).
void main() {
	uint gid = GID;
	if (gid >= pc.count) {
		return;
	}
	if (gid < CU(C_F)) {
		uint i = face_vertex(gid, 0u);
		uint j = face_vertex(gid, 1u);
		uint k = face_vertex(gid, 2u);
		vec3 xi = L3(O_CAND, i);
		uint dm = O(O_DM) + 4u * gid;
		vec3 g1;
		vec3 g2;
		stretching_gradient(L3(O_CAND, j) - xi, L3(O_CAND, k) - xi, F(dm), F(dm + 1u), F(dm + 2u), F(dm + 3u),
				F(O(O_AREA) + gid), g1, g2);
		S3(O_FG, 3u * gid, -g1 - g2);
		S3(O_FG, 3u * gid + 1u, g1);
		S3(O_FG, 3u * gid + 2u, g2);
	}
	if (gid < CU(C_H)) {
		uint hb = O(O_HINGES) + 4u * gid;
		vec3 gi;
		vec3 gj;
		vec3 gk;
		vec3 gl;
		bending_gradient(L3(O_CAND, U(hb)), L3(O_CAND, U(hb + 1u)), L3(O_CAND, U(hb + 2u)), L3(O_CAND, U(hb + 3u)),
				F(O(O_HW) + gid), gi, gj, gk, gl);
		S3(O_HG, 4u * gid, gi);
		S3(O_HG, 4u * gid + 1u, gj);
		S3(O_HG, 4u * gid + 2u, gk);
		S3(O_HG, 4u * gid + 3u, gl);
	}
}
#endif

#ifdef K_GATHER
// Per vertex: inertia, gravity, body contact and friction, plus gathered elastic terms.
void main() {
	uint i = GID;
	if (i >= pc.count) {
		return;
	}
	if (i == 0u) {
		D[S_SUMSQ] = 0u;
		D[S_REFRESH] = 0u;
	}
	float dt = CF(C_DT);
	float m = F(O(O_MASS) + i);
	vec3 x = L3(O_CAND, i);
	vec3 g = m * (x - L3(O_INERT, i)) / (dt * dt);
	g.y += CF(C_GRAV) * m;
	uint ncol = CU(C_NCOL);
	if (ncol > 0u) {
		vec3 current = L3(O_X, i);
		float radius = CF(C_BODYR);
		float stiffness = CF(C_BODYK);
		for (uint c = 0u; c < ncol; c++) {
			uint slot = i * MAX_COLLIDERS + c;
			vec3 n = L3(O_BN, slot);
			float load;
			contact_potential(dot(x - L3(O_BPT, slot), n), radius, stiffness, load);
			if (load > 0.0) {
				g -= load * n;
				g += friction_gradient(x - current - L3(O_BMOT, slot), n, CF(C_FRIC) * load, CF(C_FEPS));
			}
		}
	}
	uint end = U(O(O_VFPTR) + i + 1u);
	for (uint k = U(O(O_VFPTR) + i); k < end; k++) {
		g += L3(O_FG, U(O(O_VFIDX) + k));
	}
	end = U(O(O_VHPTR) + i + 1u);
	for (uint k = U(O(O_VHPTR) + i); k < end; k++) {
		g += L3(O_HG, U(O(O_VHIDX) + k));
	}
	S3(O_GRAD, i, g);
}
#endif

#ifdef K_CONTACT
// Cloth self-contact penalty and friction on the snapshot's pairs (scattered with atomics).
void scatter_contact(uint i0, uint i1, uint i2, uint i3, vec4 w, vec3 sep) {
	float dist = length(sep);
	float radius = CF(C_CLOTHR);
	if (!(dist < radius)) {
		return;
	}
	float load;
	contact_potential(dist, radius, CF(C_CLOTHK), load);
	vec3 n = vec3(0.0);
	if (dist > 0.0) {
		n = sep / dist;
	} else {
		load = 0.0;
	}
	vec3 rel = w.x * (L3(O_CAND, i0) - L3(O_X, i0)) + w.y * (L3(O_CAND, i1) - L3(O_X, i1))
			+ w.z * (L3(O_CAND, i2) - L3(O_X, i2)) + w.w * (L3(O_CAND, i3) - L3(O_X, i3));
	vec3 force = -load * n + friction_gradient(rel, n, CF(C_CFRIC) * load, CF(C_FEPS));
	atomic_add3(O_GRAD, i0, w.x * force);
	atomic_add3(O_GRAD, i1, w.y * force);
	atomic_add3(O_GRAD, i2, w.z * force);
	atomic_add3(O_GRAD, i3, w.w * force);
}

void main() {
	uint gid = GID;
	if (gid >= pc.count || CF(C_CLOTHK) == 0.0) {
		return;
	}
	if (gid < CU(C_N)) {
		uint v = gid;
		uint cnt = min(U(O(O_VTCNT) + v), CU(C_CAPVT));
		vec3 p = L3(O_CAND, v);
		for (uint k = 0u; k < cnt; k++) {
			uint f = U(O(O_VTLIST) + v * CU(C_CAPVT) + k);
			uint t0 = face_vertex(f, 0u);
			uint t1 = face_vertex(f, 1u);
			uint t2 = face_vertex(f, 2u);
			vec3 bary;
			vec3 q = triangle_closest_point(L3(O_CAND, t0), L3(O_CAND, t1), L3(O_CAND, t2), p, bary);
			scatter_contact(v, t0, t1, t2, vec4(1.0, -bary.x, -bary.y, -bary.z), p - q);
		}
	}
	if (gid < CU(C_E)) {
		uint ea = gid;
		uint cnt = min(U(O(O_EECNT) + ea), CU(C_CAPEE));
		uint a0 = edge_vertex(ea, 0u);
		uint a1 = edge_vertex(ea, 1u);
		vec3 pa0 = L3(O_CAND, a0);
		vec3 pa1 = L3(O_CAND, a1);
		for (uint k = 0u; k < cnt; k++) {
			uint eb = U(O(O_EELIST) + ea * CU(C_CAPEE) + k);
			uint b0 = edge_vertex(eb, 0u);
			uint b1 = edge_vertex(eb, 1u);
			vec3 pb0 = L3(O_CAND, b0);
			vec3 pb1 = L3(O_CAND, b1);
			float s;
			float t;
			closest_edge_edge(pa0, pa1, pb0, pb1, CF(C_EDGEEPS), s, t);
			vec3 sep = pa0 + s * (pa1 - pa0) - pb0 - t * (pb1 - pb0);
			scatter_contact(a0, a1, b0, b1, vec4(1.0 - s, s, t - 1.0, -t), sep);
		}
	}
}
#endif

#ifdef K_SUMSQ
// Sum of squared free-vertex gradients (for the network's gradient RMS normalization).
void main() {
	uint i = GID;
	float v = 0.0;
	if (i < pc.count && !is_pinned(i)) {
		vec3 g = L3(O_GRAD, i);
		v = dot(g, g);
	}
	float total = reduce_sum(v);
	if (LID == 0u) {
		atomic_add_float(S_SUMSQ, total);
	}
}
#endif

#ifdef K_ENCODE
// Per vertex: 9 input features -> input encoder; stores h and LayerNorm1(h).
void layer_norm(inout float x[96], uint w, uint b) {
	float mean = 0.0;
	for (uint c = 0u; c < WIDTH; c++) {
		mean += x[c];
	}
	mean /= float(WIDTH);
	float var = 0.0;
	for (uint c = 0u; c < WIDTH; c++) {
		float d = x[c] - mean;
		var += d * d;
	}
	float inv = 1.0 / sqrt(var / float(WIDTH) + 1.0e-5);
	for (uint c = 0u; c < WIDTH; c++) {
		x[c] = (x[c] - mean) * inv * WT(w + c) + WT(b + c);
	}
}

void main() {
	uint i = GID;
	if (i >= pc.count) {
		return;
	}
	float tiny = 1.17549435e-38;
	float rms = max(sqrt(max(F(S_SUMSQ) / max(float(CU(C_FREECOUNT)) * 3.0, 1.0), tiny)), tiny);
	bool pinned = is_pinned(i);
	vec3 g = pinned ? vec3(0.0) : L3(O_GRAD, i);
	vec3 lg = pinned ? vec3(0.0) : L3(O_LGRAD, i);
	vec3 lu = pinned ? vec3(0.0) : L3(O_LUPD, i);
	float feat[9];
	feat[0] = soft_clip(g.x / rms);
	feat[1] = soft_clip(g.y / rms);
	feat[2] = soft_clip(g.z / rms);
	feat[3] = soft_clip(lg.x / rms);
	feat[4] = soft_clip(lg.y / rms);
	feat[5] = soft_clip(lg.z / rms);
	feat[6] = soft_clip(lu.x / max(exp(F(S_LS)), tiny));
	feat[7] = soft_clip(lu.y / max(exp(F(S_LS + 1u)), tiny));
	feat[8] = soft_clip(lu.z / max(exp(F(S_LS + 2u)), tiny));
	float a[96];
	for (uint o = 0u; o < WIDTH; o++) {
		float s = WT(B_E0 + o);
		for (uint k = 0u; k < 9u; k++) {
			s += WT(W_E0 + o * 9u + k) * feat[k];
		}
		a[o] = silu(s);
	}
	float h[96];
	for (uint o = 0u; o < WIDTH; o++) {
		float s = WT(B_E1 + o);
		uint row = W_E1 + o * WIDTH;
		for (uint k = 0u; k < WIDTH; k++) {
			s += WT(row + k) * a[k];
		}
		h[o] = s;
	}
	uint base = i * WIDTH;
	for (uint c = 0u; c < WIDTH; c++) {
		SF(O(O_HH) + base + c, h[c]);
	}
	layer_norm(h, N1_W, N1_B);
	for (uint c = 0u; c < WIDTH; c++) {
		SF(O(O_HA) + base + c, h[c]);
	}
}
#endif

#ifdef K_BLOCK
// Per vertex: mean-aggregation graph block, output norm, direction head, pooled features.
void layer_norm(inout float x[96], uint w, uint b) {
	float mean = 0.0;
	for (uint c = 0u; c < WIDTH; c++) {
		mean += x[c];
	}
	mean /= float(WIDTH);
	float var = 0.0;
	for (uint c = 0u; c < WIDTH; c++) {
		float d = x[c] - mean;
		var += d * d;
	}
	float inv = 1.0 / sqrt(var / float(WIDTH) + 1.0e-5);
	for (uint c = 0u; c < WIDTH; c++) {
		x[c] = (x[c] - mean) * inv * WT(w + c) + WT(b + c);
	}
}

void main() {
	uint i = GID;
	bool live = i < pc.count;
	float h[96];
	float t[96];
	float o[96];
	if (live) {
		for (uint c = 0u; c < WIDTH; c++) {
			t[c] = 0.0;
		}
		uint start = U(O(O_NBRPTR) + i);
		uint end = U(O(O_NBRPTR) + i + 1u);
		for (uint k = start; k < end; k++) {
			uint src = O(O_HA) + U(O(O_NBRIDX) + k) * WIDTH;
			for (uint c = 0u; c < WIDTH; c++) {
				t[c] += F(src + c);
			}
		}
		float inv_count = 1.0 / float(max(end - start, 1u));
		for (uint c = 0u; c < WIDTH; c++) {
			t[c] *= inv_count;
		}
		uint hb = O(O_HH) + i * WIDTH;
		for (uint r = 0u; r < WIDTH; r++) {
			float s = WT(B_P + r);
			uint row = W_P + r * WIDTH;
			for (uint k = 0u; k < WIDTH; k++) {
				s += WT(row + k) * t[k];
			}
			h[r] = F(hb + r) + s;
		}
		for (uint c = 0u; c < WIDTH; c++) {
			t[c] = h[c];
			o[c] = WT(B_M1 + c);
		}
		layer_norm(t, N2_W, N2_B);
		for (uint j = 0u; j < HIDDEN; j++) {
			float s = WT(B_M0 + j);
			uint row = W_M0 + j * WIDTH;
			for (uint k = 0u; k < WIDTH; k++) {
				s += WT(row + k) * t[k];
			}
			float gj = gelu(s);
			uint col = W_M1T + j * WIDTH;
			for (uint c = 0u; c < WIDTH; c++) {
				o[c] += WT(col + c) * gj;
			}
		}
		for (uint c = 0u; c < WIDTH; c++) {
			h[c] += o[c];
		}
		layer_norm(h, NO_W, NO_B);
		for (uint r = 0u; r < WIDTH; r++) {
			float s = WT(B_D0 + r);
			uint row = W_D0 + r * WIDTH;
			for (uint k = 0u; k < WIDTH; k++) {
				s += WT(row + k) * h[k];
			}
			t[r] = silu(s);
		}
		vec3 dir = vec3(0.0);
		for (uint a = 0u; a < 3u; a++) {
			float s = WT(B_D1 + a);
			uint row = W_D1 + a * WIDTH;
			for (uint k = 0u; k < WIDTH; k++) {
				s += WT(row + k) * t[k];
			}
			if (a == 0u) {
				dir.x = safe_tanh(s);
			} else if (a == 1u) {
				dir.y = safe_tanh(s);
			} else {
				dir.z = safe_tanh(s);
			}
		}
		S3(O_DIR, i, dir);
	}
	for (uint c = 0u; c < WIDTH; c++) {
		float total = reduce_sum(live ? h[c] : 0.0);
		if (LID == 0u) {
			SF(O(O_POOLP) + WID * WIDTH + c, total);
		}
	}
}
#endif

#ifdef K_SCALE
// One workgroup: pooled features -> scale head -> new log step scale (global, per axis).
shared float pooled[96];
shared float z1[96];

void main() {
	uint t = LID;
	uint groups = CU(C_GROUPS);
	float inv_n = 1.0 / float(CU(C_N));
	for (uint c = t; c < WIDTH; c += 64u) {
		float s = 0.0;
		for (uint g = 0u; g < groups; g++) {
			s += F(O(O_POOLP) + g * WIDTH + c);
		}
		pooled[c] = s * inv_n;
	}
	barrier();
	for (uint j = t; j < WIDTH; j += 64u) {
		float s = WT(B_S0 + j);
		uint row = W_S0 + j * WIDTH;
		for (uint k = 0u; k < WIDTH; k++) {
			s += WT(row + k) * pooled[k];
		}
		z1[j] = silu(s);
	}
	barrier();
	if (t < 3u && t < pc.count) {
		float s = WT(B_S1 + t);
		uint row = W_S1 + t * WIDTH;
		for (uint k = 0u; k < WIDTH; k++) {
			s += WT(row + k) * z1[k];
		}
		float controller = 2.0 * safe_tanh(s * 0.5) - 1.0;
		float ls = max(F(S_LS + t) + controller, -20.0);
		SF(S_SCALE + t, exp(ls));
		SF(S_LS + t, CU(C_SELF) != 0u ? min(ls, CF(C_MAXLS)) : ls);
	}
}
#endif

#ifdef K_PROPOSE
void main() {
	uint i = GID;
	if (i >= pc.count) {
		return;
	}
	vec3 cur = L3(O_CAND, i);
	vec3 scale = vec3(F(S_SCALE), F(S_SCALE + 1u), F(S_SCALE + 2u));
	vec3 dir = L3(O_DIR, i);
	vec3 proposal = cur + vec3(scale.x * dir.x, scale.y * dir.y, scale.z * dir.z);
	if (is_pinned(i)) {
		proposal = L3(O_INERT, i);
	}
	S3(O_DISP, i, proposal - cur);
	SF(O(O_FRAC) + i, 1.0);
}
#endif

#ifdef K_FINISH
void main() {
	uint i = GID;
	if (i >= pc.count) {
		return;
	}
	vec3 x = L3(O_X, i);
	vec3 c = L3(O_CAND, i);
	S3(O_PV, i, L3(O_V, i));
	S3(O_V, i, (c - x) / CF(C_DT));
	S3(O_X, i, c);
}
#endif

#ifdef K_FNORMAL
void main() {
	uint f = GID;
	if (f >= pc.count) {
		return;
	}
	if (f == 0u) {
		for (uint k = 0u; k < 3u; k++) {
			D[S_BOUNDS + k] = 0xffffffffu;
			D[S_BOUNDS + 3u + k] = 0u;
		}
	}
	vec3 a = L3(O_X, face_vertex(f, 0u));
	vec3 b = L3(O_X, face_vertex(f, 1u));
	vec3 c = L3(O_X, face_vertex(f, 2u));
	S3(O_FN, f, CF(C_NSIGN) * cross(b - a, c - a));
}
#endif

#ifdef K_OUTPUT
// Per render vertex: local position + octahedral normal in Godot's vertex stream layout.
void main() {
	uint r = GID;
	if (r >= pc.count) {
		return;
	}
	uint s = U(O(O_RMAP) + r);
	vec3 n = vec3(0.0);
	uint end = U(O(O_VFPTR) + s + 1u);
	for (uint k = U(O(O_VFPTR) + s); k < end; k++) {
		n += L3(O_FN, U(O(O_VFIDX) + k) / 3u);
	}
	vec3 local_n = vec3(dot(vec3(CF(C_NODEXF), CF(C_NODEXF + 1u), CF(C_NODEXF + 2u)), n),
			dot(vec3(CF(C_NODEXF + 3u), CF(C_NODEXF + 4u), CF(C_NODEXF + 5u)), n),
			dot(vec3(CF(C_NODEXF + 6u), CF(C_NODEXF + 7u), CF(C_NODEXF + 8u)), n));
	float l1 = abs(local_n.x) + abs(local_n.y) + abs(local_n.z);
	local_n = l1 > 0.0 ? local_n / l1 : vec3(0.0, 1.0, 0.0);
	float ox = local_n.x;
	float oy = local_n.y;
	if (local_n.z < 0.0) {
		ox = (1.0 - abs(local_n.y)) * (local_n.x >= 0.0 ? 1.0 : -1.0);
		oy = (1.0 - abs(local_n.x)) * (local_n.y >= 0.0 ? 1.0 : -1.0);
	}
	uint ux = uint(clamp((ox * 0.5 + 0.5) * 65535.0, 0.0, 65535.0));
	uint uy = uint(clamp((oy * 0.5 + 0.5) * 65535.0, 0.0, 65535.0));
	vec3 p = xf_apply(C_NODEINV, L3(O_X, s));
	uint pos = O(O_OUT) + CU(C_POSOFF) + r * CU(C_STRIDE);
	SF(pos, p.x);
	SF(pos + 1u, p.y);
	SF(pos + 2u, p.z);
	D[O(O_OUT) + CU(C_NOFF) + r * CU(C_NTSTRIDE)] = ux | (uy << 16u);
	atomicMin(D[S_BOUNDS], ordered(p.x));
	atomicMin(D[S_BOUNDS + 1u], ordered(p.y));
	atomicMin(D[S_BOUNDS + 2u], ordered(p.z));
	atomicMax(D[S_BOUNDS + 3u], ordered(p.x));
	atomicMax(D[S_BOUNDS + 4u], ordered(p.y));
	atomicMax(D[S_BOUNDS + 5u], ordered(p.z));
}
#endif
