// Minimal GLSL-on-C++ shim so tools can compile and run nedo kernels on the CPU.
// Strict enough to catch most syntax/type mistakes; not a full GLSL implementation.
#pragma once
#include <atomic>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstring>

typedef unsigned int uint;

struct vec2 { float x, y; };
struct vec3 {
	float x, y, z;
	vec3() : x(0), y(0), z(0) {}
	explicit vec3(float s) : x(s), y(s), z(s) {}
	vec3(float a, float b, float c) : x(a), y(b), z(c) {}
};
struct vec4 {
	float x, y, z, w;
	vec4() : x(0), y(0), z(0), w(0) {}
	vec4(float a, float b, float c, float d) : x(a), y(b), z(c), w(d) {}
};
struct ivec3 {
	int x, y, z;
	ivec3() : x(0), y(0), z(0) {}
	ivec3(int a, int b, int c) : x(a), y(b), z(c) {}
};

inline vec3 operator+(vec3 a, vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline vec3 operator-(vec3 a, vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline vec3 operator-(vec3 a) { return {-a.x, -a.y, -a.z}; }
inline vec3 operator*(vec3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline vec3 operator*(float s, vec3 a) { return {a.x * s, a.y * s, a.z * s}; }
inline vec3 operator/(vec3 a, float s) { return {a.x / s, a.y / s, a.z / s}; }
inline vec3 &operator+=(vec3 &a, vec3 b) { a = a + b; return a; }
inline vec3 &operator-=(vec3 &a, vec3 b) { a = a - b; return a; }
inline vec3 &operator*=(vec3 &a, float s) { a = a * s; return a; }

inline float dot(vec3 a, vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline vec3 cross(vec3 a, vec3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline float length(vec3 a) { return std::sqrt(dot(a, a)); }
inline vec3 normalize(vec3 a) { return a / length(a); }
inline float clamp(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }
inline float min(float a, float b) { return a < b ? a : b; }
inline float max(float a, float b) { return a > b ? a : b; }
inline float min(double a, double b) { return float(a < b ? a : b); }
inline float max(double a, double b) { return float(a > b ? a : b); }
inline uint min(uint a, uint b) { return a < b ? a : b; }
inline uint max(uint a, uint b) { return a > b ? a : b; }
inline float abs(float a) { return std::fabs(a); }
inline float sqrt(float a) { return std::sqrt(a); }
inline float exp(float a) { return std::exp(a); }
inline float floor(float a) { return std::floor(a); }
inline float atan(float y, float x) { return std::atan2(y, x); }

inline float uintBitsToFloat(uint u) { float f; std::memcpy(&f, &u, 4); return f; }
inline uint floatBitsToUint(float f) { uint u; std::memcpy(&u, &f, 4); return u; }

inline uint atomicMax(uint &m, uint v) {
	std::atomic_ref<uint> r(m);
	uint old = r.load();
	while (old < v && !r.compare_exchange_weak(old, v)) {}
	return old;
}
inline uint atomicMin(uint &m, uint v) {
	std::atomic_ref<uint> r(m);
	uint old = r.load();
	while (old > v && !r.compare_exchange_weak(old, v)) {}
	return old;
}
inline uint atomicExchange(uint &m, uint v) { return std::atomic_ref<uint>(m).exchange(v); }
inline uint atomicCompSwap(uint &m, uint cmp, uint v) {
	std::atomic_ref<uint>(m).compare_exchange_strong(cmp, v);
	return cmp;
}

struct PushConstants { uint count, mode, substep, round_; };

// Execution context shared by the kernels (set by the dispatcher).
extern uint *D;
extern PushConstants pc;
extern thread_local uint GID, LID, WID;
extern std::barrier<> *g_barrier;
inline void barrier() { if (g_barrier) g_barrier->arrive_and_wait(); }

#define NEDO_CPU 1
#define shared static
