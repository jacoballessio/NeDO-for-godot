"""Compile tools/nedo_kernels.glsl as C++ (see glsl_shim.h): writes kernels.cpp; then build with
   g++ -std=c++20 -O2 -fPIC -shared -w -pthread kernels.cpp -o libnedo_kernels.so
"""
KERNELS = ["PREDICT", "PREP_CTRL", "PREP_DISP", "DAT", "APPLY", "DET_CLEAR", "DET_RADIUS", "DET_INSERT",
           "DET_QUERY", "ELASTIC", "GATHER", "CONTACT", "SUMSQ", "ENCODE", "BLOCK", "SCALE", "PROPOSE",
           "FINISH", "FNORMAL", "OUTPUT"]
BARRIER = {"SUMSQ", "BLOCK", "SCALE"}
import os
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
src = os.path.join(HERE, "..", "nedo_kernels.glsl")
import re
glsl = open(src).read()
glsl = re.sub(r"\binout\s+(\w+)\s+(\w+)\[\d+\]", r"\1 *\2", glsl)   # array inout -> pointer
glsl = re.sub(r"\bout\s+(\w+)\s+(\w+)", r"\1 &\2", glsl)            # out T x -> T &x
assert not re.search(r"\b(in|out|inout)\s+\w+\s+\w+", re.sub(r"//.*", "", glsl)), "unhandled qualifier"
open("kernels_cpp.inc", "w").write(glsl)
src = "kernels_cpp.inc"
parts = ['#include "../glsl_shim.h"']
for k in KERNELS:
    parts.append(f"namespace k_{k.lower()} {{\n#define K_{k}\n#include \"{src}\"\n#undef K_{k}\n}}")
parts.append("""
#include <thread>
#include <vector>
uint *D = nullptr;
PushConstants pc;
thread_local uint GID, LID, WID;
std::barrier<> *g_barrier = nullptr;
typedef void (*KFn)();
static KFn table[] = {""" + ", ".join(f"k_{k.lower()}::main" for k in KERNELS) + """};
static bool needs_barrier[] = {""" + ", ".join("true" if k in BARRIER else "false" for k in KERNELS) + """};
extern "C" void dispatch(uint *data, int kernel, uint groups, uint count, uint mode, uint substep, uint round_) {
	D = data;
	pc = {count, mode, substep, round_};
	KFn fn = table[kernel];
	for (uint g = 0; g < groups; g++) {
		if (!needs_barrier[kernel]) {
			for (uint l = 0; l < 64; l++) { GID = g * 64 + l; LID = l; WID = g; fn(); }
			continue;
		}
		std::barrier<> bar(64);
		g_barrier = &bar;
		std::vector<std::thread> threads;
		for (uint l = 0; l < 64; l++)
			threads.emplace_back([=] { GID = g * 64 + l; LID = l; WID = g; fn(); });
		for (auto &t : threads) t.join();
		g_barrier = nullptr;
	}
}
""")
open("kernels.cpp", "w").write("\n".join(parts))
open("kernel_ids.py", "w").write("KERNELS = " + repr(KERNELS) + "\n")
