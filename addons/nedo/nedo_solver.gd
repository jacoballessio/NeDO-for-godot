class_name NeDOSolver
extends RefCounted
## GPU side of NeDOCloth: a local RenderingDevice, one storage buffer holding the whole
## solver state, and the per-frame dispatch program. Kept in step with tools/cpu/host.py,
## which runs the same kernels on the CPU against the reference implementation.

const Kernels := preload("res://addons/nedo/shaders/nedo_kernels.gd")

const REGIONS := [
	"W", "MASS", "PINNED", "NBRPTR", "NBRIDX", "FACES", "EDGES", "HINGES", "DM", "AREA", "HW", "VFPTR",
	"VFIDX", "VHPTR", "VHIDX", "RMAP", "RESTL", "X", "V", "PV", "INERT", "TARGET", "CAND", "REF", "GRAD",
	"LGRAD", "LUPD", "DIR", "DISP", "FRAC", "BPT", "BMOT", "BN", "FG", "HG", "HA", "HH", "POOLP", "VTCNT",
	"VTLIST", "EECNT", "EELIST", "HEADF", "NEXTF", "CELLF", "HEADE", "NEXTE", "CELLE", "FN", "OUT", "COL", "PINX",
]
const HEADER_WORDS := 160
const MAX_COLLIDERS := 8
const MAX_SUBSTEPS := 16
const COL_STRIDE := 212
const PREP_ROUNDS := 2

# Scalar words written by kernels.
const S_SUMSQ := 64
const S_LS := 65
const S_REFRESH := 71
const S_OVFEE := 73
const S_OVFVT := 74
const S_BOUNDS := 76
# Config words written by the host.
const C_N := 96
const C_F := 97
const C_E := 98
const C_H := 99
const C_NR := 100
const C_NCOL := 101
const C_SELF := 102
const C_HSIZE := 103
const C_CAPVT := 104
const C_CAPEE := 105
const C_GROUPS := 106
const C_FREECOUNT := 107
const C_STRIDE := 108
const C_NOFF := 109
const C_POSOFF := 110
const C_NSIGN := 111
const C_DT := 112
const C_GRAV := 113
const C_MU := 114
const C_BULK := 115
const C_SLOPE := 116
const C_BODYR := 117
const C_BODYK := 118
const C_CLOTHR := 119
const C_CLOTHK := 120
const C_FRIC := 121
const C_CFRIC := 122
const C_FEPS := 123
const C_EDGEEPS := 124
const C_QR := 125
const C_GAMMA := 126
const C_DATR := 127
const C_MAXLS := 128
const C_DAMP := 129
const C_NODEXF := 130
const C_NODEINV := 142
const C_NTSTRIDE := 154

## Compiled kernel bytecode shared by every solver in this run (kernel name -> bytes).
static var _bytecode_cache := {}

var rd: RenderingDevice
var buffer := RID()
var error := ""

var vertex_count := 0
var face_count := 0
var edge_count := 0
var hinge_count := 0
var render_count := 0
var nonmanifold_edges := 0
var cap_vt := 64
var cap_ee := 128

var _offsets := {}
var _sizes := {}
var _shaders := {}
var _pipelines := {}
var _sets := {}
var _steps: Array = []
var _static_bytes := {}
var _settings := {}
var _stride_words := 3
var _nt_stride_words := 1
var _pos_word := 0
var _normal_word := 3
var _out_words := 0
var _normal_sign := 1.0
var _substeps := 1
var _iterations := 15
var _self_collision := true
var _program_key := ""


# ------------------------------------------------------------------------------ setup

## rest_world: welded simulation vertices in world space (their initial positions).
## rest_local: the same vertices in the cloth node's space (pins follow the node).
## faces: 3 simulation indices per triangle. pinned: 1 byte per vertex.
## render_map: render vertex -> simulation vertex. layout (bytes): {stride, position, normal,
## normal_stride, size}: Godot's vertex buffer holds all positions, then all normals.
func setup(rest_world: PackedVector3Array, rest_local: PackedVector3Array, faces: PackedInt32Array,
		pinned: PackedByteArray, render_map: PackedInt32Array, normal_sign: float, layout: Dictionary,
		weights: NeDOWeights, settings: Dictionary) -> bool:
	if weights == null or not weights.is_valid():
		error = "NeDO weights are missing or invalid (expected %d parameters)." % NeDOWeights.PARAMETER_COUNT
		return false
	if layout.stride % 4 != 0 or layout.position % 4 != 0 or layout.normal % 4 != 0 \
			or layout.normal_stride % 4 != 0 or layout.size % 4 != 0 or layout.normal_stride == 0:
		error = "Unsupported vertex layout %s." % [layout]
		return false
	rd = RenderingServer.create_local_rendering_device()
	if rd == null:
		error = "NeDO needs the Forward+ or Mobile renderer (compute shaders are unavailable)."
		return false
	_settings = settings
	_stride_words = layout.stride / 4
	_nt_stride_words = layout.normal_stride / 4
	_pos_word = layout.position / 4
	_normal_word = layout.normal / 4
	_out_words = layout.size / 4
	_normal_sign = normal_sign
	render_count = render_map.size()
	_build_static(rest_world, rest_local, faces, pinned, render_map, weights)
	for name in Kernels.KERNELS:
		var shader := _compile(name)
		if not shader.is_valid():
			return false
		_shaders[name] = shader
		_pipelines[name] = rd.compute_pipeline_create(shader)
	var state := {
		"X": _vec3_bytes(rest_world),
		"LS": Vector3.ONE * log(weights.initial_scale),
	}
	_create_buffer(state)
	return true


func free_resources() -> void:
	if rd == null:
		return
	for rid in _sets.values():
		if rd.uniform_set_is_valid(rid):
			rd.free_rid(rid)
	for rid in _pipelines.values():
		rd.free_rid(rid)
	for rid in _shaders.values():
		rd.free_rid(rid)
	if buffer.is_valid():
		rd.free_rid(buffer)
	_sets.clear()
	_pipelines.clear()
	_shaders.clear()
	buffer = RID()
	rd.free()
	rd = null


# ------------------------------------------------------------------------------ per frame

## Uploads this frame's moving data. pin_xforms and each collider's xforms hold substeps + 1
## transforms from the start to the end of the frame.
func upload_frame(pin_xforms: Array[Transform3D], colliders: Array, node_xform: Transform3D, dt: float) -> void:
	var pins := PackedFloat32Array()
	for t in pin_xforms:
		pins.append_array(_xform_floats(t))
	rd.buffer_update(buffer, _offsets.PINX * 4, pins.size() * 4, pins.to_byte_array())

	var col := PackedByteArray()
	col.resize(MAX_COLLIDERS * COL_STRIDE * 4)
	for c in mini(colliders.size(), MAX_COLLIDERS):
		var entry: Array = colliders[c]
		var base: int = c * COL_STRIDE * 4
		col.encode_u32(base, entry[0])
		var params: Vector3 = entry[1]
		var extents: Vector3 = entry[2]
		for k in 3:
			col.encode_float(base + (1 + k) * 4, params[k])
			col.encode_float(base + (4 + k) * 4, extents[k])
		var xforms: Array = entry[3]
		for k in xforms.size():
			var floats := _xform_floats(xforms[k])
			for j in 12:
				col.encode_float(base + (8 + 12 * k + j) * 4, floats[j])
	rd.buffer_update(buffer, _offsets.COL * 4, col.size(), col)

	var header := PackedByteArray()
	header.resize(4)
	header.encode_u32(0, mini(colliders.size(), MAX_COLLIDERS))
	rd.buffer_update(buffer, C_NCOL * 4, 4, header)

	var node := PackedFloat32Array()
	node.append_array(_xform_floats(node_xform))
	node.append_array(_xform_floats(node_xform.affine_inverse()))
	rd.buffer_update(buffer, C_NODEXF * 4, node.size() * 4, node.to_byte_array())

	if not is_equal_approx(dt, _settings.dt):
		_settings.dt = dt
		var timing := PackedFloat32Array([dt])
		rd.buffer_update(buffer, C_DT * 4, 4, timing.to_byte_array())
		timing = PackedFloat32Array([_settings.friction_eps * dt])
		rd.buffer_update(buffer, C_FEPS * 4, 4, timing.to_byte_array())
		timing = PackedFloat32Array([exp(-_settings.damping * dt)])
		rd.buffer_update(buffer, C_DAMP * 4, 4, timing.to_byte_array())


## Records the whole frame (all substeps and iterations) and submits it to the GPU.
func submit(substeps: int, iterations: int, self_collision: bool) -> void:
	substeps = clampi(substeps, 1, MAX_SUBSTEPS)
	var key := "%d/%d/%s" % [substeps, iterations, self_collision]
	if key != _program_key:
		if self_collision != _self_collision:
			_set_word(C_SELF, 1 if self_collision else 0)
			if self_collision:
				_set_word(S_REFRESH, 1)  # contact lists are stale: detect before the next step
		_substeps = substeps
		_iterations = iterations
		_self_collision = self_collision
		_build_program()
		_program_key = key
	var cl := rd.compute_list_begin()
	var bound := RID()
	for step in _steps:
		if step[0] != bound:
			rd.compute_list_bind_compute_pipeline(cl, step[0])
			rd.compute_list_bind_uniform_set(cl, step[1], 0)
			bound = step[0]
		rd.compute_list_set_push_constant(cl, step[2], 16)
		rd.compute_list_dispatch(cl, step[3], 1, 1)
		rd.compute_list_add_barrier(cl)
	rd.compute_list_end()
	rd.submit()


## Waits for the submitted frame. Returns the render vertex stream and a stats dictionary.
func finish() -> Array:
	rd.sync()
	var vertices := rd.buffer_get_data(buffer, _offsets.OUT * 4, _out_words * 4)
	var scalars := rd.buffer_get_data(buffer, S_SUMSQ * 4, 32 * 4)
	var lo := Vector3(_unordered(scalars.decode_u32((S_BOUNDS - S_SUMSQ) * 4)),
			_unordered(scalars.decode_u32((S_BOUNDS + 1 - S_SUMSQ) * 4)),
			_unordered(scalars.decode_u32((S_BOUNDS + 2 - S_SUMSQ) * 4)))
	var hi := Vector3(_unordered(scalars.decode_u32((S_BOUNDS + 3 - S_SUMSQ) * 4)),
			_unordered(scalars.decode_u32((S_BOUNDS + 4 - S_SUMSQ) * 4)),
			_unordered(scalars.decode_u32((S_BOUNDS + 5 - S_SUMSQ) * 4)))
	var stats := {
		"aabb": AABB(lo, hi - lo),
		"overflow_vt": scalars.decode_u32((S_OVFVT - S_SUMSQ) * 4),
		"overflow_ee": scalars.decode_u32((S_OVFEE - S_SUMSQ) * 4),
		"finite": is_finite(lo.x) and is_finite(hi.x),
	}
	return [vertices, stats]


## Rebuilds the buffer with larger contact lists, keeping the simulation state.
func grow_contact_lists(min_vt: int, min_ee: int) -> void:
	cap_vt = maxi(cap_vt, _next_pow2(min_vt))
	cap_ee = maxi(cap_ee, _next_pow2(min_ee))
	var n := vertex_count
	var state := {}
	for region in ["X", "V", "PV", "LGRAD", "LUPD"]:
		state[region] = rd.buffer_get_data(buffer, _offsets[region] * 4, n * 12)
	var ls := rd.buffer_get_data(buffer, S_LS * 4, 12)
	state["LS"] = Vector3(ls.decode_float(0), ls.decode_float(4), ls.decode_float(8))
	_create_buffer(state)


## Teleports the cloth: every vertex back to the given world positions, at rest.
func reset(rest_world: PackedVector3Array, initial_scale: float) -> void:
	_create_buffer({"X": _vec3_bytes(rest_world), "LS": Vector3.ONE * log(initial_scale)})


# ------------------------------------------------------------------------------ internals

func _compile(name: String) -> RID:
	var bytecode: PackedByteArray = _bytecode_cache.get(name, PackedByteArray())
	var shader := RID()
	if not bytecode.is_empty():
		shader = rd.shader_create_from_bytecode(bytecode)
	if not shader.is_valid():
		var source := RDShaderSource.new()
		source.language = RenderingDevice.SHADER_LANGUAGE_GLSL
		source.source_compute = "#version 450\n#define K_%s\n%s" % [name, Kernels.SOURCE]
		var spirv := rd.shader_compile_spirv_from_source(source)
		if spirv.compile_error_compute != "":
			error = "NeDO kernel %s failed to compile:\n%s" % [name, spirv.compile_error_compute]
			return RID()
		bytecode = rd.shader_compile_binary_from_spirv(spirv, "nedo_" + name.to_lower())
		shader = rd.shader_create_from_bytecode(bytecode)
		if not shader.is_valid():
			error = "NeDO kernel %s could not be created." % name
			return RID()
		_bytecode_cache[name] = bytecode
	return shader


func _build_static(rest: PackedVector3Array, rest_local: PackedVector3Array, faces: PackedInt32Array,
		pinned: PackedByteArray, render_map: PackedInt32Array, weights: NeDOWeights) -> void:
	var n := rest.size()
	var nf := faces.size() / 3
	vertex_count = n
	face_count = nf

	# Unique edges and the faces around them.
	var edge_faces := {}
	for f in nf:
		for c in 3:
			var a := faces[3 * f + c]
			var b := faces[3 * f + (c + 1) % 3]
			var key := mini(a, b) * n + maxi(a, b)
			if edge_faces.has(key):
				edge_faces[key].append(f)
			else:
				edge_faces[key] = [f]
	var keys := edge_faces.keys()
	keys.sort()
	var edges := PackedInt32Array()
	var hinges := PackedInt32Array()
	var hinge_weight := PackedFloat32Array()
	# Plain Arrays on purpose: packed arrays inside an Array are copied, so append() would be lost.
	var neighbors: Array = []
	neighbors.resize(n)
	for i in n:
		neighbors[i] = [i]
	nonmanifold_edges = 0
	for key in keys:
		var p: int = key / n
		var q: int = key % n
		edges.append(p)
		edges.append(q)
		neighbors[q].append(p)
		neighbors[p].append(q)
		var fs: Array = edge_faces[key]
		if fs.size() == 2:
			var opposite := PackedInt32Array()
			for f in fs:
				for c in 3:
					var v := faces[3 * f + c]
					if v != p and v != q:
						opposite.append(v)
			hinges.append_array(PackedInt32Array([opposite[0], opposite[1], p, q]))
			hinge_weight.append(_settings.bending * rest[p].distance_to(rest[q]))
		elif fs.size() > 2:
			nonmanifold_edges += 1
	edge_count = edges.size() / 2
	hinge_count = hinges.size() / 4

	# Rest shape: per-face inverse reference matrix and area; lumped vertex mass.
	var dm := PackedFloat32Array()
	var area := PackedFloat32Array()
	var mass := PackedFloat32Array()
	dm.resize(4 * nf)
	area.resize(nf)
	mass.resize(n)
	for f in nf:
		var r0 := rest[faces[3 * f]]
		var e1 := rest[faces[3 * f + 1]] - r0
		var e2 := rest[faces[3 * f + 2]] - r0
		var cr := e1.cross(e2)
		var a := 0.5 * cr.length()
		var b0 := e1.normalized()
		var b1 := cr.normalized().cross(b0).normalized()
		var d00 := b0.dot(e1)
		var d01 := b0.dot(e2)
		var d10 := b1.dot(e1)
		var d11 := b1.dot(e2)
		var det := d00 * d11 - d01 * d10
		dm[4 * f] = d11 / det      # inv[0][0]
		dm[4 * f + 1] = -d10 / det # inv[1][0]
		dm[4 * f + 2] = -d01 / det # inv[0][1]
		dm[4 * f + 3] = d00 / det  # inv[1][1]
		area[f] = a
		for c in 3:
			mass[faces[3 * f + c]] += a / 3.0 * _settings.density

	# Incidence lists (CSR): vertex -> face corners, vertex -> hinge corners, vertex -> 1-ring.
	var vf: Array = []
	var vh: Array = []
	vf.resize(n)
	vh.resize(n)
	for i in n:
		vf[i] = []
		vh[i] = []
	for f in nf:
		for c in 3:
			vf[faces[3 * f + c]].append(3 * f + c)
	for h in hinge_count:
		for c in 4:
			vh[hinges[4 * h + c]].append(4 * h + c)
	var nbr := _csr(neighbors)
	var vfc := _csr(vf)
	var vhc := _csr(vh)

	var pinned_words := PackedInt32Array()
	pinned_words.resize(n)
	var free_count := 0
	for i in n:
		pinned_words[i] = 1 if pinned[i] != 0 else 0
		if pinned[i] == 0:
			free_count += 1

	_static_bytes = {
		"W": weights.data.to_byte_array(),
		"MASS": mass.to_byte_array(),
		"PINNED": pinned_words.to_byte_array(),
		"NBRPTR": nbr[0].to_byte_array(),
		"NBRIDX": nbr[1].to_byte_array(),
		"FACES": faces.to_byte_array(),
		"EDGES": edges.to_byte_array(),
		"HINGES": hinges.to_byte_array(),
		"DM": dm.to_byte_array(),
		"AREA": area.to_byte_array(),
		"HW": hinge_weight.to_byte_array(),
		"VFPTR": vfc[0].to_byte_array(),
		"VFIDX": vfc[1].to_byte_array(),
		"VHPTR": vhc[0].to_byte_array(),
		"VHIDX": vhc[1].to_byte_array(),
		"RMAP": render_map.to_byte_array(),
		"RESTL": _vec3_bytes(rest_local),
	}
	_settings["free_count"] = free_count


func _create_buffer(state: Dictionary) -> void:
	var n := vertex_count
	var nf := face_count
	var ne := edge_count
	var groups := (n + 63) / 64
	var hsize := 4096
	while hsize < 2 * maxi(nf, ne):
		hsize *= 2
	_sizes = {
		"V": 3 * n, "PV": 3 * n, "INERT": 3 * n, "TARGET": 3 * n, "CAND": 3 * n, "REF": 3 * n, "GRAD": 3 * n,
		"X": 3 * n, "LGRAD": 3 * n, "LUPD": 3 * n, "DIR": 3 * n, "DISP": 3 * n, "FRAC": n,
		"BPT": 3 * n * MAX_COLLIDERS, "BMOT": 3 * n * MAX_COLLIDERS, "BN": 3 * n * MAX_COLLIDERS,
		"FG": 9 * nf, "HG": 12 * hinge_count, "HA": 96 * n, "HH": 96 * n, "POOLP": 96 * groups,
		"VTCNT": n, "VTLIST": n * cap_vt, "EECNT": ne, "EELIST": ne * cap_ee,
		"HEADF": hsize, "NEXTF": nf, "CELLF": 3 * nf, "HEADE": hsize, "NEXTE": ne, "CELLE": 3 * ne,
		"FN": 3 * nf, "OUT": _out_words, "COL": MAX_COLLIDERS * COL_STRIDE,
		"PINX": 12 * (MAX_SUBSTEPS + 1),
	}
	for region in _static_bytes:
		_sizes[region] = _static_bytes[region].size() / 4

	var header := PackedByteArray()
	header.resize(HEADER_WORDS * 4)
	var at := HEADER_WORDS
	var data := PackedByteArray()
	for i in REGIONS.size():
		var region: String = REGIONS[i]
		_offsets[region] = at
		header.encode_u32(i * 4, at)
		var words := maxi(int(_sizes[region]), 1)
		var chunk: PackedByteArray = _static_bytes.get(region, state.get(region, PackedByteArray()))
		data.append_array(chunk)
		if chunk.size() < words * 4:
			var pad := PackedByteArray()
			pad.resize(words * 4 - chunk.size())
			data.append_array(pad)
		at += words

	var s: Dictionary = _settings
	var bulk: float = s.area_stiffness + s.stretch_stiffness
	var words_u := {
		C_N: n, C_F: nf, C_E: ne, C_H: hinge_count, C_NR: render_count, C_NCOL: 0,
		C_SELF: 1 if _self_collision else 0, C_HSIZE: hsize, C_CAPVT: cap_vt, C_CAPEE: cap_ee,
		C_GROUPS: groups, C_FREECOUNT: s.free_count, C_STRIDE: _stride_words, C_NOFF: _normal_word,
		C_POSOFF: _pos_word, C_NTSTRIDE: _nt_stride_words, S_REFRESH: 1,
	}
	var words_f := {
		C_NSIGN: _normal_sign, C_DT: s.dt, C_GRAV: s.gravity, C_MU: s.stretch_stiffness, C_BULK: bulk,
		C_SLOPE: (bulk * (1e-10 - 1.0) - s.stretch_stiffness) / 2e-10, C_BODYR: s.body_radius,
		C_BODYK: s.body_stiffness, C_CLOTHR: s.self_radius, C_CLOTHK: s.self_stiffness, C_FRIC: s.friction,
		C_CFRIC: s.self_friction, C_FEPS: s.friction_eps * s.dt, C_EDGEEPS: 1e-5, C_QR: s.query_radius,
		C_GAMMA: 0.85, C_DATR: 0.85 * s.query_radius * 0.5, C_MAXLS: log(0.5 * 0.85 * s.query_radius),
		C_DAMP: exp(-s.damping * s.dt),
	}
	for k in words_u:
		header.encode_u32(k * 4, words_u[k])
	for k in words_f:
		header.encode_float(k * 4, words_f[k])
	var ls: Vector3 = state.LS
	for k in 3:
		header.encode_float((S_LS + k) * 4, ls[k])
	header.append_array(data)

	for rid in _sets.values():
		if rd.uniform_set_is_valid(rid):
			rd.free_rid(rid)
	_sets.clear()
	if buffer.is_valid():
		rd.free_rid(buffer)
	buffer = rd.storage_buffer_create(header.size(), header)
	var uniform := RDUniform.new()
	uniform.uniform_type = RenderingDevice.UNIFORM_TYPE_STORAGE_BUFFER
	uniform.binding = 0
	uniform.add_id(buffer)
	for name in _shaders:
		_sets[name] = rd.uniform_set_create([uniform], _shaders[name], 0)
	_program_key = ""


func _build_program() -> void:
	var n := vertex_count
	var nf := face_count
	var ne := edge_count
	_steps.clear()
	for s in _substeps:
		_step("PREDICT", n, 0, s)
		if _self_collision:
			_detect(s)
			for r in PREP_ROUNDS:
				_step("PREP_CTRL", 1, 0, s, r)
				_step("PREP_DISP", n, 0, s)
				_step("DAT", maxi(n, ne), 0, s)
				_step("APPLY", n, 0, s)
				_detect(s)
		for it in _iterations:
			_step("ELASTIC", maxi(maxi(nf, hinge_count), 1), 0, s)
			_step("GATHER", n, 0, s)
			if _self_collision:
				_step("CONTACT", maxi(n, ne), 0, s)
			_step("SUMSQ", n, 0, s)
			_step("ENCODE", n, 0, s)
			_step("BLOCK", n, 0, s)
			_step("SCALE", 64, 0, s)
			_step("PROPOSE", n, 0, s)
			if _self_collision:
				_step("DAT", maxi(n, ne), 1, s)
			_step("APPLY", n, 1, s)
			if _self_collision:
				_detect(s)
		_step("FINISH", n, 0, s)
	_step("FNORMAL", nf, 0, 0)
	_step("OUTPUT", render_count, 0, 0)


func _detect(s: int) -> void:
	var n := vertex_count
	_step("DET_CLEAR", maxi(int(_sizes.HEADF), n), 0, s)
	_step("DET_RADIUS", maxi(face_count, edge_count), 0, s)
	_step("DET_INSERT", maxi(face_count, edge_count), 0, s)
	_step("DET_QUERY", maxi(n, edge_count), 0, s)


func _step(name: String, count: int, mode: int, substep: int, round_index := 0) -> void:
	var pc := PackedByteArray()
	pc.resize(16)
	pc.encode_u32(0, count)
	pc.encode_u32(4, mode)
	pc.encode_u32(8, substep)
	pc.encode_u32(12, round_index)
	_steps.append([_pipelines[name], _sets[name], pc, (count + 63) / 64])


func _set_word(index: int, value: int) -> void:
	var b := PackedByteArray()
	b.resize(4)
	b.encode_u32(0, value)
	rd.buffer_update(buffer, index * 4, 4, b)


static func _csr(lists: Array) -> Array[PackedInt32Array]:
	var ptr := PackedInt32Array()
	var idx := PackedInt32Array()
	ptr.resize(lists.size() + 1)
	for i in lists.size():
		idx.append_array(PackedInt32Array(lists[i]))
		ptr[i + 1] = idx.size()
	var result: Array[PackedInt32Array] = [ptr, idx]
	return result


static func _vec3_bytes(points: PackedVector3Array) -> PackedByteArray:
	var floats := PackedFloat32Array()
	floats.resize(points.size() * 3)
	for i in points.size():
		floats[3 * i] = points[i].x
		floats[3 * i + 1] = points[i].y
		floats[3 * i + 2] = points[i].z
	return floats.to_byte_array()


static func _xform_floats(t: Transform3D) -> PackedFloat32Array:
	var b := t.basis
	return PackedFloat32Array([b.x.x, b.x.y, b.x.z, b.y.x, b.y.y, b.y.z, b.z.x, b.z.y, b.z.z,
			t.origin.x, t.origin.y, t.origin.z])


static func _unordered(u: int) -> float:
	var bits := (u & 0x7fffffff) if (u & 0x80000000) != 0 else (~u & 0xffffffff)
	var b := PackedByteArray()
	b.resize(4)
	b.encode_u32(0, bits)
	return b.decode_float(0)


static func _next_pow2(v: int) -> int:
	var p := 1
	while p < v:
		p *= 2
	return p
