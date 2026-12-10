@tool
@icon("res://addons/nedo/icons/nedo_cloth.svg")
class_name NeDOCloth
extends MeshInstance3D
## Cloth simulated on the GPU by NeDO, a learned iterative solver that stays penetration-free.
##
## Give it a triangle mesh (a subdivided PlaneMesh works) and press play. The cloth collides
## with NeDOCollider nodes and with itself. Vertices can be pinned so they follow this node.
## The simulation runs in world space; the mesh shows the result one physics frame later.
##
## NeDO was trained with a 1/300 s time step: with the default 60 Hz physics, keep substeps at 5.
## Units are meters and kilograms; gravity points down -Y.

enum PinMode {
	## Nothing is pinned (besides `pinned_vertices`).
	NONE,
	## Pin vertices whose vertex color has red > 0.5.
	VERTEX_COLOR_RED,
	## Pin the vertices at the mesh's +X / -X / +Y / -Y / +Z / -Z edge (within `pin_tolerance`).
	EDGE_POS_X,
	EDGE_NEG_X,
	EDGE_POS_Y,
	EDGE_NEG_Y,
	EDGE_POS_Z,
	EDGE_NEG_Z,
}

const DEFAULT_WEIGHTS := "res://addons/nedo/weights/nedo_2026-12-05.tres"
const WELD_EPSILON := 1.0e-5

## Run the simulation. Turning it off freezes the cloth where it is.
@export var simulate: bool = true
## Trained network parameters. Leave empty to use the bundled checkpoint.
@export var weights: NeDOWeights

@export_group("Solver")
## Time steps per physics frame. 5 at 60 Hz matches the 1/300 s step NeDO was trained with.
@export_range(1, 16) var substeps: int = 5
## Learned-optimizer iterations per time step. Fewer is faster; too few becomes unstable.
@export_range(1, 60) var iterations: int = 15
## Cloth-cloth contact with NeDO's penetration-free guarantee. Costs extra GPU time.
@export var self_collision: bool = true
## Multiplies the project's default 3D gravity.
@export var gravity_scale: float = 1.0

@export_group("Pinning")
@export var pin_mode: PinMode = PinMode.NONE
@export_range(0.0, 1.0, 0.0001, "or_greater", "suffix:m") var pin_tolerance: float = 0.001
## Extra pinned vertices, by index into the mesh's vertex array.
@export var pinned_vertices: PackedInt32Array

@export_group("Material")
## Mass per area.
@export_range(0.001, 10.0, 0.001, "or_greater", "suffix:kg/m²") var density: float = 0.2
## Stretch resistance (shear modulus times thickness).
@export_range(0.1, 1000.0, 0.1, "or_greater", "suffix:N/m") var stretch_stiffness: float = 10.0
## Resistance to area change, added to the stretch stiffness.
@export_range(0.0, 1000.0, 0.1, "or_greater", "suffix:N/m") var area_stiffness: float = 20.0
## Bending resistance.
@export_range(0.0, 1.0, 0.0001, "or_greater") var bending_stiffness: float = 0.001
## Friction against colliders.
@export_range(0.0, 2.0, 0.01) var friction: float = 0.6
## Friction of cloth against itself.
@export_range(0.0, 2.0, 0.01) var self_friction: float = 0.6
## Velocity damping rate (1/s). 0 is NeDO's default.
@export_range(0.0, 10.0, 0.01) var damping: float = 0.0

@export_group("Collision")
## Colliders this cloth reacts to. Empty: every NeDOCollider in the scene (up to 8).
@export var colliders: Array[NeDOCollider] = []
## Distance kept from colliders.
@export_range(0.0001, 0.1, 0.0001, "suffix:m") var collider_thickness: float = 0.002
@export var collider_stiffness: float = 1000.0
## Distance kept between cloth layers.
@export_range(0.0001, 0.1, 0.0001, "suffix:m") var self_thickness: float = 0.002
@export var self_stiffness: float = 1000.0
## Contact search radius for self-collision. Must stay well above `self_thickness`.
@export_range(0.001, 0.5, 0.001, "suffix:m") var query_radius: float = 0.02

var _solver: NeDOSolver
var _pending := false
var _source_mesh: Mesh
var _sim_mesh: ArrayMesh
var _rest_local := PackedVector3Array()
var _last_node_xform := Transform3D()
var _last_collider_xforms := {}
var _warned := {}


func _ready() -> void:
	if Engine.is_editor_hint():
		return
	_start()


func _exit_tree() -> void:
	if not Engine.is_editor_hint():
		_stop()


func _physics_process(delta: float) -> void:
	if Engine.is_editor_hint() or _solver == null:
		return
	if _pending:
		_pending = false
		_apply(_solver.finish())
	if not simulate or _solver == null:
		return
	var steps := clampi(substeps, 1, NeDOSolver.MAX_SUBSTEPS)
	var dt := delta / steps
	if absf(dt * 300.0 - 1.0) > 0.5:
		_warn_once("dt", "NeDO was trained with a 1/300 s step; this cloth uses %.5f s (physics %d Hz, %d substeps). Adjust substeps if it misbehaves."
				% [dt, Engine.physics_ticks_per_second, steps])
	_upload(steps, dt)
	_solver.submit(steps, iterations, self_collision)
	_pending = true


## Puts the cloth back in its rest shape at the node's current transform.
func reset_simulation() -> void:
	if _solver == null:
		return
	if _pending:
		_solver.finish()
		_pending = false
	_last_node_xform = global_transform
	_last_collider_xforms.clear()
	_solver.reset(_world_rest(), _weights().initial_scale)


## Rebuilds the simulation from the current mesh and properties (use after changing
## the mesh, pins or material at runtime).
func restart() -> void:
	_stop()
	_start()


func _get_configuration_warnings() -> PackedStringArray:
	var warnings := PackedStringArray()
	if mesh == null:
		warnings.append("Assign a triangle mesh (for example a PlaneMesh with subdivisions).")
	if str(ProjectSettings.get_setting("rendering/renderer/rendering_method", "")) == "gl_compatibility":
		warnings.append("NeDO needs the Forward+ or Mobile renderer; Compatibility has no compute shaders.")
	if weights != null and not weights.is_valid():
		warnings.append("The weights resource does not hold a NeDO checkpoint.")
	return warnings


# ------------------------------------------------------------------------------ setup

func _start() -> void:
	if mesh == null:
		push_warning("NeDOCloth '%s' has no mesh." % name)
		return
	if mesh.get_surface_count() > 1:
		_warn_once("surfaces", "NeDOCloth '%s' simulates only the first mesh surface." % name)
	var arrays := mesh.surface_get_arrays(0)
	var positions: PackedVector3Array = arrays[Mesh.ARRAY_VERTEX]
	var indices := PackedInt32Array()
	if arrays[Mesh.ARRAY_INDEX] != null:
		indices = arrays[Mesh.ARRAY_INDEX]
	if indices.is_empty():
		indices.resize(positions.size())
		for i in positions.size():
			indices[i] = i

	# Weld render vertices that share a position (UV seams) into one simulation vertex.
	var weld := {}
	var render_map := PackedInt32Array()
	render_map.resize(positions.size())
	var rest_local := PackedVector3Array()
	for r in positions.size():
		var p := positions[r]
		var key := Vector3i(roundi(p.x / WELD_EPSILON), roundi(p.y / WELD_EPSILON), roundi(p.z / WELD_EPSILON))
		if not weld.has(key):
			weld[key] = rest_local.size()
			rest_local.append(p)
		render_map[r] = weld[key]
	var n := rest_local.size()

	var xform := global_transform
	var faces := PackedInt32Array()
	var used := PackedByteArray()
	used.resize(n)
	var orientation := 0.0
	var normals := PackedVector3Array()
	if arrays[Mesh.ARRAY_NORMAL] != null:
		normals = arrays[Mesh.ARRAY_NORMAL]
	for t in indices.size() / 3:
		var a := render_map[indices[3 * t]]
		var b := render_map[indices[3 * t + 1]]
		var c := render_map[indices[3 * t + 2]]
		if a == b or b == c or a == c:
			continue
		var cr := (xform * rest_local[b] - xform * rest_local[a]).cross(xform * rest_local[c] - xform * rest_local[a])
		if cr.length_squared() <= 1.0e-24:
			continue
		faces.append_array(PackedInt32Array([a, b, c]))
		used[a] = 1
		used[b] = 1
		used[c] = 1
		if normals.size() == positions.size():
			var nl := (rest_local[b] - rest_local[a]).cross(rest_local[c] - rest_local[a])
			orientation += nl.dot(normals[indices[3 * t]])
	if faces.is_empty():
		push_error("NeDOCloth '%s': the mesh has no usable triangles." % name)
		return
	# Godot's front faces wind clockwise, so cross(b - a, c - a) points backwards by default.
	var normal_sign := -1.0
	if normals.size() == positions.size():
		normal_sign = 1.0 if orientation >= 0.0 else -1.0

	var pinned := _pins(arrays, positions, rest_local, render_map)
	for i in n:
		if used[i] == 0:
			pinned[i] = 1  # stray vertex outside any triangle: keep it in place

	_source_mesh = mesh
	_sim_mesh = _render_mesh(arrays, positions)
	if _sim_mesh == null:
		return
	var fmt := _sim_mesh.surface_get_format(0)
	var count := positions.size()
	# Godot 4.2+ stores all positions first, then all normals (octahedral, 2 x 16 bit).
	# Derive the normal stride from the real buffer so either layout works.
	var stride := RenderingServer.mesh_surface_get_format_vertex_stride(fmt, count)
	var normal_offset := RenderingServer.mesh_surface_get_format_offset(fmt, count, Mesh.ARRAY_NORMAL)
	var surface := RenderingServer.mesh_get_surface(_sim_mesh.get_rid(), 0)
	var vertex_data: PackedByteArray = surface.get("vertex_data", PackedByteArray())
	var size := vertex_data.size()
	var normal_stride := stride
	if normal_offset >= stride * count:
		normal_stride = (size - normal_offset) / count
	var layout := {
		"stride": stride,
		"normal_stride": normal_stride,
		"position": RenderingServer.mesh_surface_get_format_offset(fmt, count, Mesh.ARRAY_VERTEX),
		"normal": normal_offset,
		"size": size,
	}

	_rest_local = rest_local
	var solver := NeDOSolver.new()
	var ok := solver.setup(_world_rest(), rest_local, faces, pinned, render_map, normal_sign, layout,
			_weights(), _settings(1.0 / (Engine.physics_ticks_per_second * clampi(substeps, 1, NeDOSolver.MAX_SUBSTEPS))))
	if not ok:
		push_error("NeDOCloth '%s': %s" % [name, solver.error])
		solver.free_resources()
		return
	if solver.nonmanifold_edges > 0:
		_warn_once("manifold", "NeDOCloth '%s': %d edges are shared by more than two triangles; bending is skipped there."
				% [name, solver.nonmanifold_edges])
	_solver = solver
	mesh = _sim_mesh
	_last_node_xform = xform
	_last_collider_xforms.clear()


func _stop() -> void:
	if _solver != null:
		if _pending:
			_solver.finish()
		_solver.free_resources()
	_solver = null
	_pending = false
	if _source_mesh != null:
		mesh = _source_mesh
		_source_mesh = null
	custom_aabb = AABB()


func _render_mesh(arrays: Array, positions: PackedVector3Array) -> ArrayMesh:
	var out := []
	out.resize(Mesh.ARRAY_MAX)
	out[Mesh.ARRAY_VERTEX] = positions
	var normals := PackedVector3Array()
	if arrays[Mesh.ARRAY_NORMAL] != null:
		normals = arrays[Mesh.ARRAY_NORMAL]
	if normals.size() != positions.size():
		normals.resize(positions.size())
		normals.fill(Vector3.UP)
	out[Mesh.ARRAY_NORMAL] = normals
	for slot in [Mesh.ARRAY_TEX_UV, Mesh.ARRAY_TEX_UV2, Mesh.ARRAY_COLOR, Mesh.ARRAY_INDEX]:
		out[slot] = arrays[slot]
	var result := ArrayMesh.new()
	result.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, out)
	var material := _source_mesh.surface_get_material(0)
	if material != null:
		result.surface_set_material(0, material)
	return result


func _pins(arrays: Array, positions: PackedVector3Array, rest_local: PackedVector3Array,
		render_map: PackedInt32Array) -> PackedByteArray:
	var pinned := PackedByteArray()
	pinned.resize(rest_local.size())
	match pin_mode:
		PinMode.VERTEX_COLOR_RED:
			var colors := PackedColorArray()
			if arrays[Mesh.ARRAY_COLOR] != null:
				colors = arrays[Mesh.ARRAY_COLOR]
			if colors.is_empty():
				push_warning("NeDOCloth '%s': pin mode is vertex color, but the mesh has no vertex colors." % name)
			for r in colors.size():
				if colors[r].r > 0.5:
					pinned[render_map[r]] = 1
		PinMode.NONE:
			pass
		_:
			var axis := (pin_mode - PinMode.EDGE_POS_X) / 2
			var positive := (pin_mode - PinMode.EDGE_POS_X) % 2 == 0
			var extreme := -INF if positive else INF
			for p in rest_local:
				extreme = maxf(extreme, p[axis]) if positive else minf(extreme, p[axis])
			for i in rest_local.size():
				if absf(rest_local[i][axis] - extreme) <= pin_tolerance:
					pinned[i] = 1
	for r in pinned_vertices:
		if r >= 0 and r < positions.size():
			pinned[render_map[r]] = 1
	return pinned


func _settings(dt: float) -> Dictionary:
	return {
		"dt": dt,
		"gravity": float(ProjectSettings.get_setting("physics/3d/default_gravity", 9.8)) * gravity_scale,
		"density": density,
		"stretch_stiffness": stretch_stiffness,
		"area_stiffness": area_stiffness,
		"bending": bending_stiffness,
		"friction": friction,
		"self_friction": self_friction,
		"damping": damping,
		"friction_eps": 0.01,
		"body_radius": collider_thickness,
		"body_stiffness": collider_stiffness,
		"self_radius": self_thickness,
		"self_stiffness": self_stiffness,
		"query_radius": maxf(query_radius, 4.0 * self_thickness),
	}


func _weights() -> NeDOWeights:
	if weights != null:
		return weights
	return load(DEFAULT_WEIGHTS) as NeDOWeights


func _world_rest() -> PackedVector3Array:
	var xform := global_transform
	var out := PackedVector3Array()
	out.resize(_rest_local.size())
	for i in _rest_local.size():
		out[i] = xform * _rest_local[i]
	return out


# ------------------------------------------------------------------------------ per frame

func _upload(steps: int, dt: float) -> void:
	var node_xform := global_transform
	var pin_xforms: Array[Transform3D] = []
	for k in steps + 1:
		pin_xforms.append(_last_node_xform.interpolate_with(node_xform, float(k) / steps))
	_last_node_xform = node_xform

	var entries := []
	var seen := {}
	for c in _active_colliders():
		var current := c.rigid_transform()
		var id := c.get_instance_id()
		var previous: Transform3D = _last_collider_xforms.get(id, current)
		seen[id] = current
		var xforms := []
		for k in steps + 1:
			xforms.append(previous.interpolate_with(current, float(k) / steps))
		var params := c.shape_params(c.global_transform.basis.get_scale())
		entries.append([c.shape_id(), params[0], params[1], xforms])
	_last_collider_xforms = seen
	_solver.upload_frame(pin_xforms, entries, node_xform, dt)


func _active_colliders() -> Array[NeDOCollider]:
	var result: Array[NeDOCollider] = []
	var source: Array = colliders
	if source.is_empty():
		source = get_tree().get_nodes_in_group(NeDOCollider.GROUP)
	for node in source:
		var c := node as NeDOCollider
		if c == null or not c.enabled or not c.is_inside_tree():
			continue
		if result.size() == NeDOSolver.MAX_COLLIDERS:
			_warn_once("colliders", "NeDOCloth '%s': only the first %d colliders are used." % [name, NeDOSolver.MAX_COLLIDERS])
			break
		result.append(c)
	return result


func _apply(result: Array) -> void:
	var stats: Dictionary = result[1]
	if not stats.finite:
		push_error("NeDOCloth '%s': the simulation diverged; resetting. Try more iterations or substeps." % name)
		reset_simulation()
		return
	RenderingServer.mesh_surface_update_vertex_region(_sim_mesh.get_rid(), 0, 0, result[0])
	var box: AABB = stats.aabb
	custom_aabb = box.grow(maxf(query_radius, 0.05))
	if stats.overflow_vt > 0 or stats.overflow_ee > 0:
		_solver.grow_contact_lists(stats.overflow_vt, stats.overflow_ee)


func _warn_once(key: String, message: String) -> void:
	if not _warned.has(key):
		_warned[key] = true
		push_warning(message)
