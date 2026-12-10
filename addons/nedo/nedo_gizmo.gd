@tool
extends EditorNode3DGizmoPlugin
## Draws NeDOCollider shapes in the 3D editor.

const SEGMENTS := 32


func _init() -> void:
	create_material("lines", Color(1.0, 0.5, 0.5))


func _get_gizmo_name() -> String:
	return "NeDOCollider"


func _has_gizmo(node: Node3D) -> bool:
	return node is NeDOCollider


func _redraw(gizmo: EditorNode3DGizmo) -> void:
	gizmo.clear()
	var c := gizmo.get_node_3d() as NeDOCollider
	if c == null:
		return
	var lines := PackedVector3Array()
	match c.shape:
		NeDOCollider.Shape.PLANE:
			var s := 1.0
			var corners := [Vector3(-s, 0, -s), Vector3(s, 0, -s), Vector3(s, 0, s), Vector3(-s, 0, s)]
			for i in 4:
				lines.append_array(PackedVector3Array([corners[i], corners[(i + 1) % 4]]))
			for i in range(-3, 4):
				var t := s * i / 4.0
				lines.append_array(PackedVector3Array([Vector3(t, 0, -s), Vector3(t, 0, s), Vector3(-s, 0, t), Vector3(s, 0, t)]))
			lines.append_array(PackedVector3Array([Vector3.ZERO, Vector3(0, 0.5, 0)]))
		NeDOCollider.Shape.SPHERE:
			_circle(lines, Vector3.ZERO, c.radius, Vector3.RIGHT, Vector3.UP)
			_circle(lines, Vector3.ZERO, c.radius, Vector3.RIGHT, Vector3.BACK)
			_circle(lines, Vector3.ZERO, c.radius, Vector3.UP, Vector3.BACK)
		NeDOCollider.Shape.CAPSULE:
			var half := maxf(c.height * 0.5 - c.radius, 0.0)
			for y in [-half, half]:
				_circle(lines, Vector3(0, y, 0), c.radius, Vector3.RIGHT, Vector3.BACK)
			for side in [Vector3.RIGHT, Vector3.LEFT, Vector3.BACK, Vector3.FORWARD]:
				lines.append_array(PackedVector3Array([side * c.radius + Vector3(0, -half, 0), side * c.radius + Vector3(0, half, 0)]))
			for axis in [Vector3.RIGHT, Vector3.BACK]:
				_arc(lines, Vector3(0, half, 0), c.radius, axis, Vector3.UP)
				_arc(lines, Vector3(0, -half, 0), c.radius, axis, Vector3.DOWN)
		NeDOCollider.Shape.BOX:
			var e := c.size * 0.5
			for a in [-1.0, 1.0]:
				for b in [-1.0, 1.0]:
					lines.append_array(PackedVector3Array([Vector3(-e.x, a * e.y, b * e.z), Vector3(e.x, a * e.y, b * e.z)]))
					lines.append_array(PackedVector3Array([Vector3(a * e.x, -e.y, b * e.z), Vector3(a * e.x, e.y, b * e.z)]))
					lines.append_array(PackedVector3Array([Vector3(a * e.x, b * e.y, -e.z), Vector3(a * e.x, b * e.y, e.z)]))
	gizmo.add_lines(lines, get_material("lines", gizmo))


func _circle(lines: PackedVector3Array, center: Vector3, r: float, u: Vector3, v: Vector3) -> void:
	for i in SEGMENTS:
		var a0 := TAU * i / SEGMENTS
		var a1 := TAU * (i + 1) / SEGMENTS
		lines.append(center + (u * cos(a0) + v * sin(a0)) * r)
		lines.append(center + (u * cos(a1) + v * sin(a1)) * r)


func _arc(lines: PackedVector3Array, center: Vector3, r: float, u: Vector3, v: Vector3) -> void:
	for i in SEGMENTS / 2:
		var a0 := PI * i / (SEGMENTS / 2)
		var a1 := PI * (i + 1) / (SEGMENTS / 2)
		lines.append(center + (u * cos(a0) + v * sin(a0)) * r)
		lines.append(center + (u * cos(a1) + v * sin(a1)) * r)
