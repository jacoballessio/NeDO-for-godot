@tool
extends EditorPlugin
## NeDOCloth and NeDOCollider are global classes (class_name), so they are in the Create Node
## dialog as soon as the addon is in the project. The plugin adds the collider gizmo.

const Gizmo := preload("res://addons/nedo/nedo_gizmo.gd")

var _gizmo: EditorNode3DGizmoPlugin


func _enter_tree() -> void:
	_gizmo = Gizmo.new()
	add_node_3d_gizmo_plugin(_gizmo)
	var method := str(ProjectSettings.get_setting("rendering/renderer/rendering_method", "forward_plus"))
	if method == "gl_compatibility":
		push_warning("NeDO Cloth needs the Forward+ or Mobile renderer (compute shaders). The Compatibility renderer is not supported.")


func _exit_tree() -> void:
	remove_node_3d_gizmo_plugin(_gizmo)
	_gizmo = null
