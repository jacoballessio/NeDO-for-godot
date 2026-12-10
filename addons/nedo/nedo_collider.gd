@tool
@icon("res://addons/nedo/icons/nedo_collider.svg")
class_name NeDOCollider
extends Node3D
## A shape that NeDOCloth collides with. Move it like any Node3D (animate it, parent it to a
## character bone, a RigidBody3D...); the cloth sees its motion and gets friction from it.
##
## Every NeDOCloth collides with every NeDOCollider in the scene tree (up to 8 per cloth),
## unless the cloth lists specific colliders in its `colliders` property.
## Scale: spheres and capsules use the largest axis scale; boxes use per-axis scale.

enum Shape {
	## Infinite plane through the node's origin, facing the node's +Y axis.
	PLANE,
	## Sphere of `radius` around the origin.
	SPHERE,
	## Capsule along the node's Y axis: total `height`, end caps of `radius`.
	CAPSULE,
	## Box of `size` centered on the origin.
	BOX,
}

@export var shape: Shape = Shape.SPHERE:
	set(value):
		shape = value
		notify_property_list_changed()
		update_gizmos()
@export_range(0.001, 100.0, 0.001, "or_greater", "suffix:m") var radius: float = 0.5:
	set(value):
		radius = value
		update_gizmos()
@export_range(0.001, 100.0, 0.001, "or_greater", "suffix:m") var height: float = 2.0:
	set(value):
		height = value
		update_gizmos()
@export var size: Vector3 = Vector3.ONE:
	set(value):
		size = value
		update_gizmos()
## Turn off to make cloth ignore this collider without removing it.
@export var enabled: bool = true

const GROUP := &"nedo_colliders"


func _validate_property(property: Dictionary) -> void:
	var name: String = property.name
	var hidden := (name == "radius" and shape not in [Shape.SPHERE, Shape.CAPSULE]) \
		or (name == "height" and shape != Shape.CAPSULE) \
		or (name == "size" and shape != Shape.BOX)
	if hidden:
		property.usage = PROPERTY_USAGE_NO_EDITOR


func _enter_tree() -> void:
	add_to_group(GROUP)


func _exit_tree() -> void:
	remove_from_group(GROUP)


## Shape type id used by the shaders.
func shape_id() -> int:
	return int(shape)


## Shape parameters in world units for the given world scale: [params(radius, half_height, 0), half_extents].
func shape_params(world_scale: Vector3) -> Array[Vector3]:
	var s := maxf(absf(world_scale.x), maxf(absf(world_scale.y), absf(world_scale.z)))
	match shape:
		Shape.SPHERE:
			return [Vector3(radius * s, 0.0, 0.0), Vector3.ZERO]
		Shape.CAPSULE:
			var r := radius * maxf(absf(world_scale.x), absf(world_scale.z))
			var half := maxf(height * 0.5 * absf(world_scale.y) - r, 0.0)
			return [Vector3(r, half, 0.0), Vector3.ZERO]
		Shape.BOX:
			return [Vector3.ZERO, (size * 0.5) * world_scale.abs()]
	return [Vector3.ZERO, Vector3.ZERO]


## Rigid (scale-free) world transform of the collider.
func rigid_transform() -> Transform3D:
	var t := global_transform
	return Transform3D(t.basis.orthonormalized(), t.origin)
