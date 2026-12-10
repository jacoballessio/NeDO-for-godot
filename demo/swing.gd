extends Node3D
## Moves back and forth along Z (drives the capsule collider through the curtain).
## Starts at the far end so it does not begin inside the cloth.

@export var amplitude: float = 0.7
@export var speed: float = 1.1

var _origin: Vector3
var _time := 0.0


func _ready() -> void:
	_origin = position


func _physics_process(delta: float) -> void:
	_time += delta
	position = _origin + Vector3(0.0, 0.0, cos(_time * speed) * amplitude)
