extends Node3D
## NeDO demo: a cloth drops onto a ball; a pinned curtain is pushed by a swinging capsule.

@onready var _help: Label = $Hud/Help


func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventKey and event.pressed and not event.echo:
		match event.keycode:
			KEY_SPACE:
				for cloth in _cloths():
					cloth.reset_simulation()
			KEY_S:
				for cloth in _cloths():
					cloth.self_collision = not cloth.self_collision


func _process(_delta: float) -> void:
	var cloths := _cloths()
	var self_on := not cloths.is_empty() and cloths[0].self_collision
	_help.text = "NeDO cloth  ·  %d FPS  ·  Space: reset  ·  S: self-collision %s" \
			% [Engine.get_frames_per_second(), "on" if self_on else "off"]


func _cloths() -> Array[NeDOCloth]:
	var result: Array[NeDOCloth] = []
	for child in get_children():
		if child is NeDOCloth:
			result.append(child)
	return result
