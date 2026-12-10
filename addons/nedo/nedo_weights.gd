@icon("res://addons/nedo/icons/nedo_cloth.svg")
class_name NeDOWeights
extends Resource
## Trained parameters of the NeDO learned optimizer (width 96, depth 1), flattened in the
## order the compute shaders read them. Generate new files with tools/export_weights.py.

## Where these weights came from.
@export var checkpoint: String = ""
## Initial step scale of the optimizer (from the checkpoint's network config).
@export var initial_scale: float = 1.0e-4
## 113,574 float parameters.
@export var data: PackedFloat32Array

const PARAMETER_COUNT := 113574


func is_valid() -> bool:
	return data.size() == PARAMETER_COUNT
