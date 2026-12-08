extends RLMario
## Mario advanced by the comparison scene, a whole number of libsm64 ticks at a time,
## instead of by the physics frames.

func _physics_process(_delta: float) -> void:
	pass


func tick_once() -> void:
	_tick()
	_update_non_lerped_members_from_mario_state()
	_update_lerped_members_from_mario_state(1.0)
