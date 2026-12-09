extends MarioAgent
class_name ChaseAgent

@export var is_chaser := false
@export var enemy: Node3D

func get_obs() -> Dictionary:
	var obs := []
	if mario and enemy:
		obs.append_array(scaled_vector(enemy.global_position - mario.global_position, POSITION_SCALE))
		obs.append_array(_motion_obs())

		# Add role flag (1 for chaser, 0 for runner)
		obs.append(1.0 if is_chaser else 0.0)

		obs.append_array(_ray_obs())
	else:
		obs.resize(3 + 6 + 1 + RAY_COLUMNS * RAY_ROWS)
		obs.fill(0.0)
	return {"obs": obs}

func _shaping_reward() -> float:
	if not mario or not enemy:
		return 0.0
	# The chaser is paid for closing in, the runner for staying far.
	if is_chaser:
		return _progress_to(enemy.global_position)
	return mario.global_position.distance_to(enemy.global_position) * 0.01

## The episode is shared with the other Mario, so ChaseEnv ends it for both.
func _episode_tick() -> void:
	pass
