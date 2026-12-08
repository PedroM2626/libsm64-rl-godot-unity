extends AIController3D
## One Mario on one copy of the comparison course.

const Task = preload("res://rl_compare/compare_task.gd")
const CompareMario = preload("res://rl_compare/compare_mario.gd")

var mario: CompareMario
## Position of this copy of the course.
var offset := Vector3.ZERO
## Ticks still to run for the last action received.
var ticks_left := 0

var _decisions := 0
var _last_position := Vector3.ZERO
var _last_distance := 0.0
var _velocity := Vector3.ZERO


## AIController3D counts physics frames here and asks for a reset after reset_after of
## them. Episodes are limited in decisions instead (see _finish_decision).
func _physics_process(_delta: float) -> void:
	pass


func spawn() -> void:
	mario.global_position = Task.to_godot(offset + Task.SPAWN)
	mario.create()
	_clear_episode()


func local_position() -> Vector3:
	return Task.from_godot(mario.global_position) - offset


func get_obs() -> Dictionary:
	return {"obs": Task.observation(local_position(), _velocity, mario.face_angle)}


func get_reward() -> float:
	return reward


func get_action_space() -> Dictionary:
	# Stick x, stick y, A, B, Z. A button is held while its value is positive.
	return {"move": {"size": 5, "action_type": "continuous"}}


func set_action(action) -> void:
	var move: Array = action["move"]
	mario.rl_stick = Vector2(clampf(move[0], -1.0, 1.0), clampf(move[1], -1.0, 1.0))
	mario.rl_button_a = move[2] > 0.0
	mario.rl_button_b = move[3] > 0.0
	mario.rl_button_z = move[4] > 0.0
	ticks_left = Task.TICKS_PER_DECISION


## Runs one libsm64 tick of the current decision and closes it after the last one.
func tick() -> void:
	mario.tick_once()
	ticks_left -= 1
	if ticks_left == 0:
		_finish_decision()


func restart() -> void:
	mario.respawn(Task.to_godot(offset + Task.SPAWN))
	_clear_episode()


func _finish_decision() -> void:
	_decisions += 1
	var position_now := local_position()
	_velocity = (position_now - _last_position) / Task.DECISION_SECONDS
	_last_position = position_now

	var distance := position_now.distance_to(Task.GOAL)
	var reached := distance < Task.GOAL_RADIUS
	var fell := position_now.y < Task.FALL_HEIGHT
	reward = _last_distance - distance + Task.STEP_PENALTY
	_last_distance = distance
	if reached:
		reward += Task.GOAL_REWARD
	elif fell:
		reward += Task.FALL_REWARD

	if reached or fell or _decisions >= Task.MAX_DECISIONS:
		done = true
		restart()


func _clear_episode() -> void:
	_decisions = 0
	_last_position = Task.SPAWN
	_last_distance = Task.SPAWN.distance_to(Task.GOAL)
	_velocity = Vector3.ZERO
	ticks_left = 0
