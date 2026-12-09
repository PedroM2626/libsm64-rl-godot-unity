extends AIController3D
## One Mario trying to follow the waypoints of a task.
## CompareAgent.cs is the same code for Unity: keep the two in step.

const Task = preload("res://rl_compare/compare_task.gd")
const CompareMario = preload("res://rl_compare/compare_mario.gd")

var task: Task
var mario: CompareMario
## Ticks still to run for the last action received.
var ticks_left := 0

var _stick := Vector2.ZERO
var _buttons := [false, false, false]
var _decisions := 0
var _waypoint := 0
var _last_position := Vector3.ZERO
var _last_distance := 0.0
var _velocity := Vector3.ZERO


## AIController3D counts physics frames here and asks for a reset after reset_after of
## them. Episodes are limited in decisions instead (see _finish_decision).
func _physics_process(_delta: float) -> void:
	pass


func get_obs() -> Dictionary:
	return {"obs": task.observation(mario.location, mario.frame, _velocity, mario.face_angle,
			mario.on_ground(), _waypoint)}


func get_reward() -> float:
	return reward


func get_action_space() -> Dictionary:
	# Stick x, stick y, A, B, Z. A button is held while its value is positive.
	return {"move": {"size": Task.ACTION_SIZE, "action_type": "continuous"}}


func set_action(action) -> void:
	var move: Array = action["move"]
	_stick = Vector2(clampf(move[0], -1.0, 1.0), clampf(move[1], -1.0, 1.0))
	_buttons = [move[2] > 0.0, move[3] > 0.0, move[4] > 0.0]
	ticks_left = task.ticks_per_decision


## Runs one libsm64 tick of the current decision and closes it after the last one.
func tick() -> void:
	mario.tick(_stick, _buttons[0], _buttons[1], _buttons[2])
	ticks_left -= 1
	if ticks_left == 0:
		_finish_decision()


func restart() -> void:
	mario.spawn()
	_decisions = 0
	_waypoint = 0
	_last_position = task.spawn
	_last_distance = task.spawn.distance_to(task.waypoints[0])
	_velocity = Vector3.ZERO
	ticks_left = 0


func _finish_decision() -> void:
	_decisions += 1
	var place := mario.location
	_velocity = place - _last_position
	_last_position = place

	var distance := place.distance_to(task.waypoints[_waypoint])
	var finished := false
	reward = float(task.rewards["progress"]) * (_last_distance - distance) + float(task.rewards["step"])
	if distance < task.waypoint_radius:
		if _waypoint == task.waypoints.size() - 1:
			finished = true
			reward += float(task.rewards["goal"])
		else:
			reward += float(task.rewards["waypoint"])
			_waypoint += 1
			distance = place.distance_to(task.waypoints[_waypoint])
	_last_distance = distance

	var lost := not finished and task.is_lost(place)
	if lost:
		reward += float(task.rewards["fall"])

	if finished or lost or _decisions >= task.max_decisions:
		done = true
		restart()
