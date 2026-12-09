extends AIController3D
class_name MarioAgent

# Scales that keep the observations inside [-1, 1] on the arenas of this project.
const POSITION_SCALE := 30.0 # meters
const VELOCITY_SCALE := 30.0 # meters per second
const RAY_COLUMNS := 8
const RAY_ROWS := 4
const RAY_LENGTH := 10.0
## Height of the ray sensor above Mario's feet.
const RAY_HEIGHT := 1.0
const TARGET_DISTANCE := 2.0
## Mario has fallen off the course below this height.
const FALL_HEIGHT := -10.0
## Reward for each meter closer to what Mario is after. Moving away costs the same,
## so going back and forth earns nothing.
const PROGRESS_REWARD := 0.5

@export var mario: RLMario
@export var target_node: Node3D

var raycast_sensor: Node3D
var start_pos: Vector3

## Distance at the last decision, or -1 before the first one of an episode.
var _previous_distance := -1.0
var current_steps := 0
var current_episode := 1
var last_reward := 0.0
var total_reward := 0.0

func _ready() -> void:
	super._ready()
	add_to_group("AGENT")
	if mario:
		start_pos = mario.global_position

	# RayCast sensor from the godot_rl_agents addon, for environment awareness.
	# duplicate() of an environment also copies the sensor of the original, so reuse it.
	raycast_sensor = get_node_or_null("RaycastSensor")
	if not raycast_sensor:
		var RayCastSensor = load("res://addons/godot_rl_agents/sensors/sensors_3d/RaycastSensor3D.gd")
		raycast_sensor = RayCastSensor.new()
		raycast_sensor.name = "RaycastSensor"
		# Set before add_child(): outside the editor the rays are only built in _ready().
		raycast_sensor.n_rays_width = RAY_COLUMNS
		raycast_sensor.n_rays_height = RAY_ROWS
		raycast_sensor.ray_length = RAY_LENGTH
		add_child(raycast_sensor)

func get_obs() -> Dictionary:
	var obs := []
	if mario and target_node:
		# 1. Spatial awareness (target relative position)
		obs.append_array(scaled_vector(target_node.global_position - mario.global_position, POSITION_SCALE))
		# 2. Physics and internal Mario state
		obs.append_array(_motion_obs())
		# 3. Vision
		obs.append_array(_ray_obs())
	else:
		# Fill with zeros if nodes are missing
		obs.resize(3 + 6 + RAY_COLUMNS * RAY_ROWS)
		obs.fill(0.0)

	return {"obs": obs}

static func scaled_vector(vector: Vector3, divisor: float) -> Array:
	var scaled := (vector / divisor).clampf(-1.0, 1.0)
	return [scaled.x, scaled.y, scaled.z]

## Velocity (3), facing angle, action id and airborne bit.
func _motion_obs() -> Array:
	var obs := scaled_vector(mario.velocity, VELOCITY_SCALE)
	var action := int(mario.action)
	obs.append(wrapf(mario.face_angle, -PI, PI) / PI)
	obs.append(float(action & LibSM64.ACT_ID_MASK) / float(LibSM64.ACT_ID_MASK))
	obs.append(1.0 if action & LibSM64.ACT_FLAG_AIR else 0.0)
	return obs

## Moves the sensor to Mario and reads it. The sensor looks along +Z, while
## Mario's forward direction is (-cos(face_angle), 0, sin(face_angle)).
func _ray_obs() -> Array:
	raycast_sensor.global_position = mario.global_position + Vector3(0.0, RAY_HEIGHT, 0.0)
	raycast_sensor.global_rotation = Vector3(0.0, mario.face_angle - PI / 2.0, 0.0)
	return raycast_sensor.get_observation()

## The keys are in alphabetical order on purpose. A policy outputs one value per key, in
## the order of the action space: gymnasium 1.0, which the training scripts pin, sorts the
## keys, while the ONNX runner inside Godot follows this dictionary. If they disagree, the
## same model presses other buttons in the engine than it did in training.
func get_action_space() -> Dictionary:
	return {
		"button_a": {"size": 1, "action_type": "continuous"},
		"button_b": {"size": 1, "action_type": "continuous"},
		"button_z": {"size": 1, "action_type": "continuous"},
		"stick_x": {"size": 1, "action_type": "continuous"},
		"stick_y": {"size": 1, "action_type": "continuous"}
	}

func set_action(action) -> void:
	if not mario: return

	var stick_x = _read_action_value(action.get("stick_x", 0.0))
	var stick_y = _read_action_value(action.get("stick_y", 0.0))
	var button_a = _read_action_value(action.get("button_a", 0.0))
	var button_b = _read_action_value(action.get("button_b", 0.0))
	var button_z = _read_action_value(action.get("button_z", 0.0))

	mario.rl_stick = Vector2(
		clamp(stick_x, -1.0, 1.0),
		clamp(stick_y, -1.0, 1.0)
	)

	mario.rl_button_a = button_a > 0.0
	mario.rl_button_b = button_b > 0.0
	mario.rl_button_z = button_z > 0.0

func _read_action_value(value) -> float:
	if value is Array:
		return float(value[0]) if value.size() > 0 else 0.0
	return float(value)

func get_reward() -> float:
	# `reward` holds the events since the last read. Once `done` is set, Mario is
	# already back at the spawn, so there is no distance shaping to add.
	var step_reward := reward
	if not done:
		step_reward += _shaping_reward()
		current_steps += 1
		total_reward += step_reward
	last_reward = step_reward
	return step_reward

func _shaping_reward() -> float:
	if not mario or not target_node:
		return 0.0
	return _progress_to(target_node.global_position)

## Reward for how much closer Mario got to [param point] since the last decision.
func _progress_to(point: Vector3) -> float:
	var distance := mario.global_position.distance_to(point)
	var gained := 0.0 if _previous_distance < 0.0 else _previous_distance - distance
	_previous_distance = distance
	return gained * PROGRESS_REWARD

func _physics_process(delta: float) -> void:
	super._physics_process(delta) # counts n_steps, sets needs_reset after reset_after
	_episode_tick()

## Ends and restarts episodes. Agents that share an episode with others override
## this and leave it to their environment.
func _episode_tick() -> void:
	if not mario or not target_node or mario.id < 0:
		return

	if needs_reset:
		if n_steps > reset_after:
			done = true # time limit
		else:
			discard_episode() # reset requested by the trainer or the HUD
		reset()
	elif mario.global_position.distance_to(target_node.global_position) < TARGET_DISTANCE:
		_end_episode(10.0)
	elif mario.global_position.y < FALL_HEIGHT:
		# No penalty: losing the rest of the episode is cost enough.
		_end_episode(0.0)

func _end_episode(final_reward: float) -> void:
	reward += final_reward
	done = true
	reset()

## Forgets what is pending from an episode that is being restarted from outside.
func discard_episode() -> void:
	done = false
	_previous_distance = -1.0
	zero_reward()

## Respawns Mario. Leaves `reward` and `done` alone: sync.gd still has to read them.
func reset() -> void:
	super.reset()
	_previous_distance = -1.0
	current_steps = 0
	current_episode += 1
	total_reward = 0.0
	if mario:
		mario.respawn(start_pos)

		# ChaseMario and BrawlMario need their team appearance again
		if mario.has_method("apply_tint"):
			mario.apply_tint()
		if mario.has_method("apply_team_appearance"):
			mario.apply_team_appearance()
