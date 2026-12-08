extends LibSM64Mario
class_name RLMario

var rl_stick := Vector2.ZERO
var rl_cam_look := Vector2(0, -1)
var rl_button_a := false
var rl_button_b := false
var rl_button_z := false

var _ticked_since_spawn := false

func _ready() -> void:
	super._ready()
	# Observations and episode checks must see the simulation, not a render blend of two ticks.
	interpolate = false

func _physics_process(delta: float) -> void:
	super._physics_process(delta)
	if id >= 0:
		# LibSM64Mario only copies position and velocity in _process().
		_update_lerped_members_from_mario_state(1.0)

func create() -> void:
	super.create()
	_ticked_since_spawn = false

func _tick() -> void:
	super._tick()
	_ticked_since_spawn = true

## Replaces this Mario with a fresh one at [param spawn_position]. Teleporting is
## not enough: it keeps the action, health and speed of the previous episode.
func respawn(spawn_position: Vector3) -> void:
	rl_stick = Vector2.ZERO
	rl_button_a = false
	rl_button_b = false
	rl_button_z = false

	if id < 0:
		global_position = spawn_position
	elif not _ticked_since_spawn:
		# Deleting a Mario that never ticked crashes libsm64, and it is still pristine.
		teleport(spawn_position)
	else:
		delete()
		global_position = spawn_position
		global_rotation = Vector3.ZERO
		create()
		# create() keeps these cached values of the old Mario until the next tick.
		_velocity = Vector3.ZERO
		_forward_velocity = 0.0
		_action = LibSM64.ActionFlags.ACT_UNINITIALIZED
		_flags = 0 as LibSM64.MarioFlags
		_health = FULL_HEALTH

func _make_mario_inputs() -> LibSM64MarioInputs:
	var mario_inputs := LibSM64MarioInputs.new()

	mario_inputs.stick = rl_stick
	mario_inputs.cam_look = rl_cam_look

	mario_inputs.button_a = rl_button_a
	mario_inputs.button_b = rl_button_b
	mario_inputs.button_z = rl_button_z

	return mario_inputs
