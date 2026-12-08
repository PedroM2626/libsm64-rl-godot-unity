extends Node3D
## Scene of the engine comparison (see comparison/README.md).
##
## While training, each physics frame is one decision: sync.gd exchanges observations and
## actions, then this node runs the libsm64 ticks of that decision. When playing an ONNX
## policy ("-- --onnx=<file>") the ticks are spread out so that Mario moves in real time.

const Task = preload("res://rl_compare/compare_task.gd")
const CompareAgent = preload("res://rl_compare/compare_agent.gd")
const CompareMario = preload("res://rl_compare/compare_mario.gd")
const SyncScript = preload("res://addons/godot_rl_agents/sync.gd")
const SurfacesHandler = preload("res://addons/libsm64_godot/handlers/libsm64_static_surfaces_handler.gd")
const RLArena = preload("res://rl_common/rl_arena.gd")

## Physics frames per libsm64 tick when playing a policy (60 frames and 30 ticks per second).
const FRAMES_PER_TICK := 2

var _agents: Array[CompareAgent] = []
var _real_time := false
var _frame := 0


func _ready() -> void:
	# After sync.gd, so that the actions of this frame are already set.
	process_physics_priority = 1

	if not RLArena.load_rom():
		push_error("ROM not found: put " + RLArena.ROM_NAME + " in the project folder")
		return
	if not LibSM64Global.init():
		push_error("Failed to init LibSM64")
		return

	_build_course()
	_spawn_agents()

	var sync := SyncScript.new()
	sync.action_repeat = 1
	RLArena.apply_onnx_argument(sync)
	if sync.control_mode == sync.ControlModes.ONNX_INFERENCE:
		_real_time = true
		sync.action_repeat = Task.TICKS_PER_DECISION * FRAMES_PER_TICK
	add_child(sync)


func _physics_process(_delta: float) -> void:
	_frame += 1
	for agent in _agents:
		if agent.needs_reset:
			agent.needs_reset = false
			agent.done = false
			agent.zero_reward()
			agent.restart()
		elif _real_time:
			if agent.ticks_left > 0 and _frame % FRAMES_PER_TICK == 0:
				agent.tick()
		else:
			while agent.ticks_left > 0:
				agent.tick()


func _spawn_agents() -> void:
	for i in Task.AGENTS:
		var mario := CompareMario.new()
		mario.rl_cam_look = Vector2(1.0, 0.0) # libsm64 +z, along the course
		add_child(mario)

		var agent := CompareAgent.new()
		agent.mario = mario
		agent.offset = Vector3(i * Task.ENV_SPACING, 0.0, 0.0)
		add_child(agent)
		agent.spawn()
		_agents.append(agent)


func _build_course() -> void:
	var platform_material := StandardMaterial3D.new()
	platform_material.albedo_color = Color(0.35, 0.6, 0.35)
	var goal_material := StandardMaterial3D.new()
	goal_material.albedo_color = Color(1.0, 0.8, 0.1)

	for i in Task.AGENTS:
		var offset := Vector3(i * Task.ENV_SPACING, 0.0, 0.0)
		for platform in Task.PLATFORMS:
			_add_box(offset + platform[0], platform[1], platform_material)
		# Only a marker: it is not part of the libsm64 world.
		var goal := _make_box(Vector3(0.6, 0.6, 0.6), goal_material)
		add_child(goal)
		goal.global_position = Task.to_godot(offset + Task.GOAL + Vector3(0.0, 0.8, 0.0))

	var margin := Task.DEATH_FLOOR_MARGIN
	var min_x := -margin
	var max_x := (Task.AGENTS - 1) * Task.ENV_SPACING + margin
	var min_z := -margin
	var max_z := Task.GOAL.z + margin
	var death_floor := _add_box(
		Vector3((min_x + max_x) / 2.0, Task.DEATH_FLOOR_Y - 0.5, (min_z + max_z) / 2.0),
		Vector3(max_x - min_x, 1.0, max_z - min_z), null)
	death_floor.visible = false

	var surfaces := SurfacesHandler.new()
	add_child(surfaces)
	surfaces.load_static_surfaces()


## [param center] and [param size] are in libsm64 coordinates.
func _add_box(center: Vector3, size: Vector3, material: Material) -> MeshInstance3D:
	var box := _make_box(Vector3(size.z, size.y, size.x), material)
	box.add_to_group(&"libsm64_static_surfaces")
	add_child(box)
	box.global_position = Task.to_godot(center)
	return box


func _make_box(size: Vector3, material: Material) -> MeshInstance3D:
	var mesh := BoxMesh.new()
	mesh.size = size
	var instance := MeshInstance3D.new()
	instance.mesh = mesh
	instance.material_override = material
	return instance


func _exit_tree() -> void:
	LibSM64Global.terminate()
