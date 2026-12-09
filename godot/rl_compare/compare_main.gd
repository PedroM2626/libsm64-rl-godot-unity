extends Node3D
## Scene of the engine comparison (see comparison/README.md). "--task=<file>" selects one of
## comparison/tasks; without it, the editor uses the parkour task.
##
## While training, each physics frame is one decision: sync.gd exchanges observations and
## actions, then this node runs the libsm64 ticks of that decision. When playing an ONNX
## policy ("-- --onnx=<file>") the ticks are spread out so that Mario moves in real time.

const Task = preload("res://rl_compare/compare_task.gd")
const CompareAgent = preload("res://rl_compare/compare_agent.gd")
const CompareMario = preload("res://rl_compare/compare_mario.gd")
const SyncScript = preload("res://addons/godot_rl_agents/sync.gd")
const RLArena = preload("res://rl_common/rl_arena.gd")

## Physics frames per libsm64 tick when playing a policy (60 frames and 30 ticks per second).
const FRAMES_PER_TICK := 2

var _task := Task.new()
var _agents: Array[CompareAgent] = []
var _real_time := false
var _frame := 0


func _ready() -> void:
	# After sync.gd, so that the actions of this frame are already set.
	process_physics_priority = 1

	var path := _task_path()
	if not _task.load_file(path):
		push_error("Cannot read the task file " + path)
		get_tree().quit(1)
		return
	if not RLArena.load_rom():
		push_error("ROM not found: put " + RLArena.ROM_NAME + " in the project folder")
		return
	if not LibSM64Global.init():
		push_error("Failed to init LibSM64")
		return

	# Every Mario shares the static surfaces: libsm64 Marios do not collide with each other.
	LibSM64.static_surfaces_load(CompareMario.make_surfaces(_task.triangles, _task.types, LibSM64.scale_factor))
	if DisplayServer.get_name() != "headless":
		_build_view()
	for i in _task.agents:
		_spawn_agent(i)

	var sync := SyncScript.new()
	sync.action_repeat = 1
	RLArena.apply_onnx_argument(sync)
	if sync.control_mode == sync.ControlModes.ONNX_INFERENCE:
		_real_time = true
		sync.action_repeat = _task.ticks_per_decision * FRAMES_PER_TICK
	add_child(sync)


func _task_path() -> String:
	for argument in OS.get_cmdline_args() + OS.get_cmdline_user_args():
		if argument.begins_with("--task="):
			return argument.trim_prefix("--task=")
	return ProjectSettings.globalize_path("res://").path_join("../comparison/tasks/parkour.json")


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


func _spawn_agent(index: int) -> void:
	var mario := CompareMario.new()
	mario.task = _task
	mario.index = index
	add_child(mario)

	var agent := CompareAgent.new()
	agent.task = _task
	agent.mario = mario
	add_child(agent)
	agent.restart()
	_agents.append(agent)


## Meshes of the surfaces, markers on the waypoints and a camera that sees all of it.
## None of this is part of the libsm64 world.
func _build_view() -> void:
	var bounds := AABB(_to_view(_task.spawn), Vector3.ZERO)
	if _task.drawn_triangles > 0:
		_add_mesh(_task.triangles.slice(0, 3 * _task.drawn_triangles), Color(0.35, 0.6, 0.35))
	for i in _task.planet_centers.size():
		_add_mesh(_task.planet_triangles[i], Color.from_hsv(0.08 + 0.23 * i, 0.55, 0.75))
	for vertex in _task.triangles.slice(0, 3 * _task.drawn_triangles):
		bounds = bounds.expand(_to_view(vertex))
	for i in _task.planet_centers.size():
		var radius := _task.planet_radii[i] / LibSM64.scale_factor
		var center := _to_view(_task.planet_centers[i])
		bounds = bounds.expand(center + Vector3.ONE * radius).expand(center - Vector3.ONE * radius)

	for i in _task.waypoints.size():
		var goal := i == _task.waypoints.size() - 1
		var marker := MeshInstance3D.new()
		var box := BoxMesh.new()
		box.size = Vector3.ONE * (0.6 if goal else 0.2)
		marker.mesh = box
		var material := StandardMaterial3D.new()
		material.albedo_color = Color(1.0, 0.8, 0.1) if goal else Color(1.0, 1.0, 1.0)
		marker.material_override = material
		add_child(marker)
		marker.global_position = _to_view(_task.waypoints[i] + _task.up_at(_task.waypoints[i]) * 80.0)

	var camera: Camera3D = $Camera3D
	var radius := bounds.size.length() / 2.0
	var direction := Vector3(0.35, 0.65, 1.0).normalized()
	camera.global_position = bounds.get_center() + direction * radius / tan(deg_to_rad(camera.fov) / 2.0) * 0.9
	camera.look_at(bounds.get_center())
	camera.far = 20.0 * radius


func _to_view(point: Vector3) -> Vector3:
	return CompareMario.to_godot(point, LibSM64.scale_factor)


func _add_mesh(triangles: PackedVector3Array, color: Color) -> void:
	var tool := SurfaceTool.new()
	tool.begin(Mesh.PRIMITIVE_TRIANGLES)
	for i in range(0, triangles.size(), 3):
		var a := _to_view(triangles[i])
		var b := _to_view(triangles[i + 1])
		var c := _to_view(triangles[i + 2])
		tool.set_normal((b - a).cross(c - a).normalized())
		# Godot's front faces are clockwise.
		for vertex in [a, c, b]:
			tool.add_vertex(vertex)
	var material := StandardMaterial3D.new()
	material.albedo_color = color
	var instance := MeshInstance3D.new()
	instance.mesh = tool.commit()
	instance.material_override = material
	add_child(instance)


func _exit_tree() -> void:
	LibSM64Global.terminate()
