extends RefCounted
## Prepares the static geometry shared by the RL scenes.

const SURFACES_GROUP := &"libsm64_static_surfaces"
## libsm64 treats the space outside its surfaces as a wall, so without a floor far
## below the arenas Mario cannot fall off a platform.
const DEATH_FLOOR_Y := -15.0
const DEATH_FLOOR_MARGIN := 20.0
const ROM_NAME := "baserom.us.z64"

## Loads the ROM from the project folder, the working directory or next to the executable.
static func load_rom() -> bool:
	var beside_executable := OS.get_executable_path().get_base_dir().path_join(ROM_NAME)
	for path in ["res://" + ROM_NAME, ROM_NAME, beside_executable]:
		if FileAccess.file_exists(path) and LibSM64Global.load_rom_file(path):
			return true
	return false

## "-- --onnx=<file>" on the command line plays a trained policy instead of waiting for a
## trainer. Call before the sync node initializes. Needs Godot .NET.
static func apply_onnx_argument(sync: Node) -> void:
	for argument in OS.get_cmdline_user_args():
		if argument.begins_with("--onnx="):
			sync.control_mode = sync.ControlModes.ONNX_INFERENCE
			sync.onnx_model_path = argument.trim_prefix("--onnx=")

## Call once every environment is in place and before load_static_surfaces().
static func prepare(root: Node3D) -> void:
	var bounds := AABB()
	var has_bounds := false
	for node in root.get_tree().get_nodes_in_group(SURFACES_GROUP):
		var mesh_instance := node as MeshInstance3D
		if not mesh_instance or not mesh_instance.mesh:
			continue
		# The ray sensors only see physics bodies.
		mesh_instance.create_trimesh_collision()
		var box := mesh_instance.global_transform * mesh_instance.mesh.get_aabb()
		bounds = bounds.merge(box) if has_bounds else box
		has_bounds = true
	if not has_bounds:
		return

	var plane := PlaneMesh.new()
	plane.size = Vector2(bounds.size.x, bounds.size.z) + Vector2.ONE * 2.0 * DEATH_FLOOR_MARGIN
	var death_floor := MeshInstance3D.new()
	death_floor.name = "DeathFloor"
	death_floor.mesh = plane
	death_floor.visible = false
	root.add_child(death_floor)
	var center := bounds.get_center()
	death_floor.global_position = Vector3(center.x, DEATH_FLOOR_Y, center.z)
	# Added to the group after the loop, so it gets no collision body and the rays ignore it.
	death_floor.add_to_group(SURFACES_GROUP)
