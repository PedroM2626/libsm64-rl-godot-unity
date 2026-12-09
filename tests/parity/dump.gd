extends SceneTree
## Prints what compare_task.gd computes for a task and a list of Mario states.
## Program.cs does the same with CompareTask.cs; tests/test_engines.py compares the two.
##
##   godot --headless --path godot --script <this file> -- <task.json> <cases.json> <out.json>


func _initialize() -> void:
	var args := OS.get_cmdline_user_args()
	var task = load("res://rl_compare/compare_task.gd").new()
	if not task.load_file(args[0]):
		push_error("Could not read " + args[0])
		quit(1)
		return

	var results := []
	for state in JSON.parse_string(FileAccess.get_file_as_string(args[1])):
		var position := _vector(state["position"])
		var f: Array = state["frame"]
		var up: Vector3 = task.up_at(position)
		results.append({
			"observation": task.observation(position, Quaternion(f[0], f[1], f[2], f[3]),
					_vector(state["velocity"]), state["face_angle"], state["on_ground"], int(state["waypoint"])),
			"up": [up.x, up.y, up.z],
			"lost": task.is_lost(position),
			"strength": task.strength_at(position) if task.has_planets() else 1.0,
		})

	var planets := []
	for planet in task.planet_triangles:
		planets.append(_flat(planet))
	var out := FileAccess.open(args[2], FileAccess.WRITE)
	out.store_string(JSON.stringify({"triangles": _flat(task.triangles), "planets": planets, "cases": results},
			"", true, true))
	out.close()
	quit()


func _vector(values: Array) -> Vector3:
	return Vector3(values[0], values[1], values[2])


func _flat(points: PackedVector3Array) -> Array:
	var values := []
	for point in points:
		values.append_array([point.x, point.y, point.z])
	return values
