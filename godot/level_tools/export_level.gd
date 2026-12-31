extends SceneTree
## Writes the static surfaces and planets of a scene and the places of its nodes, in libsm64 coordinates.
## LevelExporter.cs does the same for Unity. comparison/export_level.py runs both and turns
## the result into a task file:
##
##   godot --headless --path godot --script res://level_tools/export_level.gd -- <scene> <out.json>
##
## The scene is not added to the tree, so none of its scripts start.

const Surfaces = preload("res://addons/libsm64_godot/handlers/libsm64_surface_handler_base.gd")
const STATIC_GROUP := &"libsm64_static_surfaces"
const MOVING_GROUP := &"libsm64_surface_objects"

var _objects := []
var _nodes := []
var _planets := []
var _warnings := []


func _initialize() -> void:
	var args := OS.get_cmdline_user_args()
	if args.size() != 2:
		_fail("Usage: -- <scene> <out.json>")
		return
	var packed := load(args[0]) as PackedScene
	var root: Node = packed.instantiate() if packed else null
	if not root:
		_fail("Could not open the scene " + args[0])
		return
	_visit(root, root, Transform3D.IDENTITY)
	root.free()

	var out := FileAccess.open(args[1], FileAccess.WRITE)
	if not out:
		_fail("Could not write " + args[1])
		return
	out.store_string(JSON.stringify({"engine": "godot", "scene": args[0], "objects": _objects,
			"nodes": _nodes, "planets": _planets, "warnings": _warnings}, "", true, true))
	out.close()
	quit()


func _fail(message: String) -> void:
	printerr(message)
	quit(1)


# Outside the tree there are no global transforms, so they are worked out on the way down.
func _visit(node: Node, root: Node, parent: Transform3D) -> void:
	var place := parent
	if node is Node3D:
		place = node.transform if node.top_level else parent * node.transform
		var path := str(root.get_path_to(node)) if node != root else str(root.name)
		_nodes.append({"path": path, "p": _to_sm64(place.origin)})
		if node.is_in_group(MOVING_GROUP):
			_warnings.append("%s moves in the game and was left out" % path)
		if node.is_in_group(STATIC_GROUP):
			_add_surfaces(node, path, place)
		if node.has_method(&"planet_data"):
			_add_planet(node, path, place)
	for child in node.get_children():
		_visit(child, root, place)


func _add_surfaces(node: Node3D, path: String, place: Transform3D) -> void:
	var faces := PackedVector3Array()
	if not (node is MeshInstance3D and not node.mesh):
		faces = Surfaces.get_faces_from_node(node)
	if faces.is_empty():
		_warnings.append("%s has no faces that can be read" % path)
		return
	var triangles := []
	for i in range(0, faces.size(), 3):
		# libsm64 winds its triangles the other way, as in LibSM64SurfaceArray.add_triangle.
		for corner in [1, 0, 2]:
			for value in _to_sm64(place * faces[i + corner]):
				triangles.append(floori(value + 0.5))
	var properties := Surfaces.find_surface_properties(node)
	_objects.append({
		"path": path,
		"surface": properties.surface_type if properties else 0,
		"terrain": properties.terrain_type if properties else 0,
		"force": properties.force if properties else 0,
		"triangles": triangles,
	})


func _add_planet(node: Node3D, path: String, place: Transform3D) -> void:
	var planet: Dictionary = node.planet_data()
	planet["path"] = path
	planet["center"] = _to_sm64(place.origin)
	# Where the axes of libsm64 end up, to see how the planet is turned and scaled.
	planet["axes"] = []
	for axis in [Vector3(0.0, 0.0, 1.0), Vector3(0.0, 1.0, 0.0), Vector3(-1.0, 0.0, 0.0)]:
		var turned: Vector3 = place.basis * axis
		planet["axes"].append_array([turned.z, turned.y, -turned.x])
	_planets.append(planet)


func _to_sm64(point: Vector3) -> Array:
	return [point.z * 100.0, point.y * 100.0, -point.x * 100.0]
