extends SceneTree
## Builds an editable scene from the pieces that comparison/import_scene.py writes.
## LevelImporter.cs does the same for Unity.
##
##   godot --headless --path godot --script res://level_tools/import_level.gd -- <pieces.json> <out.tscn>

const PropertiesComponent = preload("res://addons/libsm64_godot/components/libsm64_surface_properties_component.gd")
const SurfacesHandler = preload("res://addons/libsm64_godot/handlers/libsm64_static_surfaces_handler.gd")
const PLANET_SCRIPT := "res://level_tools/level_planet.gd"
const STATIC_GROUP := &"libsm64_static_surfaces"

var _root: Node3D
var _materials := {}
var _properties := {}


func _initialize() -> void:
	var args := OS.get_cmdline_user_args()
	if args.size() != 2:
		_fail("Usage: -- <pieces.json> <out.tscn>")
		return
	var data = JSON.parse_string(FileAccess.get_file_as_string(args[0]))
	if typeof(data) != TYPE_DICTIONARY:
		_fail("Could not read " + args[0])
		return

	_root = Node3D.new()
	_root.name = data["name"]
	_add(_root, SurfacesHandler.new(), "LibSM64StaticSurfacesHandler")
	var light := DirectionalLight3D.new()
	light.rotation_degrees = Vector3(-50.0, -30.0, 0.0)
	_add(_root, light, "DirectionalLight3D")
	var surfaces := Node3D.new()
	_add(_root, surfaces, "Surfaces")
	for piece in data["pieces"]:
		_add_piece(surfaces, piece)
	if data["planets"]:
		# Loaded only here, because players exported before planets do not have it.
		var script = load(PLANET_SCRIPT)
		if not script:
			_fail("This player was exported without %s. Use the editor or export it again" % PLANET_SCRIPT)
			return
		var planets := Node3D.new()
		_add(_root, planets, "Planets")
		for planet in data["planets"]:
			_add_planet(planets, planet, script)
	var markers := Node3D.new()
	_add(_root, markers, "Markers")
	for marker in data["markers"]:
		var node := Marker3D.new()
		node.position = _to_godot(marker["p"])
		_add(markers, node, marker["name"])

	var packed := PackedScene.new()
	var error := packed.pack(_root)
	if error == OK:
		error = ResourceSaver.save(packed, args[1])
	_root.free()
	if error != OK:
		_fail("Could not save %s: %s" % [args[1], error_string(error)])
		return
	quit()


func _fail(message: String) -> void:
	printerr(message)
	quit(1)


func _add(parent: Node, node: Node, called: String) -> void:
	node.name = called
	parent.add_child(node)
	node.owner = _root # Only the nodes with an owner are saved.


func _add_piece(parent: Node, piece: Dictionary) -> void:
	var node := MeshInstance3D.new()
	node.position = _to_godot(piece["center"])
	if piece["box"]:
		var box := BoxMesh.new()
		box.size = Vector3(piece["size"][2], piece["size"][1], piece["size"][0]) / 100.0
		node.mesh = box
	else:
		node.mesh = _mesh(piece["vertices"], piece["triangles"])
	var surface := int(piece["surface"])
	if not _materials.has(surface):
		var material := StandardMaterial3D.new()
		material.albedo_color = Color(piece["color"][0], piece["color"][1], piece["color"][2])
		_materials[surface] = material
	node.material_override = _materials[surface]
	node.add_to_group(STATIC_GROUP, true)
	_add(parent, node, piece["name"])
	if surface != 0:
		if not _properties.has(surface):
			var properties := LibSM64SurfaceProperties.new()
			properties.surface_type = surface
			_properties[surface] = properties
		var component := PropertiesComponent.new()
		component.surface_properties = _properties[surface]
		_add(node, component, "SurfaceProperties")


func _add_planet(parent: Node, planet: Dictionary, script: Script) -> void:
	var node := MeshInstance3D.new()
	node.set_script(script)
	node.position = _to_godot(planet["center"])
	node.shape = script.SHAPES.find(planet["shape"])
	node.color = Color(planet["color"][0], planet["color"][1], planet["color"][2])
	node.size = Vector3(planet["size"][2], planet["size"][1], planet["size"][0]) / 100.0
	for length in ["radius", "major", "minor", "inner", "falloff"]:
		node.set(length, planet[length] / 100.0)
	for number in ["opening", "strength", "inner_strength"]:
		node.set(number, planet[number])
	node.rebuild()
	_add(parent, node, planet["name"])


func _mesh(vertices: Array, triangles: Array) -> ArrayMesh:
	var tool := SurfaceTool.new()
	tool.begin(Mesh.PRIMITIVE_TRIANGLES)
	tool.set_smooth_group(-1) # flat
	for i in range(0, triangles.size(), 3):
		# The other winding, as in export_level.gd.
		for corner in [1, 0, 2]:
			var v := 3 * int(triangles[i + corner])
			tool.add_vertex(_to_godot(vertices.slice(v, v + 3)))
	tool.generate_normals()
	return tool.commit()


func _to_godot(p: Array) -> Vector3:
	return Vector3(-p[2], p[1], p[0]) / 100.0
