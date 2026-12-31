@tool
extends MeshInstance3D
## A planet of a comparison task, to be edited in a scene. comparison/import_scene.py makes
## them and export_level.py turns them back into a task. LevelPlanet.cs does the same for Unity.
##
## Lengths are in meters. The gravity only exists in the task: this node just shows the
## surface that the task will have. A planet may be scaled, but only as far as it keeps its shape.

const Task = preload("res://rl_compare/compare_task.gd")
const SHAPES := ["sphere", "box", "torus", "hollow"]

@export_enum("Sphere", "Box", "Torus", "Hollow") var shape := 0:
	set(value):
		shape = value
		_changed()
@export var color := Color(0.7, 0.7, 0.7):
	set(value):
		color = value
		_changed()
## Of a sphere, or the outside of a hollow one.
@export_range(0.01, 100.0, 0.01, "or_greater") var radius := 6.0:
	set(value):
		radius = value
		_changed()

@export_group("Box")
@export var size := Vector3(6.0, 6.0, 6.0):
	set(value):
		size = value
		_changed()

@export_group("Torus")
## From the center to the middle of the tube.
@export_range(0.01, 100.0, 0.01, "or_greater") var major := 5.0:
	set(value):
		major = value
		_changed()
## Of the tube.
@export_range(0.01, 100.0, 0.01, "or_greater") var minor := 2.0:
	set(value):
		minor = value
		_changed()

@export_group("Hollow")
## Radius of the cavity.
@export_range(0.01, 100.0, 0.01, "or_greater") var inner := 4.5:
	set(value):
		inner = value
		_changed()
## Half the angle of the opening at the top, in degrees.
@export_range(1.0, 179.0, 0.1) var opening := 40.0:
	set(value):
		opening = value
		_changed()

@export_group("Gravity")
## Relative to the gravity of the game.
@export var strength := 1.0
## In the cavity of a hollow planet.
@export var inner_strength := 1.0
## Distance from the surface where gravity ends, or 0 if it does not fade.
@export_range(0.0, 100.0, 0.01, "or_greater") var falloff := 0.0

var _dirty := false


func _ready() -> void:
	rebuild()


## Several properties may change at once.
func _changed() -> void:
	if is_inside_tree() and not _dirty:
		_dirty = true
		rebuild.call_deferred()


## The shape in the form of a task, in libsm64 units and axes.
func planet_data() -> Dictionary:
	return {
		"shape": SHAPES[shape],
		"radius": radius * 100.0,
		"size": [size.z * 100.0, size.y * 100.0, size.x * 100.0],
		"major": major * 100.0,
		"minor": minor * 100.0,
		"inner": inner * 100.0,
		"opening": opening,
		"strength": strength,
		"inner_strength": inner_strength,
		"falloff": falloff * 100.0,
	}


func rebuild() -> void:
	_dirty = false
	var dimensions := Vector3(radius, 0.0, 0.0)
	match shape:
		Task.BOX:
			dimensions = Vector3(size.z, size.y, size.x) / 2.0
		Task.TORUS:
			dimensions = Vector3(major, minor, 0.0)
		Task.HOLLOW:
			dimensions = Vector3(radius, inner, 0.0)
	dimensions *= 100.0
	if shape == Task.HOLLOW:
		dimensions.z = opening
	var corners: PackedVector3Array = Task.new()._planet_mesh(shape, Vector3.ZERO, dimensions)
	var tool := SurfaceTool.new()
	tool.begin(Mesh.PRIMITIVE_TRIANGLES)
	tool.set_smooth_group(-1) # flat
	for i in range(0, corners.size(), 3):
		# The other winding, as in export_level.gd.
		for corner in [1, 0, 2]:
			var p := corners[i + corner]
			tool.add_vertex(Vector3(-p.z, p.y, p.x) / 100.0)
	tool.generate_normals()
	mesh = tool.commit()
	var material := StandardMaterial3D.new()
	material.albedo_color = color
	material_override = material
