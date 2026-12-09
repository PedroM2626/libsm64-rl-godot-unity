extends MeshInstance3D
## One Mario driven straight through libsm64, in libsm64 coordinates and units.
##
## libsm64 only knows gravity along -y. Under planet gravity, each Mario therefore has his
## own copy of the nearby planets, turned around him every tick so that down is -y for
## libsm64; [member frame] turns that libsm64 world back into the task's.
## CompareMario.cs is the same code for Unity: keep the two in step.

const Task = preload("res://rl_compare/compare_task.gd")
static var MATERIAL: StandardMaterial3D = preload("res://addons/libsm64_godot/libsm64_mario/libsm64_mario_default_material.tres")

const ACT_FLAG_AIR := 0x800
## Radians that gravity may turn in one tick.
const MAX_TURN := PI / 18.0
## Distance between the copies of the planets, one per Mario.
const ANCHOR_SPACING := 10000.0
const TICKS_PER_SECOND := 30.0

var task: Task
var index := 0
## Position in the task's world.
var location := Vector3.ZERO
var frame := Quaternion()
var face_angle := 0.0
var action := 0

var _velocity := Vector3.ZERO # in libsm64's world, units per tick
var _id := -1
var _surfaces := -1
var _anchor := Vector3.ZERO
var _draw := DisplayServer.get_name() != "headless"
var _scale: float = LibSM64.scale_factor


static func make_surfaces(triangles: PackedVector3Array, types: PackedInt32Array, scale: float) -> LibSM64SurfaceArray:
	var surfaces := LibSM64SurfaceArray.new()
	for i in types.size():
		# add_triangle() takes Godot coordinates with the first two corners swapped, and
		# truncates: the quarter unit keeps whole numbers whole.
		surfaces.add_triangle(_surface_vertex(triangles[3 * i + 1], scale),
				_surface_vertex(triangles[3 * i], scale),
				_surface_vertex(triangles[3 * i + 2], scale), types[i])
	return surfaces


static func _surface_vertex(vertex: Vector3, scale: float) -> Vector3:
	var whole := Task.whole(vertex)
	return to_godot(whole + whole.sign() * 0.25, scale)


## libsm64-godot maps a libsm64 position (x, y, z) to Godot's (-z, y, x), in meters.
static func to_godot(value: Vector3, scale: float) -> Vector3:
	return Vector3(-value.z, value.y, value.x) / scale


static func from_godot(value: Vector3, scale: float) -> Vector3:
	return Vector3(value.z, value.y, -value.x) * scale


func spawn() -> void:
	despawn()
	location = task.spawn
	frame = Quaternion()
	face_angle = 0.0
	action = 0
	_velocity = Vector3.ZERO
	var start := task.spawn
	if task.has_planets():
		frame = Quaternion(Vector3.UP, task.up_at(location))
		_anchor = Vector3(index * ANCHOR_SPACING, 0.0, 0.0)
		_place_planets()
		start = _anchor
	_id = LibSM64.mario_create(to_godot(start, _scale))


func despawn() -> void:
	if _id >= 0:
		LibSM64.mario_delete(_id)
		_id = -1
	if _surfaces >= 0:
		LibSM64.surface_object_delete(_surfaces)
		_surfaces = -1


## One libsm64 tick (1/30 s) with the camera looking along +z.
func tick(stick: Vector2, button_a: bool, button_b: bool, button_z: bool) -> void:
	if task.has_planets():
		_scale_gravity()
		_turn_gravity()
		_place_planets()
		LibSM64.set_mario_position(_id, to_godot(_anchor, _scale))

	var inputs := LibSM64MarioInputs.new()
	inputs.cam_look = Vector2(1.0, 0.0)
	inputs.stick = stick
	inputs.button_a = button_a
	inputs.button_b = button_b
	inputs.button_z = button_z
	# The mesh of Mario is only needed to draw him, and building it costs more than the tick.
	var state: LibSM64MarioState
	var mesh: Array
	if _draw:
		var output := LibSM64.mario_tick(_id, inputs)
		state = output[0]
		mesh = output[1]
	else:
		state = LibSM64.mario_tick_state(_id, inputs)

	var moved_to := from_godot(state.position, _scale)
	if task.has_planets():
		location += Task.rotate(frame, moved_to - _anchor)
	else:
		location = moved_to
	_velocity = from_godot(state.velocity, _scale) / TICKS_PER_SECOND
	face_angle = state.face_angle
	action = state.action
	if _draw:
		_update_mesh(mesh, moved_to)


func on_ground() -> bool:
	return action & ACT_FLAG_AIR == 0


## In the air, adds or takes away part of libsm64's gravity, as the planet below says.
func _scale_gravity() -> void:
	if action & ACT_FLAG_AIR == 0:
		return
	var strength := task.strength_at(location)
	if strength == 1.0:
		return
	var velocity := Vector3(_velocity.x, _velocity.y - (strength - 1.0) * Task.GRAVITY, _velocity.z)
	var forward_speed := velocity.x * sin(face_angle) + velocity.z * cos(face_angle)
	LibSM64.set_mario_velocity(_id, to_godot(velocity, _scale) * TICKS_PER_SECOND)
	LibSM64.set_mario_forward_velocity(_id, forward_speed * TICKS_PER_SECOND / _scale)
	_velocity = velocity


func _turn_gravity() -> void:
	var target := task.up_at(location)
	var current := Task.rotate(frame, Vector3.UP)
	var x := float(current.y) * target.z - float(current.z) * target.y
	var y := float(current.z) * target.x - float(current.x) * target.z
	var z := float(current.x) * target.y - float(current.y) * target.x
	var sine := sqrt(x * x + y * y + z * z)
	var cosine := float(current.x) * target.x + float(current.y) * target.y + float(current.z) * target.z
	var angle := atan2(sine, cosine)
	if angle < 0.0001:
		return
	var axis := Task.rotate(frame, Vector3.RIGHT)
	if sine >= 0.000001:
		axis = Vector3(x / sine, y / sine, z / sine)
	var half := minf(angle, MAX_TURN) / 2.0
	var turned := Task.combine(Quaternion(axis.x * sin(half), axis.y * sin(half), axis.z * sin(half), cos(half)), frame)

	# On the ground Mario turns with the planet. In the air he keeps his momentum in the
	# task's world, which is what lets him jump from one planet to another.
	if action & ACT_FLAG_AIR != 0:
		var velocity := Task.rotate(Task.conjugate(turned), Task.rotate(frame, _velocity))
		var forward := Task.rotate(Task.conjugate(turned),
				Task.rotate(frame, Vector3(sin(face_angle), 0.0, cos(face_angle))))
		if Vector2(forward.x, forward.z).length() > 0.001:
			face_angle = atan2(forward.x, forward.z)
			LibSM64.set_mario_face_angle(_id, face_angle)
		var forward_speed := velocity.x * sin(face_angle) + velocity.z * cos(face_angle)
		LibSM64.set_mario_velocity(_id, to_godot(velocity, _scale) * TICKS_PER_SECOND)
		LibSM64.set_mario_forward_velocity(_id, forward_speed * TICKS_PER_SECOND / _scale)
		_velocity = velocity
	frame = turned


func _place_planets() -> void:
	var surfaces := LibSM64SurfaceArray.new()
	var nearest := task.nearest_planet(location)
	var added := 0
	for planet in task.planet_centers.size():
		if planet == nearest or task.distance_to_planet(planet, location) <= Task.PLANET_VIEW:
			added += _add_planet(surfaces, planet, Task.PLANET_NEAR)
	if added == 0:
		_add_planet(surfaces, nearest, INF)
	if _surfaces >= 0:
		LibSM64.surface_object_delete(_surfaces)
	_surfaces = LibSM64.surface_object_create(Vector3.ZERO, Quaternion(), surfaces)


## Adds the triangles of a planet near Mario, turned into his libsm64 world. Returns how many.
func _add_planet(surfaces: LibSM64SurfaceArray, planet: int, reach: float) -> int:
	# The rotation matrix of the inverse of the frame, in double precision.
	var qx := -float(frame.x)
	var qy := -float(frame.y)
	var qz := -float(frame.z)
	var qw := float(frame.w)
	var m00 := 1.0 - 2.0 * (qy * qy + qz * qz)
	var m01 := 2.0 * (qx * qy - qw * qz)
	var m02 := 2.0 * (qx * qz + qw * qy)
	var m10 := 2.0 * (qx * qy + qw * qz)
	var m11 := 1.0 - 2.0 * (qx * qx + qz * qz)
	var m12 := 2.0 * (qy * qz - qw * qx)
	var m20 := 2.0 * (qx * qz - qw * qy)
	var m21 := 2.0 * (qy * qz + qw * qx)
	var m22 := 1.0 - 2.0 * (qx * qx + qy * qy)

	var vertices: PackedVector3Array = task.planet_vertices[planet]
	var indices: PackedInt32Array = task.planet_indices[planet]
	var middles: PackedVector3Array = task.planet_middles[planet]
	var turned := PackedVector3Array() # in the form add_triangle() takes
	turned.resize(vertices.size())
	var done := PackedByteArray()
	done.resize(vertices.size())
	var added := 0
	for triangle in middles.size():
		var middle := middles[triangle]
		var dx := float(middle.x) - location.x
		var dy := float(middle.y) - location.y
		var dz := float(middle.z) - location.z
		if dx * dx + dy * dy + dz * dz > reach * reach:
			continue
		for corner in 3:
			var i := indices[3 * triangle + corner]
			if done[i] == 0:
				done[i] = 1
				var x := float(vertices[i].x) - location.x
				var y := float(vertices[i].y) - location.y
				var z := float(vertices[i].z) - location.z
				var wx := floorf(m00 * x + m01 * y + m02 * z + _anchor.x + 0.5)
				var wy := floorf(m10 * x + m11 * y + m12 * z + _anchor.y + 0.5)
				var wz := floorf(m20 * x + m21 * y + m22 * z + _anchor.z + 0.5)
				turned[i] = to_godot(Vector3(wx + 0.25 * signf(wx), wy + 0.25 * signf(wy), wz + 0.25 * signf(wz)), _scale)
		surfaces.add_triangle(turned[indices[3 * triangle + 1]], turned[indices[3 * triangle]],
				turned[indices[3 * triangle + 2]])
		added += 1
	return added


## [param local] is where Mario is in libsm64's world.
func _update_mesh(arrays: Array, local: Vector3) -> void:
	if arrays.is_empty() or arrays[Mesh.ARRAY_VERTEX].is_empty():
		return
	var array_mesh := mesh as ArrayMesh
	if array_mesh == null:
		array_mesh = ArrayMesh.new()
		mesh = array_mesh
		MATERIAL.next_pass.albedo_texture = LibSM64Global.mario_texture
	array_mesh.clear_surfaces()
	array_mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
	set_surface_override_material(0, MATERIAL)

	if task.has_planets():
		# From this Mario's libsm64 world to the task's, both seen in Godot axes.
		var axis_swapped := Vector3(-frame.z, frame.y, frame.x)
		var turn := Quaternion(axis_swapped.x, axis_swapped.y, axis_swapped.z, frame.w)
		global_transform = Transform3D(Basis(turn), to_godot(location, _scale) - turn * to_godot(local, _scale))
