extends RefCounted
## One task of the engine comparison, read from comparison/tasks/*.json.
## Everything here is in libsm64 coordinates and units (100 units are 1 m).
## CompareTask.cs is the same code for Unity: keep the two in step.

const OBSERVATION_SIZE := 24
const ACTION_SIZE := 5
## Planets this close to a Mario are part of his collision surfaces,
const PLANET_VIEW := 1500.0
## but only their triangles within this distance of him.
const PLANET_NEAR := 800.0
## Farther than this from every planet, a Mario is lost.
const LOST_DISTANCE := 1500.0
const PLANET_SUBDIVISIONS := 2
const GRID_CELL := 500.0
## Where the ground is sampled around Mario: angle from his facing (degrees), distance.
const PROBES := [
	[0.0, 200.0], [0.0, 400.0], [0.0, 600.0], [45.0, 250.0], [-45.0, 250.0],
	[90.0, 250.0], [-90.0, 250.0], [135.0, 250.0], [-135.0, 250.0], [180.0, 250.0],
]
const PROBE_HEIGHT := 200.0

var agents := 8
var ticks_per_decision := 4
var max_decisions := 400
var spawn := Vector3.ZERO
var waypoints: Array[Vector3] = []
var waypoint_radius := 200.0
var fall_below := 0.0
var rewards := {}
## Static surfaces: three vertices and one surface type per triangle.
var triangles := PackedVector3Array()
var types := PackedInt32Array()
## How many of them to draw: all but the death floor, which comes last.
var drawn_triangles := 0
var planet_centers: Array[Vector3] = []
var planet_radii := PackedFloat32Array()
## World vertices of each planet, three per triangle.
var planet_triangles: Array[PackedVector3Array] = []
## The same planets as shared vertices, three indices and one center per triangle.
var planet_vertices: Array[PackedVector3Array] = []
var planet_indices: Array[PackedInt32Array] = []
var planet_middles: Array[PackedVector3Array] = []

## Floor triangles of the static surfaces by horizontal cell, for the ground samples.
var _grid := {}


static func vector(values: Array) -> Vector3:
	return Vector3(values[0], values[1], values[2])


# Gravity feeds back into the physics, so its math is written out: it is done in double
# precision and in the same order in both engines, whose own vector types differ.

static func unit(v: Vector3) -> Vector3:
	var length := sqrt(float(v.x) * v.x + float(v.y) * v.y + float(v.z) * v.z)
	return Vector3(v.x / length, v.y / length, v.z / length)


static func rotate(q: Quaternion, v: Vector3) -> Vector3:
	var x := float(q.x)
	var y := float(q.y)
	var z := float(q.z)
	var tx := 2.0 * (y * v.z - z * v.y)
	var ty := 2.0 * (z * v.x - x * v.z)
	var tz := 2.0 * (x * v.y - y * v.x)
	return Vector3(
		v.x + q.w * tx + (y * tz - z * ty),
		v.y + q.w * ty + (z * tx - x * tz),
		v.z + q.w * tz + (x * ty - y * tx))


static func conjugate(q: Quaternion) -> Quaternion:
	return Quaternion(-q.x, -q.y, -q.z, q.w)


## The unit quaternion that applies [param b] and then [param a].
static func combine(a: Quaternion, b: Quaternion) -> Quaternion:
	var x := float(a.w) * b.x + float(a.x) * b.w + float(a.y) * b.z - float(a.z) * b.y
	var y := float(a.w) * b.y - float(a.x) * b.z + float(a.y) * b.w + float(a.z) * b.x
	var z := float(a.w) * b.z + float(a.x) * b.y - float(a.y) * b.x + float(a.z) * b.w
	var w := float(a.w) * b.w - float(a.x) * b.x - float(a.y) * b.y - float(a.z) * b.z
	var length := sqrt(x * x + y * y + z * z + w * w)
	return Quaternion(x / length, y / length, z / length, w / length)


## Whole units, halves rounded up.
static func whole(v: Vector3) -> Vector3:
	return Vector3(floor(v.x + 0.5), floor(v.y + 0.5), floor(v.z + 0.5))


func load_file(path: String) -> bool:
	var data = JSON.parse_string(FileAccess.get_file_as_string(path))
	if typeof(data) != TYPE_DICTIONARY:
		return false
	agents = int(data["agents"])
	ticks_per_decision = int(data["ticks_per_decision"])
	max_decisions = int(data["max_decisions"])
	spawn = vector(data["spawn"])
	waypoint_radius = data["waypoint_radius"]
	fall_below = data["fall_below"]
	rewards = data["rewards"]
	for waypoint in data["waypoints"]:
		waypoints.append(vector(waypoint["p"]))

	for box in data.get("boxes", []):
		_add_box(vector(box["center"]), vector(box["size"]))
	var vertices: Array = data.get("vertices", [])
	var indices: Array = data.get("triangles", [])
	var surfaces: Array = data.get("surfaces", [])
	for i in surfaces.size():
		for corner in 3:
			var v := 3 * int(indices[3 * i + corner])
			triangles.append(Vector3(vertices[v], vertices[v + 1], vertices[v + 2]))
		types.append(int(surfaces[i]))
	_build_grid()
	drawn_triangles = types.size()
	if float(data["death_floor"]) > -100000.0:
		_add_death_floor(data["death_floor"])

	for planet in data.get("planets", []):
		var center := vector(planet["center"])
		planet_centers.append(center)
		planet_radii.append(planet["radius"])
		planet_triangles.append(_sphere(center, planet["radius"]))
		_share_vertices(planet_triangles[-1])
	return true


func has_planets() -> bool:
	return not planet_centers.is_empty()


func distance_to_planet(index: int, point: Vector3) -> float:
	return point.distance_to(planet_centers[index]) - planet_radii[index]


## The planet whose surface is closest: its center is where gravity pulls to.
func nearest_planet(point: Vector3) -> int:
	var best := 0
	var best_distance := INF
	for i in planet_centers.size():
		var distance := distance_to_planet(i, point)
		if distance < best_distance:
			best = i
			best_distance = distance
	return best


func up_at(point: Vector3) -> Vector3:
	if not has_planets():
		return Vector3.UP
	return unit(point - planet_centers[nearest_planet(point)])


func is_lost(point: Vector3) -> bool:
	if has_planets():
		return distance_to_planet(nearest_planet(point), point) > LOST_DISTANCE
	return point.y < fall_below


## Distance from [param origin] to the ground below it, or INF.
func ground_distance(origin: Vector3, up: Vector3) -> float:
	if has_planets():
		var closest := INF
		for i in planet_centers.size():
			var x := float(origin.x) - planet_centers[i].x
			var y := float(origin.y) - planet_centers[i].y
			var z := float(origin.z) - planet_centers[i].z
			var b := -(x * up.x + y * up.y + z * up.z)
			var c := x * x + y * y + z * z - float(planet_radii[i]) * planet_radii[i]
			var discriminant := b * b - c
			if discriminant < 0.0:
				continue
			var t := -b - sqrt(discriminant)
			if t < 0.0:
				if c >= 0.0:
					continue
				t = 0.0
			closest = minf(closest, t)
		return closest

	var highest := -INF
	var cell := Vector2i(floori(origin.x / GRID_CELL), floori(origin.z / GRID_CELL))
	for index in _grid.get(cell, []):
		var a := triangles[3 * index]
		var b := triangles[3 * index + 1]
		var c := triangles[3 * index + 2]
		var area := (b.z - c.z) * (a.x - c.x) + (c.x - b.x) * (a.z - c.z)
		if absf(area) < 0.001:
			continue
		var u := ((b.z - c.z) * (origin.x - c.x) + (c.x - b.x) * (origin.z - c.z)) / area
		var v := ((c.z - a.z) * (origin.x - c.x) + (a.x - c.x) * (origin.z - c.z)) / area
		if u < -0.0001 or v < -0.0001 or u + v > 1.0001:
			continue
		var height := u * a.y + v * b.y + (1.0 - u - v) * c.y
		if height <= origin.y and height > highest:
			highest = height
	return origin.y - highest


## [param frame] turns the Mario's own axes into the world's.
func observation(position: Vector3, frame: Quaternion, velocity: Vector3, face_angle: float,
		on_ground: bool, waypoint: int) -> Array:
	var inverse := conjugate(frame)
	var up := rotate(frame, Vector3.UP)
	var current := waypoints[waypoint]
	var following := waypoints[mini(waypoint + 1, waypoints.size() - 1)]
	var to_current := rotate(inverse, current - position) / 2000.0
	var to_following := rotate(inverse, following - current) / 2000.0
	var speed := rotate(inverse, velocity) / 200.0
	var values := [
		to_current.x, to_current.y, to_current.z,
		to_following.x, to_following.y, to_following.z,
		speed.x, speed.y, speed.z,
		sin(face_angle), cos(face_angle),
		clampf((ground_distance(position + up * 50.0, up) - 50.0) / 500.0, 0.0, 1.0),
		1.0 if on_ground else 0.0,
	]
	for probe in PROBES:
		var angle: float = face_angle + deg_to_rad(probe[0])
		var point: Vector3 = position + rotate(frame, Vector3(sin(angle), 0.0, cos(angle)) * float(probe[1])) \
				+ up * PROBE_HEIGHT
		values.append(clampf((PROBE_HEIGHT - ground_distance(point, up)) / 500.0, -1.0, 1.0))
	values.append(float(waypoint) / waypoints.size())
	return values


## Adds a triangle whose winding faces [param outward].
func _add_triangle(into: PackedVector3Array, a: Vector3, b: Vector3, c: Vector3, outward: Vector3) -> void:
	var flipped := (b - a).cross(c - a).dot(outward) < 0.0
	into.append(a)
	into.append(c if flipped else b)
	into.append(b if flipped else c)


func _add_box(center: Vector3, size: Vector3) -> void:
	var half := size / 2.0
	for axis in 3:
		for side in [-1.0, 1.0]:
			var normal := Vector3.ZERO
			normal[axis] = side
			var first := Vector3.ZERO
			first[(axis + 1) % 3] = half[(axis + 1) % 3]
			var second := Vector3.ZERO
			second[(axis + 2) % 3] = half[(axis + 2) % 3]
			var middle := center + normal * half[axis]
			_add_triangle(triangles, middle - first - second, middle + first - second, middle + first + second, normal)
			_add_triangle(triangles, middle - first - second, middle + first + second, middle - first + second, normal)
			types.append(0)
			types.append(0)


## libsm64 treats the space outside its surfaces as a wall, so without a floor far below,
## Mario cannot fall off a platform.
func _add_death_floor(height: float) -> void:
	var low := Vector2(spawn.x, spawn.z)
	var high := low
	for vertex in triangles:
		low = low.min(Vector2(vertex.x, vertex.z))
		high = high.max(Vector2(vertex.x, vertex.z))
	low -= Vector2.ONE * 3000.0
	high += Vector2.ONE * 3000.0
	var a := Vector3(low.x, height, low.y)
	var b := Vector3(high.x, height, low.y)
	var c := Vector3(high.x, height, high.y)
	var d := Vector3(low.x, height, high.y)
	_add_triangle(triangles, a, b, c, Vector3.UP)
	_add_triangle(triangles, a, c, d, Vector3.UP)
	types.append(0)
	types.append(0)


func _build_grid() -> void:
	for index in types.size():
		var a := triangles[3 * index]
		var b := triangles[3 * index + 1]
		var c := triangles[3 * index + 2]
		var normal := (b - a).cross(c - a)
		if normal.y <= 0.01 * normal.length():
			continue
		var low := a.min(b).min(c)
		var high := a.max(b).max(c)
		for x in range(floori(low.x / GRID_CELL), floori(high.x / GRID_CELL) + 1):
			for z in range(floori(low.z / GRID_CELL), floori(high.z / GRID_CELL) + 1):
				var cell := Vector2i(x, z)
				if not _grid.has(cell):
					_grid[cell] = []
				_grid[cell].append(index)


func _share_vertices(corners: PackedVector3Array) -> void:
	var seen := {}
	var vertices := PackedVector3Array()
	var indices := PackedInt32Array()
	var middles := PackedVector3Array()
	for corner in corners:
		if not seen.has(corner):
			seen[corner] = vertices.size()
			vertices.append(corner)
		indices.append(seen[corner])
	for i in range(0, corners.size(), 3):
		middles.append(whole((corners[i] + corners[i + 1] + corners[i + 2]) / 3.0))
	planet_vertices.append(vertices)
	planet_indices.append(indices)
	planet_middles.append(middles)


## Icosphere, with vertices rounded to whole units so that neighbors share them.
func _sphere(center: Vector3, radius: float) -> PackedVector3Array:
	var t := (1.0 + sqrt(5.0)) / 2.0
	var corners: Array[Vector3] = [
		Vector3(-1, t, 0), Vector3(1, t, 0), Vector3(-1, -t, 0), Vector3(1, -t, 0),
		Vector3(0, -1, t), Vector3(0, 1, t), Vector3(0, -1, -t), Vector3(0, 1, -t),
		Vector3(t, 0, -1), Vector3(t, 0, 1), Vector3(-t, 0, -1), Vector3(-t, 0, 1),
	]
	var faces := [
		[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
		[1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
		[3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
		[4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
	]
	var current: Array = []
	for face in faces:
		current.append([corners[face[0]].normalized(), corners[face[1]].normalized(), corners[face[2]].normalized()])
	for level in PLANET_SUBDIVISIONS:
		var finer: Array = []
		for face in current:
			var ab: Vector3 = (face[0] + face[1]).normalized()
			var bc: Vector3 = (face[1] + face[2]).normalized()
			var ca: Vector3 = (face[2] + face[0]).normalized()
			finer.append([face[0], ab, ca])
			finer.append([face[1], bc, ab])
			finer.append([face[2], ca, bc])
			finer.append([ab, bc, ca])
		current = finer
	var result := PackedVector3Array()
	for face in current:
		var a := whole(center + face[0] * radius)
		var b := whole(center + face[1] * radius)
		var c := whole(center + face[2] * radius)
		_add_triangle(result, a, b, c, (a + b + c) / 3.0 - center)
	return result
