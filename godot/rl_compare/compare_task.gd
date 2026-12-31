@tool # For the planets that level_tools/level_planet.gd shows in the editor.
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
## Shapes of a planet.
const SPHERE := 0
const BOX := 1
const TORUS := 2
const HOLLOW := 3
## The longest edge of the triangles of a box, and how many pieces the others are cut into.
const BOX_CELL := 200.0
const TORUS_RING := 24
const TORUS_TUBE := 12
const HOLLOW_RINGS := 8
const HOLLOW_SEGMENTS := 20
## Gravity on a Mario in the air, in libsm64 units per tick. A planet's strength scales it.
const GRAVITY := 4.0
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
## How far a planet reaches from its center, for the camera.
var planet_radii := PackedFloat32Array()
var planet_shapes := PackedInt32Array()
## Sphere: its radius. Box: half its size. Torus: the radius of the ring and of the tube.
## Hollow sphere: the outer and the inner radius, and the half angle of its opening in degrees.
var planet_sizes: Array[Vector3] = []
## Gravity relative to libsm64's. A hollow planet has another one inside, and gravity can
## fade with the distance from the surface (to nothing at [member planet_falloffs]).
var planet_strengths := PackedFloat32Array()
var planet_inner_strengths := PackedFloat32Array()
var planet_falloffs := PackedFloat32Array()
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
		var shape := _shape_named(planet.get("shape", "sphere"))
		var size := Vector3.ZERO
		var reach := 0.0
		match shape:
			BOX:
				size = vector(planet["size"]) / 2.0
				reach = size.length()
			TORUS:
				size = Vector3(planet["major"], planet["minor"], 0.0)
				reach = size.x + size.y
			HOLLOW:
				size = Vector3(planet["radius"], planet["inner"], planet.get("opening", 40.0))
				reach = size.x
			_:
				size = Vector3(planet["radius"], 0.0, 0.0)
				reach = size.x
		planet_centers.append(center)
		planet_shapes.append(shape)
		planet_sizes.append(size)
		planet_radii.append(reach)
		var strength := float(planet.get("strength", 1.0))
		planet_strengths.append(strength)
		planet_inner_strengths.append(float(planet.get("inner_strength", strength)))
		planet_falloffs.append(float(planet.get("falloff", 0.0)))
		planet_triangles.append(_planet_mesh(shape, center, size))
		_share_vertices(planet_triangles[-1])
	return true


func _shape_named(name: String) -> int:
	var index := ["sphere", "box", "torus", "hollow"].find(name)
	assert(index >= 0, "Unknown planet shape " + name)
	return maxi(index, 0)


func has_planets() -> bool:
	return not planet_centers.is_empty()


func distance_to_planet(index: int, point: Vector3) -> float:
	if planet_shapes[index] == SPHERE:
		return point.distance_to(planet_centers[index]) - planet_sizes[index].x
	return field(index, point)[0]


## The planet whose surface is closest: that is the one whose gravity pulls.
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
	var index := nearest_planet(point)
	if planet_shapes[index] == SPHERE:
		return unit(point - planet_centers[index])
	return field(index, point)[1]


## How strong gravity is at [param point], relative to libsm64's.
func strength_at(point: Vector3) -> float:
	var index := nearest_planet(point)
	var here := field(index, point)
	var strength := float(planet_inner_strengths[index] if here[2] else planet_strengths[index])
	var falloff := float(planet_falloffs[index])
	if falloff > 0.0:
		strength *= maxf(0.0, 1.0 - maxf(here[0], 0.0) / falloff)
	return strength


## How far [param point] is from the surface of a planet (negative inside it), which way is
## up there and whether it is in the cavity of a hollow planet, where up is toward the center.
## Gravity feeds back into the physics, so this is written out in double precision.
func field(index: int, point: Vector3) -> Array:
	var center := planet_centers[index]
	var size := planet_sizes[index]
	var x := float(point.x) - center.x
	var y := float(point.y) - center.y
	var z := float(point.z) - center.z
	match planet_shapes[index]:
		BOX:
			var wx := x - clampf(x, -size.x, size.x)
			var wy := y - clampf(y, -size.y, size.y)
			var wz := z - clampf(z, -size.z, size.z)
			var length := sqrt(wx * wx + wy * wy + wz * wz)
			if length > 0.0:
				return [length, Vector3(wx / length, wy / length, wz / length), false]
			# Inside the box: out through the nearest face.
			var px := size.x - absf(x)
			var py := size.y - absf(y)
			var pz := size.z - absf(z)
			if px <= py and px <= pz:
				return [-px, Vector3(1.0 if x >= 0.0 else -1.0, 0.0, 0.0), false]
			if py <= pz:
				return [-py, Vector3(0.0, 1.0 if y >= 0.0 else -1.0, 0.0), false]
			return [-pz, Vector3(0.0, 0.0, 1.0 if z >= 0.0 else -1.0), false]
		TORUS:
			var rho := sqrt(x * x + z * z)
			var rx := 1.0
			var rz := 0.0
			if rho > 0.000001:
				rx = x / rho
				rz = z / rho
			var wx := x - rx * size.x
			var wz := z - rz * size.x
			var length := sqrt(wx * wx + y * y + wz * wz)
			if length < 0.000001:
				return [-size.y, Vector3.UP, false]
			return [length - size.y, Vector3(wx / length, y / length, wz / length), false]
		HOLLOW:
			var length := sqrt(x * x + y * y + z * z)
			if length < 0.000001:
				return [size.y, Vector3.UP, true]
			if length >= (size.x + size.y) / 2.0:
				return [length - size.x, Vector3(x / length, y / length, z / length), false]
			return [size.y - length, Vector3(-x / length, -y / length, -z / length), true]
	return [point.distance_to(center) - size.x, unit(point - center), false]


func is_lost(point: Vector3) -> bool:
	if has_planets():
		return distance_to_planet(nearest_planet(point), point) > LOST_DISTANCE
	return point.y < fall_below


## Distance from [param origin] to the ground below it, or INF.
func ground_distance(origin: Vector3, up: Vector3) -> float:
	if has_planets():
		var closest := INF
		for i in planet_centers.size():
			closest = minf(closest, _ground_below_planet(i, origin, up))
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


## Distance along -[param up] from [param origin] to the surface of a planet, or INF.
func _ground_below_planet(index: int, origin: Vector3, up: Vector3) -> float:
	var center := planet_centers[index]
	var size := planet_sizes[index]
	var x := float(origin.x) - center.x
	var y := float(origin.y) - center.y
	var z := float(origin.z) - center.z
	var radius := size.x
	match planet_shapes[index]:
		BOX:
			# The ray against the three pairs of faces.
			var near := -INF
			var far := INF
			var position := [x, y, z]
			var direction := [-float(up.x), -float(up.y), -float(up.z)]
			for axis in 3:
				var low: float = -size[axis] - position[axis]
				var high: float = size[axis] - position[axis]
				if absf(direction[axis]) < 0.000000000001:
					if low > 0.0 or high < 0.0:
						return INF
					continue
				var a: float = low / direction[axis]
				var b: float = high / direction[axis]
				near = maxf(near, minf(a, b))
				far = minf(far, maxf(a, b))
			if near > far or far < 0.0:
				return INF
			return maxf(near, 0.0)
		TORUS:
			# Sphere tracing: the distance to the torus is the length of a safe step.
			var travelled := 0.0
			for step in 48:
				var px := x - up.x * travelled
				var py := y - up.y * travelled
				var pz := z - up.z * travelled
				var rho := sqrt(px * px + pz * pz)
				var distance := sqrt((rho - size.x) * (rho - size.x) + py * py) - size.y
				if distance < 0.5:
					return travelled
				travelled += distance
				if travelled > 2000.0:
					return INF
			return INF
		HOLLOW:
			var squared := x * x + y * y + z * z
			if squared < (size.x + size.y) * (size.x + size.y) / 4.0:
				# In the cavity the ground is the inside of the inner sphere.
				var inner := size.y
				var beyond := squared - inner * inner
				if beyond >= 0.0:
					return 0.0
				var along := -(x * up.x + y * up.y + z * up.z)
				return -along + sqrt(along * along - beyond)
	var b := -(x * up.x + y * up.y + z * up.z)
	var c := x * x + y * y + z * z - radius * radius
	var discriminant := b * b - c
	if discriminant < 0.0:
		return INF
	var t := -b - sqrt(discriminant)
	if t < 0.0:
		if c >= 0.0:
			return INF
		t = 0.0
	return t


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


func _planet_mesh(shape: int, center: Vector3, size: Vector3) -> PackedVector3Array:
	match shape:
		BOX:
			return _box_mesh(center, size)
		TORUS:
			return _torus_mesh(center, size.x, size.y)
		HOLLOW:
			return _hollow_mesh(center, size.x, size.y, size.z)
	return _sphere(center, size.x)


## A box cut into squares, so that every triangle is near whoever stands on it.
func _box_mesh(center: Vector3, half: Vector3) -> PackedVector3Array:
	var result := PackedVector3Array()
	for axis in 3:
		var u := (axis + 1) % 3
		var v := (axis + 2) % 3
		var cuts_u := maxi(1, ceili(2.0 * half[u] / BOX_CELL))
		var cuts_v := maxi(1, ceili(2.0 * half[v] / BOX_CELL))
		for side in [-1.0, 1.0]:
			var normal := Vector3.ZERO
			normal[axis] = side
			for i in cuts_u:
				for j in cuts_v:
					var corners := []
					for corner in [[0, 0], [1, 0], [1, 1], [0, 1]]:
						var point := [float(center.x), float(center.y), float(center.z)]
						point[axis] += side * half[axis]
						point[u] += -half[u] + 2.0 * half[u] * (i + corner[0]) / cuts_u
						point[v] += -half[v] + 2.0 * half[v] * (j + corner[1]) / cuts_v
						corners.append(whole(Vector3(point[0], point[1], point[2])))
					_add_triangle(result, corners[0], corners[1], corners[2], normal)
					_add_triangle(result, corners[0], corners[2], corners[3], normal)
	return result


## A ring of a tube, around the y axis.
func _torus_mesh(center: Vector3, major: float, minor: float) -> PackedVector3Array:
	var result := PackedVector3Array()
	var points := []
	for i in TORUS_RING:
		var theta := TAU * i / TORUS_RING
		var row := []
		for j in TORUS_TUBE:
			var phi := TAU * j / TORUS_TUBE
			var radius := major + minor * cos(phi)
			row.append(whole(Vector3(center.x + radius * cos(theta), center.y + minor * sin(phi),
					center.z + radius * sin(theta))))
		points.append(row)
	for i in TORUS_RING:
		for j in TORUS_TUBE:
			var a: Vector3 = points[i][j]
			var b: Vector3 = points[(i + 1) % TORUS_RING][j]
			var c: Vector3 = points[(i + 1) % TORUS_RING][(j + 1) % TORUS_TUBE]
			var d: Vector3 = points[i][(j + 1) % TORUS_TUBE]
			_add_triangle(result, a, b, c, _away_from_tube(center, major, (a + b + c) / 3.0))
			_add_triangle(result, a, c, d, _away_from_tube(center, major, (a + c + d) / 3.0))
	return result


func _away_from_tube(center: Vector3, major: float, point: Vector3) -> Vector3:
	var x := float(point.x) - center.x
	var z := float(point.z) - center.z
	var rho := sqrt(x * x + z * z)
	return Vector3(x - x / rho * major, point.y - center.y, z - z / rho * major)


## Two spheres with an opening around the +y pole, joined by a lip. The outer one faces
## out, the inner one faces the center.
func _hollow_mesh(center: Vector3, outer: float, inner: float, opening: float) -> PackedVector3Array:
	var result := PackedVector3Array()
	var start := opening * (PI / 180.0)
	var outside := []
	var inside := []
	for k in HOLLOW_RINGS + 1:
		var alpha := start + (PI - start) * k / HOLLOW_RINGS
		var outer_row := []
		var inner_row := []
		for l in HOLLOW_SEGMENTS:
			var lambda := TAU * l / HOLLOW_SEGMENTS
			var dx := sin(alpha) * cos(lambda)
			var dy := cos(alpha)
			var dz := sin(alpha) * sin(lambda)
			outer_row.append(whole(Vector3(center.x + outer * dx, center.y + outer * dy, center.z + outer * dz)))
			inner_row.append(whole(Vector3(center.x + inner * dx, center.y + inner * dy, center.z + inner * dz)))
		outside.append(outer_row)
		inside.append(inner_row)
	for k in HOLLOW_RINGS:
		for l in HOLLOW_SEGMENTS:
			var n := (l + 1) % HOLLOW_SEGMENTS
			for rows in [[outside, 1.0], [inside, -1.0]]:
				var a: Vector3 = rows[0][k][l]
				var b: Vector3 = rows[0][k][n]
				var c: Vector3 = rows[0][k + 1][n]
				var d: Vector3 = rows[0][k + 1][l]
				_add_visible(result, a, b, c, (a + b + c) / 3.0 - center, rows[1])
				_add_visible(result, a, c, d, (a + c + d) / 3.0 - center, rows[1])
	# The lip, facing the opening.
	for l in HOLLOW_SEGMENTS:
		var n := (l + 1) % HOLLOW_SEGMENTS
		var middle := TAU * (l + 0.5) / HOLLOW_SEGMENTS
		var toward := Vector3(-cos(start) * cos(middle), sin(start), -cos(start) * sin(middle))
		var a: Vector3 = outside[0][l]
		var b: Vector3 = outside[0][n]
		var c: Vector3 = inside[0][n]
		var d: Vector3 = inside[0][l]
		_add_visible(result, a, b, c, toward, 1.0)
		_add_visible(result, a, c, d, toward, 1.0)
	return result


## Adds the triangle, unless two of its corners are the same (at the pole).
func _add_visible(into: PackedVector3Array, a: Vector3, b: Vector3, c: Vector3, outward: Vector3, facing: float) -> void:
	if a == b or b == c or a == c:
		return
	_add_triangle(into, a, b, c, outward * facing)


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
