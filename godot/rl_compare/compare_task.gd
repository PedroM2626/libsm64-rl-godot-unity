extends RefCounted
## The task of the engine comparison. It is mirrored by
## unity/Assets/ParkourRL/Scripts/Compare/CompareTask.cs: keep both files in step.
##
## Coordinates are those of libsm64, in meters: y is up and the course runs along +z.

const AGENTS := 8
## Distance between the copies of the course, along x.
const ENV_SPACING := 16.0
const TICKS_PER_DECISION := 4
const DECISION_SECONDS := TICKS_PER_DECISION / 30.0
const MAX_DECISIONS := 300

const SPAWN := Vector3(0.0, 0.0, -2.0)
const GOAL := Vector3(0.0, 1.0, 18.0)
const GOAL_RADIUS := 1.5
const FALL_HEIGHT := -5.0
## Top of the floor under the course: libsm64 only lets Mario move above some surface.
const DEATH_FLOOR_Y := -15.0
const DEATH_FLOOR_MARGIN := 20.0
## Center and size of each platform.
const PLATFORMS := [
	[Vector3(0.0, -0.5, 0.0), Vector3(8.0, 1.0, 8.0)],
	[Vector3(0.0, 0.0, 9.0), Vector3(6.0, 1.0, 6.0)],
	[Vector3(0.0, 0.5, 17.0), Vector3(6.0, 1.0, 6.0)],
]

const STEP_PENALTY := -0.02
const GOAL_REWARD := 10.0
const FALL_REWARD := -10.0

const POSITION_SCALE := 20.0
const VELOCITY_SCALE := 20.0
const HEIGHT_SCALE := 5.0
const OBSERVATION_SIZE := 13


## libsm64-godot maps a libsm64 position (x, y, z) to Godot's (-z, y, x).
static func to_godot(position: Vector3) -> Vector3:
	return Vector3(-position.z, position.y, position.x)


static func from_godot(position: Vector3) -> Vector3:
	return Vector3(position.z, position.y, -position.x)


## Height of the surface under [param position], relative to the course.
static func floor_height(position: Vector3) -> float:
	var height := DEATH_FLOOR_Y
	for platform in PLATFORMS:
		var center: Vector3 = platform[0]
		var half: Vector3 = platform[1] / 2.0
		var top := center.y + half.y
		if absf(position.x - center.x) <= half.x and absf(position.z - center.z) <= half.z \
				and top <= position.y + 0.1:
			height = maxf(height, top)
	return height


static func observation(position: Vector3, velocity: Vector3, face_angle: float) -> Array:
	var to_goal := ((GOAL - position) / POSITION_SCALE).clampf(-1.0, 1.0)
	var place := (position / POSITION_SCALE).clampf(-1.0, 1.0)
	var speed := (velocity / VELOCITY_SCALE).clampf(-1.0, 1.0)
	var height := position.y - floor_height(position)
	return [
		to_goal.x, to_goal.y, to_goal.z,
		place.x, place.y, place.z,
		speed.x, speed.y, speed.z,
		sin(face_angle), cos(face_angle),
		clampf(height / HEIGHT_SCALE, 0.0, 1.0),
		1.0 if height < 0.05 else 0.0,
	]
