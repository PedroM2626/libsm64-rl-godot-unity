//! The comparison task without a game engine: many Marios stepped straight through libsm64.
//!
//! The rules are those of compare_task.gd and CompareTask.cs. Keep the three in step.
//! Coordinates and units are libsm64's (100 units are 1 m). Python (engine.py) loads libsm64,
//! builds the static triangles and calls this library through ctypes.
//!
//! libsm64 keeps its state in globals, so a process can hold only one environment, used
//! from one thread.

mod planets;

use planets::Planet;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};

const OBSERVATION_SIZE: usize = 24;
const ACTION_SIZE: usize = 5;
const ACT_FLAG_AIR: u32 = 0x800;
const GRID_CELL: f32 = 500.0;
const PROBE_HEIGHT: f32 = 200.0;
const GEOMETRY_VERTICES: usize = 3 * 1024;
/// Planets this close to a Mario are part of his collision surfaces,
const PLANET_VIEW: f64 = 1500.0;
/// but only their triangles within this distance of him.
const PLANET_NEAR: f64 = 800.0;
/// Farther than this from every planet, a Mario is lost.
const LOST_DISTANCE: f64 = 1500.0;
/// Distance between the places in libsm64's world where each Mario has his planets.
const ANCHOR_SPACING: f32 = 10000.0;
/// Gravity on a Mario in the air, in units per tick.
const GRAVITY: f64 = 4.0;
/// Radians that gravity may turn in one tick.
const MAX_TURN: f64 = std::f64::consts::PI / 18.0;
const UP: V3 = [0.0, 1.0, 0.0];
const TEXTURE_BYTES: usize = 4 * 64 * 11 * 64;
/// Where the ground is sampled around Mario: angle from his facing (degrees), distance.
const PROBES: [(f32, f32); 10] = [
    (0.0, 200.0), (0.0, 400.0), (0.0, 600.0), (45.0, 250.0), (-45.0, 250.0),
    (90.0, 250.0), (-90.0, 250.0), (135.0, 250.0), (-135.0, 250.0), (180.0, 250.0),
];

type V3 = [f32; 3];
/// A unit quaternion: x, y, z, w.
type Quaternion = [f32; 4];
const IDENTITY: Quaternion = [0.0, 0.0, 0.0, 1.0];

#[repr(C)]
struct Surface {
    kind: i16,
    force: i16,
    terrain: u16,
    vertices: [[i32; 3]; 3],
}

/// A surface object that stays at the origin.
#[repr(C)]
struct SurfaceObject {
    position: V3,
    rotation: V3,
    count: u32,
    surfaces: *const Surface,
}

#[repr(C)]
struct Inputs {
    cam_look: [f32; 2],
    stick: [f32; 2],
    a: u8,
    b: u8,
    z: u8,
}

#[repr(C)]
#[derive(Default)]
struct State {
    position: V3,
    velocity: V3,
    face_angle: f32,
    forward_velocity: f32,
    health: i16,
    action: u32,
    anim_id: i32,
    anim_frame: i16,
    flags: u32,
    particle_flags: u32,
    invinc_timer: i16,
}

#[repr(C)]
struct Geometry {
    position: *mut f32,
    normal: *mut f32,
    color: *mut f32,
    uv: *mut f32,
    triangles: u16,
}

/// The functions of libsm64 that the environment uses, resolved by the caller.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Sm64 {
    global_init: unsafe extern "C" fn(*const u8, *mut u8),
    global_terminate: unsafe extern "C" fn(),
    static_surfaces_load: unsafe extern "C" fn(*const c_void, u32),
    mario_create: unsafe extern "C" fn(f32, f32, f32) -> i32,
    mario_tick: unsafe extern "C" fn(i32, *const c_void, *mut c_void, *mut c_void),
    mario_delete: unsafe extern "C" fn(i32),
    set_position: unsafe extern "C" fn(i32, f32, f32, f32),
    set_face_angle: unsafe extern "C" fn(i32, f32),
    set_velocity: unsafe extern "C" fn(i32, f32, f32, f32),
    set_forward_velocity: unsafe extern "C" fn(i32, f32),
    surface_object_create: unsafe extern "C" fn(*const c_void) -> u32,
    surface_object_delete: unsafe extern "C" fn(u32),
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Task {
    agents: u32,
    ticks_per_decision: u32,
    max_decisions: u32,
    waypoint_count: u32,
    planet_count: u32,
    triangle_count: u32,
    /// Triangles that count as ground for the observations: all but the death floor, which is last.
    ground_count: u32,
    /// Whether libsm64 needs somewhere to write Mario's mesh. The one of build_sm64.py does not.
    mesh: u32,
    spawn: V3,
    waypoint_radius: f32,
    fall_below: f32,
    progress: f32,
    step: f32,
    waypoint: f32,
    goal: f32,
    fall: f32,
}

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn length(v: V3) -> f32 {
    dot(v, v).sqrt()
}

// Gravity feeds back into the physics, so its math is written out in double precision and in
// the same order as in the other engines.

fn rotate(q: Quaternion, v: V3) -> V3 {
    let [x, y, z, w] = q.map(f64::from);
    let v = v.map(f64::from);
    let tx = 2.0 * (y * v[2] - z * v[1]);
    let ty = 2.0 * (z * v[0] - x * v[2]);
    let tz = 2.0 * (x * v[1] - y * v[0]);
    [
        (v[0] + w * tx + (y * tz - z * ty)) as f32,
        (v[1] + w * ty + (z * tx - x * tz)) as f32,
        (v[2] + w * tz + (x * ty - y * tx)) as f32,
    ]
}

fn conjugate(q: Quaternion) -> Quaternion {
    [-q[0], -q[1], -q[2], q[3]]
}

/// The unit quaternion that applies b and then a.
fn combine(a: Quaternion, b: Quaternion) -> Quaternion {
    let (a, b) = (a.map(f64::from), b.map(f64::from));
    let x = a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1];
    let y = a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0];
    let z = a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3];
    let w = a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2];
    let length = (x * x + y * y + z * z + w * w).sqrt();
    [x, y, z, w].map(|value| (value / length) as f32)
}

/// The shortest turn from +y to the direction.
fn turn_from_up(to: V3) -> Quaternion {
    let [x, y, z] = to.map(f64::from);
    if y < -0.999999 {
        return [1.0, 0.0, 0.0, 0.0];
    }
    let length = (z * z + x * x + (1.0 + y) * (1.0 + y)).sqrt();
    [(z / length) as f32, 0.0, (-x / length) as f32, ((1.0 + y) / length) as f32]
}

/// libsm64-godot speaks meters, so in Godot every position is divided and multiplied back in
/// 32 bits. This repeats that, to the last bit.
fn as_godot_reports(v: V3) -> V3 {
    v.map(|x| x / 100.0 * 100.0)
}

// The same for velocities, whose unit in Godot is the meter per second.

fn velocity_as_godot_reports(v: V3) -> V3 {
    v.map(|x| (x as f64 / (100.0 * (1.0 / 30.0))) as f32 * 100.0 / 30.0)
}

fn velocity_as_godot_sets(v: V3) -> V3 {
    v.map(|x| x / 100.0 * 30.0 * (100.0 * (1.0 / 30.0)) as f32)
}

fn forward_speed_as_godot_sets(value: f64) -> f32 {
    let units_per_second = (value * 30.0 / 100.0) as f32 * 100.0;
    (units_per_second as f64 * (1.0 / 30.0)) as f32
}

/// Floor triangles by horizontal cell, for the ground samples.
struct Ground {
    low: [i32; 2],
    size: [i32; 2],
    cells: Vec<Vec<[V3; 3]>>,
}

impl Ground {
    fn cell(value: f32) -> i32 {
        (value / GRID_CELL).floor() as i32
    }

    fn new(triangles: &[[V3; 3]]) -> Self {
        let floors: Vec<_> = triangles
            .iter()
            .filter(|t| {
                let normal = cross(sub(t[1], t[0]), sub(t[2], t[0]));
                normal[1] > 0.01 * length(normal)
            })
            .map(|t| {
                let range = |axis: usize| {
                    let low = t[0][axis].min(t[1][axis]).min(t[2][axis]);
                    let high = t[0][axis].max(t[1][axis]).max(t[2][axis]);
                    (Self::cell(low), Self::cell(high))
                };
                (t, range(0), range(2))
            })
            .collect();
        let low = [
            floors.iter().map(|f| f.1 .0).min().unwrap_or(0),
            floors.iter().map(|f| f.2 .0).min().unwrap_or(0),
        ];
        let size = [
            floors.iter().map(|f| f.1 .1).max().unwrap_or(-1) - low[0] + 1,
            floors.iter().map(|f| f.2 .1).max().unwrap_or(-1) - low[1] + 1,
        ];
        let mut cells = vec![Vec::new(); (size[0] * size[1]) as usize];
        for (triangle, xs, zs) in floors {
            for x in xs.0..=xs.1 {
                for z in zs.0..=zs.1 {
                    cells[((x - low[0]) * size[1] + z - low[1]) as usize].push(*triangle);
                }
            }
        }
        Ground { low, size, cells }
    }

    /// Distance from the origin to the ground below it, or infinity. The math is in double
    /// precision, as in the other engines: a probe can be level with the top of a platform.
    fn distance(&self, origin: V3) -> f32 {
        let x = Self::cell(origin[0]) - self.low[0];
        let z = Self::cell(origin[2]) - self.low[1];
        if x < 0 || z < 0 || x >= self.size[0] || z >= self.size[1] {
            return f32::INFINITY;
        }
        let origin = origin.map(f64::from);
        let mut highest = f64::NEG_INFINITY;
        for triangle in &self.cells[(x * self.size[1] + z) as usize] {
            let [a, b, c] = triangle.map(|v| v.map(f64::from));
            let area = (b[2] - c[2]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[2] - c[2]);
            if area.abs() < 0.001 {
                continue;
            }
            let (dx, dz) = (origin[0] - c[0], origin[2] - c[2]);
            let u = ((b[2] - c[2]) * dx + (c[0] - b[0]) * dz) / area;
            let v = ((c[2] - a[2]) * dx + (a[0] - c[0]) * dz) / area;
            if u < -0.0001 || v < -0.0001 || u + v > 1.0001 {
                continue;
            }
            let height = u * a[1] + v * b[1] + (1.0 - u - v) * c[1];
            if height <= origin[1] && height > highest {
                highest = height;
            }
        }
        (origin[1] - highest) as f32
    }
}

struct Mario {
    id: i32,
    position: V3, // in the task's world
    moved: V3,    // in the last decision
    velocity: V3, // in libsm64's world, units per tick
    /// Turns libsm64's world, where down is -y, into the task's.
    frame: Quaternion,
    face_angle: f32,
    on_ground: bool,
    decisions: u32,
    waypoint: usize,
    last_distance: f32,
}

impl Default for Mario {
    fn default() -> Self {
        Mario {
            id: -1,
            position: [0.0; 3],
            moved: [0.0; 3],
            velocity: [0.0; 3],
            frame: IDENTITY,
            face_angle: 0.0,
            on_ground: true,
            decisions: 0,
            waypoint: 0,
            last_distance: 0.0,
        }
    }
}

impl Mario {
    fn set_velocity(&mut self, sm64: &Sm64, velocity: V3, yaw: f64) {
        let forward = velocity[0] as f64 * yaw.sin() + velocity[2] as f64 * yaw.cos();
        let [x, y, z] = velocity_as_godot_sets(velocity);
        unsafe {
            (sm64.set_velocity)(self.id, x, y, z);
            (sm64.set_forward_velocity)(self.id, forward_speed_as_godot_sets(forward));
        }
        self.velocity = velocity;
    }
}

pub struct Env {
    sm64: Sm64,
    task: Task,
    waypoints: Vec<V3>,
    ground: Ground,
    planets: Vec<Planet>,
    marios: Vec<Mario>,
    // Kept between ticks to save allocations.
    surfaces: Vec<Surface>,
    turned: Vec<Option<[i32; 3]>>,
    // Mario's mesh, which nobody reads. Empty when libsm64 can do without it.
    mesh: Vec<f32>,
    // libsm64 may read the ROM after its start.
    _rom: Vec<u8>,
}

static IN_USE: AtomicBool = AtomicBool::new(false);

impl Env {
    /// Where a Mario is in libsm64's world when there are planets.
    fn anchor(index: usize) -> V3 {
        [index as f32 * ANCHOR_SPACING, 0.0, 0.0]
    }

    /// Starts an episode. False when there is no floor under the spawn.
    fn spawn(&mut self, index: usize) -> bool {
        let position = self.task.spawn;
        let old = self.marios[index].id;
        if old >= 0 {
            unsafe { (self.sm64.mario_delete)(old) };
        }
        self.marios[index] = Mario {
            id: -1,
            position,
            last_distance: length(sub(position, self.waypoints[0])),
            ..Mario::default()
        };
        let create = self.sm64.mario_create;
        let id = if self.planets.is_empty() {
            unsafe { create(position[0], position[1], position[2]) }
        } else {
            self.marios[index].frame = turn_from_up(planets::up_at(&self.planets, position));
            let start = Self::anchor(index);
            self.with_planets(index, |_, _| unsafe { create(start[0], start[1], start[2]) })
        };
        self.marios[index].id = id;
        id >= 0
    }

    fn decide(&mut self, index: usize, action: &[f32]) {
        // The camera looks along +z.
        let inputs = Inputs {
            cam_look: [0.0, 1.0],
            stick: [action[0].clamp(-1.0, 1.0), action[1].clamp(-1.0, 1.0)],
            a: (action[2] > 0.0) as u8,
            b: (action[3] > 0.0) as u8,
            z: (action[4] > 0.0) as u8,
        };
        let before = self.marios[index].position;
        for _ in 0..self.task.ticks_per_decision {
            if self.planets.is_empty() {
                let state = self.tick(index, &inputs);
                self.marios[index].position = as_godot_reports(state.position);
                continue;
            }
            self.scale_gravity(index);
            self.turn_gravity(index);
            let anchor = Self::anchor(index);
            let state = self.with_planets(index, |env, id| {
                unsafe { (env.sm64.set_position)(id, anchor[0], anchor[1], anchor[2]) };
                env.tick(index, &inputs)
            });
            let mario = &mut self.marios[index];
            let step = sub(as_godot_reports(state.position), anchor);
            mario.position = add(mario.position, rotate(mario.frame, step));
            mario.velocity = velocity_as_godot_reports(state.velocity);
        }
        let mario = &mut self.marios[index];
        mario.moved = sub(mario.position, before);
    }

    fn tick(&mut self, index: usize, inputs: &Inputs) -> State {
        // Start of each part of the mesh: positions, normals, colors and texture coordinates.
        let mesh = &mut self.mesh;
        let [position, normal, color, uv] = [0, 1, 2, 3].map(|part| {
            mesh.get_mut(part * 3 * GEOMETRY_VERTICES).map_or(std::ptr::null_mut(), |start| start as *mut f32)
        });
        let mut geometry = Geometry { position, normal, color, uv, triangles: 0 };
        let mario = &mut self.marios[index];
        let mut state = State::default();
        unsafe {
            (self.sm64.mario_tick)(
                mario.id,
                inputs as *const Inputs as *const c_void,
                &mut state as *mut State as *mut c_void,
                &mut geometry as *mut Geometry as *mut c_void,
            );
        }
        mario.face_angle = state.face_angle;
        mario.on_ground = state.action & ACT_FLAG_AIR == 0;
        state
    }

    /// In the air, adds or takes away part of libsm64's gravity, as the planet below says.
    fn scale_gravity(&mut self, index: usize) {
        let mario = &mut self.marios[index];
        if mario.on_ground {
            return;
        }
        let strength = planets::strength_at(&self.planets, mario.position);
        if strength == 1.0 {
            return;
        }
        let mut velocity = mario.velocity;
        velocity[1] = (velocity[1] as f64 - (strength - 1.0) * GRAVITY) as f32;
        mario.set_velocity(&self.sm64, velocity, mario.face_angle as f64);
    }

    fn turn_gravity(&mut self, index: usize) {
        let mario = &mut self.marios[index];
        let target = planets::up_at(&self.planets, mario.position).map(f64::from);
        let current = rotate(mario.frame, UP).map(f64::from);
        let x = current[1] * target[2] - current[2] * target[1];
        let y = current[2] * target[0] - current[0] * target[2];
        let z = current[0] * target[1] - current[1] * target[0];
        let sine = (x * x + y * y + z * z).sqrt();
        let cosine = current[0] * target[0] + current[1] * target[1] + current[2] * target[2];
        let angle = sine.atan2(cosine);
        if angle < 0.0001 {
            return;
        }
        let axis = if sine >= 0.000001 {
            [(x / sine) as f32, (y / sine) as f32, (z / sine) as f32]
        } else {
            rotate(mario.frame, [1.0, 0.0, 0.0])
        };
        let (sin, cos) = (angle.min(MAX_TURN) / 2.0).sin_cos();
        let [x, y, z] = axis.map(|value| (value as f64 * sin) as f32);
        let turned = combine([x, y, z, cos as f32], mario.frame);

        // On the ground Mario turns with the planet. In the air he keeps his momentum in the
        // task's world, which is what lets him jump from one planet to another.
        if !mario.on_ground {
            let inverse = conjugate(turned);
            let turn = |v| rotate(inverse, rotate(mario.frame, v));
            let kept = turn(mario.velocity);
            let mut yaw = mario.face_angle as f64;
            let forward = turn([yaw.sin() as f32, 0.0, yaw.cos() as f32]);
            if length([forward[0], 0.0, forward[2]]) > 0.001 {
                yaw = (forward[0] as f64).atan2(forward[2] as f64);
                mario.face_angle = yaw as f32;
                unsafe { (self.sm64.set_face_angle)(mario.id, mario.face_angle) };
            }
            mario.set_velocity(&self.sm64, kept, yaw);
        }
        mario.frame = turned;
    }

    /// Runs something with the planets near a Mario in libsm64's world, turned so that his
    /// down is -y. libsm64 searches every loaded surface, so those of the others are not there.
    fn with_planets<T>(&mut self, index: usize, run: impl FnOnce(&mut Self, i32) -> T) -> T {
        let location = self.marios[index].position;
        let nearest = planets::nearest(&self.planets, location);
        self.surfaces.clear();
        for planet in 0..self.planets.len() {
            if planet == nearest || self.planets[planet].distance(location) <= PLANET_VIEW {
                self.add_planet(index, planet, PLANET_NEAR);
            }
        }
        if self.surfaces.is_empty() {
            self.add_planet(index, nearest, f64::INFINITY);
        }
        let object = SurfaceObject {
            position: [0.0; 3],
            rotation: [0.0; 3],
            count: self.surfaces.len() as u32,
            surfaces: self.surfaces.as_ptr(),
        };
        let id = unsafe { (self.sm64.surface_object_create)(&object as *const SurfaceObject as *const c_void) };
        let result = run(self, self.marios[index].id);
        unsafe { (self.sm64.surface_object_delete)(id) };
        result
    }

    /// Adds the triangles of a planet near a Mario, turned into his libsm64 world.
    fn add_planet(&mut self, index: usize, planet: usize, reach: f64) {
        let mario = &self.marios[index];
        let planet = &self.planets[planet];
        let anchor = Self::anchor(index).map(f64::from);
        let location = mario.position.map(f64::from);
        // The rotation matrix of the inverse of the frame.
        let [x, y, z, w] = conjugate(mario.frame).map(f64::from);
        let matrix = [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ];
        let from_mario = |v: V3| [0, 1, 2].map(|i| v[i] as f64 - location[i]);
        self.turned.clear();
        self.turned.resize(planet.vertices.len(), None);
        for (corners, middle) in &planet.triangles {
            let d = from_mario(*middle);
            if d[0] * d[0] + d[1] * d[1] + d[2] * d[2] > reach * reach {
                continue;
            }
            let vertices = corners.map(|corner| {
                *self.turned[corner].get_or_insert_with(|| {
                    let v = from_mario(planet.vertices[corner]);
                    [0, 1, 2].map(|i| {
                        let row = matrix[i];
                        (row[0] * v[0] + row[1] * v[1] + row[2] * v[2] + anchor[i] + 0.5).floor() as i32
                    })
                })
            });
            self.surfaces.push(Surface { kind: 0, force: 0, terrain: 0, vertices });
        }
    }

    fn is_lost(&self, position: V3) -> bool {
        if self.planets.is_empty() {
            position[1] < self.task.fall_below
        } else {
            self.planets[planets::nearest(&self.planets, position)].distance(position) > LOST_DISTANCE
        }
    }

    /// Distance from the origin to the ground below it, or infinity.
    fn ground_distance(&self, origin: V3, up: V3) -> f32 {
        if self.planets.is_empty() {
            self.ground.distance(origin)
        } else {
            planets::ground_distance(&self.planets, origin, up)
        }
    }

    /// The reward of the decision that just ran and whether it ended the episode.
    fn finish_decision(&mut self, index: usize) -> (f32, bool) {
        let is_lost = self.is_lost(self.marios[index].position);
        let task = &self.task;
        let mario = &mut self.marios[index];
        mario.decisions += 1;
        let mut distance = length(sub(mario.position, self.waypoints[mario.waypoint]));
        let mut reward = task.progress * (mario.last_distance - distance) + task.step;
        let mut finished = false;
        if distance < task.waypoint_radius {
            if mario.waypoint == self.waypoints.len() - 1 {
                finished = true;
                reward += task.goal;
            } else {
                reward += task.waypoint;
                mario.waypoint += 1;
                distance = length(sub(mario.position, self.waypoints[mario.waypoint]));
            }
        }
        mario.last_distance = distance;
        let lost = !finished && is_lost;
        if lost {
            reward += task.fall;
        }
        (reward, finished || lost || mario.decisions >= task.max_decisions)
    }

    fn observe(&self, index: usize, out: &mut [f32]) {
        let mario = &self.marios[index];
        let p = mario.position;
        let current = self.waypoints[mario.waypoint];
        let following = self.waypoints[(mario.waypoint + 1).min(self.waypoints.len() - 1)];
        let (frame, inverse) = (mario.frame, conjugate(mario.frame));
        let up = rotate(frame, UP);
        let to_current = rotate(inverse, sub(current, p));
        let to_following = rotate(inverse, sub(following, current));
        let moved = rotate(inverse, mario.moved);
        for axis in 0..3 {
            out[axis] = to_current[axis] / 2000.0;
            out[3 + axis] = to_following[axis] / 2000.0;
            out[6 + axis] = moved[axis] / 200.0;
        }
        let sin_cos = |angle: f64| {
            let (sin, cos) = angle.sin_cos();
            (sin as f32, cos as f32)
        };
        let above = |point: V3, height: f32| add(point, up.map(|x| x * height));
        (out[9], out[10]) = sin_cos(mario.face_angle as f64);
        out[11] = ((self.ground_distance(above(p, 50.0), up) - 50.0) / 500.0).clamp(0.0, 1.0);
        out[12] = mario.on_ground as u8 as f32;
        for (value, (degrees, reach)) in out[13..23].iter_mut().zip(PROBES) {
            let (sin, cos) = sin_cos(mario.face_angle as f64 + (degrees as f64).to_radians());
            let point = above(add(p, rotate(frame, [sin * reach, 0.0, cos * reach])), PROBE_HEIGHT);
            *value = ((PROBE_HEIGHT - self.ground_distance(point, up)) / 500.0).clamp(-1.0, 1.0);
        }
        out[23] = mario.waypoint as f32 / self.waypoints.len() as f32;
    }

    fn observe_all(&self, observations: &mut [f32]) {
        for (index, out) in observations.chunks_exact_mut(OBSERVATION_SIZE).enumerate() {
            self.observe(index, out);
        }
    }
}

/// Returns null when this process already has an environment or the task is not valid.
///
/// # Safety
/// The pointers must be valid for the counts in `task`: three floats per waypoint, nine per
/// triangle, one type per triangle and one entry per planet. The functions must come from a matching libsm64.
#[no_mangle]
pub unsafe extern "C" fn native_create(
    sm64: *const Sm64, rom: *const u8, rom_size: usize, task: *const Task,
    waypoints: *const f32, triangles: *const f32, kinds: *const i16, planets: *const planets::Settings,
) -> *mut Env {
    let (sm64, task) = (*sm64, *task);
    if task.agents == 0 || task.ticks_per_decision == 0 || task.waypoint_count == 0
        || task.triangle_count + task.planet_count == 0 || task.ground_count > task.triangle_count
    {
        return std::ptr::null_mut();
    }
    let planets: Option<Vec<Planet>> =
        std::slice::from_raw_parts(planets, task.planet_count as usize).iter().map(|&p| Planet::new(p)).collect();
    let Some(planets) = planets else { return std::ptr::null_mut() };
    if IN_USE.swap(true, Ordering::SeqCst) {
        return std::ptr::null_mut();
    }
    let rom = std::slice::from_raw_parts(rom, rom_size).to_vec();
    let waypoints = std::slice::from_raw_parts(waypoints as *const V3, task.waypoint_count as usize).to_vec();
    let triangles = std::slice::from_raw_parts(triangles as *const [V3; 3], task.triangle_count as usize);
    let kinds = std::slice::from_raw_parts(kinds, task.triangle_count as usize);

    let mut texture = vec![0u8; TEXTURE_BYTES];
    (sm64.global_init)(rom.as_ptr(), texture.as_mut_ptr());
    let surfaces: Vec<Surface> = triangles
        .iter()
        .zip(kinds)
        .map(|(triangle, &kind)| Surface {
            kind,
            force: 0,
            terrain: 0,
            // Whole units, halves rounded up.
            vertices: triangle.map(|v| v.map(|x| (x as f64 + 0.5).floor() as i32)),
        })
        .collect();
    (sm64.static_surfaces_load)(surfaces.as_ptr() as *const c_void, task.triangle_count);

    let marios = (0..task.agents).map(|_| Mario::default()).collect();
    Box::into_raw(Box::new(Env {
        sm64,
        task,
        waypoints,
        ground: Ground::new(&triangles[..task.ground_count as usize]),
        planets,
        marios,
        surfaces: Vec::new(),
        turned: Vec::new(),
        mesh: vec![0.0; if task.mesh != 0 { 11 * GEOMETRY_VERTICES } else { 0 }],
        _rom: rom,
    }))
}

/// Starts a new episode for every Mario. Returns 0, or 1 when there is no floor under the spawn.
///
/// # Safety
/// `env` comes from native_create and `observations` has room for 24 floats per Mario.
#[no_mangle]
pub unsafe extern "C" fn native_reset(env: *mut Env, observations: *mut f32) -> i32 {
    let env = &mut *env;
    for index in 0..env.marios.len() {
        if !env.spawn(index) {
            return 1;
        }
    }
    env.observe_all(std::slice::from_raw_parts_mut(observations, env.marios.len() * OBSERVATION_SIZE));
    0
}

/// One decision of every Mario. The observation of a finished one is the first of his next
/// episode. Returns like native_reset, which must run first.
///
/// # Safety
/// As native_reset, with 5 floats of actions, a reward and a done flag per Mario.
#[no_mangle]
pub unsafe extern "C" fn native_step(
    env: *mut Env, actions: *const f32, observations: *mut f32, rewards: *mut f32, dones: *mut u8,
) -> i32 {
    let env = &mut *env;
    let count = env.marios.len();
    let actions = std::slice::from_raw_parts(actions, count * ACTION_SIZE);
    let rewards = std::slice::from_raw_parts_mut(rewards, count);
    let dones = std::slice::from_raw_parts_mut(dones, count);
    for index in 0..count {
        if env.marios[index].id < 0 {
            return 1;
        }
        env.decide(index, &actions[index * ACTION_SIZE..][..ACTION_SIZE]);
        let (reward, done) = env.finish_decision(index);
        rewards[index] = reward;
        dones[index] = done as u8;
        if done && !env.spawn(index) {
            return 1;
        }
    }
    env.observe_all(std::slice::from_raw_parts_mut(observations, count * OBSERVATION_SIZE));
    0
}

/// # Safety
/// `env` comes from native_create and is not used again.
#[no_mangle]
pub unsafe extern "C" fn native_destroy(env: *mut Env) {
    let env = Box::from_raw(env);
    for mario in env.marios.iter().filter(|mario| mario.id >= 0) {
        (env.sm64.mario_delete)(mario.id);
    }
    (env.sm64.global_terminate)();
    IN_USE.store(false, Ordering::SeqCst);
}
