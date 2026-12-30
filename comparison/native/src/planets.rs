//! Planets: their meshes, their gravity and the ground below a point.
//!
//! The same math as compare_task.gd and CompareTask.cs, in the same order. What feeds back
//! into the physics is in double precision there, and so it is here.

use crate::{add, cross, dot, length, sub, V3};
use std::collections::HashMap;
use std::f64::consts::{PI, TAU};

const SUBDIVISIONS: usize = 2;
/// The longest edge of the triangles of a box, and how many pieces the others are cut into.
const BOX_CELL: f64 = 200.0;
const TORUS_RING: usize = 24;
const TORUS_TUBE: usize = 12;
const HOLLOW_RINGS: usize = 8;
const HOLLOW_SEGMENTS: usize = 20;

const SPHERE: u32 = 0;
const BOX: u32 = 1;
const TORUS: u32 = 2;
const HOLLOW: u32 = 3;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Settings {
    shape: u32,
    center: V3,
    /// Sphere: its radius. Box: half its size. Torus: the radius of the ring and of the tube.
    /// Hollow sphere: the outer and the inner radius, and half the angle of its opening in degrees.
    size: V3,
    /// Gravity relative to libsm64's, and the same inside a hollow planet.
    strength: f32,
    inner_strength: f32,
    /// Distance from the surface where gravity fades to nothing. 0 when it does not fade.
    falloff: f32,
}

pub struct Planet {
    settings: Settings,
    pub vertices: Vec<V3>,
    /// Three vertices per triangle, and its middle.
    pub triangles: Vec<([usize; 3], V3)>,
}

pub struct Field {
    /// From the surface. Negative inside the planet.
    distance: f64,
    up: V3,
    in_cavity: bool,
}

fn scale(v: V3, by: f32) -> V3 {
    v.map(|x| x * by)
}

fn divide(v: V3, by: f32) -> V3 {
    v.map(|x| x / by)
}

/// Whole units, halves rounded up.
fn rounded(v: V3) -> V3 {
    v.map(|x| (x as f64 + 0.5).floor() as f32)
}

pub fn unit(v: V3) -> V3 {
    let [x, y, z] = v.map(f64::from);
    let length = (x * x + y * y + z * z).sqrt();
    [(x / length) as f32, (y / length) as f32, (z / length) as f32]
}

/// Distance from the origin to a sphere around it in the direction -up, or infinity.
fn sphere_below([x, y, z]: [f64; 3], up: [f64; 3], radius: f64) -> f64 {
    let b = -(x * up[0] + y * up[1] + z * up[2]);
    let c = x * x + y * y + z * z - radius * radius;
    let discriminant = b * b - c;
    if discriminant < 0.0 {
        return f64::INFINITY;
    }
    let t = -b - discriminant.sqrt();
    if t >= 0.0 {
        t
    } else if c >= 0.0 {
        f64::INFINITY
    } else {
        0.0
    }
}

impl Planet {
    pub fn new(settings: Settings) -> Option<Self> {
        let Settings { shape, center, size, .. } = settings;
        let mesh = match shape {
            SPHERE => sphere_mesh(center, size[0]),
            BOX => box_mesh(center, size),
            TORUS => torus_mesh(center, size[0], size[1]),
            HOLLOW => hollow_mesh(center, size[0], size[1], size[2]),
            _ => return None,
        };
        let mut seen = HashMap::new();
        let mut vertices = Vec::new();
        let triangles = mesh
            .iter()
            .map(|corners| {
                let indices = corners.map(|corner| {
                    *seen.entry(corner.map(|x| x as i32)).or_insert_with(|| {
                        vertices.push(corner);
                        vertices.len() - 1
                    })
                });
                (indices, rounded(divide(add(add(corners[0], corners[1]), corners[2]), 3.0)))
            })
            .collect();
        Some(Planet { settings, vertices, triangles })
    }

    fn offset(&self, point: V3) -> [f64; 3] {
        let center = self.settings.center;
        [0, 1, 2].map(|i| point[i] as f64 - center[i] as f64)
    }

    pub fn distance(&self, point: V3) -> f64 {
        if self.settings.shape == SPHERE {
            length(sub(point, self.settings.center)) as f64 - self.settings.size[0] as f64
        } else {
            self.field(point).distance
        }
    }

    fn field(&self, point: V3) -> Field {
        let field = |distance, up: [f64; 3], in_cavity| Field { distance, up: up.map(|x| x as f32), in_cavity };
        let size = self.settings.size.map(f64::from);
        let p @ [x, y, z] = self.offset(point);
        match self.settings.shape {
            BOX => {
                let w = [0, 1, 2].map(|i| p[i] - p[i].max(-size[i]).min(size[i]));
                let length = (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt();
                if length > 0.0 {
                    return field(length, w.map(|v| v / length), false);
                }
                // Inside the box: out through the nearest face.
                let inside = [0, 1, 2].map(|i| size[i] - p[i].abs());
                let axis = if inside[0] <= inside[1] && inside[0] <= inside[2] {
                    0
                } else if inside[1] <= inside[2] {
                    1
                } else {
                    2
                };
                let mut up = [0.0; 3];
                up[axis] = if p[axis] >= 0.0 { 1.0 } else { -1.0 };
                field(-inside[axis], up, false)
            }
            TORUS => {
                let rho = (x * x + z * z).sqrt();
                let (rx, rz) = if rho > 0.000001 { (x / rho, z / rho) } else { (1.0, 0.0) };
                let (wx, wz) = (x - rx * size[0], z - rz * size[0]);
                let length = (wx * wx + y * y + wz * wz).sqrt();
                if length < 0.000001 {
                    return field(-size[1], [0.0, 1.0, 0.0], false);
                }
                field(length - size[1], [wx / length, y / length, wz / length], false)
            }
            HOLLOW => {
                let length = (x * x + y * y + z * z).sqrt();
                if length < 0.000001 {
                    field(size[1], [0.0, 1.0, 0.0], true)
                } else if length >= (size[0] + size[1]) / 2.0 {
                    field(length - size[0], [x / length, y / length, z / length], false)
                } else {
                    field(size[1] - length, [-x / length, -y / length, -z / length], true)
                }
            }
            _ => Field {
                distance: self.distance(point),
                up: unit(sub(point, self.settings.center)),
                in_cavity: false,
            },
        }
    }

    /// Distance along -up from the origin to the surface, or infinity.
    fn ground_below(&self, origin: V3, up: V3) -> f64 {
        let size = self.settings.size.map(f64::from);
        let up = up.map(f64::from);
        let p @ [x, y, z] = self.offset(origin);
        match self.settings.shape {
            BOX => {
                // The ray against the three pairs of faces.
                let (mut near, mut far) = (f64::NEG_INFINITY, f64::INFINITY);
                for axis in 0..3 {
                    let direction = -up[axis];
                    let (low, high) = (-size[axis] - p[axis], size[axis] - p[axis]);
                    if direction.abs() < 0.000000000001 {
                        if low > 0.0 || high < 0.0 {
                            return f64::INFINITY;
                        }
                        continue;
                    }
                    let (entry, exit) = (low / direction, high / direction);
                    near = near.max(entry.min(exit));
                    far = far.min(entry.max(exit));
                }
                if near > far || far < 0.0 {
                    f64::INFINITY
                } else {
                    near.max(0.0)
                }
            }
            TORUS => {
                // Sphere tracing: the distance to the torus is the length of a safe step.
                let mut travelled = 0.0;
                for _ in 0..48 {
                    let [px, py, pz] = [0, 1, 2].map(|i| p[i] - up[i] * travelled);
                    let rho = (px * px + pz * pz).sqrt();
                    let distance = ((rho - size[0]) * (rho - size[0]) + py * py).sqrt() - size[1];
                    if distance < 0.5 {
                        return travelled;
                    }
                    travelled += distance;
                    if travelled > 2000.0 {
                        break;
                    }
                }
                f64::INFINITY
            }
            HOLLOW => {
                let squared = x * x + y * y + z * z;
                let middle = size[0] + size[1];
                if squared >= middle * middle / 4.0 {
                    return sphere_below(p, up, size[0]);
                }
                // In the cavity the ground is the inside of the inner sphere.
                let beyond = squared - size[1] * size[1];
                if beyond >= 0.0 {
                    return 0.0;
                }
                let along = -(x * up[0] + y * up[1] + z * up[2]);
                -along + (along * along - beyond).sqrt()
            }
            _ => sphere_below(p, up, size[0]),
        }
    }
}

/// The planet whose surface is closest: that is the one whose gravity pulls.
pub fn nearest(planets: &[Planet], point: V3) -> usize {
    let mut best = (0, f64::INFINITY);
    for (index, planet) in planets.iter().enumerate() {
        let distance = planet.distance(point);
        if distance < best.1 {
            best = (index, distance);
        }
    }
    best.0
}

pub fn up_at(planets: &[Planet], point: V3) -> V3 {
    planets[nearest(planets, point)].field(point).up
}

/// How strong gravity is at the point, relative to libsm64's.
pub fn strength_at(planets: &[Planet], point: V3) -> f64 {
    let planet = &planets[nearest(planets, point)];
    let here = planet.field(point);
    let Settings { strength, inner_strength, falloff, .. } = planet.settings;
    let strength = if here.in_cavity { inner_strength } else { strength } as f64;
    if falloff > 0.0 {
        strength * (1.0 - here.distance.max(0.0) / falloff as f64).max(0.0)
    } else {
        strength
    }
}

pub fn ground_distance(planets: &[Planet], origin: V3, up: V3) -> f32 {
    planets.iter().map(|planet| planet.ground_below(origin, up) as f32).fold(f32::INFINITY, f32::min)
}

type Mesh = Vec<[V3; 3]>;

/// Adds a triangle whose winding faces outward.
fn add_triangle(mesh: &mut Mesh, a: V3, b: V3, c: V3, outward: V3) {
    let flipped = dot(cross(sub(b, a), sub(c, a)), outward) < 0.0;
    mesh.push(if flipped { [a, c, b] } else { [a, b, c] });
}

/// Icosphere, with vertices rounded to whole units so that neighbors share them.
fn sphere_mesh(center: V3, radius: f32) -> Mesh {
    let t = (1.0 + 5f32.sqrt()) / 2.0;
    let corners: [V3; 12] = [
        [-1.0, t, 0.0], [1.0, t, 0.0], [-1.0, -t, 0.0], [1.0, -t, 0.0],
        [0.0, -1.0, t], [0.0, 1.0, t], [0.0, -1.0, -t], [0.0, 1.0, -t],
        [t, 0.0, -1.0], [t, 0.0, 1.0], [-t, 0.0, -1.0], [-t, 0.0, 1.0],
    ];
    const FACES: [[usize; 3]; 20] = [
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ];
    let normalized = |v: V3| divide(v, length(v));
    let mut current: Mesh = FACES.iter().map(|face| face.map(|i| normalized(corners[i]))).collect();
    for _ in 0..SUBDIVISIONS {
        current = current
            .iter()
            .flat_map(|&[a, b, c]| {
                let [ab, bc, ca] = [normalized(add(a, b)), normalized(add(b, c)), normalized(add(c, a))];
                [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
            })
            .collect();
    }
    let mut mesh = Mesh::new();
    for triangle in current {
        let [a, b, c] = triangle.map(|v| rounded(add(center, scale(v, radius))));
        add_triangle(&mut mesh, a, b, c, sub(divide(add(add(a, b), c), 3.0), center));
    }
    mesh
}

/// A box cut into squares, so that every triangle is near whoever stands on it.
fn box_mesh(center: V3, half: V3) -> Mesh {
    let mut mesh = Mesh::new();
    let (center, wide) = (center.map(f64::from), half.map(f64::from));
    for axis in 0..3 {
        let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
        let cuts = |axis: usize| ((2.0 * wide[axis] / BOX_CELL).ceil() as usize).max(1);
        for side in [-1.0, 1.0] {
            let mut normal = [0.0; 3];
            normal[axis] = side as f32;
            for i in 0..cuts(u) {
                for j in 0..cuts(v) {
                    let [a, b, c, d] = [(0, 0), (1, 0), (1, 1), (0, 1)].map(|(step_u, step_v)| {
                        let mut point = center;
                        point[axis] += side * wide[axis];
                        point[u] += -wide[u] + 2.0 * wide[u] * (i + step_u) as f64 / cuts(u) as f64;
                        point[v] += -wide[v] + 2.0 * wide[v] * (j + step_v) as f64 / cuts(v) as f64;
                        rounded(point.map(|x| x as f32))
                    });
                    add_triangle(&mut mesh, a, b, c, normal);
                    add_triangle(&mut mesh, a, c, d, normal);
                }
            }
        }
    }
    mesh
}

/// A ring of a tube, around the y axis.
fn torus_mesh(center: V3, major: f32, minor: f32) -> Mesh {
    let [x, y, z] = center.map(f64::from);
    let point = |i: usize, j: usize| {
        let theta = TAU * (i % TORUS_RING) as f64 / TORUS_RING as f64;
        let phi = TAU * (j % TORUS_TUBE) as f64 / TORUS_TUBE as f64;
        let radius = major as f64 + minor as f64 * phi.cos();
        rounded([
            (x + radius * theta.cos()) as f32,
            (y + minor as f64 * phi.sin()) as f32,
            (z + radius * theta.sin()) as f32,
        ])
    };
    let away_from_tube = |a: V3, b: V3, c: V3| {
        let p = divide(add(add(a, b), c), 3.0).map(f64::from);
        let (dx, dz) = (p[0] - x, p[2] - z);
        let rho = (dx * dx + dz * dz).sqrt();
        [(dx - dx / rho * major as f64) as f32, (p[1] - y) as f32, (dz - dz / rho * major as f64) as f32]
    };
    let mut mesh = Mesh::new();
    for i in 0..TORUS_RING {
        for j in 0..TORUS_TUBE {
            let (a, b, c, d) = (point(i, j), point(i + 1, j), point(i + 1, j + 1), point(i, j + 1));
            add_triangle(&mut mesh, a, b, c, away_from_tube(a, b, c));
            add_triangle(&mut mesh, a, c, d, away_from_tube(a, c, d));
        }
    }
    mesh
}

/// Two spheres with an opening around the +y pole, joined by a lip. The outer one faces out,
/// the inner one faces the center.
fn hollow_mesh(center: V3, outer: f32, inner: f32, opening: f32) -> Mesh {
    let start = opening as f64 * (PI / 180.0);
    let point = |radius: f32, k: usize, l: usize| {
        let alpha = start + (PI - start) * k as f64 / HOLLOW_RINGS as f64;
        let lambda = TAU * (l % HOLLOW_SEGMENTS) as f64 / HOLLOW_SEGMENTS as f64;
        let direction = [alpha.sin() * lambda.cos(), alpha.cos(), alpha.sin() * lambda.sin()];
        rounded([0, 1, 2].map(|i| (center[i] as f64 + radius as f64 * direction[i]) as f32))
    };
    let mut mesh = Mesh::new();
    // Adds the triangle, unless two of its corners are the same (at the pole).
    let mut add_visible = |a: V3, b: V3, c: V3, outward: V3| {
        if a != b && b != c && a != c {
            add_triangle(&mut mesh, a, b, c, outward);
        }
    };
    let from_center = |a, b, c, facing| scale(sub(divide(add(add(a, b), c), 3.0), center), facing);
    for k in 0..HOLLOW_RINGS {
        for l in 0..HOLLOW_SEGMENTS {
            for (radius, facing) in [(outer, 1.0), (inner, -1.0)] {
                let (a, b) = (point(radius, k, l), point(radius, k, l + 1));
                let (c, d) = (point(radius, k + 1, l + 1), point(radius, k + 1, l));
                add_visible(a, b, c, from_center(a, b, c, facing));
                add_visible(a, c, d, from_center(a, c, d, facing));
            }
        }
    }
    // The lip, facing the opening.
    for l in 0..HOLLOW_SEGMENTS {
        let middle = TAU * (l as f64 + 0.5) / HOLLOW_SEGMENTS as f64;
        let toward = [-start.cos() * middle.cos(), start.sin(), -start.cos() * middle.sin()].map(|x| x as f32);
        let (a, b) = (point(outer, 0, l), point(outer, 0, l + 1));
        let (c, d) = (point(inner, 0, l + 1), point(inner, 0, l));
        add_visible(a, b, c, toward);
        add_visible(a, c, d, toward);
    }
    mesh
}
