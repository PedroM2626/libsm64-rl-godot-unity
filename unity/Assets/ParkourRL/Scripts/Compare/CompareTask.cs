using System;
using System.Collections.Generic;
using System.IO;
using UnityEngine;

namespace ParkourRL
{
    /// <summary>
    /// One task of the engine comparison, read from comparison/tasks/*.json.
    /// Everything here is in libsm64 coordinates and units (100 units are 1 m).
    /// compare_task.gd is the same code for Godot: keep the two in step.
    /// </summary>
    public class CompareTask
    {
        public const int ObservationSize = 24;
        public const int ActionSize = 5;
        // Planets this close to a Mario are part of his collision surfaces,
        public const float PlanetView = 1500f;
        // but only their triangles within this distance of him.
        public const float PlanetNear = 800f;
        // Farther than this from every planet, a Mario is lost.
        public const float LostDistance = 1500f;
        private const int PlanetSubdivisions = 2;
        private const float GridCell = 500f;
        private const float ProbeHeight = 200f;
        // Where the ground is sampled around Mario: angle from his facing (degrees), distance.
        private static readonly Vector2[] Probes =
        {
            new Vector2(0, 200), new Vector2(0, 400), new Vector2(0, 600), new Vector2(45, 250), new Vector2(-45, 250),
            new Vector2(90, 250), new Vector2(-90, 250), new Vector2(135, 250), new Vector2(-135, 250), new Vector2(180, 250),
        };

        [Serializable] private class Rewards { public float progress, step, waypoint, goal, fall; }
        [Serializable] private class Point { public float[] p; }
        [Serializable] private class Box { public float[] center, size; }
        [Serializable] private class Planet { public float[] center; public float radius; }

        [Serializable]
        private class Data
        {
            public int agents, ticks_per_decision, max_decisions;
            public float[] spawn;
            public float waypoint_radius, fall_below, death_floor;
            public Rewards rewards;
            public Point[] waypoints;
            public Box[] boxes;
            public Planet[] planets;
            public float[] vertices;
            public int[] triangles, surfaces;
        }

        public int Agents, TicksPerDecision, MaxDecisions;
        public Vector3 Spawn;
        public Vector3[] Waypoints;
        public float WaypointRadius;
        public float ProgressReward, StepReward, WaypointReward, GoalReward, FallReward;
        private float fallBelow;

        // Static surfaces: three vertices and one surface type per triangle.
        public readonly List<Vector3> Triangles = new List<Vector3>();
        public readonly List<short> Types = new List<short>();
        // How many of them to draw: all but the death floor, which comes last.
        public int DrawnTriangles;
        public readonly List<Vector3> PlanetCenters = new List<Vector3>();
        public readonly List<float> PlanetRadii = new List<float>();
        public readonly List<List<Vector3>> PlanetTriangles = new List<List<Vector3>>();
        // The same planets as shared vertices, three indices and one center per triangle.
        public readonly List<Vector3[]> PlanetVertices = new List<Vector3[]>();
        public readonly List<int[]> PlanetIndices = new List<int[]>();
        public readonly List<Vector3[]> PlanetMiddles = new List<Vector3[]>();

        // Floor triangles of the static surfaces by horizontal cell, for the ground samples.
        private readonly Dictionary<Vector2Int, List<int>> grid = new Dictionary<Vector2Int, List<int>>();

        public bool HasPlanets => PlanetCenters.Count > 0;

        private static Vector3 ToVector(float[] v) => new Vector3(v[0], v[1], v[2]);

        // Gravity feeds back into the physics, so its math is written out: it is done in
        // double precision and in the same order in both engines, whose own vector types differ.

        public static Vector3 Unit(Vector3 v)
        {
            double length = Math.Sqrt((double)v.x * v.x + (double)v.y * v.y + (double)v.z * v.z);
            return new Vector3((float)(v.x / length), (float)(v.y / length), (float)(v.z / length));
        }

        public static Vector3 Rotate(Quaternion q, Vector3 v)
        {
            double x = q.x, y = q.y, z = q.z;
            double tx = 2.0 * (y * v.z - z * v.y);
            double ty = 2.0 * (z * v.x - x * v.z);
            double tz = 2.0 * (x * v.y - y * v.x);
            return new Vector3(
                (float)(v.x + q.w * tx + (y * tz - z * ty)),
                (float)(v.y + q.w * ty + (z * tx - x * tz)),
                (float)(v.z + q.w * tz + (x * ty - y * tx)));
        }

        public static Quaternion Conjugate(Quaternion q) => new Quaternion(-q.x, -q.y, -q.z, q.w);

        /// <summary>The unit quaternion that applies b and then a.</summary>
        public static Quaternion Combine(Quaternion a, Quaternion b)
        {
            double x = (double)a.w * b.x + (double)a.x * b.w + (double)a.y * b.z - (double)a.z * b.y;
            double y = (double)a.w * b.y - (double)a.x * b.z + (double)a.y * b.w + (double)a.z * b.x;
            double z = (double)a.w * b.z + (double)a.x * b.y - (double)a.y * b.x + (double)a.z * b.w;
            double w = (double)a.w * b.w - (double)a.x * b.x - (double)a.y * b.y - (double)a.z * b.z;
            double length = Math.Sqrt(x * x + y * y + z * z + w * w);
            return new Quaternion((float)(x / length), (float)(y / length), (float)(z / length), (float)(w / length));
        }

        public static CompareTask Load(string path)
        {
            var data = JsonUtility.FromJson<Data>(File.ReadAllText(path));
            var task = new CompareTask
            {
                Agents = data.agents,
                TicksPerDecision = data.ticks_per_decision,
                MaxDecisions = data.max_decisions,
                Spawn = ToVector(data.spawn),
                WaypointRadius = data.waypoint_radius,
                fallBelow = data.fall_below,
                ProgressReward = data.rewards.progress,
                StepReward = data.rewards.step,
                WaypointReward = data.rewards.waypoint,
                GoalReward = data.rewards.goal,
                FallReward = data.rewards.fall,
                Waypoints = Array.ConvertAll(data.waypoints, w => ToVector(w.p)),
            };

            foreach (var box in data.boxes ?? new Box[0])
                task.AddBox(ToVector(box.center), ToVector(box.size));
            int count = data.surfaces?.Length ?? 0;
            for (int i = 0; i < count; i++)
            {
                for (int corner = 0; corner < 3; corner++)
                {
                    int v = 3 * data.triangles[3 * i + corner];
                    task.Triangles.Add(new Vector3(data.vertices[v], data.vertices[v + 1], data.vertices[v + 2]));
                }
                task.Types.Add((short)data.surfaces[i]);
            }
            task.BuildGrid();
            task.DrawnTriangles = task.Types.Count;
            if (data.death_floor > -100000f)
                task.AddDeathFloor(data.death_floor);

            foreach (var planet in data.planets ?? new Planet[0])
            {
                task.PlanetCenters.Add(ToVector(planet.center));
                task.PlanetRadii.Add(planet.radius);
                task.PlanetTriangles.Add(Sphere(ToVector(planet.center), planet.radius));
                task.ShareVertices(task.PlanetTriangles[task.PlanetTriangles.Count - 1]);
            }
            return task;
        }

        public float DistanceToPlanet(int index, Vector3 point) =>
            Vector3.Distance(point, PlanetCenters[index]) - PlanetRadii[index];

        /// <summary>The planet whose surface is closest: its center is where gravity pulls to.</summary>
        public int NearestPlanet(Vector3 point)
        {
            int best = 0;
            float bestDistance = float.PositiveInfinity;
            for (int i = 0; i < PlanetCenters.Count; i++)
            {
                float distance = DistanceToPlanet(i, point);
                if (distance < bestDistance)
                {
                    best = i;
                    bestDistance = distance;
                }
            }
            return best;
        }

        public Vector3 UpAt(Vector3 point) =>
            HasPlanets ? Unit(point - PlanetCenters[NearestPlanet(point)]) : Vector3.up;

        public bool IsLost(Vector3 point) =>
            HasPlanets ? DistanceToPlanet(NearestPlanet(point), point) > LostDistance : point.y < fallBelow;

        /// <summary>Distance from the origin to the ground below it, or infinity.</summary>
        public float GroundDistance(Vector3 origin, Vector3 up)
        {
            if (HasPlanets)
            {
                float closest = float.PositiveInfinity;
                for (int i = 0; i < PlanetCenters.Count; i++)
                {
                    double x = (double)origin.x - PlanetCenters[i].x;
                    double y = (double)origin.y - PlanetCenters[i].y;
                    double z = (double)origin.z - PlanetCenters[i].z;
                    double b = -(x * up.x + y * up.y + z * up.z);
                    double c = x * x + y * y + z * z - (double)PlanetRadii[i] * PlanetRadii[i];
                    double discriminant = b * b - c;
                    if (discriminant < 0.0)
                        continue;
                    double t = -b - Math.Sqrt(discriminant);
                    if (t < 0.0)
                    {
                        if (c >= 0.0)
                            continue;
                        t = 0.0;
                    }
                    closest = Mathf.Min(closest, (float)t);
                }
                return closest;
            }

            float highest = float.NegativeInfinity;
            var cell = new Vector2Int(Mathf.FloorToInt(origin.x / GridCell), Mathf.FloorToInt(origin.z / GridCell));
            if (grid.TryGetValue(cell, out var indices))
            {
                foreach (int index in indices)
                {
                    Vector3 a = Triangles[3 * index], b = Triangles[3 * index + 1], c = Triangles[3 * index + 2];
                    float area = (b.z - c.z) * (a.x - c.x) + (c.x - b.x) * (a.z - c.z);
                    if (Mathf.Abs(area) < 0.001f)
                        continue;
                    float u = ((b.z - c.z) * (origin.x - c.x) + (c.x - b.x) * (origin.z - c.z)) / area;
                    float v = ((c.z - a.z) * (origin.x - c.x) + (a.x - c.x) * (origin.z - c.z)) / area;
                    if (u < -0.0001f || v < -0.0001f || u + v > 1.0001f)
                        continue;
                    float height = u * a.y + v * b.y + (1f - u - v) * c.y;
                    if (height <= origin.y && height > highest)
                        highest = height;
                }
            }
            return origin.y - highest;
        }

        /// <param name="frame">Turns the Mario's own axes into the world's.</param>
        public float[] Observation(Vector3 position, Quaternion frame, Vector3 velocity, float faceAngle,
            bool onGround, int waypoint)
        {
            Quaternion inverse = Conjugate(frame);
            Vector3 up = Rotate(frame, Vector3.up);
            Vector3 current = Waypoints[waypoint];
            Vector3 following = Waypoints[Mathf.Min(waypoint + 1, Waypoints.Length - 1)];
            Vector3 toCurrent = Rotate(inverse, current - position) / 2000f;
            Vector3 toFollowing = Rotate(inverse, following - current) / 2000f;
            Vector3 speed = Rotate(inverse, velocity) / 200f;

            var values = new float[ObservationSize];
            int i = 0;
            foreach (Vector3 v in new[] { toCurrent, toFollowing, speed })
            {
                values[i++] = v.x;
                values[i++] = v.y;
                values[i++] = v.z;
            }
            values[i++] = Mathf.Sin(faceAngle);
            values[i++] = Mathf.Cos(faceAngle);
            values[i++] = Mathf.Clamp01((GroundDistance(position + up * 50f, up) - 50f) / 500f);
            values[i++] = onGround ? 1f : 0f;
            foreach (var probe in Probes)
            {
                float angle = faceAngle + probe.x * Mathf.Deg2Rad;
                Vector3 point = position + Rotate(frame, new Vector3(Mathf.Sin(angle), 0f, Mathf.Cos(angle)) * probe.y)
                    + up * ProbeHeight;
                values[i++] = Mathf.Clamp((ProbeHeight - GroundDistance(point, up)) / 500f, -1f, 1f);
            }
            values[i] = (float)waypoint / Waypoints.Length;
            return values;
        }

        // Adds a triangle whose winding faces outward.
        private static void AddTriangle(List<Vector3> into, Vector3 a, Vector3 b, Vector3 c, Vector3 outward)
        {
            bool flipped = Vector3.Dot(Vector3.Cross(b - a, c - a), outward) < 0f;
            into.Add(a);
            into.Add(flipped ? c : b);
            into.Add(flipped ? b : c);
        }

        private void AddBox(Vector3 center, Vector3 size)
        {
            Vector3 half = size / 2f;
            for (int axis = 0; axis < 3; axis++)
            {
                foreach (float side in new[] { -1f, 1f })
                {
                    Vector3 normal = Vector3.zero, first = Vector3.zero, second = Vector3.zero;
                    normal[axis] = side;
                    first[(axis + 1) % 3] = half[(axis + 1) % 3];
                    second[(axis + 2) % 3] = half[(axis + 2) % 3];
                    Vector3 middle = center + normal * half[axis];
                    AddTriangle(Triangles, middle - first - second, middle + first - second, middle + first + second, normal);
                    AddTriangle(Triangles, middle - first - second, middle + first + second, middle - first + second, normal);
                    Types.Add(0);
                    Types.Add(0);
                }
            }
        }

        // libsm64 treats the space outside its surfaces as a wall, so without a floor far
        // below, Mario cannot fall off a platform.
        private void AddDeathFloor(float height)
        {
            var low = new Vector2(Spawn.x, Spawn.z);
            var high = low;
            foreach (var vertex in Triangles)
            {
                low = Vector2.Min(low, new Vector2(vertex.x, vertex.z));
                high = Vector2.Max(high, new Vector2(vertex.x, vertex.z));
            }
            low -= Vector2.one * 3000f;
            high += Vector2.one * 3000f;
            var a = new Vector3(low.x, height, low.y);
            var b = new Vector3(high.x, height, low.y);
            var c = new Vector3(high.x, height, high.y);
            var d = new Vector3(low.x, height, high.y);
            AddTriangle(Triangles, a, b, c, Vector3.up);
            AddTriangle(Triangles, a, c, d, Vector3.up);
            Types.Add(0);
            Types.Add(0);
        }

        private void BuildGrid()
        {
            for (int index = 0; index < Types.Count; index++)
            {
                Vector3 a = Triangles[3 * index], b = Triangles[3 * index + 1], c = Triangles[3 * index + 2];
                Vector3 normal = Vector3.Cross(b - a, c - a);
                if (normal.y <= 0.01f * normal.magnitude)
                    continue;
                Vector3 low = Vector3.Min(Vector3.Min(a, b), c);
                Vector3 high = Vector3.Max(Vector3.Max(a, b), c);
                for (int x = Mathf.FloorToInt(low.x / GridCell); x <= Mathf.FloorToInt(high.x / GridCell); x++)
                {
                    for (int z = Mathf.FloorToInt(low.z / GridCell); z <= Mathf.FloorToInt(high.z / GridCell); z++)
                    {
                        var cell = new Vector2Int(x, z);
                        if (!grid.TryGetValue(cell, out var indices))
                            grid[cell] = indices = new List<int>();
                        indices.Add(index);
                    }
                }
            }
        }

        private void ShareVertices(List<Vector3> corners)
        {
            var seen = new Dictionary<Vector3Int, int>();
            var vertices = new List<Vector3>();
            var indices = new int[corners.Count];
            var middles = new Vector3[corners.Count / 3];
            for (int i = 0; i < corners.Count; i++)
            {
                var key = new Vector3Int((int)corners[i].x, (int)corners[i].y, (int)corners[i].z);
                if (!seen.TryGetValue(key, out int index))
                {
                    seen[key] = index = vertices.Count;
                    vertices.Add(corners[i]);
                }
                indices[i] = index;
            }
            for (int i = 0; i < middles.Length; i++)
                middles[i] = Rounded((corners[3 * i] + corners[3 * i + 1] + corners[3 * i + 2]) / 3f);
            PlanetVertices.Add(vertices.ToArray());
            PlanetIndices.Add(indices);
            PlanetMiddles.Add(middles);
        }

        /// <summary>Whole units, halves rounded up.</summary>
        public static Vector3 Rounded(Vector3 v) => new Vector3(
            (float)Math.Floor(v.x + 0.5), (float)Math.Floor(v.y + 0.5), (float)Math.Floor(v.z + 0.5));

        // Icosphere, with vertices rounded to whole units so that neighbors share them.
        private static List<Vector3> Sphere(Vector3 center, float radius)
        {
            float t = (1f + Mathf.Sqrt(5f)) / 2f;
            Vector3[] corners =
            {
                new Vector3(-1, t, 0), new Vector3(1, t, 0), new Vector3(-1, -t, 0), new Vector3(1, -t, 0),
                new Vector3(0, -1, t), new Vector3(0, 1, t), new Vector3(0, -1, -t), new Vector3(0, 1, -t),
                new Vector3(t, 0, -1), new Vector3(t, 0, 1), new Vector3(-t, 0, -1), new Vector3(-t, 0, 1),
            };
            int[] faces =
            {
                0, 11, 5, 0, 5, 1, 0, 1, 7, 0, 7, 10, 0, 10, 11,
                1, 5, 9, 5, 11, 4, 11, 10, 2, 10, 7, 6, 7, 1, 8,
                3, 9, 4, 3, 4, 2, 3, 2, 6, 3, 6, 8, 3, 8, 9,
                4, 9, 5, 2, 4, 11, 6, 2, 10, 8, 6, 7, 9, 8, 1,
            };
            var current = new List<Vector3>();
            foreach (int corner in faces)
                current.Add(corners[corner].normalized);
            for (int level = 0; level < PlanetSubdivisions; level++)
            {
                var finer = new List<Vector3>();
                for (int i = 0; i < current.Count; i += 3)
                {
                    Vector3 a = current[i], b = current[i + 1], c = current[i + 2];
                    Vector3 ab = (a + b).normalized, bc = (b + c).normalized, ca = (c + a).normalized;
                    finer.AddRange(new[] { a, ab, ca, b, bc, ab, c, ca, bc, ab, bc, ca });
                }
                current = finer;
            }
            var result = new List<Vector3>();
            for (int i = 0; i < current.Count; i += 3)
            {
                Vector3 a = Rounded(center + current[i] * radius);
                Vector3 b = Rounded(center + current[i + 1] * radius);
                Vector3 c = Rounded(center + current[i + 2] * radius);
                AddTriangle(result, a, b, c, (a + b + c) / 3f - center);
            }
            return result;
        }
    }
}
