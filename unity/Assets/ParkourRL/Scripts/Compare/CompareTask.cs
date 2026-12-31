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
        // Shapes of a planet.
        public const int SphereShape = 0, BoxShape = 1, TorusShape = 2, HollowShape = 3;
        // The longest edge of the triangles of a box, and how many pieces the others are cut into.
        private const float BoxCell = 200f;
        private const int TorusRing = 24, TorusTube = 12, HollowRings = 8, HollowSegments = 20;
        // Gravity on a Mario in the air, in libsm64 units per tick. A planet's strength scales it.
        public const double Gravity = 4.0;
        private const double Tau = 2.0 * Math.PI;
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
        [Serializable]
        private class Planet
        {
            public string shape = "sphere";
            public float[] center, size;
            public float radius, inner, major, minor;
            public float opening = 40f;
            public float strength = 1f, inner_strength = -1f, falloff;
        }

        /// <summary>See <see cref="Field"/>.</summary>
        public struct PlanetField
        {
            public double Distance;
            public Vector3 Up;
            public bool InCavity;
        }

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
        // How far a planet reaches from its center, for the camera.
        public readonly List<float> PlanetRadii = new List<float>();
        public readonly List<int> PlanetShapes = new List<int>();
        // Sphere: its radius. Box: half its size. Torus: the radius of the ring and of the tube.
        // Hollow sphere: the outer and the inner radius, and the half angle of its opening in degrees.
        public readonly List<Vector3> PlanetSizes = new List<Vector3>();
        // Gravity relative to libsm64's. A hollow planet has another one inside, and gravity can
        // fade with the distance from the surface (to nothing at the falloff).
        public readonly List<float> PlanetStrengths = new List<float>();
        public readonly List<float> PlanetInnerStrengths = new List<float>();
        public readonly List<float> PlanetFalloffs = new List<float>();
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
                int shape = Array.IndexOf(new[] { "sphere", "box", "torus", "hollow" }, planet.shape);
                if (shape < 0)
                    throw new ArgumentException("Unknown planet shape " + planet.shape);
                Vector3 center = ToVector(planet.center);
                Vector3 size;
                float reach;
                switch (shape)
                {
                    case BoxShape:
                        size = ToVector(planet.size) / 2f;
                        reach = size.magnitude;
                        break;
                    case TorusShape:
                        size = new Vector3(planet.major, planet.minor, 0f);
                        reach = size.x + size.y;
                        break;
                    case HollowShape:
                        size = new Vector3(planet.radius, planet.inner, planet.opening);
                        reach = size.x;
                        break;
                    default:
                        size = new Vector3(planet.radius, 0f, 0f);
                        reach = size.x;
                        break;
                }
                task.PlanetCenters.Add(center);
                task.PlanetShapes.Add(shape);
                task.PlanetSizes.Add(size);
                task.PlanetRadii.Add(reach);
                task.PlanetStrengths.Add(planet.strength);
                task.PlanetInnerStrengths.Add(planet.inner_strength < 0f ? planet.strength : planet.inner_strength);
                task.PlanetFalloffs.Add(planet.falloff);
                task.PlanetTriangles.Add(PlanetMesh(shape, center, size));
                task.ShareVertices(task.PlanetTriangles[task.PlanetTriangles.Count - 1]);
            }
            return task;
        }

        public double DistanceToPlanet(int index, Vector3 point) =>
            PlanetShapes[index] == SphereShape
                ? (double)Vector3.Distance(point, PlanetCenters[index]) - PlanetSizes[index].x
                : Field(index, point).Distance;

        /// <summary>The planet whose surface is closest: that is the one whose gravity pulls.</summary>
        public int NearestPlanet(Vector3 point)
        {
            int best = 0;
            double bestDistance = double.PositiveInfinity;
            for (int i = 0; i < PlanetCenters.Count; i++)
            {
                double distance = DistanceToPlanet(i, point);
                if (distance < bestDistance)
                {
                    best = i;
                    bestDistance = distance;
                }
            }
            return best;
        }

        public Vector3 UpAt(Vector3 point)
        {
            if (!HasPlanets)
                return Vector3.up;
            int index = NearestPlanet(point);
            return PlanetShapes[index] == SphereShape ? Unit(point - PlanetCenters[index]) : Field(index, point).Up;
        }

        /// <summary>How strong gravity is at the point, relative to libsm64's.</summary>
        public double StrengthAt(Vector3 point)
        {
            int index = NearestPlanet(point);
            PlanetField here = Field(index, point);
            double strength = here.InCavity ? PlanetInnerStrengths[index] : PlanetStrengths[index];
            double falloff = PlanetFalloffs[index];
            if (falloff > 0.0)
                strength *= Math.Max(0.0, 1.0 - Math.Max(here.Distance, 0.0) / falloff);
            return strength;
        }

        /// <summary>
        /// How far the point is from the surface of a planet (negative inside it), which way is up
        /// there and whether it is in the cavity of a hollow planet, where up is toward the center.
        /// Gravity feeds back into the physics, so this is written out in double precision.
        /// </summary>
        public PlanetField Field(int index, Vector3 point)
        {
            Vector3 center = PlanetCenters[index];
            Vector3 size = PlanetSizes[index];
            double x = (double)point.x - center.x;
            double y = (double)point.y - center.y;
            double z = (double)point.z - center.z;
            switch (PlanetShapes[index])
            {
                case BoxShape:
                {
                    double wx = x - Math.Min(Math.Max(x, -size.x), size.x);
                    double wy = y - Math.Min(Math.Max(y, -size.y), size.y);
                    double wz = z - Math.Min(Math.Max(z, -size.z), size.z);
                    double length = Math.Sqrt(wx * wx + wy * wy + wz * wz);
                    if (length > 0.0)
                        return Field(length, (float)(wx / length), (float)(wy / length), (float)(wz / length), false);
                    // Inside the box: out through the nearest face.
                    double px = size.x - Math.Abs(x);
                    double py = size.y - Math.Abs(y);
                    double pz = size.z - Math.Abs(z);
                    if (px <= py && px <= pz)
                        return Field(-px, x >= 0.0 ? 1f : -1f, 0f, 0f, false);
                    if (py <= pz)
                        return Field(-py, 0f, y >= 0.0 ? 1f : -1f, 0f, false);
                    return Field(-pz, 0f, 0f, z >= 0.0 ? 1f : -1f, false);
                }
                case TorusShape:
                {
                    double rho = Math.Sqrt(x * x + z * z);
                    double rx = 1.0, rz = 0.0;
                    if (rho > 0.000001)
                    {
                        rx = x / rho;
                        rz = z / rho;
                    }
                    double wx = x - rx * size.x;
                    double wz = z - rz * size.x;
                    double length = Math.Sqrt(wx * wx + y * y + wz * wz);
                    if (length < 0.000001)
                        return Field(-size.y, 0f, 1f, 0f, false);
                    return Field(length - size.y, (float)(wx / length), (float)(y / length), (float)(wz / length), false);
                }
                case HollowShape:
                {
                    double length = Math.Sqrt(x * x + y * y + z * z);
                    if (length < 0.000001)
                        return Field(size.y, 0f, 1f, 0f, true);
                    if (length >= ((double)size.x + size.y) / 2.0)
                        return Field(length - size.x, (float)(x / length), (float)(y / length), (float)(z / length), false);
                    return Field(size.y - length, (float)(-x / length), (float)(-y / length), (float)(-z / length), true);
                }
            }
            return Field((double)Vector3.Distance(point, center) - size.x, Unit(point - center), false);
        }

        private static PlanetField Field(double distance, float x, float y, float z, bool inCavity) =>
            Field(distance, new Vector3(x, y, z), inCavity);

        private static PlanetField Field(double distance, Vector3 up, bool inCavity) =>
            new PlanetField { Distance = distance, Up = up, InCavity = inCavity };

        public bool IsLost(Vector3 point) =>
            HasPlanets ? DistanceToPlanet(NearestPlanet(point), point) > LostDistance : point.y < fallBelow;

        /// <summary>Distance from the origin to the ground below it, or infinity.</summary>
        public float GroundDistance(Vector3 origin, Vector3 up)
        {
            if (HasPlanets)
            {
                float closest = float.PositiveInfinity;
                for (int i = 0; i < PlanetCenters.Count; i++)
                    closest = Mathf.Min(closest, (float)GroundBelowPlanet(i, origin, up));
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

        // Distance along -up from the origin to the surface of a planet, or infinity.
        private double GroundBelowPlanet(int index, Vector3 origin, Vector3 up)
        {
            Vector3 center = PlanetCenters[index];
            Vector3 size = PlanetSizes[index];
            double x = (double)origin.x - center.x;
            double y = (double)origin.y - center.y;
            double z = (double)origin.z - center.z;
            double radius = size.x;
            switch (PlanetShapes[index])
            {
                case BoxShape:
                {
                    // The ray against the three pairs of faces.
                    double near = double.NegativeInfinity, far = double.PositiveInfinity;
                    double[] position = { x, y, z };
                    double[] direction = { -(double)up.x, -(double)up.y, -(double)up.z };
                    for (int axis = 0; axis < 3; axis++)
                    {
                        double low = -(double)size[axis] - position[axis];
                        double high = (double)size[axis] - position[axis];
                        if (Math.Abs(direction[axis]) < 0.000000000001)
                        {
                            if (low > 0.0 || high < 0.0)
                                return double.PositiveInfinity;
                            continue;
                        }
                        double entry = low / direction[axis];
                        double exit = high / direction[axis];
                        near = Math.Max(near, Math.Min(entry, exit));
                        far = Math.Min(far, Math.Max(entry, exit));
                    }
                    if (near > far || far < 0.0)
                        return double.PositiveInfinity;
                    return Math.Max(near, 0.0);
                }
                case TorusShape:
                {
                    // Sphere tracing: the distance to the torus is the length of a safe step.
                    double travelled = 0.0;
                    for (int step = 0; step < 48; step++)
                    {
                        double px = x - up.x * travelled;
                        double py = y - up.y * travelled;
                        double pz = z - up.z * travelled;
                        double rho = Math.Sqrt(px * px + pz * pz);
                        double distance = Math.Sqrt((rho - size.x) * (rho - size.x) + py * py) - size.y;
                        if (distance < 0.5)
                            return travelled;
                        travelled += distance;
                        if (travelled > 2000.0)
                            return double.PositiveInfinity;
                    }
                    return double.PositiveInfinity;
                }
                case HollowShape:
                {
                    double squared = x * x + y * y + z * z;
                    if (squared < ((double)size.x + size.y) * ((double)size.x + size.y) / 4.0)
                    {
                        // In the cavity the ground is the inside of the inner sphere.
                        double inner = size.y;
                        double beyond = squared - inner * inner;
                        if (beyond >= 0.0)
                            return 0.0;
                        double along = -(x * up.x + y * up.y + z * up.z);
                        return -along + Math.Sqrt(along * along - beyond);
                    }
                    break;
                }
            }
            double b = -(x * up.x + y * up.y + z * up.z);
            double c = x * x + y * y + z * z - radius * radius;
            double discriminant = b * b - c;
            if (discriminant < 0.0)
                return double.PositiveInfinity;
            double t = -b - Math.Sqrt(discriminant);
            if (t < 0.0)
            {
                if (c >= 0.0)
                    return double.PositiveInfinity;
                t = 0.0;
            }
            return t;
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

        internal static List<Vector3> PlanetMesh(int shape, Vector3 center, Vector3 size)
        {
            switch (shape)
            {
                case BoxShape: return BoxMesh(center, size);
                case TorusShape: return TorusMesh(center, size.x, size.y);
                case HollowShape: return HollowMesh(center, size.x, size.y, size.z);
            }
            return Sphere(center, size.x);
        }

        // A box cut into squares, so that every triangle is near whoever stands on it.
        private static List<Vector3> BoxMesh(Vector3 center, Vector3 half)
        {
            var result = new List<Vector3>();
            for (int axis = 0; axis < 3; axis++)
            {
                int u = (axis + 1) % 3, v = (axis + 2) % 3;
                int cutsU = Math.Max(1, (int)Math.Ceiling(2.0 * half[u] / BoxCell));
                int cutsV = Math.Max(1, (int)Math.Ceiling(2.0 * half[v] / BoxCell));
                foreach (double side in new[] { -1.0, 1.0 })
                {
                    Vector3 normal = Vector3.zero;
                    normal[axis] = (float)side;
                    for (int i = 0; i < cutsU; i++)
                    {
                        for (int j = 0; j < cutsV; j++)
                        {
                            var corners = new Vector3[4];
                            for (int corner = 0; corner < 4; corner++)
                            {
                                int stepU = corner == 1 || corner == 2 ? 1 : 0;
                                int stepV = corner >= 2 ? 1 : 0;
                                double[] point = { center.x, center.y, center.z };
                                point[axis] += side * half[axis];
                                point[u] += -(double)half[u] + 2.0 * half[u] * (i + stepU) / cutsU;
                                point[v] += -(double)half[v] + 2.0 * half[v] * (j + stepV) / cutsV;
                                corners[corner] = Rounded(new Vector3((float)point[0], (float)point[1], (float)point[2]));
                            }
                            AddTriangle(result, corners[0], corners[1], corners[2], normal);
                            AddTriangle(result, corners[0], corners[2], corners[3], normal);
                        }
                    }
                }
            }
            return result;
        }

        // A ring of a tube, around the y axis.
        private static List<Vector3> TorusMesh(Vector3 center, float major, float minor)
        {
            var result = new List<Vector3>();
            var points = new Vector3[TorusRing, TorusTube];
            for (int i = 0; i < TorusRing; i++)
            {
                double theta = Tau * i / TorusRing;
                for (int j = 0; j < TorusTube; j++)
                {
                    double phi = Tau * j / TorusTube;
                    double radius = major + minor * Math.Cos(phi);
                    points[i, j] = Rounded(new Vector3((float)(center.x + radius * Math.Cos(theta)),
                        (float)(center.y + minor * Math.Sin(phi)), (float)(center.z + radius * Math.Sin(theta))));
                }
            }
            for (int i = 0; i < TorusRing; i++)
            {
                for (int j = 0; j < TorusTube; j++)
                {
                    Vector3 a = points[i, j];
                    Vector3 b = points[(i + 1) % TorusRing, j];
                    Vector3 c = points[(i + 1) % TorusRing, (j + 1) % TorusTube];
                    Vector3 d = points[i, (j + 1) % TorusTube];
                    AddTriangle(result, a, b, c, AwayFromTube(center, major, (a + b + c) / 3f));
                    AddTriangle(result, a, c, d, AwayFromTube(center, major, (a + c + d) / 3f));
                }
            }
            return result;
        }

        private static Vector3 AwayFromTube(Vector3 center, float major, Vector3 point)
        {
            double x = (double)point.x - center.x;
            double z = (double)point.z - center.z;
            double rho = Math.Sqrt(x * x + z * z);
            return new Vector3((float)(x - x / rho * major), (float)((double)point.y - center.y), (float)(z - z / rho * major));
        }

        // Two spheres with an opening around the +y pole, joined by a lip. The outer one faces
        // out, the inner one faces the center.
        private static List<Vector3> HollowMesh(Vector3 center, float outer, float inner, float opening)
        {
            var result = new List<Vector3>();
            double start = opening * (Math.PI / 180.0);
            var outside = new Vector3[HollowRings + 1, HollowSegments];
            var inside = new Vector3[HollowRings + 1, HollowSegments];
            for (int k = 0; k <= HollowRings; k++)
            {
                double alpha = start + (Math.PI - start) * k / HollowRings;
                for (int l = 0; l < HollowSegments; l++)
                {
                    double lambda = Tau * l / HollowSegments;
                    double dx = Math.Sin(alpha) * Math.Cos(lambda);
                    double dy = Math.Cos(alpha);
                    double dz = Math.Sin(alpha) * Math.Sin(lambda);
                    outside[k, l] = Rounded(new Vector3((float)(center.x + outer * dx), (float)(center.y + outer * dy),
                        (float)(center.z + outer * dz)));
                    inside[k, l] = Rounded(new Vector3((float)(center.x + inner * dx), (float)(center.y + inner * dy),
                        (float)(center.z + inner * dz)));
                }
            }
            for (int k = 0; k < HollowRings; k++)
            {
                for (int l = 0; l < HollowSegments; l++)
                {
                    int n = (l + 1) % HollowSegments;
                    foreach (var rows in new[] { (outside, 1f), (inside, -1f) })
                    {
                        Vector3 a = rows.Item1[k, l], b = rows.Item1[k, n], c = rows.Item1[k + 1, n], d = rows.Item1[k + 1, l];
                        AddVisible(result, a, b, c, (a + b + c) / 3f - center, rows.Item2);
                        AddVisible(result, a, c, d, (a + c + d) / 3f - center, rows.Item2);
                    }
                }
            }
            // The lip, facing the opening.
            for (int l = 0; l < HollowSegments; l++)
            {
                int n = (l + 1) % HollowSegments;
                double middle = Tau * (l + 0.5) / HollowSegments;
                var toward = new Vector3((float)(-Math.Cos(start) * Math.Cos(middle)), (float)Math.Sin(start),
                    (float)(-Math.Cos(start) * Math.Sin(middle)));
                Vector3 a = outside[0, l], b = outside[0, n], c = inside[0, n], d = inside[0, l];
                AddVisible(result, a, b, c, toward, 1f);
                AddVisible(result, a, c, d, toward, 1f);
            }
            return result;
        }

        private static bool Same(Vector3 a, Vector3 b) => a.x == b.x && a.y == b.y && a.z == b.z;

        // Adds the triangle, unless two of its corners are the same (at the pole).
        private static void AddVisible(List<Vector3> into, Vector3 a, Vector3 b, Vector3 c, Vector3 outward, float facing)
        {
            if (Same(a, b) || Same(b, c) || Same(a, c))
                return;
            AddTriangle(into, a, b, c, outward * facing);
        }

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
