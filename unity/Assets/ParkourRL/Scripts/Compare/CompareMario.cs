using System;
using System.Collections.Generic;
using System.Linq;
using LibSM64;
using UnityEngine;

namespace ParkourRL
{
    /// <summary>
    /// One Mario driven straight through libsm64, in libsm64 coordinates and units.
    ///
    /// libsm64 only knows gravity along -y. Under planet gravity, each Mario therefore has his
    /// own copy of the nearby planets, turned around him every tick so that down is -y for
    /// libsm64; Frame turns that libsm64 world back into the task's.
    /// compare_mario.gd is the same code for Godot: keep the two in step.
    /// </summary>
    public class CompareMario
    {
        private const uint ActFlagAir = 0x800;
        // Radians that gravity may turn in one tick.
        private const double MaxTurn = Math.PI / 18.0;
        // Distance between the copies of the planets, one per Mario.
        private const float AnchorSpacing = 10000f;
        private const uint None = uint.MaxValue;

        // Position in the task's world.
        public Vector3 Location { get; private set; }
        public Quaternion Frame { get; private set; } = Quaternion.identity;
        public float FaceAngle { get; private set; }
        public bool OnGround => (action & ActFlagAir) == 0;

        private readonly CompareTask task;
        private readonly Vector3 anchor;
        private readonly SM64Native.Geometry geometry = new SM64Native.Geometry();
        private uint action;
        private Vector3 velocity; // in libsm64's world, units per tick
        private uint id = None;
        private uint surfaces = None;
        private GameObject view;
        private Mesh mesh;

        public CompareMario(CompareTask task, int index)
        {
            this.task = task;
            anchor = new Vector3(index * AnchorSpacing, 0f, 0f);
        }

        public void Spawn()
        {
            Despawn();
            Location = task.Spawn;
            Frame = Quaternion.identity;
            FaceAngle = 0f;
            action = 0;
            velocity = Vector3.zero;
            Vector3 start = task.Spawn;
            if (task.HasPlanets)
            {
                Frame = Quaternion.FromToRotation(Vector3.up, task.UpAt(Location));
                PlacePlanets();
                start = anchor;
            }
            id = SM64Native.CreateMario(start);
        }

        public void Despawn()
        {
            if (id != None)
                SM64Native.DeleteMario(id);
            if (surfaces != None)
                SM64Native.DeleteSurfaceObject(surfaces);
            id = None;
            surfaces = None;
        }

        /// <summary>One libsm64 tick (1/30 s) with the camera looking along +z.</summary>
        public void Tick(Vector2 stick, bool a, bool b, bool z)
        {
            if (task.HasPlanets)
            {
                ScaleGravity();
                TurnGravity();
                PlacePlanets();
                SM64Native.SetPosition(id, anchor);
            }

            var state = SM64Native.Tick(id, stick, a, b, z, geometry);
            Vector3 movedTo = AsGodotReports(state.position);
            if (task.HasPlanets)
                Location += CompareTask.Rotate(Frame, movedTo - anchor);
            else
                Location = movedTo;
            velocity = VelocityAsGodotReports(state.velocity);
            FaceAngle = state.faceAngle;
            action = state.action;
            if (view != null)
                UpdateView(state.position);
        }

        // In the air, adds or takes away part of libsm64's gravity, as the planet below says.
        private void ScaleGravity()
        {
            if (OnGround)
                return;
            double strength = task.StrengthAt(Location);
            if (strength == 1.0)
                return;
            var scaled = new Vector3(velocity.x, (float)(velocity.y - (strength - 1.0) * CompareTask.Gravity), velocity.z);
            double yaw = FaceAngle;
            double forwardSpeed = scaled.x * Math.Sin(yaw) + scaled.z * Math.Cos(yaw);
            SM64Native.SetVelocity(id, VelocityAsGodotSets(scaled), ForwardSpeedAsGodotSets(forwardSpeed));
            velocity = scaled;
        }

        private void TurnGravity()
        {
            Vector3 target = task.UpAt(Location);
            Vector3 current = CompareTask.Rotate(Frame, Vector3.up);
            double x = (double)current.y * target.z - (double)current.z * target.y;
            double y = (double)current.z * target.x - (double)current.x * target.z;
            double z = (double)current.x * target.y - (double)current.y * target.x;
            double sine = Math.Sqrt(x * x + y * y + z * z);
            double cosine = (double)current.x * target.x + (double)current.y * target.y + (double)current.z * target.z;
            double angle = Math.Atan2(sine, cosine);
            if (angle < 0.0001)
                return;
            Vector3 axis = CompareTask.Rotate(Frame, Vector3.right);
            if (sine >= 0.000001)
                axis = new Vector3((float)(x / sine), (float)(y / sine), (float)(z / sine));
            double half = Math.Min(angle, MaxTurn) / 2.0;
            var turn = new Quaternion((float)(axis.x * Math.Sin(half)), (float)(axis.y * Math.Sin(half)),
                (float)(axis.z * Math.Sin(half)), (float)Math.Cos(half));
            Quaternion turned = CompareTask.Combine(turn, Frame);

            // On the ground Mario turns with the planet. In the air he keeps his momentum in
            // the task's world, which is what lets him jump from one planet to another.
            if (!OnGround)
            {
                Quaternion inverse = CompareTask.Conjugate(turned);
                Vector3 kept = CompareTask.Rotate(inverse, CompareTask.Rotate(Frame, velocity));
                double yaw = FaceAngle;
                Vector3 forward = CompareTask.Rotate(inverse, CompareTask.Rotate(Frame,
                    new Vector3((float)Math.Sin(yaw), 0f, (float)Math.Cos(yaw))));
                if (new Vector2(forward.x, forward.z).magnitude > 0.001f)
                {
                    yaw = Math.Atan2(forward.x, forward.z);
                    FaceAngle = (float)yaw;
                    SM64Native.SetFaceAngle(id, FaceAngle);
                }
                double forwardSpeed = kept.x * Math.Sin(yaw) + kept.z * Math.Cos(yaw);
                SM64Native.SetVelocity(id, VelocityAsGodotSets(kept), ForwardSpeedAsGodotSets(forwardSpeed));
                velocity = kept;
            }
            Frame = turned;
        }

        private void PlacePlanets()
        {
            int nearest = task.NearestPlanet(Location);
            var corners = new List<int>();
            for (int planet = 0; planet < task.PlanetCenters.Count; planet++)
                if (planet == nearest || task.DistanceToPlanet(planet, Location) <= CompareTask.PlanetView)
                    AddPlanet(corners, planet, CompareTask.PlanetNear);
            if (corners.Count == 0)
                AddPlanet(corners, nearest, float.PositiveInfinity);
            if (surfaces != None)
                SM64Native.DeleteSurfaceObject(surfaces);
            surfaces = SM64Native.CreateSurfaceObject(corners.ToArray(), new short[corners.Count / 9]);
        }

        // Adds the triangles of a planet near Mario, turned into his libsm64 world.
        private void AddPlanet(List<int> into, int planet, float reach)
        {
            // The rotation matrix of the inverse of the frame, in double precision.
            double qx = -(double)Frame.x, qy = -(double)Frame.y, qz = -(double)Frame.z, qw = Frame.w;
            double m00 = 1.0 - 2.0 * (qy * qy + qz * qz);
            double m01 = 2.0 * (qx * qy - qw * qz);
            double m02 = 2.0 * (qx * qz + qw * qy);
            double m10 = 2.0 * (qx * qy + qw * qz);
            double m11 = 1.0 - 2.0 * (qx * qx + qz * qz);
            double m12 = 2.0 * (qy * qz - qw * qx);
            double m20 = 2.0 * (qx * qz - qw * qy);
            double m21 = 2.0 * (qy * qz + qw * qx);
            double m22 = 1.0 - 2.0 * (qx * qx + qy * qy);

            Vector3[] vertices = task.PlanetVertices[planet];
            int[] indices = task.PlanetIndices[planet];
            Vector3[] middles = task.PlanetMiddles[planet];
            var turned = new int[3 * vertices.Length];
            var done = new bool[vertices.Length];
            Vector3 location = Location;
            for (int triangle = 0; triangle < middles.Length; triangle++)
            {
                double dx = (double)middles[triangle].x - location.x;
                double dy = (double)middles[triangle].y - location.y;
                double dz = (double)middles[triangle].z - location.z;
                if (dx * dx + dy * dy + dz * dz > (double)reach * reach)
                    continue;
                for (int corner = 0; corner < 3; corner++)
                {
                    int i = indices[3 * triangle + corner];
                    if (!done[i])
                    {
                        done[i] = true;
                        double x = (double)vertices[i].x - location.x;
                        double y = (double)vertices[i].y - location.y;
                        double z = (double)vertices[i].z - location.z;
                        turned[3 * i] = (int)Math.Floor(m00 * x + m01 * y + m02 * z + anchor.x + 0.5);
                        turned[3 * i + 1] = (int)Math.Floor(m10 * x + m11 * y + m12 * z + anchor.y + 0.5);
                        turned[3 * i + 2] = (int)Math.Floor(m20 * x + m21 * y + m22 * z + anchor.z + 0.5);
                    }
                    into.Add(turned[3 * i]);
                    into.Add(turned[3 * i + 1]);
                    into.Add(turned[3 * i + 2]);
                }
            }
        }

        /// <summary>Draws Mario. Only for watching: the training player has no graphics.</summary>
        public void CreateView(Material material)
        {
            view = new GameObject("MarioMesh");
            mesh = new Mesh();
            mesh.MarkDynamic();
            mesh.vertices = geometry.position;
            mesh.triangles = Enumerable.Range(0, SM64Native.MaxGeometryVertices).ToArray();
            view.AddComponent<MeshFilter>().sharedMesh = mesh;
            view.AddComponent<MeshRenderer>().material = material;
        }

        private void UpdateView(Vector3 local)
        {
            mesh.vertices = geometry.position;
            mesh.normals = geometry.normal;
            mesh.colors = System.Array.ConvertAll(geometry.color, c => new Color(c.x, c.y, c.z, 1f));
            mesh.uv = geometry.uv;
            mesh.RecalculateBounds();

            // Unity mirrors libsm64's x axis. Under gravity, also go back to the task's world.
            Quaternion turn = task.HasPlanets
                ? new Quaternion(Frame.x, -Frame.y, -Frame.z, Frame.w)
                : Quaternion.identity;
            view.transform.rotation = turn;
            view.transform.localScale = new Vector3(-1f, 1f, 1f) / 100f;
            view.transform.position = task.HasPlanets
                ? ToUnity(Location) - turn * ToUnity(local)
                : Vector3.zero;
        }

        public static Vector3 ToUnity(Vector3 point) => new Vector3(-point.x, point.y, point.z) / 100f;

        // libsm64-godot speaks meters and meters per second, so in Godot every value goes
        // through a conversion and back in 32 bits. These repeat that here, to the last bit.
        // Mono may keep a float expression in double precision: each cast rounds it.

        private static Vector3 AsGodotReports(Vector3 v) => new Vector3(
            AsGodotReports(v.x), AsGodotReports(v.y), AsGodotReports(v.z));

        private static float AsGodotReports(float value)
        {
            float meters = (float)(value / 100f);
            return (float)(meters * 100f);
        }

        private static Vector3 VelocityAsGodotReports(Vector3 v) => new Vector3(
            VelocityAsGodotReports(v.x), VelocityAsGodotReports(v.y), VelocityAsGodotReports(v.z));

        private static float VelocityAsGodotReports(float value)
        {
            float metersPerSecond = (float)(value / (100.0 * (1.0 / 30.0)));
            float unitsPerSecond = (float)(metersPerSecond * 100f);
            return (float)(unitsPerSecond / 30f);
        }

        private static Vector3 VelocityAsGodotSets(Vector3 v) => new Vector3(
            VelocityAsGodotSets(v.x), VelocityAsGodotSets(v.y), VelocityAsGodotSets(v.z));

        private static float VelocityAsGodotSets(float value)
        {
            float meters = (float)(value / 100f);
            float metersPerSecond = (float)(meters * 30f);
            return (float)(metersPerSecond * (float)(100.0 * (1.0 / 30.0)));
        }

        private static float ForwardSpeedAsGodotSets(double value)
        {
            float metersPerSecond = (float)(value * 30.0 / 100.0);
            float unitsPerSecond = (float)(metersPerSecond * 100f);
            return (float)(unitsPerSecond * (1.0 / 30.0));
        }
    }
}
