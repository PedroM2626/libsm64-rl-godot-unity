using System.IO;
using UnityEngine;

namespace LibSM64
{
    /// <summary>
    /// Direct access to libsm64 in its own coordinates and units, for scenes that drive their
    /// Marios themselves instead of through SM64Mario components. Do not use both in a scene.
    /// </summary>
    public static class SM64Native
    {
        public const int MaxGeometryVertices = 3 * Interop.SM64_GEO_MAX_TRIANGLES;

        public struct State
        {
            public Vector3 position;
            public Vector3 velocity; // units per tick
            public float faceAngle;  // radians
            public uint action;
        }

        /// <summary>Mario's mesh as of the last tick, in libsm64 units.</summary>
        public sealed class Geometry
        {
            public readonly Vector3[] position = new Vector3[MaxGeometryVertices];
            public readonly Vector3[] normal = new Vector3[MaxGeometryVertices];
            public readonly Vector3[] color = new Vector3[MaxGeometryVertices];
            public readonly Vector2[] uv = new Vector2[MaxGeometryVertices];
        }

        public static Texture2D MarioTexture => Interop.marioTexture;

        public static void Init()
        {
            if (!Interop.isGlobalInit)
                Interop.GlobalInit(File.ReadAllBytes(Application.dataPath + "/../baserom.us.z64"));
        }

        public static void Terminate()
        {
            if (Interop.isGlobalInit)
                Interop.GlobalTerminate();
        }

        /// <param name="vertices">Nine coordinates per triangle.</param>
        /// <param name="types">One surface type per triangle.</param>
        public static void LoadStaticSurfaces(int[] vertices, short[] types) =>
            Interop.StaticSurfacesLoad(Surfaces(vertices, types));

        public static uint CreateSurfaceObject(int[] vertices, short[] types) =>
            Interop.SurfaceObjectCreateAtOrigin(Surfaces(vertices, types));

        public static void DeleteSurfaceObject(uint id) => Interop.SurfaceObjectDelete(id);

        /// <summary>Returns uint.MaxValue when there is no floor below the position.</summary>
        public static uint CreateMario(Vector3 position) => Interop.MarioCreate(position);

        public static void DeleteMario(uint id) => Interop.MarioDelete(id);

        public static void SetPosition(uint id, Vector3 position) => Interop.SetMarioPosition(id, position);

        public static void SetFaceAngle(uint id, float radians) => Interop.SetMarioFaceAngle(id, radians);

        public static void SetVelocity(uint id, Vector3 velocity, float forwardVelocity) =>
            Interop.SetMarioVelocity(id, velocity, forwardVelocity);

        /// <summary>One tick with the camera looking along +z.</summary>
        public static State Tick(uint id, Vector2 stick, bool a, bool b, bool z, Geometry geometry)
        {
            var inputs = new Interop.SM64MarioInputs
            {
                camLookX = 0f,
                camLookZ = 1f,
                stickX = stick.x,
                stickY = stick.y,
                buttonA = a ? (byte)1 : (byte)0,
                buttonB = b ? (byte)1 : (byte)0,
                buttonZ = z ? (byte)1 : (byte)0,
            };
            var state = Interop.MarioTick(id, inputs, geometry.position, geometry.normal, geometry.color, geometry.uv);
            return new State
            {
                position = new Vector3(state.position[0], state.position[1], state.position[2]),
                velocity = new Vector3(state.velocity[0], state.velocity[1], state.velocity[2]),
                faceAngle = state.faceAngle,
                action = state.action,
            };
        }

        private static Interop.SM64Surface[] Surfaces(int[] v, short[] types)
        {
            var surfaces = new Interop.SM64Surface[types.Length];
            for (int i = 0; i < types.Length; i++)
            {
                int o = 9 * i;
                surfaces[i] = new Interop.SM64Surface
                {
                    type = types[i],
                    v0x = v[o], v0y = v[o + 1], v0z = v[o + 2],
                    v1x = v[o + 3], v1y = v[o + 4], v1z = v[o + 5],
                    v2x = v[o + 6], v2y = v[o + 7], v2z = v[o + 8],
                };
            }
            return surfaces;
        }
    }
}
