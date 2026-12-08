using UnityEngine;

namespace ParkourRL
{
    /// <summary>
    /// The task of the engine comparison. It is mirrored by godot/rl_compare/compare_task.gd:
    /// keep both files in step.
    /// Coordinates are those of libsm64, in meters: y is up and the course runs along +z.
    /// </summary>
    public static class CompareTask
    {
        public const int Agents = 8;
        // Distance between the copies of the course, along x.
        public const float EnvSpacing = 16f;
        public const int TicksPerDecision = 4;
        public const float DecisionSeconds = TicksPerDecision / 30f;
        public const int MaxDecisions = 300;

        public static readonly Vector3 Spawn = new Vector3(0f, 0f, -2f);
        public static readonly Vector3 Goal = new Vector3(0f, 1f, 18f);
        public const float GoalRadius = 1.5f;
        public const float FallHeight = -5f;
        // Top of the floor under the course: libsm64 only lets Mario move above some surface.
        public const float DeathFloorY = -15f;
        public const float DeathFloorMargin = 20f;
        // Center and size of each platform.
        public static readonly (Vector3 center, Vector3 size)[] Platforms =
        {
            (new Vector3(0f, -0.5f, 0f), new Vector3(8f, 1f, 8f)),
            (new Vector3(0f, 0f, 9f), new Vector3(6f, 1f, 6f)),
            (new Vector3(0f, 0.5f, 17f), new Vector3(6f, 1f, 6f)),
        };

        public const float StepPenalty = -0.02f;
        public const float GoalReward = 10f;
        public const float FallReward = -10f;

        public const float PositionScale = 20f;
        public const float VelocityScale = 20f;
        public const float HeightScale = 5f;
        public const int ObservationSize = 13;

        /// <summary>libsm64-unity maps a libsm64 position (x, y, z) to Unity's (-x, y, z).</summary>
        public static Vector3 ToUnity(Vector3 position) => new Vector3(-position.x, position.y, position.z);

        public static Vector3 FromUnity(Vector3 position) => new Vector3(-position.x, position.y, position.z);

        /// <summary>Height of the surface under a position, relative to the course.</summary>
        public static float FloorHeight(Vector3 position)
        {
            float height = DeathFloorY;
            foreach (var (center, size) in Platforms)
            {
                float top = center.y + size.y / 2f;
                if (Mathf.Abs(position.x - center.x) <= size.x / 2f
                    && Mathf.Abs(position.z - center.z) <= size.z / 2f
                    && top <= position.y + 0.1f)
                    height = Mathf.Max(height, top);
            }
            return height;
        }

        public static float[] Observation(Vector3 position, Vector3 velocity, float faceAngle)
        {
            Vector3 toGoal = Clamp((Goal - position) / PositionScale);
            Vector3 place = Clamp(position / PositionScale);
            Vector3 speed = Clamp(velocity / VelocityScale);
            float height = position.y - FloorHeight(position);
            return new[]
            {
                toGoal.x, toGoal.y, toGoal.z,
                place.x, place.y, place.z,
                speed.x, speed.y, speed.z,
                Mathf.Sin(faceAngle), Mathf.Cos(faceAngle),
                Mathf.Clamp01(height / HeightScale),
                height < 0.05f ? 1f : 0f,
            };
        }

        private static Vector3 Clamp(Vector3 v) => new Vector3(
            Mathf.Clamp(v.x, -1f, 1f), Mathf.Clamp(v.y, -1f, 1f), Mathf.Clamp(v.z, -1f, 1f));
    }
}
