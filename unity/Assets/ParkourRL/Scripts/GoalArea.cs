using UnityEngine;

namespace ParkourRL
{
    /// <summary>
    /// Decides whether a Mario has reached a goal marker. libsm64 Marios have no Unity collider,
    /// so trigger callbacks never fire for them and the agents must poll this every step.
    /// </summary>
    public static class GoalArea
    {
        // The goal platforms are 8 x 8 and the markers float 0.63 above their top.
        private const float Radius = 4f;
        private const float MaxDepthBelowMarker = 1.5f;

        public static bool Contains(Transform goal, Vector3 position)
        {
            if (goal == null)
                return false;

            // A trigger collider on the marker, if there is one, defines the area.
            if (goal.TryGetComponent(out Collider area) && area.isTrigger)
                return area.bounds.Contains(position);

            float dx = position.x - goal.position.x;
            float dz = position.z - goal.position.z;
            return dx * dx + dz * dz <= Radius * Radius
                && position.y >= goal.position.y - MaxDepthBelowMarker;
        }
    }
}
