using Unity.MLAgents;
using UnityEngine;

namespace ParkourRL
{
    /// <summary>
    /// Base class of the agents that drive a libsm64 Mario. It holds the virtual controller
    /// state that MarioInputProvider feeds to the native simulation.
    /// </summary>
    public abstract class MarioAgent : Agent
    {
        [HideInInspector] public Vector2 joystickInput;
        [HideInInspector] public bool jumpPressed;
        [HideInInspector] public bool kickPressed;
        [HideInInspector] public bool stompPressed;
        [HideInInspector] public Vector3 cameraLookDirection = Vector3.forward;

        protected void ResetInputs()
        {
            joystickInput = Vector2.zero;
            jumpPressed = false;
            kickPressed = false;
            stompPressed = false;
            cameraLookDirection = Vector3.forward;
        }

        /// <summary>Points the virtual camera (and so the joystick frame) at a world position.</summary>
        protected void LookTowards(Vector3 target)
        {
            Vector3 direction = target - transform.position;
            direction.y = 0f;
            cameraLookDirection = direction.sqrMagnitude < 0.01f ? Vector3.forward : direction.normalized;
        }
    }
}
