using LibSM64;
using UnityEngine;

namespace ParkourRL
{
    /// <summary>
    /// Feeds libsm64 with the controller state of the MarioAgent on the same GameObject.
    /// </summary>
    public class MarioInputProvider : SM64InputProvider
    {
        private MarioAgent agent;

        // Looked up lazily: the environments do not all add the agent before this component.
        private MarioAgent Agent
        {
            get
            {
                if (agent == null)
                    agent = GetComponent<MarioAgent>();
                return agent;
            }
        }

        public override Vector3 GetCameraLookDirection()
        {
            return Agent != null ? Agent.cameraLookDirection.normalized : Vector3.forward;
        }

        public override Vector2 GetJoystickAxes()
        {
            return Agent != null ? Agent.joystickInput : Vector2.zero;
        }

        public override bool GetButtonHeld(Button button)
        {
            if (Agent == null)
                return false;

            switch (button)
            {
                case Button.Jump: return Agent.jumpPressed;
                case Button.Kick: return Agent.kickPressed;
                case Button.Stomp: return Agent.stompPressed;
                default: return false;
            }
        }
    }
}
