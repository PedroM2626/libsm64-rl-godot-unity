using LibSM64;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Sensors;
using UnityEngine;

namespace ParkourRL
{
    /// <summary>One Mario on one copy of the comparison course.</summary>
    public class CompareAgent : MarioAgent
    {
        // Position of this copy of the course, set by CompareEnvironment before activation.
        public Vector3 offset;

        private SM64Mario mario;
        private int decisions;
        private Vector3 lastPosition;
        private float lastDistance;
        private Vector3 velocity;

        private Vector3 LocalPosition => CompareTask.FromUnity(transform.position) - offset;

        public override void OnEpisodeBegin()
        {
            ResetInputs(); // the camera looks along +z, which is also +z in libsm64
            if (mario == null)
                mario = GetComponent<SM64Mario>();
            mario.Teleport(CompareTask.ToUnity(offset + CompareTask.Spawn));

            decisions = 0;
            lastPosition = CompareTask.Spawn;
            lastDistance = Vector3.Distance(CompareTask.Spawn, CompareTask.Goal);
            velocity = Vector3.zero;
        }

        public override void CollectObservations(VectorSensor sensor)
        {
            float faceAngle = mario != null ? mario.FaceAngle : 0f;
            foreach (float value in CompareTask.Observation(LocalPosition, velocity, faceAngle))
                sensor.AddObservation(value);
        }

        // Stick x, stick y, A, B, Z. A button is held while its value is positive.
        public override void OnActionReceived(ActionBuffers actions)
        {
            var move = actions.ContinuousActions;
            // libsm64-unity negates the vertical axis of the joystick.
            joystickInput = new Vector2(Mathf.Clamp(move[0], -1f, 1f), -Mathf.Clamp(move[1], -1f, 1f));
            jumpPressed = move[2] > 0f;
            kickPressed = move[3] > 0f;
            stompPressed = move[4] > 0f;
        }

        /// <summary>Rewards the decision that just ran and ends the episode when it is over.</summary>
        public void FinishDecision()
        {
            decisions++;
            Vector3 position = LocalPosition;
            velocity = (position - lastPosition) / CompareTask.DecisionSeconds;
            lastPosition = position;

            float distance = Vector3.Distance(position, CompareTask.Goal);
            bool reached = distance < CompareTask.GoalRadius;
            bool fell = position.y < CompareTask.FallHeight;
            float reward = lastDistance - distance + CompareTask.StepPenalty;
            lastDistance = distance;
            if (reached)
                reward += CompareTask.GoalReward;
            else if (fell)
                reward += CompareTask.FallReward;
            SetReward(reward);

            if (reached || fell || decisions >= CompareTask.MaxDecisions)
                EndEpisode();
        }
    }
}
