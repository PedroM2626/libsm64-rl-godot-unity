using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Sensors;
using UnityEngine;

namespace ParkourRL
{
    /// <summary>
    /// One Mario trying to follow the waypoints of a task.
    /// compare_agent.gd is the same code for Godot: keep the two in step.
    /// </summary>
    public class CompareAgent : Agent
    {
        // Set by CompareEnvironment before activation.
        public CompareTask task;
        public CompareMario mario;

        private Vector2 stick;
        private bool buttonA, buttonB, buttonZ;
        private int decisions;
        private int waypoint;
        private Vector3 lastPosition;
        private float lastDistance;
        private Vector3 velocity;

        public override void OnEpisodeBegin()
        {
            stick = Vector2.zero;
            buttonA = buttonB = buttonZ = false;
            mario.Spawn();
            decisions = 0;
            waypoint = 0;
            lastPosition = task.Spawn;
            lastDistance = Vector3.Distance(task.Spawn, task.Waypoints[0]);
            velocity = Vector3.zero;
        }

        public override void CollectObservations(VectorSensor sensor)
        {
            foreach (float value in task.Observation(mario.Location, mario.Frame, velocity, mario.FaceAngle,
                         mario.OnGround, waypoint))
                sensor.AddObservation(value);
        }

        // Stick x, stick y, A, B, Z. A button is held while its value is positive.
        public override void OnActionReceived(ActionBuffers actions)
        {
            var move = actions.ContinuousActions;
            stick = new Vector2(Mathf.Clamp(move[0], -1f, 1f), Mathf.Clamp(move[1], -1f, 1f));
            buttonA = move[2] > 0f;
            buttonB = move[3] > 0f;
            buttonZ = move[4] > 0f;
        }

        public void Tick() => mario.Tick(stick, buttonA, buttonB, buttonZ);

        /// <summary>Rewards the decision that just ran and ends the episode when it is over.</summary>
        public void FinishDecision()
        {
            decisions++;
            Vector3 position = mario.Location;
            velocity = position - lastPosition;
            lastPosition = position;

            float distance = Vector3.Distance(position, task.Waypoints[waypoint]);
            bool finished = false;
            float reward = task.ProgressReward * (lastDistance - distance) + task.StepReward;
            if (distance < task.WaypointRadius)
            {
                if (waypoint == task.Waypoints.Length - 1)
                {
                    finished = true;
                    reward += task.GoalReward;
                }
                else
                {
                    reward += task.WaypointReward;
                    waypoint++;
                    distance = Vector3.Distance(position, task.Waypoints[waypoint]);
                }
            }
            lastDistance = distance;

            bool lost = !finished && task.IsLost(position);
            if (lost)
                reward += task.FallReward;
            SetReward(reward);

            if (finished || lost || decisions >= task.MaxDecisions)
                EndEpisode();
        }
    }
}
