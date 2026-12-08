using UnityEngine;
using LibSM64;
using Unity.MLAgents.Sensors;
using Unity.MLAgents.Actuators;
using System.Collections.Generic;

namespace ParkourRL
{
    /// <summary>
    /// Dreamer-optimized Mario agent.
    /// Designed for world-model based reinforcement learning with enhanced observations.
    /// </summary>
    public class MarioDreamerAgent : MarioAgent
    {
        [Header("Mario Components")]
        [SerializeField] private SM64Mario marioComponent;

        [Header("Team")]
        public int teamId = 0;
        public Color teamColor = Color.magenta;

        [Header("Environment")]
        [SerializeField] private DreamerParkourEnvironment dreamerEnv;
        [SerializeField] private Transform targetGoal;

        [Header("Dreamer Observations")]
        [SerializeField] private int raycastCount = 12;
        [SerializeField] private float raycastDistance = 15f;

        private Vector3 startPosition;
        private Vector3 previousPosition;
        private float initialDistanceToGoal;
        private float previousDistanceToGoal;
        private float bestDistanceToGoal;
        private float episodeTime;

        private const float MAX_EPISODE_TIME = 60f;
        private RaycastHit[] raycastHitsCache = new RaycastHit[1];
        private float closestDistanceToGoal;

        // References to other agents
        private List<MarioDreamerAgent> rivals = new List<MarioDreamerAgent>();

        // Dreamer-specific tracking
        private float[] lastActions;
        private Vector3 lastVelocity;

        void Awake()
        {
            if (marioComponent == null)
                marioComponent = GetComponent<SM64Mario>();
            lastActions = new float[5];
        }

        public override void Initialize()
        {
            base.Initialize();
            ResetInputs();

            var bp = GetComponent<Unity.MLAgents.Policies.BehaviorParameters>();
            if (bp != null)
                bp.BrainParameters.VectorObservationSize = 47;
        }

        public override void OnEpisodeBegin()
        {
            ResetInputs();

            if (dreamerEnv != null)
            {
                dreamerEnv.RespawnAgent(this);
                startPosition = dreamerEnv.GetCurrentSpawnPoint(this);
            }
            else
            {
                transform.position = startPosition;
            }

            initialDistanceToGoal = GetDistanceToGoal();
            previousDistanceToGoal = initialDistanceToGoal;
            bestDistanceToGoal = initialDistanceToGoal;
            closestDistanceToGoal = initialDistanceToGoal;
            previousPosition = transform.position;
            episodeTime = 0f;

            // Reset last actions
            for (int i = 0; i < lastActions.Length; i++)
                lastActions[i] = 0f;
            lastVelocity = Vector3.zero;
        }

        public void SetRivals(List<MarioDreamerAgent> allAgents)
        {
            rivals = new List<MarioDreamerAgent>();
            foreach (var a in allAgents)
            {
                if (a != this)
                    rivals.Add(a);
            }
        }

        // ===== DREAMER-OPTIMIZED OBSERVATIONS: 47 obs =====
        // Enhanced for world model learning with temporal and spatial features
        public override void CollectObservations(VectorSensor sensor)
        {
            Vector3 position = transform.position;
            Vector3 envOffset = dreamerEnv != null ? dreamerEnv.transform.position : Vector3.zero;
            Vector3 localPosition = position - envOffset;

            // [3 obs] Mario position (normalized)
            sensor.AddObservation(localPosition.x / 25f);
            sensor.AddObservation(localPosition.y / 10f);
            sensor.AddObservation(localPosition.z / 25f);

            // [4 obs] Direction and distance to goal
            if (targetGoal != null)
            {
                Vector3 toGoal = targetGoal.position - position;
                sensor.AddObservation(toGoal.x / 25f);
                sensor.AddObservation(toGoal.y / 10f);
                sensor.AddObservation(toGoal.z / 25f);
                sensor.AddObservation(toGoal.magnitude / 30f);
            }
            else
            {
                sensor.AddObservation(0f);
                sensor.AddObservation(0f);
                sensor.AddObservation(0f);
                sensor.AddObservation(0f);
            }

            // [3 obs] Mario velocity (current)
            Vector3 velocity = (position - previousPosition) / Mathf.Max(Time.fixedDeltaTime, 0.001f);
            sensor.AddObservation(Mathf.Clamp(velocity.x / 10f, -1f, 1f));
            sensor.AddObservation(Mathf.Clamp(velocity.y / 10f, -1f, 1f));
            sensor.AddObservation(Mathf.Clamp(velocity.z / 10f, -1f, 1f));

            // [3 obs] Last velocity (temporal feature for world model)
            sensor.AddObservation(Mathf.Clamp(lastVelocity.x / 10f, -1f, 1f));
            sensor.AddObservation(Mathf.Clamp(lastVelocity.y / 10f, -1f, 1f));
            sensor.AddObservation(Mathf.Clamp(lastVelocity.z / 10f, -1f, 1f));

            // [1 obs] Is airborne?
            bool isGrounded = Physics.RaycastNonAlloc(position + Vector3.up * 0.1f, Vector3.down, raycastHitsCache, 0.5f) > 0;
            sensor.AddObservation(isGrounded ? 0f : 1f);

            // [1 obs] Is moving?
            sensor.AddObservation(velocity.magnitude > 0.1f ? 1f : 0f);

            // [24 obs] Enhanced raycasts (12 rays, 2 values each: distance + height diff)
            for (int i = 0; i < raycastCount; i++)
            {
                float angle = (360f / raycastCount) * i;
                Vector3 direction = Quaternion.Euler(0, angle, 0) * Vector3.forward;

                if (Physics.RaycastNonAlloc(position + Vector3.up * 0.5f, direction, raycastHitsCache, raycastDistance) > 0)
                {
                    sensor.AddObservation(raycastHitsCache[0].distance / raycastDistance);
                    sensor.AddObservation(Mathf.Clamp((raycastHitsCache[0].point.y - position.y) / 5f, -1f, 1f));
                }
                else
                {
                    sensor.AddObservation(1f);
                    sensor.AddObservation(0f);
                }
            }

            // [1 obs] Ground height below
            if (Physics.RaycastNonAlloc(position + Vector3.up * 0.5f, Vector3.down, raycastHitsCache, 20f) > 0)
            {
                sensor.AddObservation(raycastHitsCache[0].distance / 20f);
            }
            else
            {
                sensor.AddObservation(1f);
            }

            // [2 obs] Temporal features
            sensor.AddObservation(episodeTime / MAX_EPISODE_TIME);
            sensor.AddObservation(GetCurrentRanking());

            // [5 obs] Last actions (for temporal consistency)
            for (int i = 0; i < lastActions.Length; i++)
            {
                sensor.AddObservation(lastActions[i]);
            }

            // Total: 3 + 4 + 3 + 3 + 1 + 1 + 24 + 1 + 2 + 5 = 47
            // NOTE: Do NOT add padding. BrainParameters.VectorObservationSize must be 47.
            // Python side (train_dreamer.py) must use obs_dim=47 to match.

            lastVelocity = velocity;
        }

        public override void OnActionReceived(ActionBuffers actions)
        {
            // Continuous actions: joystick
            joystickInput = new Vector2(
                Mathf.Clamp(actions.ContinuousActions[0], -1f, 1f),
                Mathf.Clamp(actions.ContinuousActions[1], -1f, 1f)
            );

            // Discrete actions: [0] Jump, [1] Kick/Punch, [2] Stomp
            jumpPressed = actions.DiscreteActions[0] == 1;
            kickPressed = actions.DiscreteActions[1] == 1;
            stompPressed = actions.DiscreteActions[2] == 1;

            // Store last actions for observations
            lastActions[0] = joystickInput.x;
            lastActions[1] = joystickInput.y;
            lastActions[2] = jumpPressed ? 1f : 0f;
            lastActions[3] = kickPressed ? 1f : 0f;
            lastActions[4] = stompPressed ? 1f : 0f;

            // Camera points toward goal
            if (targetGoal != null)
                LookTowards(targetGoal.position);

            // ========== DREAMER-OPTIMIZED REWARDS ==========
            Vector3 currentPos = transform.position;
            float currentDistance = GetDistanceToGoal();

            // -- Small step penalty to encourage efficiency --
            float moveDelta = Vector3.Distance(currentPos, previousPosition);
            AddReward(-0.002f);

            // -- Progress reward (shaped) --
            // Symmetric, so walking back and forth cannot accumulate reward.
            AddReward((previousDistanceToGoal - currentDistance) * 2.5f);

            // -- Distance milestone --
            if (currentDistance < bestDistanceToGoal - 1.0f)
            {
                AddReward(3.0f);
                bestDistanceToGoal = currentDistance;
            }

            // -- Speed bonus (Dreamer encourages smooth trajectories) --
            // Only on ground gained for the first time in this episode.
            float speed = moveDelta / Time.fixedDeltaTime;
            if (speed > 2f && currentDistance < closestDistanceToGoal)
            {
                AddReward(0.01f * speed);
            }
            closestDistanceToGoal = Mathf.Min(closestDistanceToGoal, currentDistance);

            previousDistanceToGoal = currentDistance;
            previousPosition = currentPos;
        }

        public override void Heuristic(in ActionBuffers actionsOut)
        {
            var continuousActions = actionsOut.ContinuousActions;
            continuousActions[0] = Input.GetAxis("Horizontal");
            continuousActions[1] = Input.GetAxis("Vertical");

            var discreteActions = actionsOut.DiscreteActions;
            discreteActions[0] = Input.GetButton("Jump") ? 1 : 0;
            discreteActions[1] = Input.GetMouseButton(0) ? 1 : 0;
            discreteActions[2] = Input.GetKey(KeyCode.LeftShift) ? 1 : 0;
        }

        void Start()
        {
            if (GetComponent<MarioInputProvider>() == null)
            {
                gameObject.AddComponent<MarioInputProvider>();
            }
        }

        void FixedUpdate()
        {
            episodeTime += Time.fixedDeltaTime;

            if (GoalArea.Contains(targetGoal, transform.position))
            {
                ReachGoal();
                return;
            }

            // Death by fall
            if (transform.position.y < -5f)
            {
                AddReward(-15f);
                EndEpisode();
                return;
            }

            // Timeout
            if (episodeTime > MAX_EPISODE_TIME)
            {
                AddReward(-5f);
                EndEpisode();
            }
        }

        private void ReachGoal()
        {
            float timeBonus = Mathf.Max(0, (MAX_EPISODE_TIME - episodeTime) * 0.5f);
            AddReward(50f + timeBonus);

            if (dreamerEnv != null)
                dreamerEnv.RegisterFinish(this);

            EndEpisode();
        }

        public void SetGoal(Transform goal)
        {
            targetGoal = goal;
        }

        public void SetDreamerEnv(DreamerParkourEnvironment env)
        {
            dreamerEnv = env;
        }

        public float GetDistanceToGoal()
        {
            if (targetGoal == null) return 999f;
            return Vector3.Distance(transform.position, targetGoal.position);
        }

        private float GetCurrentRanking()
        {
            if (rivals.Count == 0) return 0.5f;
            
            int agentsAhead = 0;
            float myDist = GetDistanceToGoal();
            
            foreach (var rival in rivals)
            {
                if (rival != null && rival.gameObject.activeInHierarchy)
                {
                    if (rival.GetDistanceToGoal() < myDist)
                        agentsAhead++;
                }
            }
            
            return 1f - (agentsAhead / (float)rivals.Count);
        }

        public void OnRivalFinished(MarioDreamerAgent rival)
        {
            // Encouragement to finish faster
            AddReward(-1f);
        }

        public float EpisodeTime => episodeTime;
    }
}
