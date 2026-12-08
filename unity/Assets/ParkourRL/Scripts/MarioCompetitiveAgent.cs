using UnityEngine;
using LibSM64;
using Unity.MLAgents;
using Unity.MLAgents.Sensors;
using Unity.MLAgents.Actuators;
using System.Collections.Generic;

namespace ParkourRL
{
    /// <summary>
    /// Competitive Mario agent: races other Marios on the same map.
    /// Observations include the three nearest rivals. libsm64 Marios do not collide with each
    /// other, so the Kick and Stomp buttons only change Mario's own movement.
    /// NOTE (DQN slot): train_competitive_sb3.py gives DQN 18 discrete actions
    /// (3 stick X x 3 stick Y x 2 jump), so its Kick/Stomp buttons are always released.
    /// </summary>
    public class MarioCompetitiveAgent : MarioAgent
    {
        [Header("Mario Components")]
        [SerializeField] private SM64Mario marioComponent;

        [Header("Team")]
        public int teamId = 0;
        public Color teamColor = Color.red;

        [Header("Environment")]
        [SerializeField] private CompetitiveParkourEnvironment competitiveEnv;
        [SerializeField] private Transform targetGoal;

        [Header("Observations")]
        [SerializeField] private int raycastCount = 8;
        [SerializeField] private float raycastDistance = 10f;

        private Vector3 startPosition;
        private Vector3 previousPosition;
        private float initialDistanceToGoal;
        private float previousDistanceToGoal;
        private float bestDistanceToGoal;
        private float episodeTime;
        private float bestCompletionTime;

        private const float MAX_EPISODE_TIME = 45f; // More time for competition
        private RaycastHit[] raycastHitsCache = new RaycastHit[1];

        /// <summary>Number of times this agent has reached the goal since it was spawned.</summary>
        public int GoalsReached { get; private set; }

        /// <summary>Duration in seconds of the last episode that ended at the goal.</summary>
        public float LastGoalTime { get; private set; }

        // ===== EVAL MODE (in-game ONNX evaluation, see OnnxEvalRunner) =====
        // When true, OnnxEvalRunner drives this agent via SetEvalAction and the actions
        // coming from the ML-Agents policy are ignored. The training path is untouched.
        [HideInInspector] public bool evalMode = false;

        /// <summary>
        /// Inject an externally-computed action (eval only), keeping the camera facing the
        /// goal like the training path does.
        /// </summary>
        public void SetEvalAction(float joyX, float joyY, bool jump, bool kick, bool stomp)
        {
            evalMode = true;
            joystickInput = new Vector2(Mathf.Clamp(joyX, -1f, 1f), Mathf.Clamp(joyY, -1f, 1f));
            jumpPressed = jump;
            kickPressed = kick;
            stompPressed = stomp;
            if (targetGoal != null)
                LookTowards(targetGoal.position);
            // Mirror OnActionReceived bookkeeping: training updates these once per
            // decision (DecisionPeriod physics steps). The eval runner injects at the
            // same cadence, so velocity observations keep training semantics.
            // (Without this, previousPosition stays at spawn forever and the
            // velocity obs saturates — policy sees garbage and stands still.)
            previousPosition = transform.position;
            previousDistanceToGoal = GetDistanceToGoal();
        }

        // Reference to other agents in the same environment
        private List<MarioCompetitiveAgent> rivals = new List<MarioCompetitiveAgent>();

        void Awake()
        {
            if (marioComponent == null)
                marioComponent = GetComponent<SM64Mario>();
            bestCompletionTime = MAX_EPISODE_TIME;
        }

        public override void Initialize()
        {
            base.Initialize();
            ResetInputs();
            
            // Ensure BehaviorParameters has the correct observation size (42)
            var bp = GetComponent<Unity.MLAgents.Policies.BehaviorParameters>();
            if (bp != null && bp.BrainParameters.VectorObservationSize != 42)
            {
                bp.BrainParameters.VectorObservationSize = 42;
            }
        }

        public override void OnEpisodeBegin()
        {
            ResetInputs();

            if (competitiveEnv != null)
            {
                competitiveEnv.RespawnAgent(this);
                startPosition = competitiveEnv.GetCurrentSpawnPoint(this);
            }
            else
            {
                transform.position = startPosition;
            }

            initialDistanceToGoal = GetDistanceToGoal();
            previousDistanceToGoal = initialDistanceToGoal;
            bestDistanceToGoal = initialDistanceToGoal;
            previousPosition = transform.position;
            episodeTime = 0f;
        }

        public void SetRivals(List<MarioCompetitiveAgent> allAgents)
        {
            rivals = new List<MarioCompetitiveAgent>();
            foreach (var a in allAgents)
            {
                if (a != this)
                    rivals.Add(a);
            }
        }

        // ===== OBSERVATIONS: 30 + 12 (rivals) = 42 obs =====
        public override void CollectObservations(VectorSensor sensor)
        {
            Vector3 position = transform.position;
            Vector3 envOffset = competitiveEnv != null ? competitiveEnv.transform.position : Vector3.zero;
            Vector3 localPosition = position - envOffset;

            // [3 obs] Mario position (normalized and relative)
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

            // [3 obs] Mario velocity
            Vector3 velocity = (position - previousPosition) / Mathf.Max(Time.fixedDeltaTime, 0.001f);
            sensor.AddObservation(Mathf.Clamp(velocity.x / 10f, -1f, 1f));
            sensor.AddObservation(Mathf.Clamp(velocity.y / 10f, -1f, 1f));
            sensor.AddObservation(Mathf.Clamp(velocity.z / 10f, -1f, 1f));

            // [1 obs] Is airborne?
            bool isGrounded = Physics.RaycastNonAlloc(position + Vector3.up * 0.1f, Vector3.down, raycastHitsCache, 0.5f) > 0;
            sensor.AddObservation(isGrounded ? 0f : 1f);

            // [16 obs] Raycasts to detect terrain/obstacles/rivals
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

            // [1 obs] Normalized time
            sensor.AddObservation(episodeTime / MAX_EPISODE_TIME);

            // [1 obs] Relative ranking position (0=last, 1=first)
            float myRank = GetCurrentRanking();
            sensor.AddObservation(myRank);

            // [12 obs] Information about up to 3 closest rivals (4 obs each)
            // For each rival: [directionX, directionZ, distance, progressDifference]
            List<MarioCompetitiveAgent> sortedRivals = new List<MarioCompetitiveAgent>(rivals);
            sortedRivals.Sort((a, b) => 
                Vector3.Distance(position, a.transform.position).CompareTo(
                    Vector3.Distance(position, b.transform.position)));

            for (int i = 0; i < 3; i++)
            {
                if (i < sortedRivals.Count && sortedRivals[i] != null && sortedRivals[i].gameObject.activeInHierarchy)
                {
                    Vector3 toRival = sortedRivals[i].transform.position - position;
                    float rivalDist = toRival.magnitude;
                    sensor.AddObservation(toRival.x / 25f);
                    sensor.AddObservation(toRival.z / 25f);
                    sensor.AddObservation(Mathf.Clamp(rivalDist / 20f, 0, 1));
                    // Relative progress: positive = rival is closer to goal than me
                    float rivalGoalDist = sortedRivals[i].GetDistanceToGoal();
                    float progressDiff = (GetDistanceToGoal() - rivalGoalDist) / Mathf.Max(initialDistanceToGoal, 0.1f);
                    sensor.AddObservation(Mathf.Clamp(progressDiff, -1f, 1f));
                }
                else
                {
                    sensor.AddObservation(0f);
                    sensor.AddObservation(0f);
                    sensor.AddObservation(1f); // Far away
                    sensor.AddObservation(0f);
                }
            }

            // Total: 3 + 4 + 3 + 1 + 16 + 1 + 1 + 1 + 12 = 42
        }

        public override void OnActionReceived(ActionBuffers actions)
        {
            if (evalMode)
                return;

            // Continuous actions: joystick
            joystickInput = new Vector2(
                Mathf.Clamp(actions.ContinuousActions[0], -1f, 1f),
                Mathf.Clamp(actions.ContinuousActions[1], -1f, 1f)
            );

            // Discrete actions: [0] Jump, [1] Kick/Punch, [2] Stomp
            jumpPressed = actions.DiscreteActions[0] == 1;
            kickPressed = actions.DiscreteActions[1] == 1;
            stompPressed = actions.DiscreteActions[2] == 1;

            // Camera points toward goal
            if (targetGoal != null)
                LookTowards(targetGoal.position);

            // ========== COMPETITIVE REWARDS ==========
            // Goal, fall and timeout are checked in FixedUpdate.
            Vector3 currentPos = transform.position;
            float currentDistance = GetDistanceToGoal();

            // -- Inactivity penalty --
            float moveDelta = Vector3.Distance(currentPos, previousPosition);
            float stepPenalty = (moveDelta < 0.05f) ? -0.015f : -0.003f;
            AddReward(stepPenalty);

            // -- Progress reward --
            // Symmetric, so walking back and forth cannot accumulate reward.
            AddReward((previousDistanceToGoal - currentDistance) * 3.0f);

            // -- Distance milestone --
            if (currentDistance < bestDistanceToGoal - 1.0f)
            {
                AddReward(5.0f);
                bestDistanceToGoal = currentDistance;
            }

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
            discreteActions[1] = Input.GetMouseButton(0) ? 1 : 0;   // Kick
            discreteActions[2] = Input.GetKey(KeyCode.LeftShift) ? 1 : 0; // Stomp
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
            // Episode timer - runs every FixedUpdate for accuracy
            episodeTime += Time.fixedDeltaTime;

            if (GoalArea.Contains(targetGoal, transform.position))
            {
                ReachGoal();
                return;
            }

            // Death by fall (checked every physics frame)
            if (transform.position.y < startPosition.y - 3.0f)
            {
                float progressRatio = 1.0f - (GetDistanceToGoal() / Mathf.Max(initialDistanceToGoal, 0.1f));
                AddReward(-2.0f + progressRatio * 1.0f);
                EndEpisode();
                return;
            }

            // Timeout (checked every physics frame)
            if (episodeTime >= MAX_EPISODE_TIME)
            {
                float progressRatio = 1.0f - (GetDistanceToGoal() / Mathf.Max(initialDistanceToGoal, 0.1f));
                AddReward(-8.0f + progressRatio * 3.0f);
                EndEpisode();
            }
        }

        private void ReachGoal()
        {
            // Time bonus
            float timeBonus = Mathf.Max(0, MAX_EPISODE_TIME - episodeTime) * 2.0f;

            // Personal record bonus
            float recordBonus = 0f;
            if (episodeTime < bestCompletionTime)
            {
                recordBonus = (bestCompletionTime - episodeTime) * 3.0f;
                bestCompletionTime = episodeTime;
            }

            GoalsReached++;
            LastGoalTime = episodeTime;

            // The environment only keeps the scoreboard; there is no reward for beating rivals.
            if (competitiveEnv != null)
                competitiveEnv.RegisterFinish(this);

            AddReward(50f + timeBonus + recordBonus);
            EndEpisode();
        }

        // ===== PUBLIC METHODS =====

        public float GetDistanceToGoal()
        {
            if (targetGoal == null) return float.MaxValue;
            Vector3 a = transform.position;
            Vector3 b = targetGoal.position;
            return Vector3.Distance(new Vector3(a.x, 0, a.z), new Vector3(b.x, 0, b.z));
        }

        public float GetCurrentRanking()
        {
            if (rivals.Count == 0) return 1f;
            int aheadCount = 0;
            float myDist = GetDistanceToGoal();
            foreach (var rival in rivals)
            {
                if (rival != null && rival.gameObject.activeInHierarchy)
                {
                    if (myDist < rival.GetDistanceToGoal())
                        aheadCount++;
                }
            }
            return (float)aheadCount / Mathf.Max(rivals.Count, 1);
        }

        public void SetGoal(Transform g) { targetGoal = g; }
        public void SetCompetitiveEnv(CompetitiveParkourEnvironment env) { competitiveEnv = env; }
        public float EpisodeTimeElapsed => episodeTime;

        void OnDrawGizmosSelected()
        {
            Gizmos.color = teamColor;
            Vector3 position = transform.position + Vector3.up * 0.5f;

            for (int i = 0; i < raycastCount; i++)
            {
                float angle = (360f / raycastCount) * i;
                Vector3 direction = Quaternion.Euler(0, angle, 0) * Vector3.forward;
                Gizmos.DrawRay(position, direction * raycastDistance);
            }
        }
    }
}
