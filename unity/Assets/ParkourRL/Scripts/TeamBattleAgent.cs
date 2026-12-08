using UnityEngine;
using LibSM64;
using Unity.MLAgents.Sensors;
using Unity.MLAgents.Actuators;
using System.Collections.Generic;

namespace ParkourRL
{
    /// <summary>
    /// Mario in a team battle: fights with its teammates to defeat the other team.
    /// Observations include teammate and enemy positions and health.
    /// Individual rewards here; team rewards are given by TeamBattleEnvironment (MA-POCA).
    /// </summary>
    public class TeamBattleAgent : MarioAgent
    {
        [Header("Mario Components")]
        [SerializeField] private SM64Mario marioComponent;

        [Header("Team")]
        public int teamId = 0;
        public Color teamColor = Color.red;
        public TeamBattleEnvironment battleEnvironment;
        public float maxHealth = 100f;

        [Header("Observations")]
        [SerializeField] private int raycastCount = 8;
        [SerializeField] private float raycastDistance = 10f;

        // Combat state
        public float currentHealth;
        public bool lastKickPressed = false;
        public bool lastStompPressed = false;
        private float lastKickTime = 0f;
        private float lastStompTime = 0f;
        private const float COMBAT_COOLDOWN = 0.3f;

        // Team references
        private List<TeamBattleAgent> teammates = new List<TeamBattleAgent>();
        private List<TeamBattleAgent> rivals = new List<TeamBattleAgent>();

        // Rewards. A battle lasts up to about 3600 physics steps (30 per second), so the time
        // penalties add up to about 1.1: less than being eliminated (2), otherwise dying early
        // would pay off.
        private const float STEP_PENALTY = -0.0001f;
        private const float IDLE_STEP_PENALTY = -0.0003f;
        private const float APPROACH_REWARD_PER_METER = 0.05f;

        // Tracking
        private Vector3 previousPosition;
        private float previousRivalDistance;
        private int previousLivingRivals;
        private float episodeTime;
        private const float MAX_EPISODE_TIME = 120f;
        private RaycastHit[] raycastHitsCache = new RaycastHit[1];

        /// <summary>
        /// Returns only the agents that still exist and are active.
        /// </summary>
        private List<TeamBattleAgent> GetValidAgents(List<TeamBattleAgent> source)
        {
            List<TeamBattleAgent> valid = new List<TeamBattleAgent>();
            foreach (var a in source)
            {
                if (a != null && a.gameObject != null && a.gameObject.activeInHierarchy)
                    valid.Add(a);
            }
            return valid;
        }

        void Awake()
        {
            if (marioComponent == null)
                marioComponent = GetComponent<SM64Mario>();

            currentHealth = maxHealth;
        }

        public override void Initialize()
        {
            base.Initialize();
            ResetControls();
        }

        public override void OnEpisodeBegin()
        {
            ResetForBattle();
        }

        /// <summary>Restores health and per-battle state, at the current position.</summary>
        public void ResetForBattle()
        {
            ResetControls();
            currentHealth = maxHealth;
            episodeTime = 0f;
            previousPosition = transform.position;
            previousLivingRivals = 0; // no approach reward on the first step
        }

        private void ResetControls()
        {
            ResetInputs();
            lastKickPressed = false;
            lastStompPressed = false;
        }

        /// <summary>
        /// Sets the other members of this agent's team
        /// </summary>
        public void SetTeammates(List<TeamBattleAgent> allTeammates)
        {
            teammates = new List<TeamBattleAgent>();
            foreach (var agent in allTeammates)
            {
                if (agent != this)
                    teammates.Add(agent);
            }
        }

        /// <summary>
        /// Sets the members of the enemy team
        /// </summary>
        public void SetRivals(List<TeamBattleAgent> allRivals)
        {
            rivals = new List<TeamBattleAgent>(allRivals);
        }

        // ===== OBSERVATIONS: 56 total =====
        public override void CollectObservations(VectorSensor sensor)
        {
            Vector3 position = transform.position;
            Vector3 envOffset = battleEnvironment != null ? battleEnvironment.transform.position : Vector3.zero;
            Vector3 localPosition = position - envOffset;

            // [3 obs] Mario position (normalized)
            sensor.AddObservation(localPosition.x / 50f);
            sensor.AddObservation(localPosition.y / 10f);
            sensor.AddObservation(localPosition.z / 50f);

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

            // [15 obs] 5 teammate slots [posX, posZ, health], nearest first. A team of five has
            // four teammates, so the last slot stays zero.
            List<TeamBattleAgent> sortedTeammates = GetValidAgents(teammates);
            sortedTeammates.Sort((a, b) =>
                Vector3.Distance(position, a.transform.position).CompareTo(
                    Vector3.Distance(position, b.transform.position)));

            for (int i = 0; i < 5; i++)
            {
                if (i < sortedTeammates.Count)
                {
                    Vector3 toTeammate = sortedTeammates[i].transform.position - position;
                    sensor.AddObservation(toTeammate.x / 50f);
                    sensor.AddObservation(toTeammate.z / 50f);
                    sensor.AddObservation(Mathf.Clamp(sortedTeammates[i].currentHealth / maxHealth, 0f, 1f));
                }
                else
                {
                    sensor.AddObservation(0f);
                    sensor.AddObservation(0f);
                    sensor.AddObservation(0f);
                }
            }

            // [15 obs] 5 rival slots [posX, posZ, health], nearest first
            List<TeamBattleAgent> sortedRivals = GetValidAgents(rivals);
            sortedRivals.Sort((a, b) =>
                Vector3.Distance(position, a.transform.position).CompareTo(
                    Vector3.Distance(position, b.transform.position)));

            for (int i = 0; i < 5; i++)
            {
                if (i < sortedRivals.Count)
                {
                    Vector3 toRival = sortedRivals[i].transform.position - position;
                    sensor.AddObservation(toRival.x / 50f);
                    sensor.AddObservation(toRival.z / 50f);
                    sensor.AddObservation(Mathf.Clamp(sortedRivals[i].currentHealth / maxHealth, 0f, 1f));
                }
                else
                {
                    sensor.AddObservation(0f);
                    sensor.AddObservation(0f);
                    sensor.AddObservation(0f); // Eliminated enemy: no health
                }
            }

            // [1 obs] Own health normalized
            sensor.AddObservation(Mathf.Clamp(currentHealth / maxHealth, 0f, 1f));

            // Total: 3 + 3 + 1 + 16 + 1 + 1 + 15 + 15 + 1 = 56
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
            lastKickPressed = actions.DiscreteActions[1] == 1 && (Time.time - lastKickTime > COMBAT_COOLDOWN);
            lastStompPressed = actions.DiscreteActions[2] == 1 && (Time.time - lastStompTime > COMBAT_COOLDOWN);

            if (lastKickPressed) lastKickTime = Time.time;
            if (lastStompPressed) lastStompTime = Time.time;

            kickPressed = lastKickPressed;
            stompPressed = lastStompPressed;

            // Camera points in the direction of the nearest enemy
            TeamBattleAgent nearestRival = FindNearestRival(out float rivalDistance, out int livingRivals);
            if (nearestRival != null)
                LookTowards(nearestRival.transform.position);

            // ========== REWARDS ==========
            episodeTime += Time.fixedDeltaTime;
            Vector3 currentPos = transform.position;

            // -- Time penalty, larger when standing still --
            float moveDelta = Vector3.Distance(currentPos, previousPosition);
            AddReward(moveDelta < 0.05f ? IDLE_STEP_PENALTY : STEP_PENALTY);

            // -- Reward for closing in on the nearest enemy --
            // Only the change in distance counts, so moving away costs what approaching earned and
            // staying close earns nothing. Skipped when an enemy is eliminated, because the
            // nearest one is then suddenly farther away.
            if (livingRivals > 0 && livingRivals == previousLivingRivals)
                AddReward((previousRivalDistance - rivalDistance) * APPROACH_REWARD_PER_METER);
            previousRivalDistance = rivalDistance;
            previousLivingRivals = livingRivals;

            // Hits are rewarded by TeamBattleEnvironment.DealDamage.

            // -- Penalty for leaving the arena --
            if (battleEnvironment != null && battleEnvironment.IsOutOfBounds(currentPos))
            {
                AddReward(-0.1f);
            }

            previousPosition = currentPos;
        }

        private TeamBattleAgent FindNearestRival(out float distance, out int living)
        {
            TeamBattleAgent nearest = null;
            distance = float.MaxValue;
            living = 0;
            foreach (var rival in rivals)
            {
                if (rival == null || !rival.gameObject.activeInHierarchy || rival.currentHealth <= 0)
                    continue;

                living++;
                float d = Vector3.Distance(transform.position, rival.transform.position);
                if (d < distance)
                {
                    distance = d;
                    nearest = rival;
                }
            }
            return nearest;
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

        // ===== COMBAT =====

        /// <summary>
        /// Takes damage
        /// </summary>
        public void TakeDamage(float damage)
        {
            currentHealth = Mathf.Max(0, currentHealth - damage);
            AddReward(-1f); // Small penalty for being hit
        }

        /// <summary>
        /// Pushes Mario away from an attacker
        /// </summary>
        public void ApplyKnockback(Vector3 knockbackVector)
        {
            GetComponent<SM64Mario>().Teleport(transform.position + knockbackVector);
        }

        void Start()
        {
            if (GetComponent<MarioInputProvider>() == null)
            {
                gameObject.AddComponent<MarioInputProvider>();
            }
        }

        void OnDrawGizmosSelected()
        {
            // Draw line to nearest valid enemy
            var validRivals = GetValidAgents(rivals);
            if (validRivals.Count > 0)
            {
                Gizmos.color = Color.red;
                Gizmos.DrawLine(transform.position, validRivals[0].transform.position);
            }

            // Draw health
            Gizmos.color = currentHealth > maxHealth * 0.5f ? Color.green : Color.yellow;
            if (currentHealth <= 0) Gizmos.color = Color.red;
            Gizmos.DrawWireCube(transform.position + Vector3.up * 2f, Vector3.one * 0.5f);
        }
    }
}
