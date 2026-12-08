using UnityEngine;
using LibSM64;
using Unity.MLAgents;
using Unity.MLAgents.Sensors;
using Unity.MLAgents.Actuators;
using System.Collections.Generic;
using System.Linq;

namespace ParkourRL
{
    public class MarioRLAgent : MarioAgent
    {
        [Header("Mario Components")]
        [SerializeField] private SM64Mario marioComponent;
        [SerializeField] private Material marioMaterial;

        [Header("Environment")]
        [SerializeField] private ParkourEnvironment environment;
        [SerializeField] private Transform targetGoal;
        
        [Header("Dynamic Platforms")]
        [Tooltip("Automatically detect SM64StaticTerrain platforms")]
        [SerializeField] private bool autoDetectPlatforms = true;
        [Tooltip("Reward for reaching each platform")]
        [SerializeField] private float platformReward = 15f;
        [Tooltip("Tolerance radius to consider reaching the platform (uses the larger: this value or half the platform size)")]
        [SerializeField] private float platformReachRadius = 3f;

        [Header("Observations")]
        [SerializeField] private int raycastCount = 8;
        [SerializeField] private float raycastDistance = 10f;

        private Vector3 startPosition;
        private Vector3 previousPosition;
        private float initialDistanceToGoal;
        private float previousDistanceToGoal;
        private float episodeTime;
        private float bestDistanceToGoal;
        private float bestDistanceWhileGrounded; // Tracks SAFE progress (when he lands on a platform)
        private bool episodeResultReported;
        
        private int currentPlatformIndex = 0; // Next platform Mario must reach
        private bool[] platformsReached;
        private Collider[] detectedPlatforms; // Colliders of detected platforms
        private Vector3[] platformCenters; // Calculated centers of platforms
        
        // Dynamic checkpoint - proximity to next platform
        private float initialDistanceToNextPlatform;
        private float bestDistanceToNextPlatform;
        private float previousDistanceToNextPlatform;

        private const float MAX_EPISODE_TIME = 30f; // Old style: more episodes per hour to converge faster
        
        // Cache array for Raycasts to prevent ALLOC_TEMP_MAIN leakage
        private RaycastHit[] raycastHitsCache = new RaycastHit[1];

        void Awake()
        {
            if (marioComponent == null)
                marioComponent = GetComponent<SM64Mario>();
        }

        public override void Initialize()
        {
            base.Initialize();
            ResetInputs();
        }

        public override void OnEpisodeBegin()
        {
            if (environment != null)
            {
                environment.ResetEnvironment();
                // After reset (which teleports Mario), update startPosition to reflect actual spawn
                startPosition = environment.GetCurrentSpawnPoint();
            }
            else
            {
                transform.position = startPosition;
            }

            ResetInputs();

            initialDistanceToGoal = GetDistanceToGoal();
            previousDistanceToGoal = initialDistanceToGoal;
            bestDistanceToGoal = initialDistanceToGoal;
            bestDistanceWhileGrounded = initialDistanceToGoal; // Initialize safe distance
            previousPosition = transform.position;
            episodeTime = 0f;
            episodeResultReported = false;
            
            // Detect and reset platforms
            DetectPlatforms();
            currentPlatformIndex = 0;
            if (detectedPlatforms != null && detectedPlatforms.Length > 0)
            {
                platformsReached = new bool[detectedPlatforms.Length];
            }
            
            // Initialize checkpoint distances (next platform)
            InitializeCheckpointDistances();

        }

        public override void CollectObservations(VectorSensor sensor)
        {
            // Force correct VectorObservationSize
            var behaviorParams = GetComponent<Unity.MLAgents.Policies.BehaviorParameters>();
            if (behaviorParams != null && behaviorParams.BrainParameters.VectorObservationSize != 30)
            {
                behaviorParams.BrainParameters.VectorObservationSize = 30;
            }

            Vector3 position = transform.position;
            Vector3 envOffset = environment != null ? environment.transform.position : Vector3.zero;
            Vector3 localPosition = position - envOffset;

            // [3 obs] Mario position (normalized and RELATIVE to the environment)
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

            // [16 obs] Raycasts to detect terrain/obstacles (no layer mask)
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
                    sensor.AddObservation(1f); // Nothing detected = maximum distance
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
                sensor.AddObservation(1f); // No ground = falling
            }

            // [1 obs] Jump button active
            sensor.AddObservation(jumpPressed ? 1f : 0f);

            // [1 obs] Normalized time
            sensor.AddObservation(episodeTime / MAX_EPISODE_TIME);

            // Total: 3 + 4 + 3 + 1 + 16 + 1 + 1 + 1 = 30
        }

        public override void OnActionReceived(ActionBuffers actions)
        {
            // Continuous actions: joystick
            joystickInput = new Vector2(
                Mathf.Clamp(actions.ContinuousActions[0], -1f, 1f),
                Mathf.Clamp(actions.ContinuousActions[1], -1f, 1f)
            );

            // Discrete action: Jump (this behavior has no Kick/Stomp)
            jumpPressed = actions.DiscreteActions[0] == 1;
            kickPressed = false;
            stompPressed = false;

            // Point camera toward goal (movement direction)
            if (targetGoal != null)
                LookTowards(targetGoal.position);

            // ========== REWARDS ==========
            episodeTime += Time.fixedDeltaTime;
            Vector3 currentPos = transform.position;
            float currentDistance = GetDistanceToGoal();
            float distanceDelta = previousDistanceToGoal - currentDistance;

            // Clear time pressure to prevent staying idle on a platform.
            AddReward(-0.01f);

            // ===== CHECKPOINT REWARD: Proximity to next platform =====
            // This prevents Mario from jumping into the void trying to go directly to the goal
            UpdateCheckpointReward();

            // Dense reward for real progress toward the goal.
            // Symmetric, so walking back and forth cannot accumulate reward.
            AddReward(distanceDelta);

            // Intermediate progress milestone to stabilize exploration.
            if (currentDistance < bestDistanceToGoal - 2.0f)
            {
                AddReward(2.0f);
                bestDistanceToGoal = currentDistance;
            }

            previousDistanceToGoal = currentDistance;
            previousPosition = currentPos;

            // Platform check - reward for following the correct path
            CheckPlatforms();

            if (GoalArea.Contains(targetGoal, currentPos))
            {
                AddReward(50f);
                ReportEpisodeResult(true);
                EndEpisode();
                return;
            }

            // Fall: strong penalty, but without completely preventing exploration.
            if (currentPos.y < startPosition.y - 3.0f)
            {
                AddReward(-5.0f);
                ReportEpisodeResult(false);
                EndEpisode();
                return;
            }

            // Timeout proportional to progress (old style): punishes stalling, rewards real attempt.
            if (episodeTime >= MAX_EPISODE_TIME)
            {
                float progressRatio = 1.0f - (currentDistance / Mathf.Max(initialDistanceToGoal, 0.1f));
                AddReward(-5.0f + progressRatio * 3.0f);
                ReportEpisodeResult(false);
                EndEpisode();
                return;
            }

            // Periodic log
            if (StepCount % 500 == 0 && StepCount > 0)
            {
                Debug.Log($"[Mario] Step {StepCount}: Dist={currentDistance:F1}, Best={bestDistanceToGoal:F1}, " +
                          $"Reward={GetCumulativeReward():F2}, Pos={currentPos}, Y={currentPos.y:F2}");
            }
        }

        /// <summary>
        /// Collects the platforms of this environment that lie between the spawn point and the
        /// goal, ordered from the farthest to the closest to the goal.
        /// </summary>
        private void DetectPlatforms()
        {
            if (!autoDetectPlatforms)
                return;

            // The platforms are scene roots; each parallel copy keeps its own under its root object.
            Transform environmentRoot = environment != null ? environment.transform.parent : null;
            float spawnToGoal = targetGoal != null ? HorizontalDistance(startPosition, targetGoal.position) : float.MaxValue;
            List<Collider> platforms = new List<Collider>();

            foreach (var terrain in FindObjectsOfType<LibSM64.SM64StaticTerrain>())
            {
                // Skip other environments, the death floor and floors too far below
                if (terrain.transform.parent != environmentRoot ||
                    terrain.gameObject.name.ToLower().Contains("death") ||
                    terrain.transform.position.y < -15f)
                    continue;

                Collider col = terrain.GetComponent<Collider>();
                if (col == null)
                    continue;

                // Skip the platform under the spawn point and the ones behind it
                if (targetGoal != null && HorizontalDistance(col.bounds.center, targetGoal.position) > spawnToGoal - 1f)
                    continue;

                platforms.Add(col);
            }

            detectedPlatforms = (targetGoal != null
                ? platforms.OrderByDescending(p => HorizontalDistance(p.bounds.center, targetGoal.position))
                : platforms.OrderBy(p => HorizontalDistance(p.bounds.center, startPosition))).ToArray();
            platformCenters = detectedPlatforms.Select(p => p.bounds.center).ToArray();
        }

        private static float HorizontalDistance(Vector3 a, Vector3 b)
        {
            return Vector2.Distance(new Vector2(a.x, a.z), new Vector2(b.x, b.z));
        }

        /// <summary>
        /// Checks if Mario is in the area of the next platform (uses platform bounds + tolerance)
        /// </summary>
        private void CheckPlatforms()
        {
            if (detectedPlatforms == null || detectedPlatforms.Length == 0)
                return;
            if (currentPlatformIndex >= detectedPlatforms.Length)
                return;

            Collider targetPlatform = detectedPlatforms[currentPlatformIndex];
            if (targetPlatform == null)
                return;

            // Calculate reach radius based on platform size
            Bounds bounds = targetPlatform.bounds;
            float platformRadius = Mathf.Max(bounds.extents.x, bounds.extents.z) * 0.8f;
            float reachRadius = Mathf.Max(platformReachRadius, platformRadius);

            // Horizontal distance to platform center
            float horizontalDist = Vector3.Distance(
                new Vector3(transform.position.x, 0, transform.position.z),
                new Vector3(platformCenters[currentPlatformIndex].x, 0, platformCenters[currentPlatformIndex].z)
            );

            // Check if above the platform (height): its top, not its sunken body
            bool isAbovePlatform = transform.position.y >= (bounds.max.y - 0.5f) && 
                                   transform.position.y <= (bounds.max.y + 5f);

            // Check if within the platform area
            if (horizontalDist < reachRadius && isAbovePlatform && !platformsReached[currentPlatformIndex])
            {
                platformsReached[currentPlatformIndex] = true;
                AddReward(platformReward);
                currentPlatformIndex++;
                
                // Reset checkpoint distances for the next platform
                InitializeCheckpointDistances();
            }
        }

        /// <summary>
        /// Initializes checkpoint distances (next platform)
        /// </summary>
        private void InitializeCheckpointDistances()
        {
            if (detectedPlatforms == null || detectedPlatforms.Length == 0)
                return;
            if (currentPlatformIndex >= detectedPlatforms.Length)
                return;

            float distToNext = GetDistanceToNextPlatform();
            initialDistanceToNextPlatform = distToNext;
            bestDistanceToNextPlatform = distToNext;
            previousDistanceToNextPlatform = distToNext;
        }

        /// <summary>
        /// Calculates distance to the next platform (current checkpoint)
        /// </summary>
        private float GetDistanceToNextPlatform()
        {
            if (detectedPlatforms == null || currentPlatformIndex >= detectedPlatforms.Length)
                return float.MaxValue;
            if (platformCenters == null || currentPlatformIndex >= platformCenters.Length)
                return float.MaxValue;

            // Horizontal distance (ignoring height) to the next platform
            return Vector3.Distance(
                new Vector3(transform.position.x, 0, transform.position.z),
                new Vector3(platformCenters[currentPlatformIndex].x, 0, platformCenters[currentPlatformIndex].z)
            );
        }

        /// <summary>
        /// Updates rewards based on proximity to the checkpoint (next platform).
        /// This discourages jumping into the void trying to go straight to the goal.
        /// </summary>
        private void UpdateCheckpointReward()
        {
            if (detectedPlatforms == null || detectedPlatforms.Length == 0)
                return;
            if (currentPlatformIndex >= detectedPlatforms.Length)
                return;

            float currentDistToNext = GetDistanceToNextPlatform();
            
            // Progress toward the next platform, weighted above progress toward the goal.
            // Symmetric, so walking back and forth cannot accumulate reward.
            AddReward((previousDistanceToNextPlatform - currentDistToNext) * 2.0f);

            // Checkpoint progress milestone (every 2m closer)
            if (currentDistToNext < bestDistanceToNextPlatform - 2.0f)
            {
                AddReward(3.0f); // Bonus larger than goal's (which is 2.0f)
                bestDistanceToNextPlatform = currentDistToNext;
            }
            
            // Penalty for moving too far from checkpoint (prevent "exploration" in the void)
            if (currentDistToNext > bestDistanceToNextPlatform + 5.0f && bestDistanceToNextPlatform < initialDistanceToNextPlatform - 2.0f)
            {
                // Mario was already progressing but went back/moved too far away
                AddReward(-0.5f);
            }
            
            previousDistanceToNextPlatform = currentDistToNext;
        }

        public override void Heuristic(in ActionBuffers actionsOut)
        {
            var continuousActions = actionsOut.ContinuousActions;
            continuousActions[0] = Input.GetAxis("Horizontal");
            continuousActions[1] = Input.GetAxis("Vertical");

            var discreteActions = actionsOut.DiscreteActions;
            discreteActions[0] = Input.GetButton("Jump") ? 1 : 0;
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
            // Stuck Mario detection
            if (StepCount > 0 && StepCount % 300 == 0)
            {
                float moved = Vector3.Distance(transform.position, startPosition);
                if (moved < 0.5f)
                {
                    Debug.LogWarning($"[Mario] Stuck at step {StepCount}, Pos: {transform.position}, CumReward: {GetCumulativeReward():F2}");
                }
            }
        }

        private float GetDistanceToGoal()
        {
            if (targetGoal == null) return float.MaxValue;
            // Horizontal distance (XZ) to avoid penalizing vertical jumps
            Vector3 a = transform.position;
            Vector3 b = targetGoal.position;
            return Vector3.Distance(new Vector3(a.x, 0, a.z), new Vector3(b.x, 0, b.z));
        }

        private void ReportEpisodeResult(bool success)
        {
            if (episodeResultReported)
                return;

            episodeResultReported = true;
            if (environment != null)
            {
                environment.ReportEpisodeResult(success);
            }
        }

        public void SetEnvironment(ParkourEnvironment env)
        {
            environment = env;
        }

        public void SetTargetGoal(Transform goal)
        {
            targetGoal = goal;
        }

        void OnDrawGizmosSelected()
        {
            Gizmos.color = Color.yellow;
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
