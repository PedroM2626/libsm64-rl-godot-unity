using UnityEngine;
using LibSM64;
using Unity.MLAgents.Policies;
using Unity.MLAgents.Actuators;

namespace ParkourRL
{
    /// <summary>
    /// 1v1 chase environment: the pursuer must land an attack (kick or stomp) on the
    /// fugitive, while the fugitive tries to survive until the time runs out.
    /// Decentralized training with two SAC policies.
    /// </summary>
    public class ChaseTrainingEnvironment : MonoBehaviour
    {
        private const int ContinuousActionSize = 5;
        private const string PursuerBehaviorName = "ChasePursuer";
        private const string FugitiveBehaviorName = "ChaseFugitive";
        private const int VectorObservationSize = 31;

        [Header("Mario Setup")]
        [SerializeField] private GameObject marioPrefab;
        [SerializeField] private Material baseMarioMaterial;
        [SerializeField] private Material pursuerMaterial;
        [SerializeField] private Material fugitiveMaterial;

        [Header("Arena Setup")]
        [SerializeField] private Transform pursuerSpawnPoint;
        [SerializeField] private Transform fugitiveSpawnPoint;
        [SerializeField] private Transform arenaCenter;
        [SerializeField] private float arenaRadius = 22f;

        [Header("Chase Settings")]
        [SerializeField] private float maxBattleTime = 30f;
        [SerializeField] private float catchGraceAfterSpawn = 1.5f;
        [SerializeField] private float spawnJitterRadius = 1.25f;
        [SerializeField] private float minimumSpawnSeparation = 6f;

        [Header("Combat Settings")]
        [Tooltip("Maximum distance for an attack (kick/stomp) to hit the opponent.")]
        [SerializeField] private float attackDistance = 2.5f;
        [Tooltip("Maximum distance for a kick to hit (slightly smaller than stomp).")]
        [SerializeField] private float kickHitDistance = 2f;

        [Header("Visual")]
        [SerializeField] private Color pursuerColor = Color.red;
        [SerializeField] private Color fugitiveColor = new Color(0.2f, 0.9f, 1f);
        [SerializeField] private bool enableEpisodeLogs = false;

        private ChaseAgent pursuer;
        private ChaseAgent fugitive;
        private Material pursuerRuntimeMaterial;
        private Material fugitiveRuntimeMaterial;
        private Texture2D pursuerRuntimeTexture;
        private Texture2D fugitiveRuntimeTexture;
        private float battleStartTime;
        private float lastSpawnTime;
        private bool duelActive;

        void Start()
        {
            EnsureAllMeshColliders();
            SM64Context.RefreshStaticTerrain();
            Invoke(nameof(SpawnDuelAgents), 0.5f);
        }

        void FixedUpdate()
        {
            if (!duelActive)
                return;

            if (pursuer == null || fugitive == null || !pursuer.isActiveAndEnabled || !fugitive.isActiveAndEnabled)
                return;

            ProcessCombatCollision();

            if (Time.time - battleStartTime > maxBattleTime)
            {
                ResolveTimeout();
            }

            // Attacks are consumed once processed
            pursuer?.ClearAttackFlags();
            fugitive?.ClearAttackFlags();
        }

        private void EnsureAllMeshColliders()
        {
            SM64StaticTerrain[] terrains = FindObjectsOfType<SM64StaticTerrain>();
            foreach (var terrain in terrains)
            {
                if (terrain.GetComponent<MeshCollider>() == null)
                {
                    MeshFilter mf = terrain.GetComponent<MeshFilter>();
                    if (mf != null && mf.sharedMesh != null)
                    {
                        MeshCollider mc = terrain.gameObject.AddComponent<MeshCollider>();
                        mc.sharedMesh = mf.sharedMesh;
                        mc.convex = false;
                    }
                }
            }
        }

        private void SpawnDuelAgents()
        {
            if (marioPrefab == null)
            {
#if UNITY_EDITOR
                marioPrefab = UnityEditor.AssetDatabase.LoadAssetAtPath<GameObject>("Assets/Mario.prefab");
#endif
                if (marioPrefab == null)
                {
                    Debug.LogError("[ChaseTraining] Mario prefab not found.");
                    return;
                }
            }

            Material matBase = ResolveBaseMaterial();
            EnsureRuntimeVisualResources(matBase);

            Vector3 pursuerSpawnPos = GetSpawnPosition(pursuerSpawnPoint);
            Vector3 fugitiveSpawnPos = GetSpawnPosition(fugitiveSpawnPoint);
            ApplySpawnJitter(ref pursuerSpawnPos, ref fugitiveSpawnPos);

            if (pursuer == null)
                pursuer = SpawnMario("Pursuer", ChaseRole.Pursuer, pursuerSpawnPos, pursuerRuntimeMaterial, PursuerBehaviorName);
            if (fugitive == null)
                fugitive = SpawnMario("Fugitive", ChaseRole.Fugitive, fugitiveSpawnPos, fugitiveRuntimeMaterial, FugitiveBehaviorName);

            pursuer.opponent = fugitive;
            fugitive.opponent = pursuer;
            pursuer.GetComponent<SM64Mario>().Teleport(pursuerSpawnPos);
            fugitive.GetComponent<SM64Mario>().Teleport(fugitiveSpawnPos);

            lastSpawnTime = Time.time;
            battleStartTime = Time.time;
            pursuer.ResetForNewEpisode();
            fugitive.ResetForNewEpisode();
            duelActive = true;

            if (enableEpisodeLogs)
                Debug.Log($"[ChaseTraining] Episode started. Initial distance={Vector3.Distance(pursuerSpawnPos, fugitiveSpawnPos):F2}");
        }

        private void EnsureRuntimeVisualResources(Material matBase)
        {
            if (pursuerRuntimeMaterial == null)
            {
                Material source = pursuerMaterial != null ? pursuerMaterial : matBase;
                pursuerRuntimeMaterial = CreateRuntimeMaterial(source, pursuerColor, "Pursuer", out pursuerRuntimeTexture);
            }

            if (fugitiveRuntimeMaterial == null)
            {
                Material source = fugitiveMaterial != null ? fugitiveMaterial : matBase;
                fugitiveRuntimeMaterial = CreateRuntimeMaterial(source, fugitiveColor, "Fugitive", out fugitiveRuntimeTexture);
            }
        }

        private Material CreateRuntimeMaterial(Material sourceMaterial, Color color, string label, out Texture2D texture)
        {
            texture = null;
            if (sourceMaterial == null)
                return null;

            Material mat = new Material(sourceMaterial);
            mat.name = $"ChaseMario_{label}";

            texture = new Texture2D(2, 2, TextureFormat.RGBA32, false);
            texture.name = $"ChaseTex_{label}";
            texture.SetPixel(0, 0, color);
            texture.SetPixel(0, 1, color);
            texture.SetPixel(1, 0, color);
            texture.SetPixel(1, 1, color);
            texture.Apply();

            mat.mainTexture = texture;
            mat.SetTexture("_MainTex", texture);
            mat.color = Color.white;
            return mat;
        }

        private Material ResolveBaseMaterial()
        {
            Material matBase = baseMarioMaterial;
            if (matBase == null && marioPrefab != null)
            {
                SM64Mario prefabMario = marioPrefab.GetComponent<SM64Mario>();
                if (prefabMario != null)
                {
                    var matField = typeof(SM64Mario).GetField("material", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance);
                    if (matField != null)
                        matBase = matField.GetValue(prefabMario) as Material;
                }
            }
            return matBase;
        }

        private ChaseAgent SpawnMario(string label, ChaseRole role, Vector3 spawnPos, Material runtimeMaterial, string behaviorName)
        {
            GameObject marioObj = new GameObject($"Mario_{label}");
            marioObj.SetActive(false);
            marioObj.transform.position = spawnPos;

            ChaseAgent chaseAgent = marioObj.AddComponent<ChaseAgent>();
            chaseAgent.role = role;
            chaseAgent.chaseEnvironment = this;

            marioObj.AddComponent<MarioInputProvider>();
            SM64Mario sm64Mario = marioObj.AddComponent<SM64Mario>();
            ApplyMarioMaterial(sm64Mario, runtimeMaterial);

            SphereCollider combatCollider = marioObj.AddComponent<SphereCollider>();
            combatCollider.radius = 1.5f;
            combatCollider.isTrigger = true;

            var bp = marioObj.GetComponent<Unity.MLAgents.Policies.BehaviorParameters>();
            if (bp == null)
            {
                bp = marioObj.AddComponent<Unity.MLAgents.Policies.BehaviorParameters>();
            }
            bp.BehaviorName = behaviorName;
            bp.BehaviorType = Unity.MLAgents.Policies.BehaviorType.Default;
            // Fixed 31-dim obs: 15 base + 8 raycasts x2. ChaseAgent defaults
            // RaycastCount to 8 and self-corrects; enforce here as well so a
            // misconfigured prefab cannot silently produce 15-dim obs.
            int raycasts = chaseAgent != null ? chaseAgent.RaycastCount : 8;
            if (raycasts != 8)
                Debug.LogWarning($"[ChaseTraining] RaycastCount={raycasts} != 8; forcing obs size to 31.");
            bp.BrainParameters.VectorObservationSize = VectorObservationSize;
            bp.BrainParameters.NumStackedVectorObservations = 1;
            bp.BrainParameters.ActionSpec = ActionSpec.MakeContinuous(ContinuousActionSize);
            bp.TeamId = role == ChaseRole.Pursuer ? 0 : 1;

            var dr = marioObj.GetComponent<Unity.MLAgents.DecisionRequester>();
            if (dr == null)
            {
                dr = marioObj.AddComponent<Unity.MLAgents.DecisionRequester>();
            }
            dr.DecisionPeriod = 8;
            dr.TakeActionsBetweenDecisions = true;

            if (enableEpisodeLogs)
            {
                Debug.Log($"[ChaseTraining] Configured {label}: behavior={bp.BehaviorName}, cont={bp.BrainParameters.ActionSpec.NumContinuousActions}, disc={bp.BrainParameters.ActionSpec.NumDiscreteActions}, team={bp.TeamId}");
            }

            marioObj.SetActive(true);
            return chaseAgent;
        }

        private void ApplyMarioMaterial(SM64Mario sm64Mario, Material runtimeMaterial)
        {
            if (runtimeMaterial == null)
                return;

            sm64Mario.useCustomTexture = true;
            sm64Mario.tintColor = Color.white;

            var materialField = typeof(SM64Mario).GetField("material", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance);
            if (materialField != null)
                materialField.SetValue(sm64Mario, runtimeMaterial);
        }

        private Vector3 GetSpawnPosition(Transform spawnPoint)
        {
            if (spawnPoint != null)
                return spawnPoint.position + Vector3.up;

            return Vector3.up * 2f;
        }

        private void ProcessCombatCollision()
        {
            // No instant catch while the physics settles after a spawn.
            if (Time.time - lastSpawnTime < catchGraceAfterSpawn)
                return;

            float dist = Vector3.Distance(pursuer.transform.position, fugitive.transform.position);

            // The pursuer only wins if executing an attack (kick or stomp) AND is close enough
            bool attackLanded = false;
            if (dist <= attackDistance && pursuer.attackExecutedThisFrame)
            {
                // A kick needs to be closer than a stomp
                if (pursuer.lastKickPressed && dist <= kickHitDistance)
                    attackLanded = true;
                if (pursuer.lastStompPressed && dist <= attackDistance)
                    attackLanded = true;
            }

            if (!attackLanded)
                return;

            pursuer.OnSuccessfulHit(0.8f);
            fugitive.AddReward(-1.2f);
            ResolvePursuerVictory();
        }

        private void ResolvePursuerVictory()
        {
            if (!duelActive)
                return;

            duelActive = false;
            pursuer?.AddReward(8f);
            fugitive?.AddReward(-8f);
            EndAndReset();
        }

        public void ResolveTimeout()
        {
            if (!duelActive)
                return;

            duelActive = false;
            pursuer?.AddReward(-6f);
            fugitive?.AddReward(6f);
            EndAndReset();
        }

        private void EndAndReset()
        {
            // End first, so the terminal observations show the final positions, then respawn
            // right away: the new episode has already started.
            pursuer.EndEpisode();
            fugitive.EndEpisode();
            SpawnDuelAgents();
        }

        private void ApplySpawnJitter(ref Vector3 pursuerPos, ref Vector3 fugitivePos)
        {
            Vector2 pursuerJitter = Random.insideUnitCircle * spawnJitterRadius;
            Vector2 fugitiveJitter = Random.insideUnitCircle * spawnJitterRadius;

            pursuerPos += new Vector3(pursuerJitter.x, 0f, pursuerJitter.y);
            fugitivePos += new Vector3(fugitiveJitter.x, 0f, fugitiveJitter.y);

            float separation = Vector3.Distance(pursuerPos, fugitivePos);
            if (separation < minimumSpawnSeparation)
            {
                Vector3 away = (fugitivePos - pursuerPos);
                away.y = 0f;
                if (away.sqrMagnitude < 0.001f)
                    away = Vector3.right;
                away.Normalize();
                float needed = minimumSpawnSeparation - separation;
                fugitivePos += away * needed;
            }
        }

        public bool IsOutOfBounds(Vector3 position)
        {
            if (arenaCenter == null)
                return false;
            return Vector3.Distance(position, arenaCenter.position) > arenaRadius;
        }

        public float EpisodeTimeoutSeconds => maxBattleTime;
    }
}
