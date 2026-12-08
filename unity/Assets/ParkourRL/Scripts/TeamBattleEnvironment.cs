using UnityEngine;
using System.Collections.Generic;
using LibSM64;
using Unity.Barracuda;
using Unity.MLAgents;

namespace ParkourRL
{
    /// <summary>
    /// Team battle: two teams of five Marios fight until one is eliminated or the time ends,
    /// in which case the team with more survivors wins.
    /// Team rewards are distributed through MA-POCA (Multi-Agent POsthumous Credit
    /// Assignment): centralized training with decentralized execution.
    /// </summary>
    public class TeamBattleEnvironment : MonoBehaviour
    {
        private const string TeamBattleBehaviorName = "MarioTeamBattle";
        private const int TeamBattleVectorObservationSize = 56;

        [Header("Mario Setup")]
        [SerializeField] private GameObject marioPrefab;
        [SerializeField] private Material baseMarioMaterial;
        [Tooltip("Specific material for Team A. If empty, uses baseMarioMaterial with team color.")]
        [SerializeField] private Material teamAMaterial;
        [Tooltip("Specific material for Team B. If empty, uses baseMarioMaterial with team color.")]
        [SerializeField] private Material teamBMaterial;

        [Header("Warm Start")]
        [Tooltip("Assigns a model to BehaviorParameters, used for inference when no trainer is connected. To warm start training, use mlagents-learn --initialize-from.")]
        [SerializeField] private bool useWarmStartModel = false;
        [SerializeField] private NNModel warmStartModel;
        [Tooltip("Asset path to auto-load the model in the editor when the field above is empty.")]
        [SerializeField] private string warmStartModelAssetPath = "";

        [Header("Arena Setup")]
        [SerializeField] private Transform[] teamASpawnPoints;  // 5 spawn points of team A
        [SerializeField] private Transform[] teamBSpawnPoints;  // 5 spawn points of team B
        [SerializeField] private Transform arenaCenter;         // Arena center, for the bounds check
        [SerializeField] private float arenaRadius = 30f;       // Valid arena radius

        [Header("Battle Settings")]
        [SerializeField] private int marioPerTeam = 5;
        [SerializeField] private float maxBattleTime = 120f;    // Maximum battle time
        [SerializeField] private float marioHealth = 100f;      // Starting health of each Mario
        [SerializeField] private float kickDamage = 20f;        // Damage of a kick
        [SerializeField] private float stompDamage = 15f;       // Damage of a stomp
        [SerializeField] private float knockbackForce = 5f;     // Knockback force when hit

        [Header("Team Colors")]
        [Tooltip("Team A color (default = red). Leave as (0,0,0,0) to use default red.")]
        [SerializeField] private Color teamAColor = Color.red;
        [Tooltip("Team B color (default = light blue). Leave as (0,0,0,0) to use default light blue.")]
        [SerializeField] private Color teamBColor = new Color(0, 0.7f, 1f);

        // Internal state; index 0 is team A, index 1 is team B
        private List<TeamBattleAgent>[] roster;                  // every Mario of the team
        private List<TeamBattleAgent>[] agentsByTeam;            // the ones still fighting
        private SimpleMultiAgentGroup[] teamGroups;              // MA-POCA groups
        private float battleStartTime;
        private bool battleActive;

        void Awake()
        {
            roster = new[] { new List<TeamBattleAgent>(), new List<TeamBattleAgent>() };
            agentsByTeam = new[] { new List<TeamBattleAgent>(), new List<TeamBattleAgent>() };
            teamGroups = new[] { new SimpleMultiAgentGroup(), new SimpleMultiAgentGroup() };

            TryResolveWarmStartModel();
        }

        void OnValidate()
        {
            TryResolveWarmStartModel();
        }

        private void TryResolveWarmStartModel()
        {
            if (!useWarmStartModel || warmStartModel != null)
                return;

#if UNITY_EDITOR
            if (!string.IsNullOrWhiteSpace(warmStartModelAssetPath))
            {
                warmStartModel = UnityEditor.AssetDatabase.LoadAssetAtPath<NNModel>(warmStartModelAssetPath);
            }
#endif
        }

        void Start()
        {
            EnsureAllMeshColliders();
            SM64Context.RefreshStaticTerrain();
            Invoke(nameof(SpawnAllMarios), 0.5f);
        }

        void FixedUpdate()
        {
            if (!battleActive) return;

            EliminateStrays();
            ProcessCombatCollisions();

            bool teamEliminated = agentsByTeam[0].Count == 0 || agentsByTeam[1].Count == 0;
            if (teamEliminated || Time.time - battleStartTime > maxBattleTime)
            {
                EndBattle();
            }
        }

        /// <summary>Eliminates the Marios that wandered far outside the arena.</summary>
        private void EliminateStrays()
        {
            if (arenaCenter == null) return;

            foreach (var team in agentsByTeam)
            {
                foreach (var agent in team.ToArray())
                {
                    if (Vector3.Distance(agent.transform.position, arenaCenter.position) > arenaRadius * 2f)
                    {
                        agent.AddReward(-5f);
                        EliminateAgent(agent);
                    }
                }
            }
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

        private void SpawnAllMarios()
        {
            if (marioPrefab == null)
            {
                #if UNITY_EDITOR
                marioPrefab = UnityEditor.AssetDatabase.LoadAssetAtPath<GameObject>("Assets/Mario.prefab");
                #endif
                if (marioPrefab == null)
                {
                    Debug.LogError("[TeamBattleEnv] Mario prefab not found!");
                    return;
                }
            }

            // Base material
            Material matBase = baseMarioMaterial;
            if (matBase == null)
            {
                SM64Mario prefabMario = marioPrefab.GetComponent<SM64Mario>();
                if (prefabMario != null)
                {
                    var matField = typeof(SM64Mario).GetField("material",
                        System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance);
                    if (matField != null)
                        matBase = matField.GetValue(prefabMario) as Material;
                }
            }

            // Team A (red)
            Material matA = (teamAMaterial != null) ? teamAMaterial : matBase;
            for (int i = 0; i < marioPerTeam; i++)
            {
                Vector3 spawnPos = GetSpawnPosition(teamASpawnPoints, i);
                SpawnMario(0, i, spawnPos, teamAColor, matA);
            }

            // Team B (blue)
            Material matB = (teamBMaterial != null) ? teamBMaterial : matBase;
            for (int i = 0; i < marioPerTeam; i++)
            {
                Vector3 spawnPos = GetSpawnPosition(teamBSpawnPoints, i);
                SpawnMario(1, i, spawnPos, teamBColor, matB);
            }

            // Teammates and rivals
            for (int t = 0; t < 2; t++)
            {
                foreach (var agent in roster[t])
                {
                    agent.SetTeammates(roster[t]);
                    agent.SetRivals(roster[1 - t]);
                }
            }

            battleStartTime = Time.time;
            battleActive = true;
            Debug.Log($"[TeamBattleEnv] Battle started: {marioPerTeam} vs {marioPerTeam}");
        }

        private Vector3 GetSpawnPosition(Transform[] spawnPoints, int index)
        {
            if (spawnPoints != null && index < spawnPoints.Length && spawnPoints[index] != null)
            {
                return spawnPoints[index].position + Vector3.up * 1f;
            }
            else if (spawnPoints != null && spawnPoints.Length > 0 && spawnPoints[0] != null)
            {
                return spawnPoints[0].position + Vector3.up * 1f + Vector3.right * (index * 2f);
            }
            return Vector3.up * 2f + Vector3.right * (index * 2f);
        }

        private void SpawnMario(int teamId, int indexInTeam, Vector3 spawnPos, Color teamColor, Material matBase)
        {
            string teamName = (teamId == 0) ? "A" : "B";
            GameObject marioObj = new GameObject($"Mario_Team{teamName}_{indexInTeam}");
            marioObj.SetActive(false);
            marioObj.transform.position = spawnPos;

            // The agent
            TeamBattleAgent agent = marioObj.AddComponent<TeamBattleAgent>();
            agent.teamId = teamId;
            agent.teamColor = teamColor;
            agent.battleEnvironment = this;
            agent.maxHealth = marioHealth;

            // Input provider
            marioObj.AddComponent<MarioInputProvider>();

            // SM64Mario with a team-colored material
            SM64Mario sm64Mario = marioObj.AddComponent<SM64Mario>();
            if (matBase != null)
            {
                Material teamMat = new Material(matBase);
                teamMat.name = $"MarioMat_Team{teamName}_{indexInTeam}";

                // Keep SM64Mario.OnEnable() from overwriting _MainTex with Mario's own texture
                sm64Mario.useCustomTexture = true;
                sm64Mario.tintColor = Color.white; // keep the native vertex colors

                bool isCustomMaterial = (teamId == 0 && teamAMaterial != null) || (teamId == 1 && teamBMaterial != null);
                if (!isCustomMaterial)
                {
                    // Without a custom material, paint the whole body with the team color: the
                    // shader lerps from the vertex color to the texture by the texture alpha.
                    Texture2D teamTex = new Texture2D(2, 2, TextureFormat.RGBA32, false);
                    teamTex.SetPixel(0, 0, teamColor);
                    teamTex.SetPixel(0, 1, teamColor);
                    teamTex.SetPixel(1, 0, teamColor);
                    teamTex.SetPixel(1, 1, teamColor);
                    teamTex.Apply();
                    teamMat.mainTexture = teamTex;
                    teamMat.SetTexture("_MainTex", teamTex);
                    teamMat.color = Color.white; // neutral tint, the color comes from the texture
                }

                var materialField = typeof(SM64Mario).GetField("material",
                    System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance);
                if (materialField != null)
                    materialField.SetValue(sm64Mario, teamMat);
            }

            // Collider for combat detection
            SphereCollider combatCollider = marioObj.AddComponent<SphereCollider>();
            combatCollider.radius = 1.5f;
            combatCollider.isTrigger = true;

            // Behavior Parameters, set at runtime so the scene or prefab cannot disagree
            var bp = marioObj.GetComponent<Unity.MLAgents.Policies.BehaviorParameters>();
            if (bp == null)
            {
                bp = marioObj.AddComponent<Unity.MLAgents.Policies.BehaviorParameters>();
            }

            bp.BehaviorName = TeamBattleBehaviorName;
            bp.BehaviorType = Unity.MLAgents.Policies.BehaviorType.Default;
            bp.BrainParameters.VectorObservationSize = TeamBattleVectorObservationSize;
            bp.BrainParameters.NumStackedVectorObservations = 1;
            bp.BrainParameters.ActionSpec = new Unity.MLAgents.Actuators.ActionSpec(2, new int[] { 2, 2, 2 });

            // Team id differs per team
            bp.TeamId = teamId;
            // Optional model for inference without a trainer
            TryResolveWarmStartModel();
            if (useWarmStartModel && warmStartModel != null)
            {
                bp.Model = warmStartModel;
            }

            // Decision Requester
            var dr = marioObj.GetComponent<Unity.MLAgents.DecisionRequester>();
            if (dr == null)
            {
                dr = marioObj.AddComponent<Unity.MLAgents.DecisionRequester>();
                dr.DecisionPeriod = 5;
                dr.TakeActionsBetweenDecisions = true;
            }

            marioObj.SetActive(true);
            roster[teamId].Add(agent);
            agentsByTeam[teamId].Add(agent);
            teamGroups[teamId].RegisterAgent(agent);
        }

        /// <summary>
        /// Processes combat collisions: checks Kicks and Stomps between enemies
        /// </summary>
        private void ProcessCombatCollisions()
        {
            // Copies, because DealDamage can remove eliminated agents from the lists
            List<TeamBattleAgent> teamA = new List<TeamBattleAgent>(agentsByTeam[0]);
            List<TeamBattleAgent> teamB = new List<TeamBattleAgent>(agentsByTeam[1]);

            ProcessAttacks(teamA, teamB);
            ProcessAttacks(teamB, teamA);
        }

        private void ProcessAttacks(List<TeamBattleAgent> attackers, List<TeamBattleAgent> defenders)
        {
            foreach (var attacker in attackers)
            {
                if (!IsFighting(attacker)) continue;

                foreach (var defender in defenders)
                {
                    if (!IsFighting(defender)) continue;

                    // Check distance for possible impact
                    float dist = Vector3.Distance(attacker.transform.position, defender.transform.position);
                    if (attacker.lastKickPressed && dist < 2f)
                    {
                        DealDamage(defender, kickDamage, attacker);
                        attacker.lastKickPressed = false; // one hit per press
                    }
                    if (attacker.lastStompPressed && dist < 2.5f)
                    {
                        DealDamage(defender, stompDamage, attacker);
                        attacker.lastStompPressed = false; // one hit per press
                    }
                }
            }
        }

        private static bool IsFighting(TeamBattleAgent agent)
        {
            return agent != null && agent.isActiveAndEnabled && agent.currentHealth > 0;
        }

        /// <summary>
        /// Applies damage to an agent
        /// </summary>
        public void DealDamage(TeamBattleAgent defender, float damage, TeamBattleAgent attacker)
        {
            if (!IsFighting(defender)) return;

            defender.TakeDamage(damage);
            attacker.AddReward(0.5f); // small reward for landing a hit

            Vector3 knockbackDir = (defender.transform.position - attacker.transform.position).normalized;
            defender.ApplyKnockback(knockbackDir * knockbackForce);

            if (defender.currentHealth <= 0)
            {
                EliminateAgent(defender);
            }
        }

        /// <summary>
        /// Removes an eliminated agent from the battle
        /// </summary>
        public void EliminateAgent(TeamBattleAgent agent)
        {
            int teamId = agent.teamId;
            if (!agentsByTeam[teamId].Remove(agent)) return;

            // Eliminating an enemy rewards the whole opposing team
            teamGroups[1 - teamId].AddGroupReward(1.0f);
            agent.AddReward(-2f);

            // Deactivating ends this agent's trajectory and takes it out of the group, and MA-POCA
            // still credits it with what the team does later. The last member of a team stays
            // active until EndBattle, so that the defeat reaches the group.
            if (agentsByTeam[teamId].Count > 0)
            {
                agent.gameObject.SetActive(false);
            }
        }

        /// <summary>
        /// Ends the battle, distributes the team rewards and starts the next one
        /// </summary>
        private void EndBattle()
        {
            battleActive = false;

            int survivorsA = agentsByTeam[0].Count;
            int survivorsB = agentsByTeam[1].Count;
            float timeElapsed = Time.time - battleStartTime;

            if (survivorsA == survivorsB)
            {
                teamGroups[0].AddGroupReward(2f);
                teamGroups[1].AddGroupReward(2f);
                Debug.Log($"[TeamBattle] Draw after {timeElapsed:F1}s");
            }
            else
            {
                int winner = survivorsA > survivorsB ? 0 : 1;
                teamGroups[winner].AddGroupReward(10f + Mathf.Max(0f, maxBattleTime - timeElapsed) * 0.25f);
                teamGroups[1 - winner].AddGroupReward(-3f);
                Debug.Log($"[TeamBattle] Team {(winner == 0 ? 'A' : 'B')} won after {timeElapsed:F1}s");
            }

            teamGroups[0].EndGroupEpisode();
            teamGroups[1].EndGroupEpisode();
            ResetBattle();
        }

        private void ResetBattle()
        {
            // The next episode has already started, so respawn right away, reusing the agents.
            for (int t = 0; t < 2; t++)
            {
                Transform[] spawnPoints = t == 0 ? teamASpawnPoints : teamBSpawnPoints;
                agentsByTeam[t].Clear();

                for (int i = 0; i < roster[t].Count; i++)
                {
                    TeamBattleAgent agent = roster[t][i];
                    Vector3 spawnPos = GetSpawnPosition(spawnPoints, i);

                    if (agent.gameObject.activeSelf)
                    {
                        agent.GetComponent<SM64Mario>().Teleport(spawnPos);
                    }
                    else
                    {
                        agent.transform.position = spawnPos;
                        agent.gameObject.SetActive(true);
                    }

                    agent.ResetForBattle();
                    teamGroups[t].RegisterAgent(agent);
                    agentsByTeam[t].Add(agent);
                }
            }

            battleStartTime = Time.time;
            battleActive = true;
        }

        /// <summary>
        /// Checks if a Mario is outside the arena
        /// </summary>
        public bool IsOutOfBounds(Vector3 position)
        {
            if (arenaCenter == null) return false;
            return Vector3.Distance(position, arenaCenter.position) > arenaRadius;
        }

        void OnDrawGizmosSelected()
        {
            // Spawn areas
            if (teamASpawnPoints != null)
            {
                Gizmos.color = Color.red;
                foreach (var sp in teamASpawnPoints)
                {
                    if (sp != null)
                        Gizmos.DrawWireSphere(sp.position, 0.8f);
                }
            }

            if (teamBSpawnPoints != null)
            {
                Gizmos.color = new Color(0, 0.7f, 1f);
                foreach (var sp in teamBSpawnPoints)
                {
                    if (sp != null)
                        Gizmos.DrawWireSphere(sp.position, 0.8f);
                }
            }

            // Arena bounds
            if (arenaCenter != null)
            {
                Gizmos.color = Color.yellow;
                Gizmos.DrawWireSphere(arenaCenter.position, arenaRadius);
            }
        }
    }
}
