using UnityEngine;
using UnityEngine.UI;
using System.Collections;
using System.Collections.Generic;
using LibSM64;

namespace ParkourRL
{
    /// <summary>
    /// Environment for training the world-model (Dreamer) agents.
    /// By default every agent gets its own copy of the course; in competitive mode all of
    /// them share one course.
    /// </summary>
    public class DreamerParkourEnvironment : MonoBehaviour
    {
        [Header("Mario Material")]
        [Tooltip("Optional base material.")]
        [SerializeField] private Material baseMarioMaterial;
        [Tooltip("Optional prefab to obtain fallback material.")]
        [SerializeField] private GameObject marioPrefab;

        [Header("Dreamer Agent Colors")]
        [Tooltip("Dreamer Mario primary color.")]
        [SerializeField] private Color dreamerColor = new Color(0.8f, 0.2f, 0.8f, 1f);
        [Tooltip("Dreamer secondary color for comparison training.")]
        [SerializeField] private Color dreamerSecondaryColor = new Color(0.2f, 0.8f, 0.8f, 1f);

        [Header("Level Configuration")]
        [SerializeField] private Transform[] spawnPoints;
        [SerializeField] private Transform goal;
        [SerializeField] private Transform[] checkpointPoints;

        [Header("Dreamer Training Settings")]
        [SerializeField] private int agentCount = 4;
        [Tooltip("All agents race on the same course, each with its own behavior name")]
        [SerializeField] private bool competitiveMode = false;
        [SerializeField] private string behaviorName = "MarioDreamer";
        
        [Header("Parallel Environments")]
        [Tooltip("Spacing between parallel environments in Z axis")]
        [SerializeField] private float environmentSpacing = 50f;
        [Tooltip("Each agent gets its own copy of the course (ignored in competitive mode)")]
        [SerializeField] private bool useParallelEnvironments = true;

        private Color[] teamColors;

        private List<MarioDreamerAgent> agents = new List<MarioDreamerAgent>();
        
        // Parallel environment instances
        private class ParallelEnvInstance
        {
            public GameObject root;
            public Transform goalTransform;
            public Transform[] spawnPoints;
            public Vector3 offset;
        }
        private List<ParallelEnvInstance> parallelInstances = new List<ParallelEnvInstance>();
        
        // Scoreboard, owned by the root environment; the parallel copies report to it.
        private DreamerParkourEnvironment scoreOwner;
        private readonly Dictionary<int, int> goalsByAgent = new Dictionary<int, int>();
        private Text scoreText;
        private int envIndex; // 0 for the root environment

        // One runtime material per agent
        private List<Material> runtimeMaterials = new List<Material>();
        private Color[] predefinedColors = new Color[]
        {
            new Color(1.0f, 0.0f, 0.0f, 1.0f),      // Red
            new Color(0.0f, 0.5f, 1.0f, 1.0f),      // Blue
            new Color(0.0f, 1.0f, 0.0f, 1.0f),      // Green
            new Color(1.0f, 0.0f, 1.0f, 1.0f),      // Magenta
            new Color(1.0f, 1.0f, 0.0f, 1.0f),      // Yellow
            new Color(0.0f, 1.0f, 1.0f, 1.0f),      // Cyan
            new Color(1.0f, 0.5f, 0.0f, 1.0f),      // Orange
            new Color(0.5f, 0.0f, 1.0f, 1.0f),      // Purple
        };

        private bool UsesParallelCopies => useParallelEnvironments && !competitiveMode && agentCount > 1;

        void Awake()
        {
            teamColors = new Color[] { dreamerColor, dreamerSecondaryColor };
        }

        void Start()
        {
            // The parallel copies are configured by the root before their Start runs.
            if (scoreOwner == null)
            {
                scoreOwner = this;
                SetupScoreboard();
            }

            EnsureAllMeshColliders();

            if (transform.parent == null && UsesParallelCopies)
            {
                SpawnParallelEnvironments();
            }

            SM64Context.RefreshStaticTerrain();
            StartCoroutine(SpawnAllAgentsDelayed());
        }

        private IEnumerator SpawnAllAgentsDelayed()
        {
            // Let physics register the colliders created above.
            yield return new WaitForFixedUpdate();
            SpawnAllAgents();
        }

        private void SetupScoreboard()
        {
            GameObject canvasObj = new GameObject("DreamerScoreCanvas");
            Canvas canvas = canvasObj.AddComponent<Canvas>();
            canvas.renderMode = RenderMode.ScreenSpaceOverlay;
            canvasObj.AddComponent<CanvasScaler>();
            canvasObj.AddComponent<GraphicRaycaster>();

            GameObject textObj = new GameObject("ScoreText");
            textObj.transform.SetParent(canvasObj.transform);
            scoreText = textObj.AddComponent<Text>();
            try
            {
                scoreText.font = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
            }
            catch
            {
                scoreText.font = Font.CreateDynamicFontFromOSFont("Arial", 16);
            }
            scoreText.fontSize = 24;
            scoreText.color = Color.white;
            scoreText.alignment = TextAnchor.UpperLeft;
            
            RectTransform rt = scoreText.GetComponent<RectTransform>();
            rt.anchorMin = new Vector2(0, 1);
            rt.anchorMax = new Vector2(0, 1);
            rt.pivot = new Vector2(0, 1);
            rt.anchoredPosition = new Vector2(20, -20);
            rt.sizeDelta = new Vector2(350, 150);

            UpdateScoreboardUI();
        }

        private void UpdateScoreboardUI()
        {
            if (scoreText == null)
                return;

            string text = "<b>Dreamer Training</b>\n";
            int total = 0;
            foreach (var entry in goalsByAgent)
            {
                total += entry.Value;
                if (competitiveMode)
                {
                    string hex = ColorUtility.ToHtmlStringRGB(predefinedColors[entry.Key % predefinedColors.Length]);
                    text += $"<color=#{hex}>Agent {entry.Key}: {entry.Value}</color>\n";
                }
            }

            scoreText.text = text + $"Goals reached: {total}";
        }

        private void EnsureAllMeshColliders()
        {
            SM64StaticTerrain[] terrains = FindObjectsOfType<SM64StaticTerrain>();
            Debug.Log($"[DreamerEnv] Found {terrains.Length} SM64 terrains");
            
            int collidersAdded = 0;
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
                        collidersAdded++;
                    }
                }
            }
            Debug.Log($"[DreamerEnv] {collidersAdded} MeshColliders added");
        }

        private Material ResolveBaseMaterial()
        {
            Material matBase = baseMarioMaterial;
            if (matBase == null && marioPrefab != null)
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
            return matBase;
        }

        private Material CreateRuntimeMaterial(Material source, Color color, string label)
        {
            if (source == null) return null;

            Material mat = new Material(source);
            mat.name = $"DreamerMario_{label}";

            Texture2D tex = new Texture2D(2, 2, TextureFormat.RGBA32, false);
            tex.name = $"DreamerTex_{label}";
            tex.SetPixel(0, 0, color);
            tex.SetPixel(0, 1, color);
            tex.SetPixel(1, 0, color);
            tex.SetPixel(1, 1, color);
            tex.Apply();

            mat.mainTexture = tex;
            mat.SetTexture("_MainTex", tex);
            mat.color = Color.white;
            return mat;
        }

        private void SpawnParallelEnvironments()
        {
            Debug.Log($"[DreamerEnv] Spawning {agentCount} parallel environments...");
            
            // Collect the platforms of the original scene
            List<GameObject> scenePlatforms = new List<GameObject>();
            foreach (var terrain in FindObjectsOfType<SM64StaticTerrain>())
            {
                // Root objects only, not the ones inside other parallel copies
                if (terrain.transform.parent == null)
                    scenePlatforms.Add(terrain.gameObject);
            }
            
            Debug.Log($"[DreamerEnv] Found {scenePlatforms.Count} platforms to clone");
            
            // One copy of the course per additional agent
            for (int i = 1; i < agentCount; i++)
            {
                Vector3 offset = new Vector3(0, 0, environmentSpacing * i);
                
                // Root object of this copy
                GameObject envRoot = new GameObject($"DreamerParallelEnv_{i}");
                envRoot.transform.position = offset;
                
                // Clone each platform
                foreach (var platform in scenePlatforms)
                {
                    GameObject clone = Instantiate(platform, 
                        platform.transform.position + offset, 
                        platform.transform.rotation, 
                        envRoot.transform);
                    clone.name = platform.name + $"_Env{i}";
                    clone.transform.localScale = platform.transform.localScale;
                    
                    // Ensure the clone has a MeshCollider
                    if (clone.GetComponent<MeshCollider>() == null)
                    {
                        MeshFilter mf = clone.GetComponent<MeshFilter>();
                        if (mf != null && mf.sharedMesh != null)
                        {
                            MeshCollider mc = clone.AddComponent<MeshCollider>();
                            mc.sharedMesh = mf.sharedMesh;
                            mc.convex = false;
                        }
                    }
                }
                
                // Clone the goal
                GameObject goalClone = null;
                if (goal != null)
                {
                    goalClone = Instantiate(goal.gameObject, 
                        goal.position + offset, 
                        goal.rotation, 
                        envRoot.transform);
                    goalClone.name = $"Goal_Env{i}";
                    goalClone.tag = "Goal";
                }
                
                // Clone the spawn points
                List<Transform> clonedSpawnPoints = new List<Transform>();
                if (spawnPoints != null)
                {
                    foreach (Transform sourceSpawn in spawnPoints)
                    {
                        if (sourceSpawn == null) continue;
                        
                        GameObject spawnClone = new GameObject($"{sourceSpawn.name}_Env{i}");
                        spawnClone.transform.position = sourceSpawn.position + offset;
                        spawnClone.transform.rotation = sourceSpawn.rotation;
                        spawnClone.transform.parent = envRoot.transform;
                        clonedSpawnPoints.Add(spawnClone.transform);
                    }
                }
                
                // Fallback spawn point
                if (clonedSpawnPoints.Count == 0)
                {
                    GameObject fallbackSpawn = new GameObject($"SpawnPoint_Env{i}");
                    fallbackSpawn.transform.position = transform.position + offset;
                    fallbackSpawn.transform.parent = envRoot.transform;
                    clonedSpawnPoints.Add(fallbackSpawn.transform);
                }
                
                // Controller of this copy
                GameObject envControllerObj = new GameObject($"DreamerEnvController_Env{i}");
                envControllerObj.transform.position = offset;
                envControllerObj.transform.parent = envRoot.transform;
                
                DreamerParkourEnvironment envScript = envControllerObj.AddComponent<DreamerParkourEnvironment>();
                envScript.agentCount = 1; // one agent per copy
                envScript.useParallelEnvironments = false; // no recursion
                envScript.envIndex = i;
                envScript.scoreOwner = this;
                envScript.goal = goalClone != null ? goalClone.transform : null;
                envScript.spawnPoints = clonedSpawnPoints.ToArray();
                envScript.checkpointPoints = this.checkpointPoints;
                envScript.behaviorName = this.behaviorName;
                envScript.marioPrefab = this.marioPrefab;
                envScript.baseMarioMaterial = this.baseMarioMaterial;
                
                // Keep track of the copy
                parallelInstances.Add(new ParallelEnvInstance
                {
                    root = envRoot,
                    goalTransform = goalClone != null ? goalClone.transform : null,
                    spawnPoints = clonedSpawnPoints.ToArray(),
                    offset = offset
                });
                
                Debug.Log($"[DreamerEnv] Created parallel environment {i} at offset {offset}");
            }
            
            Debug.Log($"[DreamerEnv] Created {parallelInstances.Count} parallel environments");
        }

        private void SpawnAllAgents()
        {
            Material matBase = ResolveBaseMaterial();
            
            if (competitiveMode && agentCount < 2)
            {
                agentCount = 2;
            }

            // With parallel copies each environment holds a single agent.
            int agentsToSpawn = transform.parent != null || UsesParallelCopies ? 1 : agentCount;

            // Create runtime materials, one color per agent
            runtimeMaterials.Clear();
            for (int i = 0; i < agentsToSpawn; i++)
            {
                Color agentColor = predefinedColors[(envIndex + i) % predefinedColors.Length];
                Material runtimeMat = CreateRuntimeMaterial(matBase, agentColor, $"Dreamer{i}");
                runtimeMaterials.Add(runtimeMat);
            }

            Debug.Log($"[DreamerEnv] Starting spawn of {agentsToSpawn} Dreamer agents.");

            for (int i = 0; i < agentsToSpawn; i++)
            {
                int globalAgentId = envIndex + i;

                Vector3 spawnPos = GetSpawnPositionForIndex(i);
                Material runtimeMat = runtimeMaterials[i];
                Color teamColor = predefinedColors[globalAgentId % predefinedColors.Length];
                string agentBehaviorName = competitiveMode ? $"{behaviorName}_{globalAgentId}" : behaviorName;
                SpawnAgent(globalAgentId, spawnPos, teamColor, runtimeMat, agentBehaviorName);
            }

            Debug.Log($"[DreamerEnv] Total agents created: {agents.Count}");
            
            if (competitiveMode)
            {
                foreach (var agent in agents)
                {
                    agent.SetRivals(agents);
                }
            }

            Debug.Log("[DreamerEnv] Dreamer agents spawned successfully!");
        }

        private Vector3 GetSpawnPositionForIndex(int index)
        {
            const float spacing = 1.0f; // distance between agents sharing a spawn point

            if (spawnPoints != null && spawnPoints.Length > 0)
            {
                if (index < spawnPoints.Length && spawnPoints[index] != null)
                    return spawnPoints[index].position;

                if (spawnPoints[0] != null)
                    return spawnPoints[0].position + new Vector3(index * spacing, 0f, 0f);
            }

            return transform.position + new Vector3(index * spacing, 2f, 0f);
        }

        private void SpawnAgent(int index, Vector3 spawnPos, Color teamColor, Material runtimeMat, string agentBehaviorName)
        {
            Debug.Log($"[DreamerEnv] Spawning Agent {index} at {spawnPos} with behavior '{agentBehaviorName}'");
            
            GameObject agentObj = new GameObject($"Mario_{agentBehaviorName}_{index}");
            agentObj.SetActive(false);
            agentObj.transform.position = spawnPos;

            // The order matters: DecisionRequester has [RequireComponent(typeof(Agent))], so adding it
            // before MarioDreamerAgent would create a second, plain Agent that receives no actions.

            // 1. The agent
            MarioDreamerAgent agent = agentObj.AddComponent<MarioDreamerAgent>();

            // 2. Behavior Parameters (the agent may already have added them)
            var bp = agentObj.GetComponent<Unity.MLAgents.Policies.BehaviorParameters>();
            if (bp == null)
            {
                bp = agentObj.AddComponent<Unity.MLAgents.Policies.BehaviorParameters>();
            }
            bp.BehaviorName = agentBehaviorName;
            bp.BehaviorType = Unity.MLAgents.Policies.BehaviorType.Default;
            bp.BrainParameters.VectorObservationSize = 47;
            bp.BrainParameters.NumStackedVectorObservations = 1;
            // 2 continuous (joystick x, y) + 3 discrete (jump, kick, stomp)
            bp.BrainParameters.ActionSpec = new Unity.MLAgents.Actuators.ActionSpec(2, new int[] { 2, 2, 2 });

            // 3. DecisionRequester, after the agent
            var dr = agentObj.AddComponent<Unity.MLAgents.DecisionRequester>();
            dr.DecisionPeriod = 5;
            dr.TakeActionsBetweenDecisions = true;

            // 4. Input provider
            agentObj.AddComponent<MarioInputProvider>();
            
            // 5. SM64Mario
            SM64Mario sm64Mario = agentObj.AddComponent<SM64Mario>();
            
            // 6. Apply custom runtime material
            if (runtimeMat != null)
            {
                sm64Mario.useCustomTexture = true;
                sm64Mario.tintColor = Color.white;

                var materialField = typeof(SM64Mario).GetField("material",
                    System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance);
                if (materialField != null)
                    materialField.SetValue(sm64Mario, runtimeMat);
            }

            // Configure agent properties
            agent.teamId = index;
            agent.teamColor = teamColor;
            agent.SetGoal(goal);
            agent.SetDreamerEnv(this);
            
            agents.Add(agent);
            
            // Activate only after every component is configured
            agentObj.SetActive(true);
        }

        /// <summary>Counts a goal and, in competitive mode, penalizes the agents still racing.</summary>
        public void RegisterFinish(MarioDreamerAgent agent)
        {
            var goals = scoreOwner.goalsByAgent;
            goals.TryGetValue(agent.teamId, out int count);
            goals[agent.teamId] = count + 1;
            scoreOwner.UpdateScoreboardUI();

            if (!competitiveMode)
                return;

            foreach (var other in agents)
            {
                if (other != agent)
                    other.OnRivalFinished(agent);
            }
        }

        public void RespawnAgent(MarioDreamerAgent agent)
        {
            int idx = agents.IndexOf(agent);
            Vector3 spawnPos;

            if (spawnPoints != null && idx < spawnPoints.Length && idx >= 0 && spawnPoints[idx] != null)
            {
                spawnPos = spawnPoints[idx].position + Vector3.up * 1f;
            }
            else if (spawnPoints != null && spawnPoints.Length > 0 && spawnPoints[0] != null)
            {
                spawnPos = spawnPoints[0].position + Vector3.up * 1f + Vector3.right * (idx * 2f);
            }
            else
            {
                spawnPos = Vector3.up * 2f + Vector3.right * (idx * 2f);
            }

            SM64Mario sm64Mario = agent.GetComponent<SM64Mario>();
            if (sm64Mario != null)
            {
                sm64Mario.Teleport(spawnPos + Vector3.up * 1f);
            }
            else
            {
                agent.transform.position = spawnPos + Vector3.up * 1f;
            }
        }

        public Vector3 GetCurrentSpawnPoint(MarioDreamerAgent agent)
        {
            int idx = agents.IndexOf(agent);
            return GetSpawnPositionForIndex(idx >= 0 ? idx : 0);
        }

        public Transform[] GetCheckpointPoints()
        {
            return checkpointPoints;
        }

        void OnDrawGizmos()
        {
            if (spawnPoints != null)
            {
                for (int i = 0; i < spawnPoints.Length; i++)
                {
                    if (spawnPoints[i] != null)
                    {
                        Gizmos.color = (i < teamColors.Length) ? teamColors[i] : Color.white;
                        Gizmos.DrawWireSphere(spawnPoints[i].position, 0.8f);
                    }
                }
            }

            if (goal != null)
            {
                Gizmos.color = Color.yellow;
                Gizmos.DrawWireCube(goal.position, Vector3.one * 3f);
            }

            if (checkpointPoints != null)
            {
                Gizmos.color = Color.cyan;
                for (int i = 0; i < checkpointPoints.Length; i++)
                {
                    if (checkpointPoints[i] != null)
                    {
                        Gizmos.DrawWireSphere(checkpointPoints[i].position, 1.0f);
                    }
                }
            }
        }
    }
}
