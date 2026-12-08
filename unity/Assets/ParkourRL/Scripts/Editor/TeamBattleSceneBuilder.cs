using UnityEngine;
using LibSM64;

#if UNITY_EDITOR
using UnityEditor;
using UnityEditor.SceneManagement;
#endif

namespace ParkourRL
{
    /// <summary>
    /// Editor helper that builds the TeamBattle scene from scratch.
    /// Run it from Assets > Create > Team Battle Scene.
    /// </summary>
    public class TeamBattleSceneBuilder : MonoBehaviour
    {
#if UNITY_EDITOR

        [ContextMenu("Build Team Battle Scene")]
        public void BuildTeamBattleScene()
        {
            Debug.Log("[TeamBattleBuilder] Starting Team Battle scene construction...");

            // Clear the current scene, except this object
            ClearScene();

            // Arena
            CreateArenaPlatform();

            // Spawn points
            CreateTeamSpawnPoints();

            // Arena center marker
            CreateArenaCenterMarker();

            // Manager
            CreateTeamBattleManager();

            // Lighting
            CreateLighting();

            Debug.Log("[TeamBattleBuilder] Team Battle scene built successfully!");
            EditorSceneManager.MarkSceneDirty(EditorSceneManager.GetActiveScene());
        }

        private void ClearScene()
        {
            // Remove every object but this one
            GameObject[] allObjects = FindObjectsOfType<GameObject>();
            foreach (GameObject obj in allObjects)
            {
                if (obj != gameObject)
                {
                    DestroyImmediate(obj);
                }
            }
        }

        private void CreateArenaPlatform()
        {
            // libsm64 reads the geometry from the MeshCollider of the object with SM64StaticTerrain
            GameObject arenaPlatform = GameObject.CreatePrimitive(PrimitiveType.Cube);
            arenaPlatform.name = "ArenaPlatform";
            arenaPlatform.transform.position = Vector3.zero;
            arenaPlatform.transform.localScale = new Vector3(100, 1, 100);

            Mesh mesh = arenaPlatform.GetComponent<MeshFilter>().sharedMesh;
            DestroyImmediate(arenaPlatform.GetComponent<BoxCollider>());
            arenaPlatform.AddComponent<MeshCollider>().sharedMesh = mesh;

            Material platformMat = new Material(Shader.Find("Standard"));
            platformMat.color = new Color(0.7f, 0.6f, 0.5f);
            arenaPlatform.GetComponent<MeshRenderer>().sharedMaterial = platformMat;

            arenaPlatform.AddComponent<SM64StaticTerrain>();

            Debug.Log("[TeamBattleBuilder] Arena created!");
        }

        private void CreateTeamSpawnPoints()
        {
            // Team A Spawns
            GameObject teamASpawns = new GameObject("TeamASpawns");
            for (int i = 0; i < 5; i++)
            {
                GameObject spawn = new GameObject($"Spawn_A_{i}");
                spawn.transform.SetParent(teamASpawns.transform);
                spawn.transform.position = new Vector3(-18, 2, -10 + i * 5);
            }

            // Team B Spawns
            GameObject teamBSpawns = new GameObject("TeamBSpawns");
            for (int i = 0; i < 5; i++)
            {
                GameObject spawn = new GameObject($"Spawn_B_{i}");
                spawn.transform.SetParent(teamBSpawns.transform);
                spawn.transform.position = new Vector3(18, 2, -10 + i * 5);
            }

            Debug.Log("[TeamBattleBuilder] Spawn points created!");
        }

        private void CreateArenaCenterMarker()
        {
            GameObject centerMarker = new GameObject("ArenaCenter");
            centerMarker.transform.position = Vector3.zero;
            Debug.Log("[TeamBattleBuilder] Arena center marker created!");
        }

        private void CreateTeamBattleManager()
        {
            GameObject manager = new GameObject("TeamBattleManager");
            TeamBattleEnvironment env = manager.AddComponent<TeamBattleEnvironment>();

            // Configure references
            Transform[] teamASpawns = new Transform[5];
            Transform[] teamBSpawns = new Transform[5];

            GameObject teamASpawnsObj = GameObject.Find("TeamASpawns");
            GameObject teamBSpawnsObj = GameObject.Find("TeamBSpawns");
            GameObject arenaCenter = GameObject.Find("ArenaCenter");

            if (teamASpawnsObj != null)
            {
                for (int i = 0; i < 5; i++)
                {
                    Transform child = teamASpawnsObj.transform.GetChild(i);
                    if (child != null)
                        teamASpawns[i] = child;
                }
            }

            if (teamBSpawnsObj != null)
            {
                for (int i = 0; i < 5; i++)
                {
                    Transform child = teamBSpawnsObj.transform.GetChild(i);
                    if (child != null)
                        teamBSpawns[i] = child;
                }
            }

            // The fields are private: set them through reflection
            var teamASpawnsField = typeof(TeamBattleEnvironment).GetField("teamASpawnPoints",
                System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance);
            var teamBSpawnsField = typeof(TeamBattleEnvironment).GetField("teamBSpawnPoints",
                System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance);
            var arenaCenterField = typeof(TeamBattleEnvironment).GetField("arenaCenter",
                System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance);

            if (teamASpawnsField != null)
                teamASpawnsField.SetValue(env, teamASpawns);
            if (teamBSpawnsField != null)
                teamBSpawnsField.SetValue(env, teamBSpawns);
            if (arenaCenterField != null && arenaCenter != null)
                arenaCenterField.SetValue(env, arenaCenter.transform);

            // Load the Mario prefab
            GameObject marioPrefab = AssetDatabase.LoadAssetAtPath<GameObject>("Assets/Mario.prefab");
            var marioPrefabField = typeof(TeamBattleEnvironment).GetField("marioPrefab",
                System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance);
            if (marioPrefabField != null)
                marioPrefabField.SetValue(env, marioPrefab);

            Debug.Log("[TeamBattleBuilder] TeamBattleManager created and configured!");
        }

        private void CreateLighting()
        {
            // Directional light
            GameObject light = new GameObject("Directional Light");
            Light lightComponent = light.AddComponent<Light>();
            lightComponent.type = LightType.Directional;
            lightComponent.intensity = 1.5f;
            light.transform.position = new Vector3(10, 10, 10);
            light.transform.rotation = Quaternion.Euler(45, -30, 0);

            Debug.Log("[TeamBattleBuilder] Lighting created!");
        }

        /// <summary>
        /// Creates the scene without needing the component
        /// </summary>
        [MenuItem("Assets/Create/Team Battle Scene")]
        public static void CreateTeamBattleSceneMenu()
        {
            // New scene
            EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);

            // Builder object
            GameObject builderObj = new GameObject("_SceneBuilder");
            TeamBattleSceneBuilder builder = builderObj.AddComponent<TeamBattleSceneBuilder>();

            // Build
            builder.BuildTeamBattleScene();

            // Save
            EditorSceneManager.SaveScene(EditorSceneManager.GetActiveScene(),
                "Assets/ParkourRL/Scenes/TeamBattle.unity");

            // Remove the builder
            DestroyImmediate(builderObj);

            Debug.Log("[TeamBattleBuilder] TeamBattle.unity created and saved!");
        }

#endif
    }
}
