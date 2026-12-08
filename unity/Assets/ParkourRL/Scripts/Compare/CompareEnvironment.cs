using System.Collections.Generic;
using LibSM64;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Policies;
using UnityEngine;

namespace ParkourRL
{
    /// <summary>
    /// Scene of the engine comparison (see comparison/README.md). Builds the course, spawns
    /// the agents and steps the Academy once every CompareTask.TicksPerDecision libsm64 ticks.
    /// </summary>
    [DefaultExecutionOrder(100)] // SM64Context (-100) ticks every Mario first.
    public class CompareEnvironment : MonoBehaviour
    {
        private readonly List<CompareAgent> agents = new List<CompareAgent>();
        private int ticks;
        private bool started;
        private bool restart;

        void Awake()
        {
            Time.fixedDeltaTime = 1f / 30f; // one libsm64 tick per physics step
            Academy.Instance.AutomaticSteppingEnabled = false;
            Academy.Instance.OnEnvironmentReset += () => restart = true;

            BuildCourse();
            for (int i = 0; i < CompareTask.Agents; i++)
                agents.Add(SpawnAgent(i));
        }

        void FixedUpdate()
        {
            if (restart)
            {
                // The trainer asked for a reset. Spawn again now, so that the observation it
                // gets is of a Mario that has not ticked yet, as in Godot.
                restart = false;
                foreach (var agent in agents)
                    agent.OnEpisodeBegin();
            }
            else if (started)
            {
                if (++ticks < CompareTask.TicksPerDecision)
                    return;
                foreach (var agent in agents)
                    agent.FinishDecision();
            }
            started = true;
            ticks = 0;

            foreach (var agent in agents)
                agent.RequestDecision();
            Academy.Instance.EnvironmentStep(); // the new actions drive the next ticks
        }

        private static CompareAgent SpawnAgent(int index)
        {
            var offset = new Vector3(index * CompareTask.EnvSpacing, 0f, 0f);
            var go = new GameObject($"CompareMario_{index}");
            go.SetActive(false);
            go.transform.position = CompareTask.ToUnity(offset + CompareTask.Spawn);

            var agent = go.AddComponent<CompareAgent>();
            agent.offset = offset;

            var parameters = go.GetComponent<BehaviorParameters>();
            if (parameters == null)
                parameters = go.AddComponent<BehaviorParameters>();
            parameters.BehaviorName = "CompareMario";
            parameters.BrainParameters.VectorObservationSize = CompareTask.ObservationSize;
            parameters.BrainParameters.NumStackedVectorObservations = 1;
            parameters.BrainParameters.ActionSpec = ActionSpec.MakeContinuous(5);

            go.AddComponent<MarioInputProvider>();
            go.AddComponent<SM64Mario>();
            go.SetActive(true);
            return agent;
        }

        // The course must exist before the first Mario, whose creation loads the surfaces.
        private static void BuildCourse()
        {
            for (int i = 0; i < CompareTask.Agents; i++)
            {
                var offset = new Vector3(i * CompareTask.EnvSpacing, 0f, 0f);
                foreach (var (center, size) in CompareTask.Platforms)
                    AddBox($"Platform_{i}", offset + center, size);
            }

            float margin = CompareTask.DeathFloorMargin;
            float minX = -margin;
            float maxX = (CompareTask.Agents - 1) * CompareTask.EnvSpacing + margin;
            float minZ = -margin;
            float maxZ = CompareTask.Goal.z + margin;
            AddBox("DeathFloor",
                new Vector3((minX + maxX) / 2f, CompareTask.DeathFloorY - 0.5f, (minZ + maxZ) / 2f),
                new Vector3(maxX - minX, 1f, maxZ - minZ));
        }

        private static void AddBox(string name, Vector3 center, Vector3 size)
        {
            var box = GameObject.CreatePrimitive(PrimitiveType.Cube);
            box.name = name;
            box.transform.position = CompareTask.ToUnity(center);
            box.transform.localScale = size;
            DestroyImmediate(box.GetComponent<BoxCollider>());
            box.AddComponent<MeshCollider>().sharedMesh = box.GetComponent<MeshFilter>().sharedMesh;
            box.AddComponent<SM64StaticTerrain>();
        }
    }
}
