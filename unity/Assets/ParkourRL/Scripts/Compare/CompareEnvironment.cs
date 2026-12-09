using System.Collections.Generic;
using System.IO;
using LibSM64;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Policies;
using UnityEngine;

namespace ParkourRL
{
    /// <summary>
    /// Scene of the engine comparison (see comparison/README.md). "--task file" selects one of
    /// comparison/tasks. Each physics step is one libsm64 tick, and the Academy is stepped
    /// once every ticks_per_decision of them.
    /// </summary>
    public class CompareEnvironment : MonoBehaviour
    {
        private readonly List<CompareAgent> agents = new List<CompareAgent>();
        private CompareTask task;
        private int ticks;
        private bool started;
        private bool restart;

        void Awake()
        {
            Time.fixedDeltaTime = 1f / 30f; // one libsm64 tick per physics step
            Academy.Instance.AutomaticSteppingEnabled = false;
            Academy.Instance.OnEnvironmentReset += () => restart = true;

            task = CompareTask.Load(TaskPath());
            SM64Native.Init();
            // Every Mario shares the static surfaces: libsm64 Marios do not collide with each other.
            var vertices = new int[9 * task.Types.Count];
            for (int i = 0; i < task.Triangles.Count; i++)
            {
                Vector3 vertex = CompareTask.Rounded(task.Triangles[i]);
                vertices[3 * i] = (int)vertex.x;
                vertices[3 * i + 1] = (int)vertex.y;
                vertices[3 * i + 2] = (int)vertex.z;
            }
            SM64Native.LoadStaticSurfaces(vertices, task.Types.ToArray());

            for (int i = 0; i < task.Agents; i++)
                agents.Add(SpawnAgent(i));
        }

        private static string TaskPath()
        {
            var arguments = System.Environment.GetCommandLineArgs();
            for (int i = 0; i < arguments.Length - 1; i++)
                if (arguments[i] == "--task")
                    return arguments[i + 1];
            return Path.Combine(Application.dataPath, "../../comparison/tasks/parkour.json"); // in the Editor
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
                foreach (var agent in agents)
                    agent.Tick();
                if (++ticks < task.TicksPerDecision)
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

        private CompareAgent SpawnAgent(int index)
        {
            var go = new GameObject($"CompareMario_{index}");
            go.SetActive(false);

            var agent = go.AddComponent<CompareAgent>();
            agent.task = task;
            agent.mario = new CompareMario(task, index);

            var parameters = go.GetComponent<BehaviorParameters>();
            if (parameters == null)
                parameters = go.AddComponent<BehaviorParameters>();
            parameters.BehaviorName = "CompareMario";
            parameters.BrainParameters.VectorObservationSize = CompareTask.ObservationSize;
            parameters.BrainParameters.NumStackedVectorObservations = 1;
            parameters.BrainParameters.ActionSpec = ActionSpec.MakeContinuous(CompareTask.ActionSize);

            go.SetActive(true);
            return agent;
        }

        void OnApplicationQuit()
        {
            foreach (var agent in agents)
                agent.mario.Despawn();
            SM64Native.Terminate();
        }
    }
}
