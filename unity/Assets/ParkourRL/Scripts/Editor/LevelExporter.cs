using System;
using System.Collections.Generic;
using System.IO;
using LibSM64;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

namespace ParkourRL
{
    /// <summary>
    /// Writes the static surfaces of a scene and the places of its objects, in libsm64
    /// coordinates. export_level.gd does the same for Godot. comparison/export_level.py runs
    /// both and turns the result into a task file:
    ///   Unity.exe -batchmode -nographics -quit -projectPath unity
    ///     -executeMethod ParkourRL.LevelExporter.Export -exportScene Assets/... -exportOut out.json
    /// </summary>
    public static class LevelExporter
    {
        [Serializable]
        private class Surfaces
        {
            public string path;
            public int surface, terrain, force;
            public int[] triangles;
        }

        [Serializable]
        private class Node
        {
            public string path;
            public float[] p;
        }

        [Serializable]
        private class Level
        {
            public string engine = "unity", scene;
            public List<Surfaces> objects = new List<Surfaces>();
            public List<Node> nodes = new List<Node>();
            public List<string> warnings = new List<string>();
        }

        public static void Export()
        {
            try
            {
                string scene = Argument("-exportScene"), path = Argument("-exportOut");
                EditorSceneManager.OpenScene(scene, OpenSceneMode.Single);
                Write(scene, path);
            }
            catch (Exception e)
            {
                Debug.LogError("[LevelExporter] " + e);
                EditorApplication.Exit(1);
            }
        }

        [MenuItem("Tools/SM64/Export level geometry...")]
        private static void ExportOpenScene()
        {
            var scene = EditorSceneManager.GetActiveScene();
            string path = EditorUtility.SaveFilePanel("Export level geometry", "", scene.name + ".raw.json", "json");
            if (path != "")
                Write(scene.path, path);
        }

        internal static string Argument(string name)
        {
            string[] arguments = Environment.GetCommandLineArgs();
            int i = Array.IndexOf(arguments, name);
            if (i < 0 || i + 1 >= arguments.Length)
                throw new ArgumentException("Missing " + name);
            return arguments[i + 1];
        }

        private static void Write(string scene, string path)
        {
            var level = new Level { scene = scene };
            foreach (var place in UnityEngine.Object.FindObjectsOfType<Transform>())
            {
                Vector3 p = ToSm64(place.position);
                level.nodes.Add(new Node { path = PathOf(place), p = new[] { p.x, p.y, p.z } });
            }
            foreach (var terrain in UnityEngine.Object.FindObjectsOfType<SM64StaticTerrain>())
                AddSurfaces(level, terrain);
            foreach (var moving in UnityEngine.Object.FindObjectsOfType<SM64DynamicTerrain>())
                level.warnings.Add(PathOf(moving.transform) + " moves in the game and was left out");
            // Unity does not promise an order.
            level.nodes.Sort((a, b) => string.CompareOrdinal(a.path, b.path));
            level.objects.Sort((a, b) => string.CompareOrdinal(a.path, b.path));
            File.WriteAllText(path, JsonUtility.ToJson(level));
            Debug.Log($"[LevelExporter] {level.objects.Count} objects written to {path}");
        }

        private static void AddSurfaces(Level level, SM64StaticTerrain terrain)
        {
            string path = PathOf(terrain.transform);
            // The training scenes add the missing colliders from the visible mesh when they start.
            Mesh mesh = null;
            if (terrain.TryGetComponent(out MeshCollider collider))
                mesh = collider.sharedMesh;
            if (mesh == null && terrain.TryGetComponent(out MeshFilter filter))
                mesh = filter.sharedMesh;
            if (mesh == null)
            {
                level.warnings.Add(path + " has no mesh");
                return;
            }
            if (mesh.subMeshCount > 1)
                level.warnings.Add(path + " has several submeshes and libsm64 uses only the first");

            Vector3[] vertices = mesh.vertices;
            int[] corners = mesh.GetTriangles(0);
            var triangles = new int[3 * corners.Length];
            for (int i = 0; i < corners.Length; i++)
            {
                // libsm64 winds its triangles the other way, as in Utils.cs: corners 0, 2, 1.
                int corner = corners[i - i % 3 + (3 - i % 3) % 3];
                Vector3 vertex = ToSm64(terrain.transform.TransformPoint(vertices[corner]));
                for (int axis = 0; axis < 3; axis++)
                    triangles[3 * i + axis] = (int)Math.Floor(vertex[axis] + 0.5);
            }
            level.objects.Add(new Surfaces
            {
                path = path,
                surface = (int)terrain.SurfaceType,
                terrain = (int)terrain.TerrainType,
                triangles = triangles,
            });
        }

        // Unity mirrors libsm64's x axis.
        private static Vector3 ToSm64(Vector3 point) => new Vector3(-point.x, point.y, point.z) * 100f;

        private static string PathOf(Transform place) =>
            place.parent == null ? place.name : PathOf(place.parent) + "/" + place.name;
    }
}
