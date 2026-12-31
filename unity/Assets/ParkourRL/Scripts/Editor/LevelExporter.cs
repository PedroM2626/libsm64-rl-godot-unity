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
    /// Writes the static surfaces and planets of a scene and the places of its objects, in libsm64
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
        private class Planet
        {
            public string path, shape;
            public float[] center, axes, size;
            public float radius, major, minor, inner, opening, strength, inner_strength, falloff;
        }

        [Serializable]
        private class Level
        {
            public string engine = "unity", scene;
            public List<Surfaces> objects = new List<Surfaces>();
            public List<Node> nodes = new List<Node>();
            public List<Planet> planets = new List<Planet>();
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
            foreach (var planet in UnityEngine.Object.FindObjectsOfType<LevelPlanet>())
                level.planets.Add(Describe(planet));
            foreach (var moving in UnityEngine.Object.FindObjectsOfType<SM64DynamicTerrain>())
                level.warnings.Add(PathOf(moving.transform) + " moves in the game and was left out");
            // Unity does not promise an order.
            level.nodes.Sort((a, b) => string.CompareOrdinal(a.path, b.path));
            level.objects.Sort((a, b) => string.CompareOrdinal(a.path, b.path));
            level.planets.Sort((a, b) => string.CompareOrdinal(a.path, b.path));
            File.WriteAllText(path, JsonUtility.ToJson(level));
            Debug.Log($"[LevelExporter] {level.objects.Count} objects and {level.planets.Count} planets written to {path}");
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

        private static Planet Describe(LevelPlanet planet)
        {
            Vector3 center = ToSm64(planet.transform.position);
            // Where the axes of libsm64 end up, to see how the planet is turned and scaled.
            var axes = new List<float>();
            foreach (var axis in new[] { Vector3.left, Vector3.up, Vector3.forward })
            {
                Vector3 turned = planet.transform.TransformVector(axis);
                axes.AddRange(new[] { -turned.x, turned.y, turned.z });
            }
            return new Planet
            {
                path = PathOf(planet.transform),
                shape = planet.shape.ToString().ToLowerInvariant(),
                center = new[] { center.x, center.y, center.z },
                axes = axes.ToArray(),
                size = new[] { planet.size.x * 100f, planet.size.y * 100f, planet.size.z * 100f },
                radius = planet.radius * 100f,
                major = planet.major * 100f,
                minor = planet.minor * 100f,
                inner = planet.inner * 100f,
                opening = planet.opening,
                strength = planet.strength,
                inner_strength = planet.innerStrength,
                falloff = planet.falloff * 100f,
            };
        }

        // Unity mirrors libsm64's x axis.
        private static Vector3 ToSm64(Vector3 point) => new Vector3(-point.x, point.y, point.z) * 100f;

        private static string PathOf(Transform place) =>
            place.parent == null ? place.name : PathOf(place.parent) + "/" + place.name;
    }
}
