using System;
using System.Collections.Generic;
using System.IO;
using LibSM64;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;

namespace ParkourRL
{
    /// <summary>
    /// Builds an editable scene from the pieces that comparison/import_scene.py writes.
    /// import_level.gd does the same for Godot:
    ///   Unity.exe -batchmode -nographics -quit -projectPath unity
    ///     -executeMethod ParkourRL.LevelImporter.Import -importPieces pieces.json -importScene Assets/...
    /// </summary>
    public static class LevelImporter
    {
#pragma warning disable 0649 // JsonUtility fills these in
        [Serializable]
        private class Piece
        {
            public string name;
            public bool box;
            public int surface;
            public float[] color, center, size, vertices;
            public int[] triangles;
        }

        [Serializable]
        private class Planet
        {
            public string name, shape;
            public float[] color, center, size;
            public float radius, major, minor, inner, opening, strength, inner_strength, falloff;
        }

        [Serializable]
        private class Marker
        {
            public string name;
            public float[] p;
        }

        [Serializable]
        private class Level
        {
            public string name;
            public List<Piece> pieces;
            public List<Planet> planets;
            public List<Marker> markers;
        }
#pragma warning restore 0649

        public static void Import()
        {
            try
            {
                string path = LevelExporter.Argument("-importPieces"), scenePath = LevelExporter.Argument("-importScene");
                var level = JsonUtility.FromJson<Level>(File.ReadAllText(path));
                var scene = EditorSceneManager.NewScene(NewSceneSetup.DefaultGameObjects, NewSceneMode.Single);
                Build(level);
                Directory.CreateDirectory(Path.GetDirectoryName(scenePath));
                if (!EditorSceneManager.SaveScene(scene, scenePath))
                    throw new IOException("Could not save " + scenePath);
                Debug.Log($"[LevelImporter] {level.pieces.Count} pieces and {level.planets.Count} planets written to {scenePath}");
            }
            catch (Exception e)
            {
                Debug.LogError("[LevelImporter] " + e);
                EditorApplication.Exit(1);
            }
        }

        private static void Build(Level level)
        {
            var root = new GameObject(level.name).transform;
            var surfaces = Child(root, "Surfaces");
            var materials = new Dictionary<int, Material>();
            foreach (var piece in level.pieces)
            {
                if (!materials.TryGetValue(piece.surface, out var material))
                {
                    material = new Material(Shader.Find("Standard"))
                    {
                        name = $"Surface_{piece.surface:x4}",
                        color = new Color(piece.color[0], piece.color[1], piece.color[2]),
                    };
                    materials[piece.surface] = material;
                }
                AddPiece(surfaces, piece, material);
            }
            if (level.planets.Count > 0)
            {
                var planets = Child(root, "Planets");
                foreach (var planet in level.planets)
                    AddPlanet(planets, planet);
            }
            var markers = Child(root, "Markers");
            foreach (var marker in level.markers)
                Child(markers, marker.name).position = ToUnity(marker.p, 0);
        }

        private static Transform Child(Transform parent, string name)
        {
            var child = new GameObject(name).transform;
            child.parent = parent;
            return child;
        }

        private static void AddPiece(Transform parent, Piece piece, Material material)
        {
            GameObject go;
            if (piece.box)
            {
                go = GameObject.CreatePrimitive(PrimitiveType.Cube);
                UnityEngine.Object.DestroyImmediate(go.GetComponent<Collider>());
                go.transform.localScale = new Vector3(piece.size[0], piece.size[1], piece.size[2]) / 100f;
            }
            else
            {
                go = new GameObject();
                go.AddComponent<MeshFilter>().sharedMesh = MeshOf(piece);
                go.AddComponent<MeshRenderer>();
            }
            go.name = piece.name;
            go.transform.parent = parent;
            go.transform.position = ToUnity(piece.center, 0);
            go.GetComponent<MeshRenderer>().sharedMaterial = material;
            go.AddComponent<MeshCollider>().sharedMesh = go.GetComponent<MeshFilter>().sharedMesh;

            var terrain = new SerializedObject(go.AddComponent<SM64StaticTerrain>());
            // Levels of the original game have types that SM64SurfaceType does not name.
            terrain.FindProperty("surfaceType").intValue = piece.surface;
            terrain.ApplyModifiedPropertiesWithoutUndo();
        }

        private static void AddPlanet(Transform parent, Planet planet)
        {
            var go = new GameObject(planet.name);
            go.transform.parent = parent;
            go.transform.position = ToUnity(planet.center, 0);
            var shown = go.AddComponent<LevelPlanet>();
            shown.shape = (LevelPlanet.PlanetShape)Enum.Parse(typeof(LevelPlanet.PlanetShape), planet.shape, true);
            shown.size = new Vector3(planet.size[0], planet.size[1], planet.size[2]) / 100f;
            shown.radius = planet.radius / 100f;
            shown.major = planet.major / 100f;
            shown.minor = planet.minor / 100f;
            shown.inner = planet.inner / 100f;
            shown.opening = planet.opening;
            shown.strength = planet.strength;
            shown.innerStrength = planet.inner_strength;
            shown.falloff = planet.falloff / 100f;
            shown.Rebuild();
            go.GetComponent<MeshRenderer>().sharedMaterial = new Material(Shader.Find("Standard"))
            {
                name = planet.name,
                color = new Color(planet.color[0], planet.color[1], planet.color[2]),
            };
        }

        private static Mesh MeshOf(Piece piece)
        {
            // Every triangle has its own corners, for flat shading.
            var vertices = new Vector3[piece.triangles.Length];
            var triangles = new int[vertices.Length];
            for (int i = 0; i < vertices.Length; i++)
            {
                // The other winding, as in LevelExporter.
                int corner = i - i % 3 + (3 - i % 3) % 3;
                vertices[i] = ToUnity(piece.vertices, 3 * piece.triangles[corner]);
                triangles[i] = i;
            }
            var mesh = new Mesh { name = piece.name, indexFormat = IndexFormat.UInt32 };
            mesh.vertices = vertices;
            mesh.triangles = triangles;
            mesh.RecalculateNormals();
            mesh.RecalculateBounds();
            return mesh;
        }

        // Unity mirrors libsm64's x axis.
        private static Vector3 ToUnity(float[] values, int at) =>
            new Vector3(-values[at], values[at + 1], values[at + 2]) / 100f;
    }
}
