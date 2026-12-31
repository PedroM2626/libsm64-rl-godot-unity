using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;

namespace ParkourRL
{
    /// <summary>
    /// A planet of a comparison task, to be edited in a scene. comparison/import_scene.py makes
    /// them and export_level.py turns them back into a task. level_planet.gd does the same for Godot.
    ///
    /// Lengths are in meters. The gravity only exists in the task: this component just shows the
    /// surface that the task will have. A planet may be scaled, but only as far as it keeps its shape.
    /// </summary>
    [ExecuteAlways, RequireComponent(typeof(MeshFilter), typeof(MeshRenderer))]
    public class LevelPlanet : MonoBehaviour
    {
        // In the order of the shapes of CompareTask.
        public enum PlanetShape { Sphere, Box, Torus, Hollow }

        public PlanetShape shape;
        [Tooltip("Of a sphere, or the outside of a hollow planet"), Min(0.01f)] public float radius = 6f;
        [Header("Box")]
        public Vector3 size = new Vector3(6f, 6f, 6f);
        [Header("Torus")]
        [Tooltip("From the center to the middle of the tube"), Min(0.01f)] public float major = 5f;
        [Tooltip("Of the tube"), Min(0.01f)] public float minor = 2f;
        [Header("Hollow")]
        [Tooltip("Radius of the cavity"), Min(0.01f)] public float inner = 4.5f;
        [Tooltip("Half the angle of the opening at the top, in degrees"), Range(1f, 179f)] public float opening = 40f;
        [Header("Gravity")]
        [Tooltip("Relative to the gravity of the game")] public float strength = 1f;
        [Tooltip("In the cavity of a hollow planet")] public float innerStrength = 1f;
        [Tooltip("Distance from the surface where gravity ends, or 0 if it does not fade"), Min(0f)] public float falloff;

        private bool dirty;
        // Not saved, so that a copy of the planet makes a mesh of its own.
        private Mesh mesh;

        private void OnEnable() => Rebuild();

        // Unity does not allow changing a mesh in here.
        private void OnValidate() => dirty = true;

        private void Update()
        {
            if (dirty)
                Rebuild();
        }

        private void OnDestroy()
        {
            if (Application.isPlaying)
                Destroy(mesh);
            else
                DestroyImmediate(mesh);
        }

        public void Rebuild()
        {
            dirty = false;
            Vector3 dimensions = shape switch
            {
                PlanetShape.Box => size * 50f,
                PlanetShape.Torus => new Vector3(major, minor, 0f) * 100f,
                PlanetShape.Hollow => new Vector3(radius * 100f, inner * 100f, opening),
                _ => new Vector3(radius * 100f, 0f, 0f),
            };
            List<Vector3> corners = CompareTask.PlanetMesh((int)shape, Vector3.zero, dimensions);
            var vertices = new Vector3[corners.Count];
            var triangles = new int[corners.Count];
            for (int i = 0; i < vertices.Length; i++)
            {
                // The other winding and x axis, as in LevelExporter.
                Vector3 p = corners[i - i % 3 + (3 - i % 3) % 3];
                vertices[i] = new Vector3(-p.x, p.y, p.z) / 100f;
                triangles[i] = i;
            }
            if (mesh == null)
                mesh = new Mesh { name = "Planet", indexFormat = IndexFormat.UInt32, hideFlags = HideFlags.DontSave };
            mesh.Clear();
            mesh.vertices = vertices;
            mesh.triangles = triangles;
            mesh.RecalculateNormals();
            mesh.RecalculateBounds();
            GetComponent<MeshFilter>().sharedMesh = mesh;
        }
    }
}
