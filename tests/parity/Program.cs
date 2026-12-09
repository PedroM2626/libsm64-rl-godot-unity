// Prints what CompareTask.cs computes for a task and a list of Mario states.
// dump.gd does the same with compare_task.gd; tests/test_engines.py compares the two.
//
//   dotnet run -- <task.json> <cases.json> <out.json>

using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using ParkourRL;
using UnityEngine;

public class Case
{
    public float[] position { get; set; }
    public float[] frame { get; set; }
    public float[] velocity { get; set; }
    public float face_angle { get; set; }
    public bool on_ground { get; set; }
    public int waypoint { get; set; }
}

public static class Program
{
    private static Vector3 Vector(float[] v) => new Vector3(v[0], v[1], v[2]);

    private static IEnumerable<float> Flat(IEnumerable<Vector3> points) =>
        points.SelectMany(p => new[] { p.x, p.y, p.z });

    public static void Main(string[] args)
    {
        var task = CompareTask.Load(args[0]);
        var cases = JsonSerializer.Deserialize<List<Case>>(File.ReadAllText(args[1]));
        var results = cases.Select(c =>
        {
            Vector3 position = Vector(c.position);
            var frame = new Quaternion(c.frame[0], c.frame[1], c.frame[2], c.frame[3]);
            Vector3 up = task.UpAt(position);
            return new
            {
                observation = task.Observation(position, frame, Vector(c.velocity), c.face_angle,
                    c.on_ground, c.waypoint),
                up = new[] { up.x, up.y, up.z },
                lost = task.IsLost(position),
                strength = task.HasPlanets ? task.StrengthAt(position) : 1.0,
            };
        }).ToArray();
        File.WriteAllText(args[2], JsonSerializer.Serialize(new
        {
            triangles = Flat(task.Triangles).ToArray(),
            planets = task.PlanetTriangles.Select(planet => Flat(planet).ToArray()).ToArray(),
            cases = results,
        }));
    }
}
