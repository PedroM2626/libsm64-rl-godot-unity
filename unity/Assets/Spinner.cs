using System.Collections;
using System.Collections.Generic;
using UnityEngine;

public class Spinner : MonoBehaviour
{
    LibSM64.SM64DynamicTerrain terrain;

    void Start()
    {
        terrain = GetComponent<LibSM64.SM64DynamicTerrain>();
        if (terrain == null)
        {
            Debug.Log("[Spinner] No SM64DynamicTerrain on this object; Spinner disabled.");
            enabled = false;
        }
    }

    void FixedUpdate()
    {
        if (terrain == null)
            return;

        terrain.SetRotation( Quaternion.AngleAxis( -20 * Time.time, Vector3.up ));
    }
}
