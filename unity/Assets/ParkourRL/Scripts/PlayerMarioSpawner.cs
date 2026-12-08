using UnityEngine;
using LibSM64;

namespace ParkourRL
{
    /// <summary>
    /// Spawns a keyboard-controlled Mario to try a level by hand.
    /// Add this script to an empty GameObject of a training scene.
    /// WASD/arrows = move, Space = jump, left mouse = punch, left Shift = crouch/stomp.
    /// </summary>
    public class PlayerMarioSpawner : MonoBehaviour
    {
        [SerializeField] private Vector3 spawnPosition = new Vector3(0, 2, 0);
        [SerializeField] private Material marioMaterial;
        
        private GameObject playerMario;
        private Camera playerCam;

        void Start()
        {
            // Give the scene half a second or so to initialize
            Invoke(nameof(SpawnPlayerMario), 0.8f);
        }

        void SpawnPlayerMario()
        {
            // Take the material from the prefab if none is assigned
            if (marioMaterial == null)
            {
                #if UNITY_EDITOR
                GameObject prefab = UnityEditor.AssetDatabase.LoadAssetAtPath<GameObject>("Assets/Mario.prefab");
                if (prefab != null)
                {
                    SM64Mario prefabMario = prefab.GetComponent<SM64Mario>();
                    if (prefabMario != null)
                    {
                        var matField = typeof(SM64Mario).GetField("material", 
                            System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance);
                        if (matField != null)
                            marioMaterial = matField.GetValue(prefabMario) as Material;
                    }
                }
                #endif
            }

            // Follow camera
            GameObject camObj = new GameObject("PlayerMarioCamera");
            playerCam = camObj.AddComponent<Camera>();
            playerCam.tag = "Untagged"; // not the main camera
            camObj.transform.position = spawnPosition + new Vector3(0, 5, -8);
            camObj.transform.LookAt(spawnPosition);

            // Mario
            playerMario = new GameObject("PlayerMario_DEBUG");
            playerMario.SetActive(false);
            playerMario.transform.position = spawnPosition;

            // Keyboard input, relative to that camera
            var inputProvider = playerMario.AddComponent<PlayerTestInputProvider>();
            inputProvider.cameraTransform = camObj.transform;

            // SM64Mario
            SM64Mario sm64Mario = playerMario.AddComponent<SM64Mario>();
            if (marioMaterial != null)
            {
                var materialField = typeof(SM64Mario).GetField("material", 
                    System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance);
                if (materialField != null)
                    materialField.SetValue(sm64Mario, marioMaterial);
            }

            playerMario.SetActive(true);
            Debug.Log($"[PlayerMario] Test Mario spawned at {spawnPosition}. Control it with WASD and Space.");
        }

        void LateUpdate()
        {
            if (playerMario != null && playerCam != null)
            {
                // Follow Mario
                Vector3 targetPos = playerMario.transform.position + new Vector3(0, 5, -8);
                playerCam.transform.position = Vector3.Lerp(playerCam.transform.position, targetPos, 5f * Time.deltaTime);
                playerCam.transform.LookAt(playerMario.transform.position + Vector3.up * 1f);
            }
        }
    }

    /// <summary>
    /// Keyboard input provider: drives Mario directly with WASD and Space.
    /// </summary>
    public class PlayerTestInputProvider : SM64InputProvider
    {
        public Transform cameraTransform;

        public override Vector3 GetCameraLookDirection()
        {
            if (cameraTransform != null)
                return cameraTransform.forward;
            return Vector3.forward;
        }

        public override Vector2 GetJoystickAxes()
        {
            return new Vector2(Input.GetAxis("Horizontal"), Input.GetAxis("Vertical"));
        }

        public override bool GetButtonHeld(Button button)
        {
            switch (button)
            {
                case Button.Jump:  return Input.GetButton("Jump");
                case Button.Kick:  return Input.GetMouseButton(0);
                case Button.Stomp: return Input.GetKey(KeyCode.LeftShift);
            }
            return false;
        }
    }
}
