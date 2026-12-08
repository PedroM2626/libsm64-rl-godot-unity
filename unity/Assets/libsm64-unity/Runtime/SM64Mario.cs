using System.Linq;
using UnityEngine;

namespace LibSM64
{
    public class SM64Mario : MonoBehaviour
    {
        [SerializeField] Material material = null;

        [Tooltip("If true, _MainTex is not overwritten with the default Mario texture.")]
        public bool useCustomTexture = false;

        [Tooltip("Any color other than white replaces Mario's native vertex colors with this uniform color.")]
        public Color tintColor = Color.white;

        SM64InputProvider inputProvider;

        Vector3[][] positionBuffers;
        Vector3[][] normalBuffers;
        Vector3[] lerpPositionBuffer;
        Vector3[] lerpNormalBuffer;
        Vector3[] colorBuffer;
        Color[] colorBufferColors;
        Vector2[] uvBuffer;
        int buffIndex;
        Interop.SM64MarioState[] states;

        GameObject marioRendererObject;
        Mesh marioMesh;

        // sm64_mario_create returns this when there is no floor under the requested position.
        const uint InvalidMarioId = uint.MaxValue;
        uint marioId = InvalidMarioId;
        bool initialized;
        bool hasGeometry;
        bool warnedNoFloor;

        void OnEnable()
        {
            inputProvider = GetComponent<SM64InputProvider>();
            if( inputProvider == null )
                throw new System.Exception("Need to add an input provider component to Mario");

            // Creates the context (and initializes libsm64) on first use.
            SM64Context.RegisterMario( this );

            marioRendererObject = new GameObject("MARIO");
            marioRendererObject.hideFlags |= HideFlags.HideInHierarchy;
            
            var renderer = marioRendererObject.AddComponent<MeshRenderer>();
            var meshFilter = marioRendererObject.AddComponent<MeshFilter>();

            if (material != null)
            {
                renderer.material = material;
                if (renderer.sharedMaterial != null && !useCustomTexture)
                    renderer.sharedMaterial.SetTexture("_MainTex", Interop.marioTexture);
            }

            marioRendererObject.transform.localScale = new Vector3( -1, 1, 1 ) / Interop.SCALE_FACTOR;
            marioRendererObject.transform.localPosition = Vector3.zero;

            lerpPositionBuffer = new Vector3[3 * Interop.SM64_GEO_MAX_TRIANGLES];
            lerpNormalBuffer = new Vector3[3 * Interop.SM64_GEO_MAX_TRIANGLES];
            positionBuffers = new Vector3[][] { new Vector3[3 * Interop.SM64_GEO_MAX_TRIANGLES], new Vector3[3 * Interop.SM64_GEO_MAX_TRIANGLES] };
            normalBuffers = new Vector3[][] { new Vector3[3 * Interop.SM64_GEO_MAX_TRIANGLES], new Vector3[3 * Interop.SM64_GEO_MAX_TRIANGLES] };
            colorBuffer = new Vector3[3 * Interop.SM64_GEO_MAX_TRIANGLES];
            colorBufferColors = new Color[3 * Interop.SM64_GEO_MAX_TRIANGLES];
            uvBuffer = new Vector2[3 * Interop.SM64_GEO_MAX_TRIANGLES];

            marioMesh = new Mesh();
            marioMesh.MarkDynamic();
            marioMesh.vertices = lerpPositionBuffer;
            marioMesh.triangles = Enumerable.Range(0, 3*Interop.SM64_GEO_MAX_TRIANGLES).ToArray();
            meshFilter.sharedMesh = marioMesh;

            states = new Interop.SM64MarioState[2];
            warnedNoFloor = false;
            CreateNativeMario( transform.position );
            initialized = true;
        }

        void OnDisable()
        {
            if( marioRendererObject != null )
            {
                Destroy( marioRendererObject );
                marioRendererObject = null;
            }
            
            if( marioMesh != null )
            {
                Destroy( marioMesh );
                marioMesh = null;
            }

            initialized = false;
            if( Interop.isGlobalInit )
            {
                SM64Context.UnregisterMario( this );
                DeleteNativeMario();
            }
            marioId = InvalidMarioId;
        }

        /// <summary>libsm64 facing angle in radians as of the last tick (0 right after a spawn).</summary>
        public float FaceAngle => hasGeometry ? states[1 - buffIndex].faceAngle : 0f;

        /// <summary>
        /// Moves Mario to a new position, resetting his native state.
        /// Safe to call before the component is enabled: it then only moves the transform.
        /// </summary>
        public void Teleport(Vector3 newPos)
        {
            transform.position = newPos;
            if( !initialized || !Interop.isGlobalInit )
                return;

            DeleteNativeMario();
            warnedNoFloor = false;
            CreateNativeMario( newPos );
        }

        void CreateNativeMario( Vector3 position )
        {
            marioId = Interop.MarioCreate( new Vector3( -position.x, position.y, position.z ) * Interop.SCALE_FACTOR );
            if( marioId == InvalidMarioId && !warnedNoFloor )
            {
                warnedNoFloor = true;
                Debug.LogWarning($"[SM64Mario] No floor below {position}; will retry on the next physics steps.");
            }

            // Seed both interpolation states with the spawn position, not the world origin.
            var state = new Interop.SM64MarioState {
                position = new float[] { -position.x * Interop.SCALE_FACTOR, position.y * Interop.SCALE_FACTOR, position.z * Interop.SCALE_FACTOR },
                velocity = new float[3]
            };
            states[0] = state;
            states[1] = state;
            buffIndex = 0;
            hasGeometry = false;
        }

        void DeleteNativeMario()
        {
            // Ids are reused by libsm64, so only delete an id this component still owns.
            if( marioId != InvalidMarioId )
                Interop.MarioDelete( marioId );
            marioId = InvalidMarioId;
        }

        public void contextFixedUpdate()
        {
            if( !initialized )
                return;

            if( marioId == InvalidMarioId )
            {
                CreateNativeMario( transform.position );
                if( marioId == InvalidMarioId )
                    return;
            }

            var inputs = new Interop.SM64MarioInputs();
            var look = inputProvider.GetCameraLookDirection();
            var joystick = inputProvider.GetJoystickAxes();

            look.y = 0;
            look = look.normalized;

            inputs.camLookX = -look.x;
            inputs.camLookZ = look.z;
            inputs.stickX = joystick.x;
            inputs.stickY = -joystick.y;
            inputs.buttonA = inputProvider.GetButtonHeld( SM64InputProvider.Button.Jump  ) ? (byte)1 : (byte)0;
            inputs.buttonB = inputProvider.GetButtonHeld( SM64InputProvider.Button.Kick  ) ? (byte)1 : (byte)0;
            inputs.buttonZ = inputProvider.GetButtonHeld( SM64InputProvider.Button.Stomp ) ? (byte)1 : (byte)0;

            states[buffIndex] = Interop.MarioTick( marioId, inputs, positionBuffers[buffIndex], normalBuffers[buffIndex], colorBuffer, uvBuffer );

            for( int i = 0; i < colorBuffer.Length; ++i )
            {
                if (tintColor != Color.white)
                    colorBufferColors[i] = tintColor;
                else
                    colorBufferColors[i] = new Color( colorBuffer[i].x, colorBuffer[i].y, colorBuffer[i].z, 1 );
            }

            if( !hasGeometry )
            {
                // First tick after a (re)spawn: avoid interpolating the mesh from stale data.
                hasGeometry = true;
                positionBuffers[buffIndex].CopyTo( positionBuffers[1 - buffIndex], 0 );
                normalBuffers[buffIndex].CopyTo( normalBuffers[1 - buffIndex], 0 );
                states[1 - buffIndex] = states[buffIndex];
            }

            // Game logic reading the transform during the physics step sees the latest tick.
            // contextUpdate() interpolates it again for rendering.
            transform.position = states[buffIndex].unityPosition;

            buffIndex = 1 - buffIndex;
        }

        public void contextUpdate()
        {
            if( !initialized || !hasGeometry )
                return;

            float t = (Time.time - Time.fixedTime) / Time.fixedDeltaTime;
            int j = 1 - buffIndex;

            for( int i = 0; i < lerpPositionBuffer.Length; ++i )
            {
                lerpPositionBuffer[i] = Vector3.LerpUnclamped( positionBuffers[buffIndex][i], positionBuffers[j][i], t );
                lerpNormalBuffer[i] = Vector3.LerpUnclamped( normalBuffers[buffIndex][i], normalBuffers[j][i], t );
            }

            transform.position = Vector3.LerpUnclamped( states[buffIndex].unityPosition, states[j].unityPosition, t );

            marioMesh.vertices = lerpPositionBuffer;
            marioMesh.normals = lerpNormalBuffer;

            // Colors and UVs are uploaded here, not in the physics step, to avoid exhausting
            // Unity's temporary allocator at high ML-Agents time scales.
            marioMesh.colors = colorBufferColors;
            marioMesh.uv = uvBuffer;

            // Tangents are not recalculated: there is no normal map and it leaks temporary allocations.
            marioMesh.RecalculateBounds();
        }

        void OnDrawGizmos()
        {
            if( !Application.isPlaying )
            {
                Gizmos.color = Color.red;
                Gizmos.DrawSphere( transform.position, 0.5f );
            }
        }
    }
}