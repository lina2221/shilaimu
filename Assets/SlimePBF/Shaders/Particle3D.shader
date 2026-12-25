Shader "SlimePBF/Particle3D"
{
    Properties
    {
        _Color ("Color", Color) = (0.16, 0.78, 0.86, 1)
        _Size ("Size", float) = 0.035
    }
    SubShader
    {
        Pass
        {
            Tags { "Queue"="Opaque" "RenderType"="Opaque" }
            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma target 4.5
            #include "UnityCG.cginc"
            #include "Lighting.cginc"

            // matches the CPU struct Particle { float3 Position; int ID; }
            struct Particle
            {
                float3 x;
                int ID;
            };

            struct a2v
            {
                float4 vertex : POSITION;
                float3 normal : NORMAL;
            };

            struct v2f
            {
                float4 pos : SV_POSITION;
                float4 uv : TEXCOORD0;
                float3 normal : TEXCOORD1;
            };

            float _Size;
            fixed4 _Color;
            int _Aniso;

            StructuredBuffer<Particle> _ParticleBuffer;
            StructuredBuffer<float4x4> _CovarianceBuffer;

            v2f vert(a2v v, uint id : SV_InstanceID)
            {
                v2f o;
                float3x3 covMatrix = _Aniso > 0 ? (float3x3)_CovarianceBuffer[id] : float3x3(1,0,0,0,1,0,0,0,1);
                float3 anisoPos = mul(covMatrix, v.vertex.xyz);
                float3 worldPosition = (_ParticleBuffer[id].x * 0.1) + anisoPos * _Size;
                o.pos = mul(UNITY_MATRIX_VP, float4(worldPosition, 1.0));
                o.normal = normalize(v.normal);
                o.uv = float4(_ParticleBuffer[id].x, _ParticleBuffer[id].ID);
                return o;
            }

            static const fixed4 colors[8] = {
                fixed4(1, 0, 0, 1),
                fixed4(1, 0.5, 0, 1),
                fixed4(1, 1, 0, 1),
                fixed4(0.5, 1, 0, 1),
                fixed4(0, 1, 0, 1),
                fixed4(0, 1, 0.5, 1),
                fixed4(0, 1, 1, 1),
                fixed4(0, 0, 1, 1),
            };

            fixed4 frag(v2f i) : SV_Target
            {
                float3 N = normalize(i.normal);
                float3 L = normalize(_WorldSpaceLightPos0.xyz);
                float NoL = max(0, dot(N, L));
                float3 amb = ShadeSH9(float4(N, 1));
                int id = round(i.uv.w);
                fixed4 color = id > -0.5 ? colors[((uint)id) & 7] : _Color;
                return fixed4(color.rgb * (NoL.xxx * _LightColor0.rgb + amb), 1);
            }
            ENDCG
        }
    }
}
