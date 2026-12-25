Shader "SlimePBF/Bubbles"
{
    Properties
    {
        _Color ("Color", Color) = (1, 1, 1, 1)
        _Size ("Size", float) = 0.035
    }
    SubShader
    {
        Pass
        {
            Tags { "Queue"="Transparent" "IgnoreProjector"="True" "RenderType"="Transparent" }
            ZWrite Off
            ZTest On
            Blend SrcAlpha OneMinusSrcAlpha

            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma target 4.5
            #include "UnityCG.cginc"
            #include "Lighting.cginc"

            // matches the CPU struct Bubble
            struct Bubble
            {
                float3 Pos;
                float Radius;
                float3 Vel;
                float LifeTime;
            };

            struct a2v
            {
                float4 vertex : POSITION;
                float3 normal : NORMAL;
            };

            struct v2f
            {
                float4 pos : SV_POSITION;
                float3 worldPos : TEXCOORD0;
                float3 normal : TEXCOORD1;
            };

            float _Size;
            fixed4 _Color;

            StructuredBuffer<Bubble> _BubblesBuffer;

            v2f vert(a2v v, uint id : SV_InstanceID)
            {
                v2f o;
                Bubble b = _BubblesBuffer[id];
                float3 worldPosition = (b.Pos * 0.1) + (v.vertex.xyz - float3(0, 0.2, 0)) * (_Size * b.Radius);
                o.worldPos = worldPosition;
                o.pos = mul(UNITY_MATRIX_VP, float4(worldPosition, 1.0));
                o.normal = normalize(v.normal);
                return o;
            }

            fixed4 frag(v2f i) : SV_Target
            {
                float3 L = normalize(_WorldSpaceLightPos0.xyz);
                float3 V = normalize(_WorldSpaceCameraPos - i.worldPos);
                float3 N = normalize(i.normal);
                float NoL = max(0, dot(N, L));
                float NoH = max(0, dot(N, normalize(V + L)));
                float NoV = dot(N, V);
                float specular = pow(NoH, 100);
                float fresnell = (1 - NoV) * (1 - NoV);
                float3 sh = ShadeSH9(float4(N, 1));
                return fixed4(_Color.rgb + specular, min(1, fresnell + specular));
            }
            ENDCG
        }
    }
}
