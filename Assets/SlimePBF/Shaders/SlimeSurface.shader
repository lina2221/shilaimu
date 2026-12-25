Shader "SlimePBF/SurfaceJelly"
{
    Properties
    {
        _Color ("Color", Color) = (0.16, 0.78, 0.86, 0.86)
        _Glossiness ("Specular Power", Range(8, 128)) = 48
        _FresnelPower ("Fresnel Power", Range(1, 6)) = 2.2
        _Alpha ("Alpha", Range(0.2, 1)) = 0.85
        _RimColor ("Rim Color", Color) = (0.55, 0.95, 1.0, 1.0)
    }
    SubShader
    {
        Tags { "Queue"="Transparent" "RenderType"="Transparent" "IgnoreProjector"="True" }
        Blend SrcAlpha OneMinusSrcAlpha
        ZWrite On
        Cull Back

        Pass
        {
        CGPROGRAM
        #pragma vertex vert
        #pragma fragment frag
        #include "UnityCG.cginc"
        #include "Lighting.cginc"

        fixed4 _Color;
        fixed4 _RimColor;
        float _Glossiness;
        float _FresnelPower;
        float _Alpha;

        struct appdata
        {
            float4 vertex : POSITION;
            float3 normal : NORMAL;
        };

        struct v2f
        {
            float4 pos : SV_POSITION;
            float3 worldPos : TEXCOORD0;
            float3 worldNormal : TEXCOORD1;
        };

        v2f vert(appdata v)
        {
            v2f o;
            o.pos = UnityObjectToClipPos(v.vertex);
            o.worldPos = mul(unity_ObjectToWorld, v.vertex).xyz;
            o.worldNormal = UnityObjectToWorldNormal(v.normal);
            return o;
        }

        fixed4 frag(v2f i) : SV_Target
        {
            float3 N = normalize(i.worldNormal);
            float3 L = normalize(_WorldSpaceLightPos0.xyz);
            float3 V = normalize(_WorldSpaceCameraPos - i.worldPos);
            float3 H = normalize(V + L);

            float NoL = max(0, dot(N, L));
            float NoH = max(0, dot(N, H));
            float NoV = saturate(dot(N, V));

            float diff = NoL * 0.75 + 0.25;
            float spec = pow(NoH, _Glossiness) * 0.9;
            float fresnel = pow(1 - NoV, _FresnelPower);

            float3 col = _Color.rgb * diff * _LightColor0.rgb;
            col += spec;
            col = lerp(col, _RimColor.rgb, fresnel * 0.55);
            float alpha = saturate(_Alpha + fresnel * 0.15);
            return fixed4(col, alpha);
        }
        ENDCG
        }
    }
}
