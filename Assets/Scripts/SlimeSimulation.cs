using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// 史莱姆软体模拟（对应知乎专栏 p/465256130 讲解的物理公式）
///
/// 每个公式对应的讲解：
///  ① Verlet 位置预测 ......... v = (p_curr - p_prev)/dt，p_pred = p + v*dt + g*dt^2
///  ② 胡克定律弹簧 ............. F = -k(|d| - L0)，用 PBD 位移形式实现（更稳定）
///  ③ SPH 核函数 + 密度约束 .... rho = Σ m*W(r,h)，C = rho/rho0 - 1（不可压缩）
///  ④ 类球形约束（形状匹配）.... 把每个粒子拉回"球心 + 初始偏移"，实现类球形
///  ⑤ 黏性 ..................... 邻居速度加权平均，向邻居看齐
///  地面碰撞 ................... 位置约束 C >= 0（不许穿地）
///
/// 粒子 = 二十面体细分球面的顶点；弹簧 = 球面上的边；Mesh = 这些顶点连成的三角面。
/// </summary>
[RequireComponent(typeof(MeshFilter), typeof(MeshRenderer))]
public class SlimeSimulation : MonoBehaviour
{
    [Header("形状")]
    public float radius = 1.0f;
    [Range(0, 3)] public int subdivisions = 2;   // 2=162 个粒子，3=642 个

    [Header("物理参数")]
    public float gravity = -9.81f;
    [Range(0f, 1f)] public float damping = 0.992f;      // 速度阻尼(惯性打折)
    [Range(0f, 1f)] public float springStiffness = 0.9f; // 胡克弹簧刚度(0..1 每步投影比例)
    [Range(0f, 1f)] public float shapeStiffness = 0.28f; // 类球形回弹强度
    [Range(0f, 1f)] public float viscosity = 0.06f;      // 黏性(邻居速度平均)
    [Range(0f, 1f)] public float densityStiffness = 0.12f;// SPH 密度(不可压缩)强度
    public float groundY = 0f;
    [Range(0f, 1f)] public float bounce = 0.25f;         // 落地反弹
    [Range(0f, 1f)] public float friction = 0.18f;       // 地面摩擦
    public bool autoJiggle = true;                        // 初始晃动一下

    [Header("求解器")]
    public int iterations = 4;
    public float fixedDt = 1f / 60f;

    // ---- 粒子数据 ----
    private Vector3[] pos;      // 当前位置（世界坐标）
    private Vector3[] prevPos;  // 上一帧位置（隐式速度）
    private Vector3[] vel;      // 速度
    private Vector3[] restPos;  // 初始球面相对质心的位置（目标形状）
    private Vector3[] deltaP;   // 密度约束位移
    private float[] lambda;     // PBF 乘子
    private float[] density;    // 密度

    // ---- 拓扑 ----
    private List<int> edgeA = new List<int>();
    private List<int> edgeB = new List<int>();
    private float[] edgeRest;
    private int[] triangles;
    private List<Vector3> neighborList; // 备用

    // ---- SPH ----
    private float h;          // 光滑长度（邻居半径）
    private float rho0;       // 静息密度
    private float particleMass = 1f;

    // ---- 移动控制（由 SlimeController 驱动）----
    [Header("移动")]
    public float moveForce = 26f;        // 水平推力（加速度）
    public float maxMoveSpeed = 6f;      // 水平速度上限
    private Vector3 moveDir = Vector3.zero; // 目标水平方向（世界坐标，已归一化）

    [Header("表面重构")]
    [Tooltip("开=显示由粒子重建出的连续表面；关=隐藏表面，直接显示一个个 SPH 粒子")]
    public bool surfaceReconstruction = true;
    [Tooltip("关闭表面重构时，粒子小球的直径")]
    public float particleSize = 0.13f;

    // ---- 渲染 ----
    private Mesh mesh;
    private Vector3[] meshVerts;
    private MeshRenderer slimeRenderer;
    private Mesh particleMesh;        // 用来画粒子的内置小球
    private Material particleMat;
    private Matrix4x4[] particleMatrices;

    void Awake()
    {
        BuildIcosphere();
        InitParticles();
        BuildMesh();
        SetupMaterial();
        InitParticleDisplay();
        if (autoJiggle) Jiggle();
    }

    // 初始化"关表面重构时用来画粒子"的资源（内置小球 + 实例化材质）
    private void InitParticleDisplay()
    {
        slimeRenderer = GetComponent<MeshRenderer>();

        // 内置球体 mesh；不同 Unity 版本资源名会变，取不到就退化用 CreatePrimitive 兜底
        particleMesh = Resources.GetBuiltinResource<Mesh>("Sphere.fbx");
        if (particleMesh == null)
        {
            var tmp = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            particleMesh = tmp.GetComponent<MeshFilter>().sharedMesh;
            DestroyImmediate(tmp);
        }

        Shader sh = Shader.Find("Universal Render Pipeline/Lit");
        if (sh == null) sh = Shader.Find("Standard");
        particleMat = new Material(sh);
        particleMat.name = "SlimeParticle";
        Color c = new Color(0.35f, 0.95f, 0.55f, 1f);
        if (particleMat.HasProperty("_BaseColor")) particleMat.SetColor("_BaseColor", c);
        particleMat.color = c;
        particleMat.enableInstancing = true;
        particleMatrices = new Matrix4x4[pos.Length];
    }

    // ---------- 1. 生成二十面体细分球 ----------
    private void BuildIcosphere()
    {
        float t = (1f + Mathf.Sqrt(5f)) / 2f;
        var v = new List<Vector3> {
            new Vector3(-1, t, 0), new Vector3(1, t, 0), new Vector3(-1, -t, 0), new Vector3(1, -t, 0),
            new Vector3(0, -1, t), new Vector3(0, 1, t), new Vector3(0, -1, -t), new Vector3(0, 1, -t),
            new Vector3(t, 0, -1), new Vector3(t, 0, 1), new Vector3(-t, 0, -1), new Vector3(-t, 0, 1)
        };
        for (int i = 0; i < v.Count; i++) v[i] = v[i].normalized * radius;

        var tri = new List<int> {
            0,11,5, 0,5,1, 0,1,7, 0,7,10, 0,10,11,
            1,5,9, 5,11,4, 11,10,2, 10,7,6, 7,1,8,
            3,9,4, 3,4,2, 3,2,6, 3,6,8, 3,8,9,
            4,9,5, 2,4,11, 6,2,10, 8,6,7, 9,8,1
        };

        for (int s = 0; s < subdivisions; s++)
        {
            var midCache = new Dictionary<long, int>();
            var nt = new List<int>(tri.Count * 4);
            for (int i = 0; i < tri.Count; i += 3)
            {
                int a = tri[i], b = tri[i + 1], c = tri[i + 2];
                int ab = Mid(a, b, v, midCache), bc = Mid(b, c, v, midCache), ca = Mid(c, a, v, midCache);
                nt.Add(a); nt.Add(ab); nt.Add(ca);
                nt.Add(b); nt.Add(bc); nt.Add(ab);
                nt.Add(c); nt.Add(ca); nt.Add(bc);
                nt.Add(ab); nt.Add(bc); nt.Add(ca);
            }
            tri = nt;
        }

        // 顶点 -> 粒子
        int n = v.Count;
        restPos = new Vector3[n];
        for (int i = 0; i < n; i++) restPos[i] = v[i];

        // 三角形
        triangles = tri.ToArray();

        // 提取唯一的边（弹簧）
        var edgeSet = new Dictionary<long, bool>();
        for (int i = 0; i < tri.Count; i += 3)
        {
            AddEdge(tri[i], tri[i + 1], edgeSet);
            AddEdge(tri[i + 1], tri[i + 2], edgeSet);
            AddEdge(tri[i + 2], tri[i], edgeSet);
        }
        edgeRest = new float[edgeA.Count];
        for (int e = 0; e < edgeA.Count; e++)
            edgeRest[e] = Vector3.Distance(restPos[edgeA[e]], restPos[edgeB[e]]);

        // SPH 光滑长度 h = 平均边长 * 1.8
        float avgEdge = 0f;
        for (int e = 0; e < edgeRest.Length; e++) avgEdge += edgeRest[e];
        avgEdge /= Mathf.Max(1, edgeRest.Length);
        h = avgEdge * 1.8f;
    }

    private int Mid(int a, int b, List<Vector3> v, Dictionary<long, int> cache)
    {
        long key = ((long)Mathf.Min(a, b) << 32) | (uint)Mathf.Max(a, b);
        int idx;
        if (cache.TryGetValue(key, out idx)) return idx;
        v.Add((v[a] + v[b]).normalized * radius);
        idx = v.Count - 1;
        cache[key] = idx;
        return idx;
    }

    private void AddEdge(int a, int b, Dictionary<long, bool> set)
    {
        long key = ((long)Mathf.Min(a, b) << 32) | (uint)Mathf.Max(a, b);
        if (set.ContainsKey(key)) return;
        set[key] = true;
        edgeA.Add(a); edgeB.Add(b);
    }

    // ---------- 2. 初始化粒子 ----------
    private void InitParticles()
    {
        int n = restPos.Length;
        pos = new Vector3[n];
        prevPos = new Vector3[n];
        vel = new Vector3[n];
        deltaP = new Vector3[n];
        lambda = new float[n];
        density = new float[n];

        Vector3 center = transform.position;
        for (int i = 0; i < n; i++)
        {
            pos[i] = center + restPos[i];
            prevPos[i] = pos[i];
            vel[i] = Vector3.zero;
        }

        // 静息密度 rho0 = 初始球形的平均密度
        float sum = 0f;
        for (int i = 0; i < n; i++) sum += ComputeDensity(i);
        rho0 = sum / n;
    }

    // ---------- 3. 建 Mesh ----------
    private void BuildMesh()
    {
        mesh = new Mesh();
        mesh.name = "SlimeMesh";
        mesh.vertices = new Vector3[restPos.Length];
        mesh.triangles = triangles;
        mesh.RecalculateNormals();
        meshVerts = new Vector3[restPos.Length];
        GetComponent<MeshFilter>().sharedMesh = mesh;
        UpdateMesh();
    }

    private void SetupMaterial()
    {
        var mr = GetComponent<MeshRenderer>();
        Shader sh = Shader.Find("Universal Render Pipeline/Lit");
        if (sh == null) sh = Shader.Find("Standard");
        var mat = new Material(sh);
        mat.name = "SlimeJelly";
        Color c = new Color(0.32f, 0.92f, 0.48f, 0.78f);
        if (mat.HasProperty("_BaseColor")) mat.SetColor("_BaseColor", c);
        mat.color = c;
        // 半透明（兼容 Built-in / URP）
        if (mat.HasProperty("_Surface")) mat.SetFloat("_Surface", 1f);
        if (mat.HasProperty("_Mode")) mat.SetFloat("_Mode", 3f);
        if (mat.HasProperty("_SrcBlend")) mat.SetFloat("_SrcBlend", (float)UnityEngine.Rendering.BlendMode.SrcAlpha);
        if (mat.HasProperty("_DstBlend")) mat.SetFloat("_DstBlend", (float)UnityEngine.Rendering.BlendMode.OneMinusSrcAlpha);
        if (mat.HasProperty("_ZWrite")) mat.SetFloat("_ZWrite", 0f);
        if (mat.HasProperty("_Smoothness")) mat.SetFloat("_Smoothness", 0.85f);
        mat.renderQueue = 3000;
        mat.EnableKeyword("_ALPHABLEND_ON");
        mr.sharedMaterial = mat;
    }

    // ---------- 4. 每帧模拟 ----------
    void FixedUpdate()
    {
        Simulate(fixedDt);
        // 开着表面重构才需要把粒子同步到网格顶点；关掉时网格隐藏，无需更新
        if (surfaceReconstruction)
            UpdateMesh();
    }

    // 渲染：根据开关在"连续表面"和"SPH 粒子"之间切换
    void LateUpdate()
    {
        if (slimeRenderer != null)
            slimeRenderer.enabled = surfaceReconstruction;

        if (surfaceReconstruction || particleMatrices == null || particleMesh == null)
            return;

        // 关闭表面重构：把每个粒子画成一个小球（GPU 实例化，162 个一次画完）
        for (int i = 0; i < pos.Length; i++)
        {
            particleMatrices[i] = Matrix4x4.TRS(
                pos[i],
                Quaternion.identity,
                Vector3.one * particleSize); // 内置 Sphere.fbx 直径为 1，缩放即直径
        }
        Graphics.DrawMeshInstanced(particleMesh, 0, particleMat, particleMatrices, pos.Length);
    }

    private void Simulate(float dt)
    {
        int n = pos.Length;

        // ① 预测：v = v*damping + g*dt + 移动力; p_pred = p + v*dt
        // 移动力均匀施加到每个粒子 -> 整个软体一起加速（方向已由相机/WSAD 算好）
        for (int i = 0; i < n; i++)
        {
            vel[i] *= damping;
            vel[i].y += gravity * dt;

            if (moveDir.sqrMagnitude > 0f)
            {
                vel[i] += moveDir * moveForce * dt;
                // 只限制水平速度，垂直方向交给重力/碰撞
                Vector3 h = new Vector3(vel[i].x, 0f, vel[i].z);
                if (h.magnitude > maxMoveSpeed)
                {
                    h = h.normalized * maxMoveSpeed;
                    vel[i].x = h.x;
                    vel[i].z = h.z;
                }
            }

            prevPos[i] = pos[i];
            pos[i] += vel[i] * dt;
        }

        // ② 约束迭代（牛顿法/投影：反复把违反规则的位置掰回来）
        for (int it = 0; it < iterations; it++)
        {
            ApplySpring();     // 胡克定律：相邻粒子距离
            ApplyShape();      // 类球形：拉回球形
            ApplyDensity(dt);  // SPH：不可压缩，防塌陷
            ApplyGround();     // 不许穿地
        }

        // ③ 由位置反推速度：v = (p - p_prev)/dt
        for (int i = 0; i < n; i++)
            vel[i] = (pos[i] - prevPos[i]) / dt;

        // ⑤ 黏性：邻居速度向平均看齐
        ApplyViscosity();
    }

    // ②-a 胡克定律弹簧：F = -k(|d| - L0)，用 PBD 位移形式实现
    private void ApplySpring()
    {
        for (int e = 0; e < edgeA.Count; e++)
        {
            int i = edgeA[e], j = edgeB[e];
            Vector3 d = pos[j] - pos[i];
            float len = d.magnitude;
            if (len < 1e-6f) continue;
            Vector3 dir = d / len;
            float C = len - edgeRest[e];                 // 违反量（伸长/压缩）
            Vector3 corr = dir * (C * springStiffness * 0.5f);
            pos[i] += corr;
            pos[j] -= corr;
        }
    }

    // ②-b 类球形约束（形状匹配）：每个粒子 -> 球心 + 初始偏移
    private void ApplyShape()
    {
        Vector3 c = Vector3.zero;
        for (int i = 0; i < pos.Length; i++) c += pos[i];
        c /= pos.Length;
        for (int i = 0; i < pos.Length; i++)
        {
            Vector3 target = c + restPos[i];
            pos[i] += (target - pos[i]) * shapeStiffness;
        }
    }

    // ②-c SPH 密度约束（PBF）：rho = Σ m W(r,h)，C = rho/rho0 - 1
    // lambda = -C / (Σ|∇C|² + ε)  —— 必须带分母，否则量级爆炸
    private void ApplyDensity(float dt)
    {
        if (densityStiffness <= 0f) return;
        int n = pos.Length;
        float eps = 100f; // 松弛因子，避免除以接近 0 的分母

        // 1) 对每个粒子算密度和 lambda
        for (int i = 0; i < n; i++)
        {
            float rho = ComputeDensity(i);
            density[i] = rho;
            float C = rho / rho0 - 1f;
            if (C < 0f) C = 0f;                       // 只排斥"太挤"，不管"太稀"

            // sumGrad2 = Σ_k |∇_{p_k} C_i|²
            float sumGrad2 = 0f;
            for (int k = 0; k < n; k++)
            {
                if (k == i) continue;
                Vector3 rik = pos[i] - pos[k];
                float r = rik.magnitude;
                if (r >= h || r < 1e-5f) continue;
                Vector3 g = SpikyGradUnit(rik / r, r, h) / rho0;
                sumGrad2 += g.sqrMagnitude;
            }
            // 加上自己那一项（∇_{p_i} C_i = -Σ_k ∇W）
            lambda[i] = -C / (sumGrad2 + eps);
        }

        // 2) 用 lambda 算位移 Δp_i = (1/rho0) Σ_j (λ_i+λ_j) ∇W
        float maxStep = edgeRest.Length > 0 ? edgeRest[0] * 0.5f : 0.05f;
        for (int i = 0; i < n; i++)
        {
            Vector3 dp = Vector3.zero;
            for (int j = 0; j < n; j++)
            {
                if (i == j) continue;
                Vector3 rij = pos[i] - pos[j];
                float r = rij.magnitude;
                if (r >= h || r < 1e-5f) continue;
                Vector3 grad = SpikyGradUnit(rij / r, r, h) / rho0;
                dp += (lambda[i] + lambda[j]) * grad * particleMass;
            }
            // 限制单步位移，防止数值爆炸
            if (dp.magnitude > maxStep) dp = dp.normalized * maxStep;
            deltaP[i] = dp * densityStiffness;
        }
        for (int i = 0; i < n; i++) pos[i] += deltaP[i];
    }

    private float ComputeDensity(int i)
    {
        float rho = 0f;
        for (int j = 0; j < pos.Length; j++)
        {
            float r = Vector3.Distance(pos[i], pos[j]);
            if (r < h) rho += particleMass * SpikyW(r, h);
        }
        return rho;
    }

    // spiky 核：W = 15/(π h^6) (h-r)^3；梯度 dW/dr = -45/(π h^6)(h-r)^2
    private float SpikyW(float r, float h)
    {
        float x = h - r;
        float h6 = h * h * h * h * h * h;
        return 15f / (Mathf.PI * h6) * x * x * x;
    }

    private Vector3 SpikyGradUnit(Vector3 dir, float r, float h)
    {
        float x = h - r;
        float h6 = h * h * h * h * h * h;
        return -45f / (Mathf.PI * h6) * x * x * dir;
    }

    // 地面约束：C >= 0（y 不能小于 groundY）
    private void ApplyGround()
    {
        for (int i = 0; i < pos.Length; i++)
        {
            if (pos[i].y < groundY)
            {
                pos[i].y = groundY;
                // 摩擦：水平方向上一帧位置靠近当前位置 -> 速度减小
                prevPos[i].x += (pos[i].x - prevPos[i].x) * friction;
                prevPos[i].z += (pos[i].z - prevPos[i].z) * friction;
                // 反弹：把"上一帧位置"抬到当前位置上方，制造向上的速度
                if (prevPos[i].y < pos[i].y)
                    prevPos[i].y = pos[i].y + (pos[i].y - prevPos[i].y) * bounce;
            }
        }
    }

    // ⑤ 黏性：v_i' = (1-k)v_i + k * 邻居平均速度
    private void ApplyViscosity()
    {
        if (viscosity <= 0f) return;
        var tmp = new Vector3[vel.Length];
        for (int i = 0; i < vel.Length; i++) tmp[i] = vel[i];
        for (int e = 0; e < edgeA.Count; e++)
        {
            int i = edgeA[e], j = edgeB[e];
            Vector3 dv = (tmp[j] - tmp[i]) * viscosity;
            vel[i] += dv;
            vel[j] -= dv;
        }
    }

    // ---------- 5. 同步 Mesh ----------
    private void UpdateMesh()
    {
        if (mesh == null) return;
        for (int i = 0; i < pos.Length; i++)
            meshVerts[i] = transform.InverseTransformPoint(pos[i]);
        mesh.vertices = meshVerts;
        mesh.RecalculateNormals();
        mesh.RecalculateBounds();
    }

    // 初始扰动：上半部分给一点速度，掉下来时晃一下
    public void Jiggle()
    {
        for (int i = 0; i < vel.Length; i++)
        {
            float w = Mathf.Clamp01(restPos[i].y / radius + 0.5f);
            vel[i] += new Vector3(
                Mathf.PerlinNoise(i * 0.37f, 0f) - 0.5f,
                0f,
                Mathf.PerlinNoise(0f, i * 0.41f) - 0.5f) * 1.5f * w;
        }
    }

    // 粒子质心（软体真实位置），供相机跟随使用
    public Vector3 CenterOfMass
    {
        get
        {
            if (pos == null || pos.Length == 0) return transform.position;
            Vector3 c = Vector3.zero;
            for (int i = 0; i < pos.Length; i++) c += pos[i];
            return c / pos.Length;
        }
    }

    // 由 SlimeController 每帧调用：设置目标水平移动方向（世界坐标）
    public void SetMoveInput(Vector3 worldDir)
    {
        moveDir = worldDir;
        if (moveDir.sqrMagnitude > 1f) moveDir.Normalize();
    }

    // 点击/按键时戳一下（可外部调用）
    public void Poke(Vector3 worldPoint, float strength = 3f)
    {
        for (int i = 0; i < pos.Length; i++)
        {
            Vector3 dir = pos[i] - worldPoint;
            float dist = dir.magnitude;
            if (dist < radius * 1.5f && dist > 1e-4f)
                vel[i] += dir.normalized * strength * (1f - dist / (radius * 1.5f));
        }
    }

    void OnDrawGizmosSelected()
    {
        Gizmos.color = Color.green;
        Vector3 c = Vector3.zero;
        if (pos != null)
        {
            for (int i = 0; i < pos.Length; i++) c += pos[i];
            c /= pos.Length;
            Gizmos.DrawWireSphere(c, radius);
        }
    }
}
