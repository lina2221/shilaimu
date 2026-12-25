using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// 史莱姆软体模拟 v2（实心粒子 + 截断势阱力 + 连通簇 + 动态表面重构）
///
/// 分层结构：
///  ① 数据层：外壳二十面体细分球 + 球内实心晶格撒点；空间哈希网格把邻居搜索降到 O(n·k)
///  ② 力学层：截断势阱力（PBD 位移形式）
///        r < r_eq        : 推力  -kRepel * (r_eq - r)，阻止靠近/重叠
///        r_eq <= r < r_cut: 引力  attractA * sin(pi*(r-r_eq)/(r_cut-r_eq))，先变大后变小
///        r >= r_cut      : 0，直接跳过（等价于截断远处引力）
///  ③ 拓扑层：键的断键/愈合（滞回 r_heal < r_break）+ 并查集连通簇 + 按簇球形约束
///  ④ 渲染层：动态表面粒子判定 + 按连通簇重建多个 Mesh；surfaceReconstruction 开关切换「连续表面 / 全部粒子球」
///
/// 保留：Verlet 预测、黏性、地面碰撞、WASD 移动力、CenterOfMass / Poke / Jiggle。
/// 注：暂不显式加表面张力系数 γ，表面收缩由势阱力引力段隐含提供。
/// </summary>
[RequireComponent(typeof(MeshFilter), typeof(MeshRenderer))]
public class SlimeSimulation : MonoBehaviour
{
    // ===== ① 形状 / 数据层 =====
    [Header("形状")]
    public float radius = 1.0f;
    [Range(0, 3)] public int subdivisions = 2;          // 外壳 2=162 顶点
    public bool solid = true;                            // 是否实心（球内撒点）
    [Range(0.12f, 0.5f)] public float particleSpacing = 0.26f; // 内部晶格间距

    // ===== ② 力学层：截断势阱力 =====
    [Header("势阱力（分子间作用力简化版）")]
    [Range(0.05f, 1f)] public float rEq = 0.26f;        // 平衡间距（引力/推力分界）
    [Range(0.2f, 1.5f)] public float rCut = 0.52f;      // 作用半径（超过则无引力）
    [Range(0f, 1f)] public float kRepel = 0.30f;        // 近距离排斥强度
    [Range(0f, 0.5f)] public float attractA = 0.30f;    // 引力峰强度（配合密度约束维持团状）
    [Range(0.001f, 0.2f)] public float maxStep = 0.04f; // 单步位移上限（防爆炸）

    // ===== ②b PBF 密度约束（体积守恒，防坍缩）=====
    [Header("PBF 密度约束（维持体积/防坍缩）")]
    [Tooltip("开启后每轮迭代按 SPH 密度把过密的粒子推开，粒子不再挤成一团")]
    public bool enableDensity = true;
    [Range(0.2f, 1.5f)] public float densityH = 0.52f;       // 光滑长度
    [Range(0.5f, 3f)] public float densityScale = 1.4f;      // 目标密度 = 初始静态密度 × 此系数
    [Range(0f, 2f)] public float densityStiff = 1.0f;        // 密度约束强度
    [Range(0f, 0.02f)] public float sCorrK = 0.002f;         // 抗拉伸项（表面张力/抗聚集）

    // ===== ③ 拓扑层：断键 / 愈合 + 无外力圆化 =====
    [Header("断键与相融（滞回）")]
    public bool enableBreak = true;
    [Range(0.1f, 2f)] public float rBreak = 0.56f;      // 超过此距离断键
    [Range(0.05f, 1.5f)] public float rHeal = 0.36f;    // 近于此距离重新连键（必须 < rBreak）

    [Header("按簇球形松弛（仅无外力时缓慢圆化）")]
    [Tooltip("只有当相连粒子团不受任何外力（含重力、地面、移动、戳动）时才生效，把该簇缓慢拉回球形；受力时自动归零，不抵抗形变")]
    [Range(0f, 0.05f)] public float shapeStiffness = 0.008f; // 很弱的圆化松弛，每帧只施加一次
    [Tooltip("判定『静止』的速度阈值：任一粒子超过此速度即认为仍在运动，不圆化")]
    public float shapeRestSpeed = 0.05f;

    // ===== 基础物理 =====
    [Header("物理参数")]
    public float gravity = -12f;
    [Range(0f, 1f)] public float damping = 0.985f;
    [Range(0f, 1f)] public float viscosity = 0.08f;     // 黏性（沿键速度平均）
    public float groundY = 0f;
    [Range(0f, 1f)] public float bounce = 0.08f;
    [Range(0f, 1f)] public float friction = 0.18f;
    public bool autoJiggle = true;

    [Header("求解器")]
    public int iterations = 4;
    public float fixedDt = 1f / 60f;

    // ===== 移动控制 =====
    [Header("移动")]
    public float moveForce = 26f;
    public float maxMoveSpeed = 6f;
    private Vector3 moveDir = Vector3.zero;
    private float perturbCooldown = 0f; // Poke/Jiggle 后的短暂外力期，抑制圆化

    // ===== ④ 渲染层 =====
    [Header("表面重构")]
    [Tooltip("开=重建连续表面；关=隐藏表面，直接显示所有 SPH 粒子球")]
    public bool surfaceReconstruction = true;
    [Tooltip("关闭表面重构时，粒子小球的直径")]
    public float particleSize = 0.13f;
    [Range(0.1f, 0.9f)] public float surfaceThreshold = 0.42f; // 旧凸包：表面粒子判定阈值
    [Range(0.2f, 1.5f)] public float surfaceDetectRadius = 0.52f;

    [Header("表面重建方式（各向异性密度场 + Marching Cubes）")]
    [Tooltip("开=协方差/椭球 splat/模糊/Marching Cubes 平滑表面（推荐，不跳动、靠近自动融合、拉远自动分离）；关=旧的支撑函数凸包")]
    public bool useDensityFieldSurface = true;
    [Tooltip("密度场光滑长度：应约等于 2 倍粒子间距，决定表面平滑度")]
    [Range(0.3f, 1.0f)] public float surfaceH = 0.52f;
    [Tooltip("体素边长：越小越精细但越慢，0.18 对 333 粒子约 11 体素/直径，精度与帧率平衡")]
    [Range(0.06f, 0.3f)] public float surfaceCellSize = 0.18f;
    [Tooltip("等值面阈值：越小表面越鼓，越大越贴身；1.0 时半径≈粒子外壳半径")]
    [Range(0.2f, 4f)] public float surfaceIsoThreshold = 1.0f;
    [Tooltip("是否按邻域协方差把粒子拉成各向异性椭球再 splat")]
    public bool surfaceAnisotropic = true;
    [Tooltip("密度网格模糊次数，抹平颗粒凸起")]
    [Range(0, 2)] public int surfaceBlurPasses = 1;

    // ---- 粒子数据 ----
    private Vector3[] pos;      // 当前位置（世界坐标）
    private Vector3[] prevPos;  // 上一帧位置（隐式速度）
    private Vector3[] vel;      // 速度
    private Vector3[] restPos;  // 初始相对球心偏移（目标形状）
    private int particleCount;

    // ---- 势阱力累积缓冲 ----
    private Vector3[] forceAcc;
    private int[] forceCnt;

    // ---- PBF 密度约束缓冲 ----
    private float densityW0;      // 初始静态目标密度 rho0
    private float dh2;            // densityH^2
    private float poly6Coef;      // 315/(64*pi*h^9)
    private float spikyGradCoef;  // -45/(pi*h^6)
    private float wDq;            // W_poly6((0.25h)^2)
    private float[] rhoBuf;
    private Vector3[] gradBuf;
    private float[] sigmaBuf;
    private float[] lambdaBuf;
    private Vector3[] dpBuf;
    private const int SinTableSize = 256;
    private static readonly float[] AttractSinTable = BuildAttractSinTable();

    private static float[] BuildAttractSinTable()
    {
        var t = new float[SinTableSize + 1];
        for (int k = 0; k <= SinTableSize; k++)
            t[k] = Mathf.Sin(Mathf.PI * k / SinTableSize);
        return t;
    }

    // ---- 按簇约束缓冲（长度 = particleCount，足够容纳任意簇数）----
    private Vector3[] avgRestBuf;
    private Vector3[] centerBuf;
    private int[] sizeBuf;
    private int[] rootToCluster;   // 并查集根 -> 簇号（避免每帧 new）

    // ---- 黏性缓冲（复用，避免每帧 new）----
    private Vector3[] velSumBuf;
    private int[] velCntBuf;

    // ---- 空间哈希 ----
    private readonly Dictionary<long, List<int>> grid = new Dictionary<long, List<int>>();
    private readonly List<List<int>> bucketPool = new List<List<int>>();
    private float cellSize;

    // ---- 拓扑：键 + 连通簇 ----
    private readonly HashSet<long> bonds = new HashSet<long>();
    private int[] clusterId;
    private int[] ufParent;
    private int[] ufRank;
    private Vector3[] clusterCenter;
    private int[] clusterSize;
    private int clusterCount;
    private readonly List<int> pairI = new List<int>();
    private readonly List<int> pairJ = new List<int>();
    private readonly List<float> pairR = new List<float>();

    // ---- 表面判定 ----
    private bool[] isSurface;
    private Vector3[] surfDirSum;
    private int[] surfCount;

    // ---- 渲染 ----
    private MeshRenderer slimeRenderer;
    private Mesh particleMesh;
    private Material particleMat;
    private Material surfaceMat;
    private Matrix4x4[] particleMatrices;
    private Vector3[] hullDirs;    // 支撑函数凸包用的固定方向（单位球顶点）
    private int[] hullTris;        // 对应三角面
    private Vector3[] hullVerts;
    private readonly List<Mesh> clusterMeshes = new List<Mesh>();
    private SlimeSurfaceReconstructor densitySurface; // 密度场 + Marching Cubes 表面重建器

    void Awake()
    {
        BuildParticles();
        InitSimArrays();
        SetupMaterials();
        InitParticleDisplay();
        densitySurface = new SlimeSurfaceReconstructor();
        RebuildGrid();
        CollectPairs();
        UpdateBondsAndClusters();
        if (!useDensityFieldSurface) DetectSurface(); // 密度场模式不需要表面粒子判定
        if (autoJiggle) Jiggle();
    }

    // ---------- ① 生成外壳 + 实心内部粒子 ----------
    private void BuildParticles()
    {
        Vector3[] shellLocal;
        BuildIcosphereGeometry(subdivisions, out shellLocal, out hullTris);

        var allRest = new List<Vector3>();

        // 外壳：缩放到 radius
        for (int i = 0; i < shellLocal.Length; i++)
            allRest.Add(shellLocal[i] * radius);

        // 内部：立方晶格撒点，只保留球内且离外壳不太近的点
        if (solid)
        {
            float sp = particleSpacing;
            float innerR = radius - sp * 0.45f;
            int g = Mathf.CeilToInt(innerR / sp);
            for (int ix = -g; ix <= g; ix++)
            for (int iy = -g; iy <= g; iy++)
            for (int iz = -g; iz <= g; iz++)
            {
                Vector3 p = new Vector3(ix * sp, iy * sp, iz * sp);
                if (p.magnitude > innerR) continue;
                // 与外壳粒子保持最小间距，避免重叠
                bool tooClose = false;
                for (int s = 0; s < shellLocal.Length; s++)
                {
                    Vector3 spPos = shellLocal[s] * radius;
                    if ((p - spPos).sqrMagnitude < sp * sp * 0.36f) { tooClose = true; break; }
                }
                if (tooClose) continue;
                allRest.Add(p);
            }
        }

        particleCount = allRest.Count;
        restPos = allRest.ToArray();

        // 支撑函数凸包模板：直接用单位 icosphere 顶点方向
        hullDirs = shellLocal;
        hullVerts = new Vector3[hullDirs.Length];
        cellSize = Mathf.Max(rEq, rCut, densityH);
        // 预计算 SPH 核系数（Poly6 密度核、Spiky 梯度核）
        dh2 = densityH * densityH;
        poly6Coef = 315f / (64f * Mathf.PI * Mathf.Pow(densityH, 9f));
        spikyGradCoef = -45f / (Mathf.PI * Mathf.Pow(densityH, 6f));
        wDq = WPoly6(0.25f * densityH * 0.25f * densityH);
    }

    // Poly6 密度核 W(r^2)
    private float WPoly6(float r2)
    {
        if (r2 >= dh2) return 0f;
        float v = dh2 - r2;
        return v * v * v * poly6Coef;
    }

    // Spiky 梯度核标量系数 dW/dr（负值，指向 r 减小方向）
    private float SpikyGrad(float r)
    {
        if (r >= densityH || r < 1e-6f) return 0f;
        float v = densityH - r;
        return spikyGradCoef * v * v;
    }

    // 生成单位 icosphere 的顶点与三角形（可被外壳和凸包模板复用）
    private static void BuildIcosphereGeometry(int subdiv, out Vector3[] verts, out int[] tris)
    {
        float t = (1f + Mathf.Sqrt(5f)) / 2f;
        var v = new List<Vector3> {
            new Vector3(-1, t, 0), new Vector3(1, t, 0), new Vector3(-1, -t, 0), new Vector3(1, -t, 0),
            new Vector3(0, -1, t), new Vector3(0, 1, t), new Vector3(0, -1, -t), new Vector3(0, 1, -t),
            new Vector3(t, 0, -1), new Vector3(t, 0, 1), new Vector3(-t, 0, -1), new Vector3(-t, 0, 1)
        };
        for (int i = 0; i < v.Count; i++) v[i] = v[i].normalized;

        var tri = new List<int> {
            0,11,5, 0,5,1, 0,1,7, 0,7,10, 0,10,11,
            1,5,9, 5,11,4, 11,10,2, 10,7,6, 7,1,8,
            3,9,4, 3,4,2, 3,2,6, 3,6,8, 3,8,9,
            4,9,5, 2,4,11, 6,2,10, 8,6,7, 9,8,1
        };

        for (int s = 0; s < subdiv; s++)
        {
            var midCache = new Dictionary<long, int>();
            var nt = new List<int>(tri.Count * 4);
            for (int i = 0; i < tri.Count; i += 3)
            {
                int a = tri[i], b = tri[i + 1], c = tri[i + 2];
                int ab = MidUnit(a, b, v, midCache), bc = MidUnit(b, c, v, midCache), ca = MidUnit(c, a, v, midCache);
                nt.Add(a); nt.Add(ab); nt.Add(ca);
                nt.Add(b); nt.Add(bc); nt.Add(ab);
                nt.Add(c); nt.Add(ca); nt.Add(bc);
                nt.Add(ab); nt.Add(bc); nt.Add(ca);
            }
            tri = nt;
        }
        verts = v.ToArray();
        tris = tri.ToArray();
    }

    private static int MidUnit(int a, int b, List<Vector3> v, Dictionary<long, int> cache)
    {
        long key = ((long)Mathf.Min(a, b) << 32) | (uint)Mathf.Max(a, b);
        int idx;
        if (cache.TryGetValue(key, out idx)) return idx;
        v.Add((v[a] + v[b]).normalized);
        idx = v.Count - 1;
        cache[key] = idx;
        return idx;
    }

    private void InitSimArrays()
    {
        pos = new Vector3[particleCount];
        prevPos = new Vector3[particleCount];
        vel = new Vector3[particleCount];
        clusterId = new int[particleCount];
        ufParent = new int[particleCount];
        ufRank = new int[particleCount];
        isSurface = new bool[particleCount];
        surfDirSum = new Vector3[particleCount];
        surfCount = new int[particleCount];
        forceAcc = new Vector3[particleCount];
        forceCnt = new int[particleCount];
        rhoBuf = new float[particleCount];
        gradBuf = new Vector3[particleCount];
        sigmaBuf = new float[particleCount];
        lambdaBuf = new float[particleCount];
        dpBuf = new Vector3[particleCount];
        avgRestBuf = new Vector3[particleCount];
        centerBuf = new Vector3[particleCount];
        sizeBuf = new int[particleCount];
        rootToCluster = new int[particleCount];
        velSumBuf = new Vector3[particleCount];
        velCntBuf = new int[particleCount];
        clusterCenter = new Vector3[particleCount];
        clusterSize = new int[particleCount];
        particleMatrices = new Matrix4x4[particleCount];

        Vector3 center = transform.position;
        for (int i = 0; i < particleCount; i++)
        {
            pos[i] = center + restPos[i];
            prevPos[i] = pos[i];
            vel[i] = Vector3.zero;
        }

        // 标定目标密度 rho0：初始静止排布下每个粒子的平均 SPH 密度 × densityScale
        float sum = 0f;
        for (int i = 0; i < particleCount; i++)
        {
            float rho = 0f;
            for (int j = 0; j < particleCount; j++)
            {
                if (j == i) continue;
                rho += WPoly6((pos[i] - pos[j]).sqrMagnitude);
            }
            sum += rho;
        }
        densityW0 = (sum / Mathf.Max(1, particleCount)) * densityScale;
        if (densityW0 < 1e-5f) densityW0 = 1e-5f;
    }

    // ---------- ① 空间哈希 ----------
    private long CellKey(int cx, int cy, int cz)
    {
        return ((long)(cx + 32768) << 40) | ((long)(cy + 32768) << 20) | (uint)(cz + 32768);
    }

    private void RebuildGrid()
    {
        foreach (var kv in grid)
        {
            kv.Value.Clear();
            bucketPool.Add(kv.Value);
        }
        grid.Clear();
        float inv = 1f / cellSize;
        for (int i = 0; i < particleCount; i++)
        {
            int cx = Mathf.FloorToInt(pos[i].x * inv);
            int cy = Mathf.FloorToInt(pos[i].y * inv);
            int cz = Mathf.FloorToInt(pos[i].z * inv);
            long key = CellKey(cx, cy, cz);
            List<int> bucket;
            if (!grid.TryGetValue(key, out bucket))
            {
                bucket = bucketPool.Count > 0 ? bucketPool[bucketPool.Count - 1] : new List<int>();
                if (bucketPool.Count > 0) bucketPool.RemoveAt(bucketPool.Count - 1);
                grid[key] = bucket;
            }
            bucket.Add(i);
        }
    }

    private void CollectNeighbors(int i, float searchR, List<int> result)
    {
        result.Clear();
        float inv = 1f / cellSize;
        int cx = Mathf.FloorToInt(pos[i].x * inv);
        int cy = Mathf.FloorToInt(pos[i].y * inv);
        int cz = Mathf.FloorToInt(pos[i].z * inv);
        float r2 = searchR * searchR;
        for (int dx = -1; dx <= 1; dx++)
        for (int dy = -1; dy <= 1; dy++)
        for (int dz = -1; dz <= 1; dz++)
        {
            List<int> bucket;
            if (!grid.TryGetValue(CellKey(cx + dx, cy + dy, cz + dz), out bucket)) continue;
            for (int b = 0; b < bucket.Count; b++)
            {
                int j = bucket[b];
                if (j == i) continue;
                if ((pos[i] - pos[j]).sqrMagnitude < r2) result.Add(j);
            }
        }
    }

    // 收集 r < max(rCut, densityH) 的无序粒子对（i < j），供势阱力、断合与密度约束共用
    private void CollectPairs()
    {
        pairI.Clear(); pairJ.Clear(); pairR.Clear();
        float searchR = Mathf.Max(rCut, densityH);
        float r2 = searchR * searchR;
        float inv = 1f / cellSize;
        for (int i = 0; i < particleCount; i++)
        {
            int cx = Mathf.FloorToInt(pos[i].x * inv);
            int cy = Mathf.FloorToInt(pos[i].y * inv);
            int cz = Mathf.FloorToInt(pos[i].z * inv);
            for (int dx = -1; dx <= 1; dx++)
            for (int dy = -1; dy <= 1; dy++)
            for (int dz = -1; dz <= 1; dz++)
            {
                List<int> bucket;
                if (!grid.TryGetValue(CellKey(cx + dx, cy + dy, cz + dz), out bucket)) continue;
                for (int b = 0; b < bucket.Count; b++)
                {
                    int j = bucket[b];
                    if (j <= i) continue;
                    float d2 = (pos[i] - pos[j]).sqrMagnitude;
                    if (d2 < r2)
                    {
                        pairI.Add(i); pairJ.Add(j); pairR.Add(Mathf.Sqrt(d2));
                    }
                }
            }
        }
    }

    // ---------- ③ 断键 / 愈合 + 并查集连通簇 ----------
    private static long PairKey(int i, int j)
    {
        return ((long)Mathf.Min(i, j) << 32) | (uint)Mathf.Max(i, j);
    }

    private void UpdateBondsAndClusters()
    {
        if (enableBreak)
        {
            float rBreak2 = rBreak * rBreak;
            float rHeal2 = rHeal * rHeal;
            // 扫描 rCut 内的候选对：断键用实距，愈合也只发生在 rHeal(<rCut) 内
            for (int p = 0; p < pairI.Count; p++)
            {
                int i = pairI[p], j = pairJ[p];
                float d2 = pairR[p] * pairR[p];
                long key = PairKey(i, j);
                if (bonds.Contains(key))
                {
                    if (d2 > rBreak2) bonds.Remove(key);
                }
                else
                {
                    if (d2 < rHeal2) bonds.Add(key);
                }
            }
        }
        else
        {
            // 不启用断裂：所有候选对视为连着
            bonds.Clear();
            for (int p = 0; p < pairI.Count; p++) bonds.Add(PairKey(pairI[p], pairJ[p]));
        }

        // 并查集求连通分量
        for (int i = 0; i < particleCount; i++) { ufParent[i] = i; ufRank[i] = 0; }
        foreach (long key in bonds)
        {
            int i = (int)(key >> 32);
            int j = (int)(key & 0xFFFFFFFFL);
            Union(i, j);
        }
        for (int i = 0; i < particleCount; i++) rootToCluster[i] = -1;
        clusterCount = 0;
        for (int i = 0; i < particleCount; i++)
        {
            int r = Find(i);
            if (rootToCluster[r] < 0) rootToCluster[r] = clusterCount++;
            clusterId[i] = rootToCluster[r];
        }
        // 复用数组：只清零本帧实际用到的簇槽位
        for (int c = 0; c < clusterCount; c++) { clusterCenter[c] = Vector3.zero; clusterSize[c] = 0; }
        for (int i = 0; i < particleCount; i++)
        {
            int c = clusterId[i];
            clusterCenter[c] += pos[i];
            clusterSize[c]++;
        }
        for (int c = 0; c < clusterCount; c++)
            if (clusterSize[c] > 0) clusterCenter[c] /= clusterSize[c];
    }

    private int Find(int x)
    {
        while (ufParent[x] != x)
        {
            ufParent[x] = ufParent[ufParent[x]];
            x = ufParent[x];
        }
        return x;
    }

    private void Union(int a, int b)
    {
        int ra = Find(a), rb = Find(b);
        if (ra == rb) return;
        if (ufRank[ra] < ufRank[rb]) { int t = ra; ra = rb; rb = t; }
        ufParent[rb] = ra;
        if (ufRank[ra] == ufRank[rb]) ufRank[ra]++;
    }

    // ---------- ② 势阱力：截断的分子间作用力（PBD 位移形式） ----------
    // 先按邻居累积位移再取平均，避免多邻居逐对叠加导致数值爆炸
    private void ApplyPairForce()
    {
        float span = Mathf.Max(0.001f, rCut - rEq);
        for (int i = 0; i < particleCount; i++) { forceAcc[i] = Vector3.zero; forceCnt[i] = 0; }

        for (int p = 0; p < pairI.Count; p++)
        {
            int i = pairI[p], j = pairJ[p];
            Vector3 diff = pos[j] - pos[i];
            float r = diff.magnitude;
            if (r < 1e-5f || r >= rCut) continue;

            Vector3 dir = diff / r;
            float force; // 正=吸引(i 向 j 靠)，负=排斥(推开)
            if (r < rEq)
                force = -kRepel * (rEq - r);
            else
            {
                float u = (r - rEq) / span;           // 0..1
                int si = Mathf.Clamp((int)(u * SinTableSize), 0, SinTableSize);
                force = attractA * AttractSinTable[si]; // 先变大后变小，两端为 0（查表代替 Sin）
            }

            Vector3 corr = dir * (force * 0.5f);      // 对称各分一半
            forceAcc[i] += corr;
            forceAcc[j] -= corr;
            forceCnt[i]++;
            forceCnt[j]++;
        }

        for (int i = 0; i < particleCount; i++)
        {
            if (forceCnt[i] == 0) continue;
            Vector3 d = forceAcc[i] / forceCnt[i];
            if (d.sqrMagnitude > maxStep * maxStep) d = d.normalized * maxStep;
            pos[i] += d;
        }
    }

    // ---------- ②b PBF 密度约束：体积守恒，防坍缩 ----------
    // C_i = rho_i/rho0 - 1（只约束压缩，C>0 时把过密邻居推开）
    // lambda_i = -C_i / (Σ|∇C_i|² + ε)
    // Δp_i = 1/rho0 * Σ_j (lambda_i + lambda_j + s_corr) * ∇W_spiky(r_ij)
    private void ApplyDensity()
    {
        if (!enableDensity) return;
        float invRho0 = 1f / densityW0;

        // ① 单次 pair 遍历累积 rho_i、grad_i、sigma_grad_i
        for (int i = 0; i < particleCount; i++)
        {
            rhoBuf[i] = 0f;
            gradBuf[i] = Vector3.zero;
            sigmaBuf[i] = 0f;
        }
        for (int p = 0; p < pairI.Count; p++)
        {
            int i = pairI[p], j = pairJ[p];
            Vector3 diff = pos[i] - pos[j];
            float r = diff.magnitude;
            if (r >= densityH || r < 1e-6f) continue;

            float w = WPoly6(diff.sqrMagnitude);
            Vector3 g = diff * (SpikyGrad(r) / r * invRho0); // ∇_{p_i} W_ij / rho0
            float g2 = g.sqrMagnitude;
            rhoBuf[i] += w; rhoBuf[j] += w;
            gradBuf[i] += g; gradBuf[j] -= g;   // ∇W_ji = -∇W_ij
            sigmaBuf[i] += g2; sigmaBuf[j] += g2;
        }
        for (int i = 0; i < particleCount; i++)
        {
            sigmaBuf[i] += gradBuf[i].sqrMagnitude; // Σ_k |∇_{p_k} C_i|² 的第二项
            float c = Mathf.Max(0f, rhoBuf[i] * invRho0 - 1f); // 只约束压缩
            lambdaBuf[i] = -c / (sigmaBuf[i] + 1e-6f) * densityStiff;
        }

        // ② 计算 Δp_i（含 s_corr 抗拉伸项）
        for (int i = 0; i < particleCount; i++) dpBuf[i] = Vector3.zero;
        for (int p = 0; p < pairI.Count; p++)
        {
            int i = pairI[p], j = pairJ[p];
            Vector3 diff = pos[i] - pos[j];
            float r = diff.magnitude;
            if (r >= densityH || r < 1e-6f) continue;

            Vector3 g = diff * (SpikyGrad(r) / r);
            float corr = wDq > 1e-9f ? WPoly6(diff.sqrMagnitude) / wDq : 0f;
            float sCorr = -sCorrK * corr * corr * corr * corr;
            float coef = (lambdaBuf[i] + lambdaBuf[j] + sCorr) * invRho0;
            Vector3 dp = g * coef;
            dpBuf[i] += dp;
            dpBuf[j] -= dp;
        }
        for (int i = 0; i < particleCount; i++) pos[i] += dpBuf[i];
    }

    // ---------- ③ 按簇球形松弛（仅无外力时）----------
    // 作用：一堆相连的粒子在没有任何外力（含重力、地面、移动、戳动）时，慢慢变回球形。
    // 它不是形状记忆约束——绝不抵抗挤压/形变；只要存在任何外力就整体让位。
    private bool HasExternalForce()
    {
        if (Mathf.Abs(gravity) > 1e-4f) return true;      // 重力始终算外力
        if (moveDir.sqrMagnitude > 1e-6f) return true;    // 移动力
        if (perturbCooldown > 0f) return true;            // 刚被戳/晃动
        float rest2 = shapeRestSpeed * shapeRestSpeed;
        for (int i = 0; i < particleCount; i++)
        {
            if (vel[i].sqrMagnitude > rest2) return true; // 还在运动（下落/弹跳/被推）
            if (pos[i].y <= groundY + 0.02f) return true; // 与地面接触/受支撑
        }
        return false;
    }

    private void ApplyClusterShape()
    {
        if (shapeStiffness <= 0f || clusterCount == 0) return;
        if (HasExternalForce()) return; // 有外力：完全让位，不产生任何圆化

        // 每簇按各自实时质心 + 该簇成员初始相对偏移的均值，构造目标形状
        // 用初始 restPos 保证分离后各自还能维持类球形，但目标中心跟随本簇质心
        for (int c = 0; c < clusterCount; c++) { avgRestBuf[c] = Vector3.zero; centerBuf[c] = Vector3.zero; sizeBuf[c] = 0; }
        for (int i = 0; i < particleCount; i++)
        {
            int c = clusterId[i];
            avgRestBuf[c] += restPos[i];
            centerBuf[c] += pos[i];
            sizeBuf[c]++;
        }
        for (int c = 0; c < clusterCount; c++)
            if (sizeBuf[c] > 0) { avgRestBuf[c] /= sizeBuf[c]; centerBuf[c] /= sizeBuf[c]; }

        for (int i = 0; i < particleCount; i++)
        {
            int c = clusterId[i];
            Vector3 target = centerBuf[c] + (restPos[i] - avgRestBuf[c]);
            pos[i] += (target - pos[i]) * shapeStiffness;
        }
    }

    // ---------- 地面碰撞 ----------
    private void ApplyGround()
    {
        for (int i = 0; i < particleCount; i++)
        {
            if (pos[i].y < groundY)
            {
                pos[i].y = groundY;
                prevPos[i].x += (pos[i].x - prevPos[i].x) * friction;
                prevPos[i].z += (pos[i].z - prevPos[i].z) * friction;
                if (prevPos[i].y < pos[i].y)
                    prevPos[i].y = pos[i].y + (pos[i].y - prevPos[i].y) * bounce;
            }
        }
    }

    // ---------- 黏性：沿活跃键向邻居平均速度收敛 ----------
    // 注意：必须按邻居数归一化成凸组合。若逐条键叠加 vel[i]+=(vel[j]-vel[i])*viscosity，
    // 一个粒子有十几条键就会等效放大十几倍，变成能量泵，几帧指数爆炸到 NaN。
    private void ApplyViscosity()
    {
        if (viscosity <= 0f) return;
        for (int i = 0; i < particleCount; i++) { velSumBuf[i] = Vector3.zero; velCntBuf[i] = 0; }
        foreach (long key in bonds)
        {
            int i = (int)(key >> 32);
            int j = (int)(key & 0xFFFFFFFFL);
            velSumBuf[i] += vel[j]; velCntBuf[i]++;
            velSumBuf[j] += vel[i]; velCntBuf[j]++;
        }
        float a = Mathf.Clamp01(viscosity);
        for (int i = 0; i < particleCount; i++)
        {
            if (velCntBuf[i] == 0) continue;
            Vector3 avg = velSumBuf[i] / velCntBuf[i];
            vel[i] += (avg - vel[i]) * a;
        }
    }

    // ---------- ④ 动态表面粒子判定 ----------
    // 邻居方向越集中于单侧(=方向向量和模长占比高)越是表面；四周包围则内部
    private void DetectSurface()
    {
        for (int i = 0; i < particleCount; i++) { surfDirSum[i] = Vector3.zero; surfCount[i] = 0; }
        float r2 = surfaceDetectRadius * surfaceDetectRadius;
        float inv = 1f / cellSize;
        // 只累积每个粒子邻域的方向和（对称对一次算两边）
        int reach = Mathf.Max(1, Mathf.CeilToInt(surfaceDetectRadius / cellSize));
        for (int i = 0; i < particleCount; i++)
        {
            int cx = Mathf.FloorToInt(pos[i].x * inv);
            int cy = Mathf.FloorToInt(pos[i].y * inv);
            int cz = Mathf.FloorToInt(pos[i].z * inv);
            for (int dx = -reach; dx <= reach; dx++)
            for (int dy = -reach; dy <= reach; dy++)
            for (int dz = -reach; dz <= reach; dz++)
            {
                List<int> bucket;
                if (!grid.TryGetValue(CellKey(cx + dx, cy + dy, cz + dz), out bucket)) continue;
                for (int b = 0; b < bucket.Count; b++)
                {
                    int j = bucket[b];
                    if (j == i) continue;
                    Vector3 d = pos[j] - pos[i];
                    float d2 = d.sqrMagnitude;
                    if (d2 >= r2 || d2 < 1e-8f) continue;
                    surfDirSum[i] += d / Mathf.Sqrt(d2);
                    surfCount[i]++;
                }
            }
        }
        for (int i = 0; i < particleCount; i++)
        {
            if (surfCount[i] == 0) { isSurface[i] = true; continue; }
            float coverage = surfDirSum[i].magnitude / surfCount[i];
            isSurface[i] = coverage > surfaceThreshold;
        }
    }

    // ---------- 主模拟步 ----------
    void FixedUpdate()
    {
        Simulate(fixedDt);
    }

    private void Simulate(float dt)
    {
        if (perturbCooldown > 0f) perturbCooldown = Mathf.Max(0f, perturbCooldown - dt);

        // ① Verlet 预测 + 移动力
        for (int i = 0; i < particleCount; i++)
        {
            vel[i] *= damping;
            vel[i].y += gravity * dt;
            if (moveDir.sqrMagnitude > 0f)
            {
                vel[i] += moveDir * moveForce * dt;
                Vector3 h = new Vector3(vel[i].x, 0f, vel[i].z);
                if (h.magnitude > maxMoveSpeed)
                {
                    h = h.normalized * maxMoveSpeed;
                    vel[i].x = h.x; vel[i].z = h.z;
                }
            }
            prevPos[i] = pos[i];
            pos[i] += vel[i] * dt;
        }

        // 基于预测位置重建空间哈希、邻居对、连通簇
        RebuildGrid();
        CollectPairs();
        UpdateBondsAndClusters();

        // ② 约束迭代（势阱力 + PBF 密度约束 + 地面；球形松弛不参与迭代）
        for (int it = 0; it < iterations; it++)
        {
            ApplyPairForce();
            ApplyDensity();
            ApplyGround();
        }

        // ②.5 无外力时才缓慢圆化（每帧一次，不抵抗形变）
        ApplyClusterShape();

        // ③ 反推速度 + 黏性
        for (int i = 0; i < particleCount; i++)
            vel[i] = (pos[i] - prevPos[i]) / dt;
        ApplyViscosity();

        // 表面判定只在「开表面重构 + 旧凸包模式」时需要
        // 密度场模式与粒子球模式都跳过，省一次全邻域扫描
        if (surfaceReconstruction && !useDensityFieldSurface)
        {
            RebuildGrid();
            DetectSurface();
        }

        // 数值保险丝：一旦出现 NaN/Inf 立即整体复位，避免坐标永久损坏导致画面消失
        for (int i = 0; i < particleCount; i++)
        {
            Vector3 p = pos[i];
            if (!IsFinite(p) || p.sqrMagnitude > 1e8f)
            {
                ResetParticles();
                return;
            }
        }
    }

    private static bool IsFinite(Vector3 v)
    {
        return !float.IsNaN(v.x) && !float.IsInfinity(v.x)
            && !float.IsNaN(v.y) && !float.IsInfinity(v.y)
            && !float.IsNaN(v.z) && !float.IsInfinity(v.z);
    }

    private void ResetParticles()
    {
        Vector3 center = transform.position;
        for (int i = 0; i < particleCount; i++)
        {
            pos[i] = center + restPos[i];
            prevPos[i] = pos[i];
            vel[i] = Vector3.zero;
        }
        Debug.LogWarning("[SlimeSimulation] 检测到数值发散，已自动复位粒子（可调低 kRepel / viscosity / iterations）");
    }

    // ---------- ④ 渲染：连续表面 / 粒子球 ----------
    void LateUpdate()
    {
        if (slimeRenderer != null) slimeRenderer.enabled = false; // 绘制统一走 DrawMesh
        if (surfaceReconstruction)
        {
            if (useDensityFieldSurface) DrawDensityFieldSurface();
            else DrawClusterSurfaces();
        }
        else
            DrawParticles();
    }

    // 各向异性密度场 + Marching Cubes：所有粒子共用一张密度网格，一次提取连续表面。
    // 多个连通簇自然表现为同一 Mesh 里的多个分离壳体；靠近时密度场叠加自动融合，
    // 不需要按簇分别取 max，也不会因表面粒子硬阈值翻转而跳动。
    private void DrawDensityFieldSurface()
    {
        if (densitySurface == null) densitySurface = new SlimeSurfaceReconstructor();
        Mesh mesh = densitySurface.Rebuild(
            pos, particleCount,
            surfaceH, surfaceCellSize, surfaceIsoThreshold,
            surfaceAnisotropic, surfaceBlurPasses);
        if (mesh != null)
            Graphics.DrawMesh(mesh, Matrix4x4.identity, surfaceMat, gameObject.layer);
    }

    // 每个连通簇一个 Mesh：支撑函数凸包（沿固定方向取表面粒子最大投影，天然封闭、不退化）
    private void DrawClusterSurfaces()
    {
        EnsureClusterMeshes(clusterCount);
        for (int c = 0; c < clusterCount; c++)
        {
            if (clusterSize[c] < 2) continue;
            Vector3 center = clusterCenter[c];
            for (int m = 0; m < hullDirs.Length; m++)
            {
                Vector3 d = hullDirs[m];
                float best = 0.04f; // 最小厚度，避免退化成点
                for (int i = 0; i < particleCount; i++)
                {
                    if (clusterId[i] != c || !isSurface[i]) continue;
                    float s = Vector3.Dot(pos[i] - center, d);
                    if (s > best) best = s;
                }
                hullVerts[m] = center + d * best;
            }
            Mesh mesh = clusterMeshes[c];
            mesh.Clear();
            mesh.vertices = hullVerts;
            mesh.triangles = hullTris;
            mesh.RecalculateNormals();
            mesh.RecalculateBounds();
            Graphics.DrawMesh(mesh, Matrix4x4.identity, surfaceMat, gameObject.layer);
        }
    }

    private void EnsureClusterMeshes(int count)
    {
        while (clusterMeshes.Count < count)
        {
            var m = new Mesh();
            m.name = "SlimeCluster_" + clusterMeshes.Count;
            clusterMeshes.Add(m);
        }
    }

    private void DrawParticles()
    {
        if (particleMatrices == null || particleMesh == null) return;
        for (int i = 0; i < particleCount; i++)
        {
            particleMatrices[i] = Matrix4x4.TRS(pos[i], Quaternion.identity, Vector3.one * particleSize);
        }
        Graphics.DrawMeshInstanced(particleMesh, 0, particleMat, particleMatrices, particleCount);
    }

    // ---------- 材质与粒子显示资源 ----------
    private void SetupMaterials()
    {
        slimeRenderer = GetComponent<MeshRenderer>();
        Shader sh = Shader.Find("Universal Render Pipeline/Lit");
        if (sh == null) sh = Shader.Find("Standard");

        surfaceMat = new Material(sh);
        surfaceMat.name = "SlimeJelly";
        Color c = new Color(0.32f, 0.92f, 0.48f, 0.78f);
        if (surfaceMat.HasProperty("_BaseColor")) surfaceMat.SetColor("_BaseColor", c);
        surfaceMat.color = c;
        if (surfaceMat.HasProperty("_Surface")) surfaceMat.SetFloat("_Surface", 1f);
        if (surfaceMat.HasProperty("_Mode")) surfaceMat.SetFloat("_Mode", 3f);
        if (surfaceMat.HasProperty("_SrcBlend")) surfaceMat.SetFloat("_SrcBlend", (float)UnityEngine.Rendering.BlendMode.SrcAlpha);
        if (surfaceMat.HasProperty("_DstBlend")) surfaceMat.SetFloat("_DstBlend", (float)UnityEngine.Rendering.BlendMode.OneMinusSrcAlpha);
        if (surfaceMat.HasProperty("_ZWrite")) surfaceMat.SetFloat("_ZWrite", 0f);
        if (surfaceMat.HasProperty("_Smoothness")) surfaceMat.SetFloat("_Smoothness", 0.85f);
        surfaceMat.renderQueue = 3000;
        surfaceMat.EnableKeyword("_ALPHABLEND_ON");
        slimeRenderer.sharedMaterial = surfaceMat;
    }

    private void InitParticleDisplay()
    {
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
    }

    // ---------- 外部接口 ----------
    public void Jiggle()
    {
        perturbCooldown = 0.5f;
        for (int i = 0; i < particleCount; i++)
        {
            float w = Mathf.Clamp01(restPos[i].y / radius + 0.5f);
            vel[i] += new Vector3(
                Mathf.PerlinNoise(i * 0.37f, 0f) - 0.5f,
                0f,
                Mathf.PerlinNoise(0f, i * 0.41f) - 0.5f) * 1.5f * w;
        }
    }

    // 最大连通簇的质心（分裂后相机跟随主体）
    public Vector3 CenterOfMass
    {
        get
        {
            if (pos == null || particleCount == 0) return transform.position;
            if (clusterCenter != null && clusterSize != null && clusterCount > 0)
            {
                int best = 0;
                for (int c = 1; c < clusterCount; c++)
                    if (clusterSize[c] > clusterSize[best]) best = c;
                return clusterCenter[best];
            }
            Vector3 s = Vector3.zero;
            for (int i = 0; i < particleCount; i++) s += pos[i];
            return s / particleCount;
        }
    }

    public void SetMoveInput(Vector3 worldDir)
    {
        moveDir = worldDir;
        if (moveDir.sqrMagnitude > 1f) moveDir.Normalize();
    }

    public void Poke(Vector3 worldPoint, float strength = 3f)
    {
        perturbCooldown = 0.5f;
        for (int i = 0; i < particleCount; i++)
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
        Gizmos.DrawWireSphere(CenterOfMass, radius);
    }
}
