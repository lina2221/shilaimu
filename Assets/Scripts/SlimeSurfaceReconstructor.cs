using System.Collections.Generic;
using Unity.Mathematics;
using UnityEngine;

/// <summary>
/// 基于隐式密度场的各向异性 Marching Cubes 表面重建（复刻 lamp-cap/Unity_Slime 的表面管线，纯 C# 单线程版）
///
/// 流程（每帧）：
///   ① ComputeMeanPos   : 每个粒子用 Poly6 核做邻域位置加权平均，得到平滑中心 meanPos（消除单点颗粒凸起）
///   ② ComputeCovariance: 每个粒子统计邻域协方差 → Jacobi 特征分解 → 特征值倒置归一化 → 各向异性椭球矩阵 G
///   ③ DensitySplat     : 把每个粒子按 G 拉成椭球，将 (1-r²/h²)³ 密度累加到密集体素网格
///   ④ GridBlur         : 3×3×3 距离加权模糊，抹平 splat 颗粒
///   ⑤ MarchingCubes    : 逐 voxel 检查 8 角点是否跨过等值面阈值，插值生成三角面 + 密度梯度法线
///
/// 特点：所有粒子共用同一张密度网格，因此「靠近自动融合、拉远自动分离」是密度场叠加的自然结果，
///       不像旧版支撑函数凸包那样需要按连通簇分别取 max，也不会因表面粒子硬阈值翻转而跳动。
/// 不依赖 DOTS/Job/Burst/UNITY_EDITOR，可直接挂给旧版 SlimeSimulation 使用。
/// </summary>
public class SlimeSurfaceReconstructor
{
    // 复用参考项目 LMarchingCubes.cs 中的标准 Marching Cubes 查表
    // （这里内联一份纯 C# 版本，避免依赖 UNITY_EDITOR 条件编译与 DOTS 包）
    private Mesh _mesh;
    private float[] _grid;
    private float[] _gridTmp;
    private Vector3[] _meanPos;
    private float[] _gMatrix;   // 每粒子 3x3 行主序，长度 = 9 * count

    private int _nx, _ny, _nz;
    private Vector3 _origin;    // 网格角点 0,0,0 的世界坐标
    private float _cell;

    // 预分配列表，避免每帧 new
    private readonly List<Vector3> _verts = new List<Vector3>(4096);
    private readonly List<Vector3> _normals = new List<Vector3>(4096);
    private readonly List<int> _tris = new List<int>(4096);

    public SlimeSurfaceReconstructor()
    {
        _mesh = new Mesh();
        _mesh.name = "SlimeDensityFieldSurface";
        _mesh.indexFormat = UnityEngine.Rendering.IndexFormat.UInt32;
    }

    /// <summary>重建表面并返回 Mesh（内部复用同一个 Mesh 对象）。</summary>
    public Mesh Rebuild(Vector3[] pos, int count, float h, float cell,
        float isoThreshold, bool anisotropic, int blurPasses)
    {
        if (pos == null || count < 2) return null;
        _cell = Mathf.Max(0.02f, cell);
        float h2 = h * h;

        EnsureArrays(count);

        // ① 邻域加权平均 meanPos（O(n²)，333 粒子仅 ~1e5 次，无需空间哈希）
        ComputeMeanPos(pos, count, h2);

        // ② 各向异性椭球矩阵 G（可选）
        if (anisotropic)
            ComputeAnisotropy(pos, _meanPos, count, h2);
        else
            SetIdentityG(count);

        // ③ 分配密集网格（包围盒外扩 h + 1 cell，并对齐到 cell 网格）
        if (!AllocateGrid(pos, count, h))
            return null;

        // ④ splat 密度 + 模糊
        SplatDensity(_meanPos, count, h2, anisotropic);
        for (int b = 0; b < blurPasses; b++)
            BlurGrid();

        // ⑤ Marching Cubes 提等值面
        ExtractSurface(isoThreshold);
        return _mesh;
    }

    private void EnsureArrays(int count)
    {
        if (_meanPos == null || _meanPos.Length < count) _meanPos = new Vector3[count];
        if (_gMatrix == null || _gMatrix.Length < count * 9) _gMatrix = new float[count * 9];
    }

    private void ComputeMeanPos(Vector3[] pos, int count, float h2)
    {
        for (int i = 0; i < count; i++)
        {
            Vector3 pi = pos[i];
            Vector3 sum = Vector3.zero;
            float rho = 0f;
            for (int j = 0; j < count; j++)
            {
                Vector3 d = pi - pos[j];
                float r2 = d.x * d.x + d.y * d.y + d.z * d.z;
                if (r2 >= h2) continue;
                float u = 1f - r2 / h2;
                float w = u * u * u;          // 归一化 Poly6 核，峰值 1
                rho += w;
                sum += pos[j] * w;
            }
            _meanPos[i] = rho > 1e-5f ? sum / rho : pi;
        }
    }

    private void SetIdentityG(int count)
    {
        for (int i = 0; i < count; i++)
        {
            int o = i * 9;
            _gMatrix[o] = 1; _gMatrix[o + 1] = 0; _gMatrix[o + 2] = 0;
            _gMatrix[o + 3] = 0; _gMatrix[o + 4] = 1; _gMatrix[o + 5] = 0;
            _gMatrix[o + 6] = 0; _gMatrix[o + 7] = 0; _gMatrix[o + 8] = 1;
        }
    }

    // 协方差 → Jacobi 特征分解 → 特征值倒置归一化 → 各向异性椭球拉伸矩阵
    // 分布窄的方向（小特征值）被放大，把粒子沿该方向"拉长"成椭球来填补稀疏方向
    private void ComputeAnisotropy(Vector3[] pos, Vector3[] meanPos, int count, float h2)
    {
        for (int i = 0; i < count; i++)
        {
            Vector3 m = meanPos[i];
            // 协方差矩阵（对称，行主序 3x3）
            float c00 = 0, c01 = 0, c02 = 0, c11 = 0, c12 = 0, c22 = 0;
            float rho = 0f;
            for (int j = 0; j < count; j++)
            {
                Vector3 d = pos[j] - m;
                float r2 = d.x * d.x + d.y * d.y + d.z * d.z;
                if (r2 >= h2) continue;
                float u = 1f - r2 / h2;
                float w = u * u * u;
                rho += w;
                c00 += d.x * d.x * w; c01 += d.x * d.y * w; c02 += d.x * d.z * w;
                c11 += d.y * d.y * w; c12 += d.y * d.z * w; c22 += d.z * d.z * w;
            }
            if (rho <= 1e-5f) { SetOneG(i); continue; }
            float inv = 1f / rho;
            c00 *= inv; c01 *= inv; c02 *= inv; c11 *= inv; c12 *= inv; c22 *= inv;
            float tr = (c00 + c11 + c22) / 3f;
            if (tr <= 1e-8f) { SetOneG(i); continue; }
            inv = 1f / tr;
            c00 *= inv; c01 *= inv; c02 *= inv; c11 *= inv; c12 *= inv; c22 *= inv;

            // 复用参考项目已验证的 Jacobi 特征分解（Slime.Eigen.EVD_Jacobi）
            // float3x3 按列存放：c0=(c00,c10,c20)，对称矩阵即 c0=(c00,c01,c02) 等
            var cov = new float3x3(
                c00, c01, c02,
                c01, c11, c12,
                c02, c12, c22);
            Slime.Eigen.EVD_Jacobi(cov, out float3 lambda, out float3x3 V);

            // 特征值倒置：1 / max(lambda, 0.1)，限制极端拉伸
            float s0 = 1f / Mathf.Max(lambda.x, 0.1f);
            float s1 = 1f / Mathf.Max(lambda.y, 0.1f);
            float s2 = 1f / Mathf.Max(lambda.z, 0.1f);
            float avg = (s0 + s1 + s2) / 3f;
            float3 sv = new float3(s0, s1, s2) / avg;

            // G = V * diag(sv) * V^T
            var S = new float3x3(sv.x, 0, 0,  0, sv.y, 0,  0, 0, sv.z);
            var G = math.mul(V, math.mul(S, math.transpose(V)));

            // 写入行主序 _gMatrix（G.c0 是第 0 列 = (G00,G10,G20)）
            int o = i * 9;
            _gMatrix[o + 0] = G.c0.x; _gMatrix[o + 1] = G.c1.x; _gMatrix[o + 2] = G.c2.x;
            _gMatrix[o + 3] = G.c0.y; _gMatrix[o + 4] = G.c1.y; _gMatrix[o + 5] = G.c2.y;
            _gMatrix[o + 6] = G.c0.z; _gMatrix[o + 7] = G.c1.z; _gMatrix[o + 8] = G.c2.z;
        }
    }

    private void SetOneG(int i)
    {
        int o = i * 9;
        _gMatrix[o] = 1; _gMatrix[o + 1] = 0; _gMatrix[o + 2] = 0;
        _gMatrix[o + 3] = 0; _gMatrix[o + 4] = 1; _gMatrix[o + 5] = 0;
        _gMatrix[o + 6] = 0; _gMatrix[o + 7] = 0; _gMatrix[o + 8] = 1;
    }

    private bool AllocateGrid(Vector3[] pos, int count, float h)
    {
        Vector3 minP = pos[0], maxP = pos[0];
        for (int i = 1; i < count; i++)
        {
            minP = Vector3.Min(minP, pos[i]);
            maxP = Vector3.Max(maxP, pos[i]);
        }
        float pad = h + _cell;
        minP -= Vector3.one * pad;
        maxP += Vector3.one * pad;

        _origin = new Vector3(
            Mathf.Floor(minP.x / _cell) * _cell,
            Mathf.Floor(minP.y / _cell) * _cell,
            Mathf.Floor(minP.z / _cell) * _cell);
        _nx = Mathf.Clamp(Mathf.CeilToInt((maxP.x - _origin.x) / _cell) + 1, 2, 96);
        _ny = Mathf.Clamp(Mathf.CeilToInt((maxP.y - _origin.y) / _cell) + 1, 2, 96);
        _nz = Mathf.Clamp(Mathf.CeilToInt((maxP.z - _origin.z) / _cell) + 1, 2, 96);

        int total = _nx * _ny * _nz;
        if (_grid == null || _grid.Length < total)
        {
            _grid = new float[total];
            _gridTmp = new float[total];
        }
        System.Array.Clear(_grid, 0, total);
        return true;
    }

    private int Index(int x, int y, int z) { return x + _nx * (y + _ny * z); }

    private void SplatDensity(Vector3[] pts, int count, float h2, bool anisotropic)
    {
        float invCell = 1f / _cell;
        // 各向异性 G 的特征值已归一化到均值 1（本场景拉伸通常 <1.2 倍），
        // 覆盖 h/cell 的 1.5 倍再留 1 格余量即可，避免无谓的立方级扫描
        int rad = Mathf.CeilToInt(Mathf.Sqrt(h2) / _cell * (anisotropic ? 1.5f : 1f)) + 1;
        for (int i = 0; i < count; i++)
        {
            Vector3 p = pts[i];
            Vector3 rel = p - _origin;
            int gx = Mathf.FloorToInt(rel.x * invCell);
            int gy = Mathf.FloorToInt(rel.y * invCell);
            int gz = Mathf.FloorToInt(rel.z * invCell);

            int x0 = Mathf.Max(0, gx - rad), x1 = Mathf.Min(_nx - 1, gx + rad);
            int y0 = Mathf.Max(0, gy - rad), y1 = Mathf.Min(_ny - 1, gy + rad);
            int z0 = Mathf.Max(0, gz - rad), z1 = Mathf.Min(_nz - 1, gz + rad);

            int o = i * 9;
            float g00 = _gMatrix[o], g01 = _gMatrix[o + 1], g02 = _gMatrix[o + 2];
            float g10 = _gMatrix[o + 3], g11 = _gMatrix[o + 4], g12 = _gMatrix[o + 5];
            float g20 = _gMatrix[o + 6], g21 = _gMatrix[o + 7], g22 = _gMatrix[o + 8];

            for (int z = z0; z <= z1; z++)
            {
                float dz = _origin.z + z * _cell - p.z;
                for (int y = y0; y <= y1; y++)
                {
                    float dy = _origin.y + y * _cell - p.y;
                    for (int x = x0; x <= x1; x++)
                    {
                        float dx = _origin.x + x * _cell - p.x;
                        float tx = dx, ty = dy, tz = dz;
                        if (anisotropic)
                        {
                            tx = g00 * dx + g01 * dy + g02 * dz;
                            ty = g10 * dx + g11 * dy + g12 * dz;
                            tz = g20 * dx + g21 * dy + g22 * dz;
                        }
                        float r2 = tx * tx + ty * ty + tz * tz;
                        if (r2 >= h2) continue;
                        float u = 1f - r2 / h2;
                        _grid[Index(x, y, z)] += u * u * u;
                    }
                }
            }
        }
    }

    private void BlurGrid()
    {
        int total = _nx * _ny * _nz;
        // 3x3x3 距离加权核：权重 = 1 - 0.5 * |d|
        for (int z = 0; z < _nz; z++)
        for (int y = 0; y < _ny; y++)
        for (int x = 0; x < _nx; x++)
        {
            float sum = 0f, wsum = 0f;
            for (int dz = -1; dz <= 1; dz++)
            {
                int nz = z + dz; if (nz < 0 || nz >= _nz) continue;
                for (int dy = -1; dy <= 1; dy++)
                {
                    int ny = y + dy; if (ny < 0 || ny >= _ny) continue;
                    for (int dx = -1; dx <= 1; dx++)
                    {
                        int nx = x + dx; if (nx < 0 || nx >= _nx) continue;
                        float w = 1f - 0.5f * Mathf.Sqrt(dx * dx + dy * dy + dz * dz);
                        sum += _grid[Index(nx, ny, nz)] * w;
                        wsum += w;
                    }
                }
            }
            _gridTmp[Index(x, y, z)] = sum / wsum;
        }
        System.Array.Copy(_gridTmp, _grid, total);
    }

    // 三线性插值采样密度场（用于法线中心差分）
    private float SampleDensity(float wx, float wy, float wz)
    {
        float fx = (wx - _origin.x) / _cell;
        float fy = (wy - _origin.y) / _cell;
        float fz = (wz - _origin.z) / _cell;
        int x0 = Mathf.Clamp(Mathf.FloorToInt(fx), 0, _nx - 1);
        int y0 = Mathf.Clamp(Mathf.FloorToInt(fy), 0, _ny - 1);
        int z0 = Mathf.Clamp(Mathf.FloorToInt(fz), 0, _nz - 1);
        int x1 = Mathf.Min(x0 + 1, _nx - 1), y1 = Mathf.Min(y0 + 1, _ny - 1), z1 = Mathf.Min(z0 + 1, _nz - 1);
        float tx = Mathf.Clamp01(fx - x0), ty = Mathf.Clamp01(fy - y0), tz = Mathf.Clamp01(fz - z0);

        float c000 = _grid[Index(x0, y0, z0)], c100 = _grid[Index(x1, y0, z0)];
        float c010 = _grid[Index(x0, y1, z0)], c110 = _grid[Index(x1, y1, z0)];
        float c001 = _grid[Index(x0, y0, z1)], c101 = _grid[Index(x1, y0, z1)];
        float c011 = _grid[Index(x0, y1, z1)], c111 = _grid[Index(x1, y1, z1)];
        float c00 = Mathf.Lerp(c000, c100, tx), c10 = Mathf.Lerp(c010, c110, tx);
        float c01 = Mathf.Lerp(c001, c101, tx), c11 = Mathf.Lerp(c011, c111, tx);
        return Mathf.Lerp(Mathf.Lerp(c00, c10, ty), Mathf.Lerp(c01, c11, ty), tz);
    }

    private Vector3 CalcNormal(Vector3 p)
    {
        float e = _cell;
        float nx = SampleDensity(p.x - e, p.y, p.z) - SampleDensity(p.x + e, p.y, p.z);
        float ny = SampleDensity(p.x, p.y - e, p.z) - SampleDensity(p.x, p.y + e, p.z);
        float nz = SampleDensity(p.x, p.y, p.z - e) - SampleDensity(p.x, p.y, p.z + e);
        Vector3 n = new Vector3(nx, ny, nz); // 密度由内向外递减，梯度指向内，取负为外法线
        return n.sqrMagnitude > 1e-10f ? n.normalized : Vector3.up;
    }

    private void ExtractSurface(float threshold)
    {
        _verts.Clear(); _normals.Clear(); _tris.Clear();
        int[] vertPos = SlimeMCTables.VertPos;
        int[] ev = SlimeMCTables.EdgeVert;
        int[][] triTable = SlimeMCTables.TriangleConnectionTable;
        float[] weights = new float[8];

        for (int z = 0; z < _nz - 1; z++)
        for (int y = 0; y < _ny - 1; y++)
        for (int x = 0; x < _nx - 1; x++)
        {
            int state = 0;
            for (int i = 0; i < 8; i++)
            {
                int cx = x + vertPos[i * 3 + 0];
                int cy = y + vertPos[i * 3 + 1];
                int cz = z + vertPos[i * 3 + 2];
                weights[i] = _grid[Index(cx, cy, cz)];
                if (weights[i] > threshold) state |= 1 << i;
            }
            int[] line = triTable[state];
            if (line[0] < 0) continue;

            for (int i = 0; line[i] > -1 && i < 15; i += 3)
            {
                int[] edgeIds = { line[i], line[i + 2], line[i + 1] };
                Vector3 v0 = Vector3.zero, v1 = Vector3.zero, v2 = Vector3.zero;
                for (int k = 0; k < 3; k++)
                {
                    int e = edgeIds[k];
                    int a = ev[e * 2], b = ev[e * 2 + 1];
                    float wa = weights[a], wb = weights[b];
                    float t = Mathf.Abs(wb - wa) > 1e-7f ? Mathf.Clamp01((threshold - wa) / (wb - wa)) : 0.5f;
                    float ax = x + vertPos[a * 3 + 0] + (vertPos[b * 3 + 0] - vertPos[a * 3 + 0]) * t;
                    float ay = y + vertPos[a * 3 + 1] + (vertPos[b * 3 + 1] - vertPos[a * 3 + 1]) * t;
                    float az = z + vertPos[a * 3 + 2] + (vertPos[b * 3 + 2] - vertPos[a * 3 + 2]) * t;
                    Vector3 wp = _origin + new Vector3(ax, ay, az) * _cell;
                    if (k == 0) v0 = wp; else if (k == 1) v1 = wp; else v2 = wp;
                }
                Vector3 n0 = CalcNormal(v0), n1 = CalcNormal(v1), n2 = CalcNormal(v2);
                // 保证三角形绕序与密度梯度外法线一致，避免背面剔除导致破面
                Vector3 geoN = Vector3.Cross(v1 - v0, v2 - v0);
                int start = _verts.Count;
                if (Vector3.Dot(geoN, n0 + n1 + n2) >= 0f)
                {
                    _verts.Add(v0); _verts.Add(v1); _verts.Add(v2);
                    _normals.Add(n0); _normals.Add(n1); _normals.Add(n2);
                }
                else
                {
                    _verts.Add(v0); _verts.Add(v2); _verts.Add(v1);
                    _normals.Add(n0); _normals.Add(n2); _normals.Add(n1);
                }
                _tris.Add(start); _tris.Add(start + 1); _tris.Add(start + 2);
            }
        }

        _mesh.Clear();
        if (_verts.Count == 0) return;
        _mesh.SetVertices(_verts);
        _mesh.SetNormals(_normals);
        _mesh.SetTriangles(_tris, 0);
        _mesh.RecalculateBounds();
        _mesh.UploadMeshData(false);
    }
}

/// <summary>标准 Marching Cubes 查表（与参考项目 LMarchingCubes.cs 一致）。</summary>
internal static class SlimeMCTables
{
    // 8 个 cube 角点整数偏移
    public static readonly int[] VertPos = {
        0,0,0,  1,0,0,  1,1,0,  0,1,0,
        0,0,1,  1,0,1,  1,1,1,  0,1,1
    };
    // 12 条边对应的角点对
    public static readonly int[] EdgeVert = {
        0,1,  1,2,  2,3,  0,3,
        4,5,  5,6,  6,7,  4,7,
        0,4,  1,5,  2,6,  3,7
    };
    public static readonly int[][] TriangleConnectionTable = new int[][]
    {
        new [] {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {0, 8, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {0, 1, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {1, 8, 3, 9, 8, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {1, 2, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {0, 8, 3, 1, 2, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {9, 2, 10, 0, 2, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {2, 8, 3, 2, 10, 8, 10, 9, 8, -1, -1, -1, -1, -1, -1, -1},
        new [] {3, 11, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {0, 11, 2, 8, 11, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {1, 9, 0, 2, 3, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {1, 11, 2, 1, 9, 11, 9, 8, 11, -1, -1, -1, -1, -1, -1, -1},
        new [] {3, 10, 1, 11, 10, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {0, 10, 1, 0, 8, 10, 8, 11, 10, -1, -1, -1, -1, -1, -1, -1},
        new [] {3, 9, 0, 3, 11, 9, 11, 10, 9, -1, -1, -1, -1, -1, -1, -1},
        new [] {9, 8, 10, 10, 8, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {4, 7, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {4, 3, 0, 7, 3, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {0, 1, 9, 8, 4, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {4, 1, 9, 4, 7, 1, 7, 3, 1, -1, -1, -1, -1, -1, -1, -1},
        new [] {1, 2, 10, 8, 4, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {3, 4, 7, 3, 0, 4, 1, 2, 10, -1, -1, -1, -1, -1, -1, -1},
        new [] {9, 2, 10, 9, 0, 2, 8, 4, 7, -1, -1, -1, -1, -1, -1, -1},
        new [] {2, 10, 9, 2, 9, 7, 2, 7, 3, 7, 9, 4, -1, -1, -1, -1},
        new [] {8, 4, 7, 3, 11, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {11, 4, 7, 11, 2, 4, 2, 0, 4, -1, -1, -1, -1, -1, -1, -1},
        new [] {9, 0, 1, 8, 4, 7, 2, 3, 11, -1, -1, -1, -1, -1, -1, -1},
        new [] {4, 7, 11, 9, 4, 11, 9, 11, 2, 9, 2, 1, -1, -1, -1, -1},
        new [] {3, 10, 1, 3, 11, 10, 7, 8, 4, -1, -1, -1, -1, -1, -1, -1},
        new [] {1, 11, 10, 1, 4, 11, 1, 0, 4, 7, 11, 4, -1, -1, -1, -1},
        new [] {4, 7, 8, 9, 0, 11, 9, 11, 10, 11, 0, 3, -1, -1, -1, -1},
        new [] {4, 7, 11, 4, 11, 9, 9, 11, 10, -1, -1, -1, -1, -1, -1, -1},
        new [] {9, 5, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {9, 5, 4, 0, 8, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {0, 5, 4, 1, 5, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {8, 5, 4, 8, 3, 5, 3, 1, 5, -1, -1, -1, -1, -1, -1, -1},
        new [] {1, 2, 10, 9, 5, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {3, 0, 8, 1, 2, 10, 4, 9, 5, -1, -1, -1, -1, -1, -1, -1},
        new [] {5, 2, 10, 5, 4, 2, 4, 0, 2, -1, -1, -1, -1, -1, -1, -1},
        new [] {2, 10, 5, 3, 2, 5, 3, 5, 4, 3, 4, 8, -1, -1, -1, -1},
        new [] {9, 5, 4, 2, 3, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {0, 11, 2, 0, 8, 11, 4, 9, 5, -1, -1, -1, -1, -1, -1, -1},
        new [] {0, 5, 4, 0, 1, 5, 2, 3, 11, -1, -1, -1, -1, -1, -1, -1},
        new [] {2, 1, 5, 2, 5, 8, 2, 8, 11, 4, 8, 5, -1, -1, -1, -1},
        new [] {10, 3, 11, 10, 1, 3, 9, 5, 4, -1, -1, -1, -1, -1, -1, -1},
        new [] {4, 9, 5, 0, 8, 1, 8, 10, 1, 8, 11, 10, -1, -1, -1, -1},
        new [] {5, 4, 0, 5, 0, 11, 5, 11, 10, 11, 0, 3, -1, -1, -1, -1},
        new [] {5, 4, 8, 5, 8, 10, 10, 8, 11, -1, -1, -1, -1, -1, -1, -1},
        new [] {9, 7, 8, 5, 7, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {9, 3, 0, 9, 5, 3, 5, 7, 3, -1, -1, -1, -1, -1, -1, -1},
        new [] {0, 7, 8, 0, 1, 7, 1, 5, 7, -1, -1, -1, -1, -1, -1, -1},
        new [] {1, 5, 3, 3, 5, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {9, 7, 8, 9, 5, 7, 10, 1, 2, -1, -1, -1, -1, -1, -1, -1},
        new [] {10, 1, 2, 9, 5, 0, 5, 3, 0, 5, 7, 3, -1, -1, -1, -1},
        new [] {8, 0, 2, 8, 2, 5, 8, 5, 7, 10, 5, 2, -1, -1, -1, -1},
        new [] {2, 10, 5, 2, 5, 3, 3, 5, 7, -1, -1, -1, -1, -1, -1, -1},
        new [] {7, 9, 5, 7, 8, 9, 3, 11, 2, -1, -1, -1, -1, -1, -1, -1},
        new [] {9, 5, 7, 9, 7, 2, 9, 2, 0, 2, 7, 11, -1, -1, -1, -1},
        new [] {2, 3, 11, 0, 1, 8, 1, 7, 8, 1, 5, 7, -1, -1, -1, -1},
        new [] {11, 2, 1, 11, 1, 7, 7, 1, 5, -1, -1, -1, -1, -1, -1, -1},
        new [] {9, 5, 8, 8, 5, 7, 10, 1, 3, 10, 3, 11, -1, -1, -1, -1},
        new [] {5, 7, 0, 5, 0, 9, 7, 11, 0, 1, 0, 10, 11, 10, 0, -1},
        new [] {11, 10, 0, 11, 0, 3, 10, 5, 0, 8, 0, 7, 5, 7, 0, -1},
        new [] {11, 10, 5, 7, 11, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {10, 6, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {0, 8, 3, 5, 10, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {9, 0, 1, 5, 10, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {1, 8, 3, 1, 9, 8, 5, 10, 6, -1, -1, -1, -1, -1, -1, -1},
        new [] {1, 6, 5, 2, 6, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {1, 6, 5, 1, 2, 6, 3, 0, 8, -1, -1, -1, -1, -1, -1, -1},
        new [] {9, 6, 5, 9, 0, 6, 0, 2, 6, -1, -1, -1, -1, -1, -1, -1},
        new [] {5, 9, 8, 5, 8, 2, 5, 2, 6, 3, 2, 8, -1, -1, -1, -1},
        new [] {2, 3, 11, 10, 6, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {11, 0, 8, 11, 2, 0, 10, 6, 5, -1, -1, -1, -1, -1, -1, -1},
        new [] {0, 1, 9, 2, 3, 11, 5, 10, 6, -1, -1, -1, -1, -1, -1, -1},
        new [] {5, 10, 6, 1, 9, 2, 9, 11, 2, 9, 8, 11, -1, -1, -1, -1},
        new [] {6, 3, 11, 6, 5, 3, 5, 1, 3, -1, -1, -1, -1, -1, -1, -1},
        new [] {0, 8, 11, 0, 11, 5, 0, 5, 1, 5, 11, 6, -1, -1, -1, -1},
        new [] {3, 11, 6, 0, 3, 6, 0, 6, 5, 0, 5, 9, -1, -1, -1, -1},
        new [] {6, 5, 9, 6, 9, 11, 11, 9, 8, -1, -1, -1, -1, -1, -1, -1},
        new [] {5, 10, 6, 4, 7, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {4, 3, 0, 4, 7, 3, 6, 5, 10, -1, -1, -1, -1, -1, -1, -1},
        new [] {1, 9, 0, 5, 10, 6, 8, 4, 7, -1, -1, -1, -1, -1, -1, -1},
        new [] {10, 6, 5, 1, 9, 7, 1, 7, 3, 7, 9, 4, -1, -1, -1, -1},
        new [] {6, 1, 2, 6, 5, 1, 4, 7, 8, -1, -1, -1, -1, -1, -1, -1},
        new [] {1, 2, 5, 5, 2, 6, 3, 0, 4, 3, 4, 7, -1, -1, -1, -1},
        new [] {8, 4, 7, 9, 0, 5, 0, 6, 5, 0, 2, 6, -1, -1, -1, -1},
        new [] {7, 3, 9, 7, 9, 4, 3, 2, 9, 5, 9, 6, 2, 6, 9, -1},
        new [] {3, 11, 2, 7, 8, 4, 10, 6, 5, -1, -1, -1, -1, -1, -1, -1},
        new [] {5, 10, 6, 4, 7, 2, 4, 2, 0, 2, 7, 11, -1, -1, -1, -1},
        new [] {0, 1, 9, 4, 7, 8, 2, 3, 11, 5, 10, 6, -1, -1, -1, -1},
        new [] {9, 2, 1, 9, 11, 2, 9, 4, 11, 7, 11, 4, 5, 10, 6, -1},
        new [] {8, 4, 7, 3, 11, 5, 3, 5, 1, 5, 11, 6, -1, -1, -1, -1},
        new [] {5, 1, 11, 5, 11, 6, 1, 0, 11, 7, 11, 4, 0, 4, 11, -1},
        new [] {0, 5, 9, 0, 6, 5, 0, 3, 6, 11, 6, 3, 8, 4, 7, -1},
        new [] {6, 5, 9, 6, 9, 11, 4, 7, 9, 7, 11, 9, -1, -1, -1, -1},
        new [] {10, 4, 9, 6, 4, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {4, 10, 6, 4, 9, 10, 0, 8, 3, -1, -1, -1, -1, -1, -1, -1},
        new [] {10, 0, 1, 10, 6, 0, 6, 4, 0, -1, -1, -1, -1, -1, -1, -1},
        new [] {8, 3, 1, 8, 1, 6, 8, 6, 4, 6, 1, 10, -1, -1, -1, -1},
        new [] {1, 4, 9, 1, 2, 4, 2, 6, 4, -1, -1, -1, -1, -1, -1, -1},
        new [] {3, 0, 8, 1, 2, 9, 2, 4, 9, 2, 6, 4, -1, -1, -1, -1},
        new [] {0, 2, 4, 4, 2, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {8, 3, 2, 8, 2, 4, 4, 2, 6, -1, -1, -1, -1, -1, -1, -1},
        new [] {10, 4, 9, 10, 6, 4, 11, 2, 3, -1, -1, -1, -1, -1, -1, -1},
        new [] {0, 8, 2, 2, 8, 11, 4, 9, 10, 4, 10, 6, -1, -1, -1, -1},
        new [] {3, 11, 2, 0, 1, 6, 0, 6, 4, 6, 1, 10, -1, -1, -1, -1},
        new [] {6, 4, 1, 6, 1, 10, 4, 8, 1, 2, 1, 11, 8, 11, 1, -1},
        new [] {9, 6, 4, 9, 3, 6, 9, 1, 3, 11, 6, 3, -1, -1, -1, -1},
        new [] {8, 11, 1, 8, 1, 0, 11, 6, 1, 9, 1, 4, 6, 4, 1, -1},
        new [] {3, 11, 6, 3, 6, 0, 0, 6, 4, -1, -1, -1, -1, -1, -1, -1},
        new [] {6, 4, 8, 11, 6, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {7, 10, 6, 7, 8, 10, 8, 9, 10, -1, -1, -1, -1, -1, -1, -1},
        new [] {0, 7, 3, 0, 10, 7, 0, 9, 10, 6, 7, 10, -1, -1, -1, -1},
        new [] {10, 6, 7, 1, 10, 7, 1, 7, 8, 1, 8, 0, -1, -1, -1, -1},
        new [] {10, 6, 7, 10, 7, 1, 1, 7, 3, -1, -1, -1, -1, -1, -1, -1},
        new [] {1, 2, 6, 1, 6, 8, 1, 8, 9, 8, 6, 7, -1, -1, -1, -1},
        new [] {2, 6, 9, 2, 9, 1, 6, 7, 9, 0, 9, 3, 7, 3, 9, -1},
        new [] {7, 8, 0, 7, 0, 6, 6, 0, 2, -1, -1, -1, -1, -1, -1, -1},
        new [] {7, 3, 2, 6, 7, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {2, 3, 11, 10, 6, 8, 10, 8, 9, 8, 6, 7, -1, -1, -1, -1},
        new [] {2, 0, 7, 2, 7, 11, 0, 9, 7, 6, 7, 10, 9, 10, 7, -1},
        new [] {1, 8, 0, 1, 7, 8, 1, 10, 7, 6, 7, 10, 2, 3, 11, -1},
        new [] {11, 2, 1, 11, 1, 7, 10, 6, 1, 6, 7, 1, -1, -1, -1, -1},
        new [] {8, 9, 6, 8, 6, 7, 9, 1, 6, 11, 6, 3, 1, 3, 6, -1},
        new [] {0, 9, 1, 11, 6, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {7, 8, 0, 7, 0, 6, 3, 11, 0, 11, 6, 0, -1, -1, -1, -1},
        new [] {7, 11, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {7, 6, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {3, 0, 8, 11, 7, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {0, 1, 9, 11, 7, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {8, 1, 9, 8, 3, 1, 11, 7, 6, -1, -1, -1, -1, -1, -1, -1},
        new [] {10, 1, 2, 6, 11, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {1, 2, 10, 3, 0, 8, 6, 11, 7, -1, -1, -1, -1, -1, -1, -1},
        new [] {2, 9, 0, 2, 10, 9, 6, 11, 7, -1, -1, -1, -1, -1, -1, -1},
        new [] {6, 11, 7, 2, 10, 3, 10, 8, 3, 10, 9, 8, -1, -1, -1, -1},
        new [] {7, 2, 3, 6, 2, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {7, 0, 8, 7, 6, 0, 6, 2, 0, -1, -1, -1, -1, -1, -1, -1},
        new [] {2, 7, 6, 2, 3, 7, 0, 1, 9, -1, -1, -1, -1, -1, -1, -1},
        new [] {1, 6, 2, 1, 8, 6, 1, 9, 8, 8, 7, 6, -1, -1, -1, -1},
        new [] {10, 7, 6, 10, 1, 7, 1, 3, 7, -1, -1, -1, -1, -1, -1, -1},
        new [] {10, 7, 6, 1, 7, 10, 1, 8, 7, 1, 0, 8, -1, -1, -1, -1},
        new [] {0, 3, 7, 0, 7, 10, 0, 10, 9, 6, 10, 7, -1, -1, -1, -1},
        new [] {7, 6, 10, 7, 10, 8, 8, 10, 9, -1, -1, -1, -1, -1, -1, -1},
        new [] {6, 8, 4, 11, 8, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {3, 6, 11, 3, 0, 6, 0, 4, 6, -1, -1, -1, -1, -1, -1, -1},
        new [] {8, 6, 11, 8, 4, 6, 9, 0, 1, -1, -1, -1, -1, -1, -1, -1},
        new [] {9, 4, 6, 9, 6, 3, 9, 3, 1, 11, 3, 6, -1, -1, -1, -1},
        new [] {6, 8, 4, 6, 11, 8, 2, 10, 1, -1, -1, -1, -1, -1, -1, -1},
        new [] {1, 2, 10, 3, 0, 11, 0, 6, 11, 0, 4, 6, -1, -1, -1, -1},
        new [] {4, 11, 8, 4, 6, 11, 0, 2, 9, 2, 10, 9, -1, -1, -1, -1},
        new [] {10, 9, 3, 10, 3, 2, 9, 4, 3, 11, 3, 6, 4, 6, 3, -1},
        new [] {8, 2, 3, 8, 4, 2, 4, 6, 2, -1, -1, -1, -1, -1, -1, -1},
        new [] {0, 4, 2, 4, 6, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {1, 9, 0, 2, 3, 4, 2, 4, 6, 4, 3, 8, -1, -1, -1, -1},
        new [] {1, 9, 4, 1, 4, 2, 2, 4, 6, -1, -1, -1, -1, -1, -1, -1},
        new [] {8, 1, 3, 8, 6, 1, 8, 4, 6, 6, 10, 1, -1, -1, -1, -1},
        new [] {10, 1, 0, 10, 0, 6, 6, 0, 4, -1, -1, -1, -1, -1, -1, -1},
        new [] {4, 6, 3, 4, 3, 8, 6, 10, 3, 0, 3, 9, 10, 9, 3, -1},
        new [] {10, 9, 4, 6, 10, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {4, 9, 5, 7, 6, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {0, 8, 3, 4, 9, 7, 9, 11, 7, 9, 10, 11, -1, -1, -1, -1},
        new [] {5, 0, 1, 5, 4, 0, 7, 6, 11, -1, -1, -1, -1, -1, -1, -1},
        new [] {11, 7, 6, 8, 3, 4, 3, 5, 4, 3, 1, 5, -1, -1, -1, -1},
        new [] {9, 5, 4, 10, 1, 2, 7, 6, 11, -1, -1, -1, -1, -1, -1, -1},
        new [] {6, 11, 7, 1, 2, 10, 0, 8, 3, 4, 9, 5, -1, -1, -1, -1},
        new [] {7, 6, 11, 5, 4, 10, 4, 2, 10, 4, 0, 2, -1, -1, -1, -1},
        new [] {3, 4, 8, 3, 5, 4, 3, 2, 5, 10, 5, 2, 11, 7, 6, -1},
        new [] {7, 2, 3, 7, 6, 2, 5, 4, 9, -1, -1, -1, -1, -1, -1, -1},
        new [] {9, 5, 4, 0, 8, 6, 0, 6, 2, 6, 8, 7, -1, -1, -1, -1},
        new [] {3, 6, 2, 3, 7, 6, 1, 5, 0, 5, 4, 0, -1, -1, -1, -1},
        new [] {6, 2, 8, 6, 8, 7, 2, 1, 8, 4, 8, 5, 1, 5, 8, -1},
        new [] {9, 5, 4, 10, 1, 6, 1, 7, 6, 1, 3, 7, -1, -1, -1, -1},
        new [] {1, 6, 10, 1, 7, 6, 1, 0, 7, 8, 7, 0, 9, 5, 4, -1},
        new [] {4, 0, 10, 4, 10, 5, 0, 3, 10, 6, 10, 7, 3, 7, 10, -1},
        new [] {7, 6, 10, 7, 10, 8, 5, 4, 10, 4, 8, 10, -1, -1, -1, -1},
        new [] {6, 9, 5, 6, 11, 9, 11, 8, 9, -1, -1, -1, -1, -1, -1, -1},
        new [] {3, 6, 11, 0, 6, 3, 0, 5, 6, 0, 9, 5, -1, -1, -1, -1},
        new [] {0, 11, 8, 0, 5, 11, 0, 1, 5, 5, 6, 11, -1, -1, -1, -1},
        new [] {6, 11, 3, 6, 3, 5, 5, 3, 1, -1, -1, -1, -1, -1, -1, -1},
        new [] {1, 2, 10, 9, 5, 11, 9, 11, 8, 11, 5, 6, -1, -1, -1, -1},
        new [] {0, 11, 3, 0, 6, 11, 0, 9, 6, 5, 6, 9, 1, 2, 10, -1},
        new [] {11, 8, 5, 11, 5, 6, 8, 0, 5, 10, 5, 2, 0, 2, 5, -1},
        new [] {6, 11, 3, 6, 3, 5, 2, 10, 3, 10, 5, 3, -1, -1, -1, -1},
        new [] {5, 8, 9, 5, 2, 8, 5, 6, 2, 3, 8, 2, -1, -1, -1, -1},
        new [] {9, 5, 6, 9, 6, 0, 0, 6, 2, -1, -1, -1, -1, -1, -1, -1},
        new [] {1, 5, 8, 1, 8, 0, 5, 6, 8, 3, 8, 2, 6, 2, 8, -1},
        new [] {1, 5, 6, 2, 1, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {1, 3, 6, 1, 6, 10, 3, 8, 6, 5, 6, 9, 8, 9, 6, -1},
        new [] {10, 1, 0, 10, 0, 6, 9, 5, 0, 5, 6, 0, -1, -1, -1, -1},
        new [] {0, 3, 8, 5, 6, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {10, 5, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {11, 5, 10, 7, 5, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {11, 5, 10, 11, 7, 5, 8, 3, 0, -1, -1, -1, -1, -1, -1, -1},
        new [] {5, 11, 7, 5, 10, 11, 1, 9, 0, -1, -1, -1, -1, -1, -1, -1},
        new [] {10, 7, 5, 10, 11, 7, 9, 8, 1, 8, 3, 1, -1, -1, -1, -1},
        new [] {11, 1, 2, 11, 7, 1, 7, 5, 1, -1, -1, -1, -1, -1, -1, -1},
        new [] {0, 8, 3, 1, 2, 7, 1, 7, 5, 7, 2, 11, -1, -1, -1, -1},
        new [] {9, 7, 5, 9, 2, 7, 9, 0, 2, 2, 11, 7, -1, -1, -1, -1},
        new [] {7, 5, 2, 7, 2, 11, 5, 9, 2, 3, 2, 8, 9, 8, 2, -1},
        new [] {2, 5, 10, 2, 3, 5, 3, 7, 5, -1, -1, -1, -1, -1, -1, -1},
        new [] {8, 2, 0, 8, 5, 2, 8, 7, 5, 10, 2, 5, -1, -1, -1, -1},
        new [] {9, 0, 1, 5, 10, 3, 5, 3, 7, 3, 10, 2, -1, -1, -1, -1},
        new [] {9, 8, 2, 9, 2, 1, 8, 7, 2, 10, 2, 5, 7, 5, 2, -1},
        new [] {1, 3, 5, 3, 7, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {0, 8, 7, 0, 7, 1, 1, 7, 5, -1, -1, -1, -1, -1, -1, -1},
        new [] {9, 0, 3, 9, 3, 5, 5, 3, 7, -1, -1, -1, -1, -1, -1, -1},
        new [] {9, 8, 7, 5, 9, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {5, 8, 4, 5, 10, 8, 10, 11, 8, -1, -1, -1, -1, -1, -1, -1},
        new [] {5, 0, 4, 5, 11, 0, 5, 10, 11, 11, 3, 0, -1, -1, -1, -1},
        new [] {0, 1, 9, 8, 4, 10, 8, 10, 11, 10, 4, 5, -1, -1, -1, -1},
        new [] {10, 11, 4, 10, 4, 5, 11, 3, 4, 9, 4, 1, 3, 1, 4, -1},
        new [] {2, 5, 1, 2, 8, 5, 2, 11, 8, 4, 5, 8, -1, -1, -1, -1},
        new [] {0, 4, 11, 0, 11, 3, 4, 5, 11, 2, 11, 1, 5, 1, 11, -1},
        new [] {0, 2, 5, 0, 5, 9, 2, 11, 5, 4, 5, 8, 11, 8, 5, -1},
        new [] {9, 4, 5, 2, 11, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {2, 5, 10, 3, 5, 2, 3, 4, 5, 3, 8, 4, -1, -1, -1, -1},
        new [] {5, 10, 2, 5, 2, 4, 4, 2, 0, -1, -1, -1, -1, -1, -1, -1},
        new [] {3, 10, 2, 3, 5, 10, 3, 8, 5, 4, 5, 8, 0, 1, 9, -1},
        new [] {5, 10, 2, 5, 2, 4, 1, 9, 2, 9, 4, 2, -1, -1, -1, -1},
        new [] {8, 4, 5, 8, 5, 3, 3, 5, 1, -1, -1, -1, -1, -1, -1, -1},
        new [] {0, 4, 5, 1, 0, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {8, 4, 5, 8, 5, 3, 9, 0, 5, 0, 3, 5, -1, -1, -1, -1},
        new [] {9, 4, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {4, 11, 7, 4, 9, 11, 9, 10, 11, -1, -1, -1, -1, -1, -1, -1},
        new [] {0, 8, 3, 4, 9, 7, 9, 11, 7, 9, 10, 11, -1, -1, -1, -1},
        new [] {1, 10, 11, 1, 11, 4, 1, 4, 0, 7, 4, 11, -1, -1, -1, -1},
        new [] {3, 1, 4, 3, 4, 8, 1, 10, 4, 7, 4, 11, 10, 11, 4, -1},
        new [] {4, 11, 7, 9, 11, 4, 9, 2, 11, 9, 1, 2, -1, -1, -1, -1},
        new [] {9, 7, 4, 9, 11, 7, 9, 1, 11, 2, 11, 1, 0, 8, 3, -1},
        new [] {11, 7, 4, 11, 4, 2, 2, 4, 0, -1, -1, -1, -1, -1, -1, -1},
        new [] {11, 7, 4, 11, 4, 2, 8, 3, 4, 3, 2, 4, -1, -1, -1, -1},
        new [] {2, 9, 10, 2, 7, 9, 2, 3, 7, 7, 4, 9, -1, -1, -1, -1},
        new [] {9, 10, 7, 9, 7, 4, 10, 2, 7, 8, 7, 0, 2, 0, 7, -1},
        new [] {3, 7, 10, 3, 10, 2, 7, 4, 10, 1, 10, 0, 4, 0, 10, -1},
        new [] {1, 10, 2, 8, 7, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {4, 9, 1, 4, 1, 7, 7, 1, 3, -1, -1, -1, -1, -1, -1, -1},
        new [] {4, 9, 1, 4, 1, 7, 0, 8, 1, 8, 7, 1, -1, -1, -1, -1},
        new [] {4, 0, 3, 7, 4, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {4, 8, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {9, 10, 8, 10, 11, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {3, 0, 9, 3, 9, 11, 11, 9, 10, -1, -1, -1, -1, -1, -1, -1},
        new [] {0, 1, 10, 0, 10, 8, 8, 10, 11, -1, -1, -1, -1, -1, -1, -1},
        new [] {3, 1, 10, 11, 3, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {1, 2, 11, 1, 11, 9, 9, 11, 8, -1, -1, -1, -1, -1, -1, -1},
        new [] {3, 0, 9, 3, 9, 11, 1, 2, 9, 2, 11, 9, -1, -1, -1, -1},
        new [] {0, 2, 11, 8, 0, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {3, 2, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {2, 3, 8, 2, 8, 10, 10, 8, 9, -1, -1, -1, -1, -1, -1, -1},
        new [] {9, 10, 2, 0, 9, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {2, 3, 8, 2, 8, 10, 0, 1, 8, 1, 10, 8, -1, -1, -1, -1},
        new [] {1, 10, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {1, 3, 8, 9, 1, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {0, 9, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {0, 3, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
        new [] {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1}
    };
}
