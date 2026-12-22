using UnityEngine;

/// <summary>
/// 史莱姆移动控制器：WASD 按摄像机朝向移动。
///   W = 摄像机前方（水平投影）  S = 后方
///   A = 摄像机左方              D = 右方
///
/// 自己不直接改粒子，而是把算好的世界方向交给 SlimeSimulation.SetMoveInput()，
/// 由物理脚本给每个粒子施加推力，软体整体才会一起移动。
/// </summary>
[RequireComponent(typeof(SlimeSimulation))]
public class SlimeController : MonoBehaviour
{
    [Tooltip("用哪个摄像机 determines 移动方向；留空则自动用 Camera.main")]
    public Camera viewCamera;

    [Tooltip("移动方向变化的平滑速度（越大越跟手）")]
    public float turnSmooth = 12f;

    private SlimeSimulation slime;
    private Vector3 smoothDir = Vector3.zero; // 平滑后的方向，避免瞬移感

    void Awake()
    {
        slime = GetComponent<SlimeSimulation>();
        if (viewCamera == null) viewCamera = Camera.main;
    }

    void Update()
    {
        // 1) 读 WASD -> 输入轴（也支持方向键）
        float h = Input.GetAxisRaw("Horizontal"); // A=-1, D=+1
        float v = Input.GetAxisRaw("Vertical");   // S=-1, W=+1

        Vector3 dir = Vector3.zero;
        if (viewCamera != null && (h != 0f || v != 0f))
        {
            // 2) 摄像机朝向投影到水平面（去掉 y，抬头低头不会让史莱姆飞起来）
            Vector3 camFwd = viewCamera.transform.forward;
            camFwd.y = 0f;
            camFwd.Normalize();
            Vector3 camRight = viewCamera.transform.right;
            camRight.y = 0f;
            camRight.Normalize();

            // 3) 合成方向：W/S 沿前/后，A/D 沿右/左
            dir = camFwd * v + camRight * h;
            if (dir.sqrMagnitude > 1f) dir.Normalize();
        }

        // 4) 平滑插值，转向更自然
        smoothDir = Vector3.Lerp(smoothDir, dir, turnSmooth * Time.deltaTime);
        if (smoothDir.sqrMagnitude < 0.0001f) smoothDir = Vector3.zero;

        // 5) 交给物理脚本施加推力
        slime.SetMoveInput(smoothDir);
    }

    void OnDisable()
    {
        if (slime != null) slime.SetMoveInput(Vector3.zero);
    }
}
