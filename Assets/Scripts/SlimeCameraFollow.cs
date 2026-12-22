using UnityEngine;

/// <summary>
/// 相机平滑跟随史莱姆：保持固定的观察方向与距离，史莱姆移动时相机跟着平移。
/// 挂在 Main Camera 上；target 留空则自动找名为 "Slime" 的物体。
/// </summary>
public class SlimeCameraFollow : MonoBehaviour
{
    [Tooltip("要跟随的史莱姆；留空自动找 Slime")]
    public Transform target;

    [Tooltip("相机相对史莱姆的偏移（保持固定观察角度）")]
    public Vector3 offset = new Vector3(0f, 2.2f, -6.5f);

    [Tooltip("跟随平滑度（越大越紧跟）")]
    public float smooth = 4f;

    void Awake()
    {
        if (target == null)
        {
            var go = GameObject.Find("Slime");
            if (go != null) target = go.transform;
        }
    }

    void LateUpdate()
    {
        if (target == null) return;
        // 用粒子软体的质心：史莱姆物体本身 transform 不动，质心才是它真实位置
        Vector3 focus = target.position;
        var sim = target.GetComponent<SlimeSimulation>();
        if (sim != null) focus = sim.CenterOfMass;

        Vector3 desired = focus + offset;
        transform.position = Vector3.Lerp(transform.position, desired, smooth * Time.deltaTime);
        transform.LookAt(focus + Vector3.up * 0.3f);
    }
}
