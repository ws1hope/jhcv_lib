# 盘卷位置快照接口（JHMVDetect.dll）

> 适用：`tedai_juanqu` camera0。盘卷出生拿到号后，**每帧**都能查到 id + 实时坐标。

## 1. 接口

```c
typedef struct ReelPositionEvent {
    long long reel_id;        // 完整盘卷号，如 20261106007
    int order_number;         // 当天序号（与出生事件一致）
    int station_number;       // 工位 1 / 2
    int region;               // 0=存在区，1=离开区
    int x, y;                 // 本帧框中心坐标
    int width, height;
    long long time_ms;        // 本帧 Unix 毫秒
} ReelPositionEvent;          // 默认 Pack 下 48 字节

// 返回写入条数（0..20）；buf=NULL 或 max_count<=0 返回 0
int MV_SDK_GetReelPositions(ReelPositionEvent* buf, int max_count);
```

## 2. C# 声明

```csharp
[StructLayout(LayoutKind.Sequential)]      // 默认 Pack，不要改成 Pack=1
public struct ReelPositionEvent
{
    public long reel_id;
    public int order_number;
    public int station_number;
    public int region;
    public int x;
    public int y;
    public int width;
    public int height;
    public long time_ms;
}

[DllImport("JHMVDetect.dll", CallingConvention = CallingConvention.StdCall)]
public static extern int MV_SDK_GetReelPositions(
    [Out] ReelPositionEvent[] buf, int maxCount);
```

启动自检：`Debug.Assert(Marshal.SizeOf<ReelPositionEvent>() == 48);`

## 3. 每帧调用

紧跟在 `Detect_2` 之后调用一次：

```csharp
IntPtr img = MV_SDK_ReelExportTargetTrack_Detect_2(buf, w, h, ch, inParams, out outRes);

var positions = new ReelPositionEvent[32];     // 上限 20，32 留余量
int n = MV_SDK_GetReelPositions(positions, positions.Length);
for (int i = 0; i < n; i++)
{
    var p = positions[i];
    // p.reel_id + p.x/p.y 就是这一帧"带 id 的坐标"
    ReportPosition(p.reel_id, p.station_number, p.region,
                   p.x, p.y, p.width, p.height, p.time_ms);
}
```

## 4. 语义速查

| 项 | 说明 |
|---|---|
| 快照式 | 返回**最近一次成功 `Detect_2`** 的全量，无队列；漏调一帧不丢数据 |
| 覆盖范围 | 出生后**每一帧**都在列表里，直到卷过离开线（发过 leave）为止；异常卷/回退卷不输出 |
| region | 0=存在区，1=离开区 |
| 容量 | 单帧最多 20 条；buf 太小截断并记日志 `[ReelPos] truncated` |
| 与老接口关系 | birth/leave 事件**继续可用**（一次性通知）；`order_number → reel_id` 映射表**不再需要**；`GetLastReelId` 依旧不要用于坐标绑定 |

## 5. 注意

- DLL 为 x64，C# 进程必须 64 位
- 快照只在内存中，进程重启清空（重启后盘卷重新赋号）
- 排查：快照条数应与日志 `[Draw] ... with_id=..` 一致；`[ReelBirth]` 起该卷进快照，`[ReelEvent] leave` 后消失
- 快照内容变化时 DLL 会写一行 `[ReelPos] count=.. exist=[id(x,y),..] leave=[id(x,y),..]`，可直接核对每一帧快照里的 reel_id 与中心坐标
