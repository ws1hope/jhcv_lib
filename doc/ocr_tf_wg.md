# 九阳喷号 OCR / 脱方 / 弯钢识别服务（`ocr_tf_wg`）接口说明

> 适用服务：`ocr_tf_wg`（`POST /ocr_tf_wg`）
> 脱方和弯钢检测在各自配置模型后启用。两项检测通过 `state_flag` 返回结果。

## 1. 服务概述

对连铸坯区域的**喷号识别、脱方检测、弯钢检测**三类任务提供统一识别入口。

- 两个工位：`east_detect`（东区）、`west_detect`（西区）
- 每个工位 3 路相机，与 3 个任务**按图像顺序一一对应**：

| 顺序 | 相机 | 任务 | `state_flag` 取值 | 当前状态 |
|---|---|---|---|---|
| 第 1 张 | 喷号相机 | 喷号 OCR（目标检测 → 字符实例分割+角度矫正 → 方向分类 → OCR） | `OK` / `NG` | ✅ 可用 |
| 第 2 张 | 脱方相机 | 脱方检测 | `YES` / `NO` / `NG` / `NA` | 配置 `tuofang_model` 后启用 |
| 第 3 张 | 弯钢相机 | 弯钢检测 | `YES` / `NO` / `NG` / `NA` | 配置 `wangang_model` 后启用 |

## 2. HTTP 接口定义

| 项目 | 说明 |
|---|---|
| 请求方法 | `POST` |
| 请求路径 | `/ocr_tf_wg` |
| 请求体格式 | `application/json`（UTF-8） |
| 响应格式 | `application/json`（UTF-8） |
| 健康检查 | `GET /ocr_tf_wg/hello`，返回 200 文本 |
| 服务停止 | `GET /ocr_tf_wg/stop` |

> 默认监听 `0.0.0.0:8095`，可在 config.yaml 的 `server` 段修改。

## 3. 请求格式

```json
{
  "station_id": "east_detect",
  "picture_path": "F:/gbnum_data/original/refining_1/20260813/20260813102530123.jpg&F:/gbnum_data/original/refining_1/20260813/20260813102530568.jpg&F:/gbnum_data/original/refining_1/20260813/20260813102530999.jpg"
}
```

### 3.1 请求字段说明

| 字段 | 类型 | 必填 | 含义 |
|---|---|---|---|
| `station_id` | string | 是 | 工位编号，仅允许 `east_detect`（东区）/ `west_detect`（西区） |
| `picture_path` | string | 是 | 待识别图像路径，多张用英文字符 `&` 拼接，**固定 3 张**，按顺序为：喷号相机图、脱方相机图、弯钢相机图 |

### 3.2 请求约定

- 路径分隔符 `&` 为英文字符，路径本身中的盘符、目录分隔符（`/` 或 `\`）均可。
- 3 张图按固定顺序对应 3 个任务，**不允许调换顺序**；服务按位置取图，不做内容判别。
- 缺失的相机图保留其位置，例如 `&&wangang.jpg` 只传弯钢相机图。已启用的任务缺图返回 `NG`。
- 图像路径不存在或读取失败：该任务返回 `NG`，其 `picture_path` 字段回填请求中的原始路径，其余任务不受影响。

## 4. 返回格式

```json
{
  "station_id": "east_detect",
  "time_cost": 356.78,
  "ocr": {
    "state_flag": "OK",
    "result": "T502070832XX2672,T502070832XX2673",
    "source_path": "F:/gbnum_data/original/refining_1/20260813/20260813102530123.jpg",
    "picture_path": "D:\\OcrTfWg\\result\\east_detect\\20261126\\102530123_penma.jpg"
  },
  "tuofang": {
    "state_flag": "NA",
    "source_path": "F:/gbnum_data/original/refining_1/20260813/20260813102530568.jpg",
    "picture_path": ""
  },
  "wangang": {
    "state_flag": "NA",
    "source_path": "F:/gbnum_data/original/refining_1/20260813/20260813102530999.jpg",
    "picture_path": ""
  }
}
```

### 4.1 顶层字段说明

| 字段 | 类型 | 含义 |
|---|---|---|
| `station_id` | string | 回显请求的工位编号；请求 JSON 无法解析时为 `""` |
| `time_cost` | number | 本次请求总耗时（毫秒，含读图与推理），保留 2 位小数 |
| `ocr` | object | 喷号 OCR 任务结果（含 `result` 识别文本） |
| `tuofang` | object | 脱方检测任务结果（无 `result` 字段，检出与否看 `state_flag`） |
| `wangang` | object | 弯钢检测任务结果（无 `result` 字段，检出与否看 `state_flag`） |

### 4.2 任务节点字段说明

`ocr` 节点字段：

| 字段 | 类型 | 含义 |
|---|---|---|
| `state_flag` | string | `OK` / `NG`，语义见 4.3 |
| `result` | string | 识别结果文本（多断面逗号拼接）；`NG` 时为 `""` |
| `source_path` | string | 本次任务实际使用的输入图像路径（请求中的原路径） |
| `picture_path` | string | 标注结果图保存路径（检测框、置信度、方向标志、OCR 文本均绘制在图上）；`NG` 时回填请求原路径 |

`tuofang` / `wangang` 节点字段（两者相同，**无 `result` 字段**）：

| 字段 | 类型 | 含义 |
|---|---|---|
| `state_flag` | string | `YES` / `NO` / `NG` / `NA`，语义见 4.3 |
| `source_path` | string | 本次任务实际使用的输入图像路径（请求中的原路径） |
| `picture_path` | string | 标注结果图保存路径。未生成标注图时为空字符串或回填请求原路径。 |

### 4.3 `state_flag` 状态语义（按任务）

**`ocr`（喷号 OCR）：**

| 取值 | 含义 | 触发条件 |
|---|---|---|
| `OK` | 识别成功 | 图像读取成功且 OCR 有识别结果 |
| `NG` | 识别失败 | 图像路径为空 / 读取失败 / OCR 无识别结果 |

**`tuofang`（脱方检测）/ `wangang`（弯钢检测）：**

| 取值 | 含义 | 触发条件 |
|---|---|---|
| `YES` | 检出异常 | 脱方或弯钢判据命中 |
| `NO` | 未检出 | 检测完成，未达到异常判据 |
| `NG` | 无法判定 | 缺图、读图失败，或弯钢模型、ROI、钢坯轮廓无法用于判定 |
| `NA` | 功能未启用 | 对应模型未配置 |

### 4.4 `ocr.result` 文本格式

- 同一张图检测到**多个断面**时，各断面 OCR 文本按原图 x 坐标从左到右排序，用英文逗号 `,` 拼接。
- 单断面时即为该断面文本本身；无结果时 `result = ""`。
- 文本内容为喷号字符（数字/字母），逐字符识别后按阅读顺序拼接；方向判为 180° 的断面已自动翻转矫正并反转字符顺序。
- 方向判定流程：方向分类模型（或几何规则）给出先验 → 逐块按 0°/180° 各识别一次（`ocr_flip_retry_conf_threshold>0` 时）→ 各块按两次识别的置信度计票、票数多者决定最终方向（平票沿用先验）→ 按最终方向排列文本段并拼接。

## 5. 结果图绘制说明

`ocr.picture_path` 指向的结果图包含：

- 每个断面检测框（绿色）+ 断面序号、类别、置信度标签
- 左上角红色大字：各断面 OCR 文本
- 底部调试面板：各字符「方向矫正前 / 矫正后」缩略图对照、断面号、单字符 OCR 文本、方向标志（`d0`=正向 / `d180`=翻转）、置信度（`c最终方向/反方向`，`*`=反方向置信度更高）；标题行给出 `dir`（方向被判反纠正时带 `(fix)`）、`order`（asc/desc）、`basis`（model/geometry）与 `vote`（支持该方向的票数/投票块数）

## 6. config.yaml 配置说明

```yaml
server:
  service_name: "ocr_tf_wg"
  host: "0.0.0.0"
  port: 8095

models:
  det_model: "models/ocr_tf_wg/penma_det.onnx"        # 断面定位（目标检测）
  char_seg_model: "models/ocr_tf_wg/char_seg.onnx"    # 字符实例分割
  direction_cls_model: "models/ocr_tf_wg/direction_cls.onnx"  # 方向分类（0=正向, 1=翻转180°）
  ocr_model: "models/ocr_tf_wg/ocr.onnx"              # OCR 识别
  ocr_label: "models/ocr_tf_wg/ocr.yaml"              # OCR 字典
  wangang_model: "models/ocr_tf_wg/wangang.onnx"     # 二类语义分割，类别 1 为钢坯
  char_correction: false   # 喷号纠错（第3位固定T、第11位限定AWX），默认关
  char_dedup: true         # 字符重复定位去重（IoU>0.6 保留高置信度框）
  prefix_correction: true  # 多断面前10位逐位多数投票纠错
  # 方向 OCR 投票（>0 启用，数值只作开关）：每块按 0°/180° 各识别一次，
  # 票数多者决定方向，再按该方向排列文本段
  ocr_flip_retry_conf_threshold: 0.0  # 0=不启用，只按模型方向识别一次

inference:
  device: "gpu"            # "gpu"/"cuda" 用 GPU，其他值用 CPU

output:
  result_dir: "D:\\OcrTfWg\\result"
  log_dir: "D:\\OcrTfWg\\log"
  section_crop_dir: ""     # 断面裁剪图保存目录（空=不保存）
  char_crop_dir: ""        # 矫正后字符裁剪图保存目录（空=不保存）

# 检测 ROI：工位 -> 任务 -> roiN（数量不限），两点矩形 [[x1,y1],[x2,y2]]
# 该工位该任务未配置时整图检测；配置后仅在区域内检测，结果框坐标已映射回原图
rois:
  east_detect:
    penma:
      roi1: [[100, 200], [800, 600]]
    tuofang:
      roi1: [[0, 0], [1920, 1080]]
    wangang:
      roi1: [[0, 0], [1920, 1080]]
  west_detect:
    penma:
      roi1: [[150, 250], [850, 650]]
```

### 6.1 ROI 配置要点

- 层级为 **工位（east_detect / west_detect）→ 任务（penma / tuofang / wangang）→ roiN**。
- `roiN` 支持两点矩形和三点以上的多边形。多边形外的输入像素置黑。
- 弯钢 ROI 使用旋转后的坐标。东区逆时针旋转 90°，西区顺时针旋转 90°，其他工位保持输入方向。
- 弯钢配置多个 ROI 时逐区检测。任一区检出即返回 `YES`，所有区均成功且未检出时返回 `NO`，其余检测失败返回 `NG`。

### 6.2 弯钢判定

分割分数线性插值到 ROI 后取钢坯掩码。保留最大的连通区域，略去头尾各 2%，对左右边缘分块取中位数。沿全长比较候选拐点两侧的拟合方向，使用三种拟合长度覆盖折弯和渐进弯曲。当前阈值为中心线转角至少 0.8°、两条长边各自同向转过至少 0.4°，且两边在三个不重叠的小段上均持续偏离另一侧拟合方向。偏移阈值取 2.5 像素与候选处钢坯宽度 4% 中较大者。

### 6.3 弯钢现场诊断图

配置弯钢模型后，每个实际执行的 ROI 自动生成独立 PNG，保存在弯钢结果 JPG 同目录，文件名为 `<结果图文件名去扩展名>_debug_roiNN.png`。HTTP 服务和本地测试均保存，不需要额外开启开关。

诊断图并排展示 ROI 原图、绿色前景掩码叠加图，以及钢坯边缘和中心线。青色和紫色线段表示候选拐点前后的拟合方向，圆圈标记候选位置。右侧列出候选位置、拟合段长、转角和持续偏移量，像素数值均基于未缩放的 ROI。下方 BODY 和 TIP 图用于对照旧判据。本版判定参数为代码内常量。

现场请保留原图、结果 JPG 和对应的全部诊断 PNG，并记录人工判断（正常/弯钢及弯曲位置）。掩码在面板内为缩略显示，PNG 是诊断面板，不是可直接用于逐像素计算的原尺寸掩码。推理失败时面板显示掩码不可用及失败原因；未配置模型或输入图无法读取时不生成诊断图。

## 7. 本地测试模式

```text
# HTTP 服务模式（默认）
ocr_tf_wg.exe -c config.yaml

# 本地测试（单图或目录，不走 HTTP）
ocr_tf_wg.exe --test -c config.yaml -i image.jpg -s east_detect -o out_dir -t wangang
```

- `-s` 工位号用于选择 ROI 与结果目录；`-o` 结果输出目录（默认 `ocr_tf_wg_result`）。
- 测试模式不写服务日志；返回 JSON 与服务模式一致，`picture_path` 指向输出目录中的结果图。

## 8. 联调注意事项

1. **`state_flag` 判断**：调用方应以各任务节点内的 `state_flag` 为准；顶层无统一成败标志。
2. **`ocr` 取值**：`result` 仅在 `state_flag = "OK"` 时有意义；`NG` 时 `result` 为空字符串。
3. **`tuofang` / `wangang` 取值**：通过 `state_flag` 读取判定。`YES` 表示检出，`NO` 表示未检出，`NA` 表示未配置对应模型。
4. **结果图路径**：`picture_path` 为服务端本地路径，软件方如需展示请通过共享目录或自行约定取图方式。
5. **同一请求串行处理**：服务内部加互斥锁，并发请求将排队依次处理，`time_cost` 为实际处理耗时。
6. **日志**：每次请求与识别中间结果按日写入 `log_dir`（如 `20261126@OcrTfWg.txt`），排查误识别时结合结果图与日志定位。
