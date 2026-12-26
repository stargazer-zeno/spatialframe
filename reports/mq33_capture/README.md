# MQ33 · MirrorQA 脚腿原题的检测与姿态采集

用于下一次有效计算租期采集 [MQ31](../mq31_chains/README.md) 的下肢候选并核查 [MQ32](../mq32_subject/README.md) 的选人条件。已在开发机完成输入与接口检查。**没有运行神经网络前向，尚无这 369 题的真实检测、姿态覆盖或问答分数。**

[预设协议](protocol.md) · [离线检查记录](integration.json) · [入口](../../scripts/mq33_capture.py) · [测试](../../tests/test_mq33_capture.py)

## 已核对

- 核对两份训练档案的封存摘要，重新解析每个题干并核对指代类型。按 SHA256 和尺寸验证、解码 369 张不同原图，93 种尺寸。未读取答案。20 题冒烟选取每个部位、指代类型、物名组合的首题，固定顺序。
- Grounding DINO tiny 的 8 个文件与恢复清单的 a2bb814dd30d776dcf7e30523b00659f4f141c71 一致，权重文件目录可读到 990 个张量名称。RTMW 192×256 的 ONNX 与 MQ8 指纹一致。[输入校验](../../scripts/mq33_inputs.py)保存文件摘要。尚未验证远端模型装载、算子、显存或数值结果。
- [接口检查](../../scripts/mq33_interfaces.py)调用已安装的图像处理器、分词器、检测后处理与姿态坐标变换。已知位置的模拟输出在非方图上通过 9 种类别的文字和框坐标检查，以及 3 个不同裁剪区域的中心回映。第一次模拟未设置 RTMW 的格式开关，补齐与真实参数相同的设置后通过。
- [离线集成](../../scripts/mq33_check.py)在原图上注入合成框和关节，完成 369 行序列化重放和 850 次画环。该脚本只写类型为 integration-only 的检查摘要。另以 264 张历史手题图像的 RTMW 存档核对全图基线，脚、腿中点可分分别 61、84，最大间隔 65、92，双踝 83，逐项与 MQ31 相同。这些数字只验证接口。
- 19 项新增测试涵盖排序、重复框、身份交换、颜色通道、非有限值、遮挡、多人物和多物体回退、缺行与摘要不符。工具异常会中断采集。

## 真实采集的预算与边界

| 用途 | 固定题数 | 人物检测 | 额外物体检测 | 全图姿态 | 含人框姿态的总上限 |
|---|---:|---:|---:|---:|---:|
| 首次运行检查 | 20 | 20 | 9 | 20 | 180 |
| 从头采集 | 369 | 369 | 59 | 369 | 3,321 |

[工具适配](../../scripts/mq33_backends.py)使用一张指定 CUDA 卡检测，ONNX CPU 执行姿态。上限按每题 1 次全图、至多 8 次人框估算。按首次运行的载入、检测、姿态分项和实际候选量估算预算，包含读图、检查和落盘时间。两次运行记录独立，禁止拼接。没有实测耗时预测。

[选择与统计](../../scripts/mq33_routing.py)区分无人、多人未消歧、人物过多、物体缺失或不唯一、题干无法支持选择、关节缺失、双环不可分。全图、最大框、最居中、离指定物体最近、覆盖物框最高和按题干提议分开记录。后两类物体条件比较须看共同适用人群，不能把未请求物体计入检测漏失。要求完整类别词会漏掉只解码出部分名称的框。人框数量不能证明画面人数。横向极值也可能选中不符合人物类别的旁观者。

raw.jsonl 按行保留定位原始输出、区域顺序、耗时与图像绑定。diagnostics.jsonl 留给核查者，含身份映射。anonymous.jsonl 只保存各方案的匿名坐标，按原顺序对齐，供后续按方案单独取用。coverage.json 按部位和指代分组，metadata.json 保留版本与实际成本，seal.json 记录文件指纹。整批属于私有训练产物。未验证身份时使用 H 原图回退。即使有可分坐标，也只能报告假设该人物成立时的几何覆盖。不能用这些点宣称已解决正确选人或人体左右问题。

## 使用

在项目根目录使用匹配 [环境](integration.json) 的 Python 3.10。FIRST 和 SECOND 分别是 MQ31 与 MQ32 的 run 目录。MODELS 下应有 grounding-dino-tiny 和 rtmw_pose。单元测试不需要权重。离线核查需要原训练输入、模型文件和对应依赖。输出文件、采集目录均须是新路径。

```bash
python -B -m unittest discover -s tests -p 'test_mq33*.py' -v
python -B scripts/mq33_check.py "$FIRST" "$SECOND" "$MODELS" "$NEW_JSON"
```

在已核实的计算节点上设置 CUDA_VISIBLE_DEVICES 仅暴露一张获准使用的卡，先运行下列两步。采集结束也会自动执行一次回放。

```bash
python -B scripts/mq33_capture.py smoke "$FIRST" "$SECOND" "$SMOKE" --models "$MODELS"
python -B scripts/mq33_capture.py replay "$FIRST" "$SECOND" "$SMOKE"
```

检查 20 条原图绑定与类别、人体框坐标、回退、匿名位置及工具开销。若出现系统性空输出、错误词形或坐标漂移，先排查，保留原始记录。资源和接口核验通过后在新目录执行。

```bash
python -B scripts/mq33_capture.py full "$FIRST" "$SECOND" "$FULL" --models "$MODELS"
python -B scripts/mq33_capture.py replay "$FIRST" "$SECOND" "$FULL"
```
