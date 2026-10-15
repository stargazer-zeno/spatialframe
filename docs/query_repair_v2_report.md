# 查询语义审查与最小工具修复 v2

用途：交付40图助手诊断审查、独立查询修复、训练CPU逐题比较和实验2数据准备。使用方式：先读结论与限制，逐项证据见链接；当前交接见[progress](progress.md)，运行条件见[新版协议](../configs/query_repair_v2_protocol.json)。

## 完成范围与证据边界

2026-10-15用户明确将本次40图人工盲查调整为Codex逐图视觉审查，原因是继续诊断而不等待用户逐张确认。只适用于本次诊断，不改变历史标注、不替代未来批次人工抽检或最终独立评价。旧协议和旧审计产物原样保留；新记录全部为`assistant_visual_review`、`human_review=null`、`evidence_verified=false`。

按既有sampling顺序实际查看40张原图及28张可用自动叠图；其余12图原工具unavailable，没有伪造叠图。[第一遍逐图记录](../artifacts/query_repair_v2/first_pass.json)保存题意、目标、主体、框点、不确定性、原图和观察SHA256。以八张每页五例的原图／自动图并排材料查看，[材料哈希](../artifacts/query_repair_v2/viewed_sheets.json)绑定实际查看的PNG；生成器只读取盲查包与原图。低分辨率或遮挡不作强判，未重新赋予任何身体侧别标签。

第一遍冻结SHA256为`96980e10fad451a49ccd7f8f392902350ab8a313cc82ef68d1efb7a363e707ee`，见[冻结记录](../artifacts/query_repair_v2/first_pass_freeze.json)。遵照启动要求读progress时已接触整体统计，因此不是完全无先验盲审；冻结前没有读取逐例gold、C0/ST答案、纠错类别或审核框。冻结后才关联旧统计和真实工具失败记录，未回填第一遍判断。

## 简洁视觉结论

|项目|40图的助手判断|
|---|---|
|问题清楚程度|34 clear，6 uncertain|
|查询语义|29遗漏限定，7明显误译，4基本保留|
|自动目标|14对应，10不对应，4 uncertain，12 unavailable|
|自动主体|25对应，1不对应，2 uncertain，12 unavailable|
|框点几何|21看似合理，1明显错误，6 uncertain，12 unavailable|

这些是助手描述性判断，不是独立准确率。遗漏限定不必然造成检测错误：例如R11遗漏服饰但手框可对应。具体问题包括R08否定弯臂变普通arm且检测到高举臂；R12球拍变ball；R17/R30/R36把“击球手”中的“手”当目标；R21把参照支撑腿当目标类别；R37后景投手限定丢失且选中前景击球者。R32插裤袋手被选成持相机手，R35提椅子手被选成提头盔手。

[冻结后关联](../artifacts/query_repair_v2/cpu/associations.json)允许多标签：36例查询转换错误，2例查询基本保留但检测/选择失败，3例几何看似合理但旧ST答案错误，21例至少一项无法判断。标签可重叠，不把它们相加，也不将关联写成因果。3例为R11/R18/R33，且均有查询限定遗漏；不能据此声称纯下游原因。12例旧unavailable的实际日志为10例ambiguous detections、1例缺失/低置信锚点、1例无有效检测；第一遍只知道缺少失败细节，后验解释另存，不篡改盲查记录。

## 独立修复与训练CPU检查

[query_repair_v2.py](../src/mirrorframe/query_repair_v2.py)提供`adapt(question)`与`AutomaticLocatorV2(image, question)`，未改`fixed_tools.py`。新入口继承旧模型加载和detect，复制旧固定流程只替换查询预检；选择、裁剪、阈值、姿态锚点、预算均不变。无ID、文件名、gold、审核框或人工描述输入，无新检测结果冒充真实观察。

- 最长物体词匹配区分球、球拍、网球拍、乒乓球拍、羽毛球拍。
- 使用末尾目标部位，分离“击球手”等主体角色；不再让主体中的“手”或参照腿优先成为目标。
- 保留已支持的抬起/举起/伸向/持物动作、服饰颜色、眼镜、前后景和人物角色。
- 否定、号码身份及不能可靠处理的关系/剩余修饰词返回明确unavailable，零底层调用，不生成肯定替代查询。`original`保留旧转换，`draft`只用于审计，失败时`queries=null`。号码识别需要额外身份能力，当前不假装DINO可靠读取球衣号。

[640条逐项变化](../artifacts/query_repair_v2/cpu/train_changes.jsonl)、[分类汇总](../artifacts/query_repair_v2/cpu/train_summary.json)、[输入/源码哈希](../artifacts/query_repair_v2/cpu/cpu_manifest.json)均已生成；只用冻结main train问题，不按旧dev表现调整规则。640题/320图中40条可表达、600条显式unavailable，**6.25%是查询可表达覆盖率，不是工具可用率**。可表达条目中32条主体文本改变、32条目标文本改变，2条完全不变；类别重叠。14条带否定的训练题全部明确拒绝。旧ball误配球拍共26题，新可执行球拍类共16题（后者包括原本正确的网球拍，不等同修复了16个错误）。

最小保守实现覆盖率很低，这是实际限制；没有为了提高调用率丢弃未知限定，也没有根据旧dev放宽规则。是否提升定位/答案是未检验假设。测试中的框点为合成后端契约测试，不是模型实验。没有运行旧dev、九组评价、SFT、GRPO或大模型扫描。

CPU入口及后续真实定位调用方式：

```bash
conda run -n spatialframe python -m mirrorframe.query_repair_v2 --question '红衣运动员的握球拍的手属于其自身的左侧还是右侧？'
# 仅在后续真实工具验收时使用既有模型路径，不触发下载：
conda run -n spatialframe python -m mirrorframe.query_repair_v2 --question '男子的拿球的手属于其自身的左侧还是右侧？' --image IMAGE --grounding LOCAL_DINO_DIR --pose LOCAL_RTMW_FILE
# CPU审计拒绝覆盖既有输出；重建用新目录：
conda run -n spatialframe python scripts/audit_query_repair_v2.py --out /tmp/query_repair_cpu_recheck
conda run -n spatialframe python scripts/render_query_review_v2.py --out /tmp/query_review_sheets_recheck
```

## 新来源真实库存与缺额

仓库已有v1/v2/v3已接收数据与reserve均属历史来源；`data/manifests/new_sources.template.csv`只有表头，没有新的80图清单或许可/来源去重验收。未将这些旧数据改名。公开检索后登记9个具体Commons文件（8照片+1视频），逐文件API已取得许可/作者/下载URL和远端SHA1，详见[库存](../artifacts/query_repair_v2/sources/inventory.json)。页面许可声明不是作者权利和来源独立性的最终认证。

|候选|来源与页面许可|实际状态|
|---|---|---|
|W01|[Tennis Player in Action](https://commons.wikimedia.org/wiki/File:Tennis_Player_in_Action.jpg)，CC BY-SA 4.0|已下载/验SHA1，实为乒乓球；多人手部遮挡，待标注|
|W02|[The player](https://commons.wikimedia.org/wiki/File:The_player.jpg)，CC BY-SA 2.0|已下载/验SHA1；助手查看为后脑特写，排除不可见手脚|
|W03|[Isometric walking](https://commons.wikimedia.org/wiki/File:A_man_doing_Isometric_walking.jpg)，CC0|原图HTTP429，未查看/未去重|
|W04|[Fit walking](https://commons.wikimedia.org/wiki/File:Fit_walking.webmhd.webm)，CC BY-SA 3.0|视频线索，未下载/抽帧；整视频只能作为一个连通来源|
|W05|[Caroline Vis](https://commons.wikimedia.org/wiki/File:Caroline_Vis.jpg)，CC BY-SA 3.0|原图HTTP429，未查看/未去重|
|W06|[Murray and towel girl](https://commons.wikimedia.org/wiki/File:Murray_and_towel_girl.JPG)，CC BY-SA 3.0|已下载/验SHA1，持拍手可见但人物重叠，待标注|
|W07|[Ed Richards kicking](https://commons.wikimedia.org/wiki/File:Ed_Richards_kicking.4.jpg)，CC BY-SA 4.0|原图HTTP429，未查看/未去重|
|W08|[Jeremy Cameron kicking](https://commons.wikimedia.org/wiki/File:Jeremy_Cameron_kicking.jpg)，CC BY-SA 4.0|原图HTTP429，未查看/未去重|
|W09|[Warinerbeijing](https://commons.wikimedia.org/wiki/File:Warinerbeijing.jpg)，CC BY-SA 3.0|已下载/验SHA1，多人跑步/跌倒，待确认目标可回答性|

4张实际下载图均已查看，[初步助手可见性记录](../artifacts/query_repair_v2/sources/visual_triage.json)不作为新批次接收。对历史完整MirrorQA图像库5470图完成SHA256及原向/镜像64位dHash筛查，无读取失败；4张候选无精确相同或距离≤6的候选，最近距离分别16/11/15/15。该筛查不能排除裁剪、连拍、同事件或同视频；历史原始URL/视频身份不全，**来源隔离均未通过**，不能称为“已去重的新来源数据”。候选之间及同作者/赛事连通分组仍待核查。

接受库存为**0/80图、0/160题**，四格每格仍缺20图。现有4张下载图中1张因不可见部位排除，3张仅待核候选，4张下载失败，1视频线索；没有用9个URL冒充9张合格源图。原图缓存位于库存记录的`artifacts/runs/..._source_inventory/`，不入普通Git；可用URL、远端SHA1及本地SHA256重取，紧凑库存随Git。许可要求逐文件保留署名、许可链接及衍生修改说明，不能把Commons数据库CC0当作所有照片许可。

具体采集顺序：先完成现有候选下载/身份核查，再从Commons持拍/持物与跑步/踢球/滑冰类别登记至少160个不同原始事件或独立作品候选（是采集目标，非现有库存）；保留检索条件、页面版本、作者、原始URL、视频ID和全部排除理由。不得按模型正确率挑图。来源连通组、原图/镜像/裁剪近重复复核后，只从题意和几何清楚的条目分四格，再按冻结种子20261015与来源ID的SHA256排序各取20图。不得用同视频多帧补80个独立来源。

新批次仍自动预标注+助手监督，冻结顺序后每连续20条随机人工抽1条、尾组也抽，种子20261005；有标签/有效性错误则整组人工复查。实际human_review和组批准分开保存，未解决的身体身份、几何或题意不得接收。40图授权不能替代此步骤。

## 实验2执行前仍缺的具体条件

设计继承原9组C0、OLD/NEW_CT、OLD/NEW_ST、OLD/NEW_FIXED、EMPTY_ST、EMPTY_FIXED，以及同checkpoint、相同像素/输出预算、主要比较与门槛；只版本化记录本次审查授权和保守适配器，不修改旧设计产物。

1. 80合格新源/160题及四格各20图清单、原图哈希；当前接受数为零。
2. 来源/视频/赛事连通组与历史train/reserve/dev隔离证据，裁剪近重复复核；429失败图的原图、许可署名记录仍待补全。
3. 实际框点、匿名锚点、身体身份、可回答性、body/screen题对及必要人工抽检/扩审记录；当前未创建接受标签。
4. 九组完整runner与旧/新/空观察对照接线、真实定位smoke和失败路径验收。当前交付的是独立定位入口及合成契约测试，未宣称九组runner已就绪。
5. 首次推理前冻结源码快照、问题/图像/提示/渲染器/工具/模型/adapter/预算哈希及执行清单；复用既有有效模型，检查可访问性和环境，临运行查单张空闲GPU，最多等60秒。

本轮仅准备，九组正式评价没有启动。下一唯一优先动作：按上述采集顺序建立可证明来源隔离的候选集并完成新批次标注接收，先解决80图缺额；不要在旧dev上继续放宽查询规则。

## 验收

新增9项CPU测试覆盖肯否定、最长物体词、动作/服饰/主体、显式失败、末尾目标部位、无gold接口、旧源码SHA不变、相同后端裁剪/选择/锚点流、冻结助手审查来源。交付前完整命令`conda run -n spatialframe python -m unittest discover -s tests -v`通过145项（13.894秒），[日志](../artifacts/query_repair_v2/tests_delivery.log)与[交付校验](../artifacts/query_repair_v2/delivery.json)保留证据；旧/新定位流程除预检替换外AST一致。没有新模型推理，不能以单元测试通过代替实验收益。
