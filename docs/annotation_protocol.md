# 人体四肢试点标注规范 v1

## 独立标注

两人各自使用 `artifacts/annotation/index.html`，选择不同标注者编号。第一遍不查看 `gold_private.jsonl`、模型输出或对方标注。页面显示原题，语义一律按主体自己的左右理解；若题目歧义，记录不可判原因。
界面按原始像素保存坐标，即使屏幕缩放也不使用显示坐标。红框为提问的手／脚等目标，蓝框为所属主体的可见整体。不要画对称另一侧的框。框应紧贴可见目标；无法定位不能猜。

描述目标时使用动作、物品等身份中性的描述，例如“握网球拍的手”；不要把待判断的“左手”写入目标描述。主体用衣着或图中位置区分。关节名称的left/right指解剖侧别；不可见关节设为null，不据目标答案补造关节。
可见性：visible（足够清晰）、partial（部分遮挡仍可判断）、occluded（关键结构遮挡）、uncertain（无法可靠确认）。
answerable=true须有目标框、主体框、left/right身份、两段描述；false须备注理由，身份可unknown。
难度标签：crossed、side_back、multi_subject、small、occlusion，可多选。

每题点击“保存该题并标为已提交”。导出JSONL；浏览器存储只是便利，不替代导出备份。改动字段会重置为pending。不得两人共用同一标注者编号或复制一人的结果充当第二份。

## 一致性与裁决

`mirrorframe review`要求两份文件覆盖同一个packet，不允许题目、图片、尺寸被改动。报告可回答样本身份一致率、answerable/visibility分歧、框IoU<0.5的分歧。未完成标注不进入一致率分母。
自动一致不等于金标准。所有记录仍需裁决人确认；分歧项优先。裁决之后再查看旧QA并记录冲突，不能静默将人工标注改成旧答案。

裁决文件以原标注字段为基础，增加：

```json
{
  "status": "adjudicated",
  "reviewer_ids": ["rater_a", "rater_b"],
  "adjudicator_id": "reviewer_c",
  "pair_verified": true,
  "pair_questions": {
    "body": "Which of the person's own hands is holding the racket?",
    "screen": "Is the hand holding the racket to the image-left or image-right of the midpoint between this person's shoulders?"
  }
}
```

第三名裁决人优先；人手有限时由两位标注者共同裁决并记录承担裁决的编号。上述JSON只演示新增字段，不是可直接作为样本提交的完整文件。
两题必须指向同一目标，且不在题干泄露身体身份。上肢用双肩中点，下肢用双髋中点；缺任一锚点不产生配对题。距离边界过近也不产生配对题。问题合法性由人复核，工具仅按坐标计算画面答案。

## 扩展与最终集

试点先按上下肢分层，不依据模型错误或gold筛样。补充困难图时记录选择机制，困难集与自然分布分开汇报。
新final记录来源URL/原始ID、许可、拍摄或序列分组，与全部历史图做重复审查。同人物连续帧及其变体必须在同一组。
新数据可以来自有授权的新采集或独立来源；基础模型预训练污染通常不可完全排除，应如实披露。

