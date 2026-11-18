# 全库存视觉问答数据集

库存 5837 张，保留 4500 张，共 7414 道题。剔除 1337 张，逐图原因见 excluded.jsonl。

人物和动物题分别读取 human_inputs.jsonl 和 animal_inputs.jsonl。按 question_id 连接 supervision.jsonl 与 observations.jsonl。训练只读取 train 划分。动物原题成绩按 question_origin 区分。原图、观察图和源记录使用 NAS 路径。逐题浏览请打开 review.html。

第三方 API 固定抽查 246 张，扩查 1234 张。本次验收记录的输入／输出 token 为 1262981／606952。历史暴露和标注来源见 sources.jsonl，数据表校验值及验收记录见 manifest.json。
