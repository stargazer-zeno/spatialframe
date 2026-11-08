# SFT后回答RL：固定一轮的适应性开发对照

用途：汇总真实训练、选型和已暴露72题的固定重复评价；沿用已查看结果的72题，属于适应性开发；类别偏斜，不证明独立泛化。

计算终态：compute_complete；GPU占卡墙钟合计 19.335 小时。

三种子开发集记录（不选最佳种子）：`{"RL_20261124": {"n": 104, "correct": 85, "pair_n": 52, "pairs": 35}, "SFT_20261124": {"n": 104, "correct": 87, "pair_n": 52, "pairs": 37}, "RL_20261125": {"n": 104, "correct": 89, "pair_n": 52, "pairs": 38}, "SFT_20261125": {"n": 104, "correct": 87, "pair_n": 52, "pairs": 36}, "RL_20261126": {"n": 104, "correct": 87, "pair_n": 52, "pairs": 37}, "SFT_20261126": {"n": 104, "correct": 86, "pair_n": 52, "pairs": 36}}`

完整逐步训练曲线与CSV：artifacts/answer_refinement_v1/results/training_curves.html。

|开发复评模型/模式|正确/72|完整对/36|部署请求|
|---|---:|---:|---:|
|Init/D|62|26|0|
|Init/R|63|27|30|
|Init/RO|63|27|30|
|W_20261124/D|64|28|0|
|W_20261124/R|65|29|30|
|W_20261124/RO|65|29|30|
|RL_20261124/D|62|26|0|
|RL_20261124/R|65|29|30|
|RL_20261124/RO|63|27|30|
|SFT_20261124/D|59|23|0|
|SFT_20261124/R|64|28|30|
|SFT_20261124/RO|62|26|30|
|W_20261125/D|54|19|0|
|W_20261125/R|62|26|30|
|W_20261125/RO|60|24|30|
|RL_20261125/D|56|20|0|
|RL_20261125/R|65|29|30|
|RL_20261125/RO|64|28|30|
|SFT_20261125/D|54|19|0|
|SFT_20261125/R|63|27|30|
|SFT_20261125/RO|62|26|30|
|W_20261126/D|58|22|0|
|W_20261126/R|66|30|30|
|W_20261126/RO|64|28|30|
|RL_20261126/D|58|22|0|
|RL_20261126/R|66|30|30|
|RL_20261126/RO|65|29|30|
|SFT_20261126/D|55|19|0|
|SFT_20261126/R|66|30|30|
|SFT_20261126/RO|64|28|30|

三个种子平均及范围：`{"W/D": {"correct": {"mean": 58.666666666666664, "minimum": 54, "maximum": 64}, "pairs": {"mean": 23.0, "minimum": 19, "maximum": 28}}, "W/R": {"correct": {"mean": 64.33333333333333, "minimum": 62, "maximum": 66}, "pairs": {"mean": 28.333333333333332, "minimum": 26, "maximum": 30}}, "W/RO": {"correct": {"mean": 63.0, "minimum": 60, "maximum": 65}, "pairs": {"mean": 27.0, "minimum": 24, "maximum": 29}}, "RL/D": {"correct": {"mean": 58.666666666666664, "minimum": 56, "maximum": 62}, "pairs": {"mean": 22.666666666666668, "minimum": 20, "maximum": 26}}, "RL/R": {"correct": {"mean": 65.33333333333333, "minimum": 65, "maximum": 66}, "pairs": {"mean": 29.333333333333332, "minimum": 29, "maximum": 30}}, "RL/RO": {"correct": {"mean": 64.0, "minimum": 63, "maximum": 65}, "pairs": {"mean": 28.0, "minimum": 27, "maximum": 29}}, "SFT/D": {"correct": {"mean": 56.0, "minimum": 54, "maximum": 59}, "pairs": {"mean": 20.333333333333332, "minimum": 19, "maximum": 23}}, "SFT/R": {"correct": {"mean": 64.33333333333333, "minimum": 63, "maximum": 66}, "pairs": {"mean": 28.333333333333332, "minimum": 27, "maximum": 30}}, "SFT/RO": {"correct": {"mean": 62.666666666666664, "minimum": 62, "maximum": 64}, "pairs": {"mean": 26.666666666666668, "minimum": 26, "maximum": 28}}}`

源图配对区间（先在源图内平均种子）：`{"Init": {"mean_question_gain": 2.3333333333333335, "mean_pair_gain": 2.3333333333333335, "question_delta_ci95": [0.0, 0.06944444444444445], "pair_delta_ci95": [0.0, 0.1388888888888889]}, "SFT": {"mean_question_gain": 1.0, "mean_pair_gain": 1.0, "question_delta_ci95": [0.0, 0.032407407407407406], "pair_delta_ci95": [0.0, 0.06481481481481481]}, "W": {"mean_question_gain": 1.0, "mean_pair_gain": 1.0, "question_delta_ci95": [0.0, 0.032407407407407406], "pair_delta_ci95": [0.0, 0.06481481481481481]}, "D": {"mean_question_gain": 6.666666666666667, "mean_pair_gain": 6.666666666666667, "question_delta_ci95": [0.04166666666666666, 0.15277777777777776], "pair_delta_ci95": [0.08333333333333331, 0.3055555555555555]}, "RO": {"mean_question_gain": 1.3333333333333333, "mean_pair_gain": 1.3333333333333333, "question_delta_ci95": [0.0, 0.041666666666666664], "pair_delta_ci95": [0.0, 0.08333333333333333]}}`

观察到RL增益=True；至少两个种子的配对优势=1/3；可重复开发增益=False；区间更强支持=False。
没有超过Init/SFT时不晋升RL模型。单指标改善伴随另一指标退化只报告权衡；不把开发选型收益冒充开发复评收益。

本轮到此停止，不扩展搜索、不自动启动下一实验。模型权重、原图、完整run及源码快照保留NAS；紧凑raw压缩副本与SHA、报告和协议进入Git。
路由仍固定，RL只学习三类回答；等更新/等题目暴露不是等FLOPs。72题来源偏斜且历史暴露，不宣称独立泛化。
