# 公平接口工具机会审计

用途：从完整1280题D/T原始输出独立复算；工具ok不代表定位正确，evidence_verified=false。

|路径|正确/1280|两题均正确/640|body|screen|身体左召回|身体右召回|
|---|---|---|---|---|---|---|
|C0_FORCED_ANSWER|1010|396|{'n': 640, 'correct': 440}|{'n': 640, 'correct': 570}|{'n': 306, 'correct': 148, 'recall': 0.48366013071895425}|{'n': 334, 'correct': 292, 'recall': 0.874251497005988}|
|FIXED|913|317|{'n': 640, 'correct': 372}|{'n': 640, 'correct': 541}|{'n': 306, 'correct': 274, 'recall': 0.8954248366013072}|{'n': 334, 'correct': 98, 'recall': 0.2934131736526946}|

|题型/标签/工具状态|题数|D正确|T正确|严格调用正例|D对T错|
|---|---|---|---|---|---|
|body/left/ok|215|114|193|84|5|
|body/left/unavailable|91|34|81|0|1|
|body/right/ok|232|207|62|0|145|
|body/right/unavailable|102|85|36|0|50|
|screen/left/ok|216|189|210|21|0|
|screen/left/unavailable|103|89|98|0|0|
|screen/right/ok|231|211|156|0|55|
|screen/right/unavailable|90|81|77|0|5|

严格纠错调用正例：105；直接回答正例：261。
互斥五类：{'direct_wrong_tool_correct': 105, 'direct_correct_tool_wrong': 205, 'both_correct': 516, 'both_wrong': 68, 'tool_unavailable': 386}；完整正确性交叉：{'direct_wrong_tool_correct': 164, 'direct_correct_tool_wrong': 261, 'both_correct': 749, 'both_wrong': 106}。
格式/unknown：{'d_format_failure': 0, 't_format_failure': 0, 'd_unknown': 0, 't_unknown': 0}。
左右分布：{'call_positive_by_gold': {'left': 105, 'right': 0}, 'available_harm_by_gold': {'left': 5, 'right': 200}, 'predicted': {'C0_FORCED_ANSWER': {'right': 783, 'left': 497}, 'FIXED': {'left': 906, 'right': 374}}}。工具后消息、回答接口与实际观察的作用尚未分离，左右偏移不能直接归因于几何定位质量；unavailable分层保留在上表。
旧162正例变化：{'total': 162, 'format_failure': 65, 'retained': 104, 'removed': 58, 'added': 1}。旧格式失败65条是缺乏合法内容错误证据的调用监督，不表示这些题都没有工具收益。
事后gold路径oracle上界：{'question_correct': 1174, 'question_n': 1280, 'pair_correct': 538, 'pair_n': 640, 'deployable': False}，不是可部署Agent成绩。
所有题都进入分母；无正例则停止训练，否则按冻结两组方案继续，不设额外收益门槛。
