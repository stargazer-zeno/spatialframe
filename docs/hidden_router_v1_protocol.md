# 完整隐藏表示收益路由 v1

用途：前瞻检验公开前答案隐藏向量是否提供强置信度路由之外的工具收益信息。使用：OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 PYTHONPATH=src python -m mirrorframe.hidden_router prepare|fit，然后run_hidden_router控制器。机器协议为artifacts/hidden_router_v1/protocol.json。

复用fit512题真实D/T与原始hidden2560向量，逐文件SHA核验，不重跑VLM提取。源图五折不变，每折只在训练部分重建7维置信度岭0.2起点。残差目标为T正确−D正确−起点收益分数；比较完整L2归一化hidden2560与原固定Gaussian投影32，训练折内中心化并按中心向量RMS范数缩放。对偶岭解采用lambda0.001/0.01/0.1/1、阈值0/0.02，共16候选，保存等价原始特征权重用于实际路由。不是高维无约束拟合，也不引入ID/gold/工具可用性/另一题答案。

候选须折外正确题数和完整正确源图均不低于现有强阈值起点，且题目更多、配对更多或调用更少之一成立，同时四折题目收益对D非负；按配对、题目、较少调用、较强正则、低维投影优先选择。无候选则保留起点，不运行新GPU采样或保留评价。训练、选择和效果评价都用相同阈值执行，不混用采样期望作为成功条件。

选中后保留Init强基线；Matched用另一表示和相同lambda/阈值/真实残差；Shuffle用相同表示/参数，但按完整源图打乱残差目标，共享原强起点。两控制不单独调参。若选型通过，实际smoke32fit题×2 Bernoulli动作，生成后奖励correct−0.005call，对残差权重做一次SGD0.005/clip1更新并独立重载；该头不参与评价。

新保留72题和固定校准106题八条件D/T/O/Init/Router/Matched/Shuffle/Router_O全部真实生成，在线为预定新保留前16题D/Router。两集合Router须严格超过D题数、配对不低于D；题数/配对均不低于三个控制且相对每个控制题目更多或调用更少；保留不低于同选择O，部分调用，实际在线可用调用/答案复现，采样梯度/重载均须通过。只许可探索性RL，无独立最终结论。CV已多轮开发暴露，保留train有历史训练暴露、身体右侧较多；evidence_verified=false。
