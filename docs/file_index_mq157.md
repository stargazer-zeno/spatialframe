# MQ157 文件索引

列出本轮新增的公开文件。用于核对来源判断及离线词表匹配，运行方式和证据边界见[研究记录](../reports/mq157_hands/README.md)。不含图片、逐条标注或设备凭据。

|文件|用途和输入输出|状态|
|---|---|---|
|[scripts/mq157_vocabulary.py](../scripts/mq157_vocabulary.py)|校验三份官方类别词表并对照 MQ156 两组物名，输出新 JSON。|可复算|
|[tests/test_mq157_vocabulary.py](../tests/test_mq157_vocabulary.py)|用合成行验证持物筛选、重复、歧义、严格名称和版本变化处理。|可运行|
|[reports/mq157_hands/protocol.md](../reports/mq157_hands/protocol.md)|指定资料范围、不可用输入及继续条件。|已封存|
|[reports/mq157_hands/revisions.json](../reports/mq157_hands/revisions.json)|记录 GitHub 公开资料的固定提交与文件对象号。|已核对|
|[reports/mq157_hands/match.json](../reports/mq157_hands/match.json)|由词表程序生成的来源摘要、词表交集和既有 HICO 人对计数。|已复算|
|[reports/mq157_hands/README.md](../reports/mq157_hands/README.md)|汇总手物关系、人物归属和数据许可的证据、局限及复核命令。|当前报告|
|[本页](file_index_mq157.md)|提供公开文件导航。|当前索引|
