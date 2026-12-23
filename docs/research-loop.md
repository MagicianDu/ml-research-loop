# Research Loop 的研究流程与程序进化

本次归档发布可复用的研究模块、单元测试和[跨任务结果摘要](evidence/research-loop-20261223/README.md)。共享单车示例提供可重复的候选程序和评分。其他任务提供方法与对照结果，完整实验日志和原始数据留在本地。

## 三个研究循环

| 循环 | 核心问题 | 实现与证据 |
|---|---|---|
| 定义与诊断 | 目标何时可观测，输入在预测时能否取得，失败来自数据还是算法 | [问题检查](../lib/problem_spec.py)、[划分与拟合边界](../lib/data_contract.py)、[失败归因](../lib/failure_attribution.py) |
| 假设与复核 | 哪两种解释能被同一个检验区分，在哪些条件下失效 | [判别问题](../lib/research_questions.py)、[证伪与知识记录](../lib/research_knowledge.py)、[研究图](../lib/research_graph.py) |
| 程序进化 | 选哪些父本，什么改动能产生收益，谁可以替换冠军 | [确定性算子](../lib/evolution_ops.py)、[代际搜索](../lib/evolution_search.py)、[可执行程序与谱系](../lib/program_evolution.py)、[冠军复核](../lib/champion_selection.py) |

[版本账本](../lib/version_store.py)同时记录问题 P、数据 D、工程 E、实验 X、算法 A 和知识 K。分支可以从同一历史节点开始。回退通过新增记录恢复历史版本，已花费的预算、已查看的终评数据和暂停状态继续有效。研究图按时间和访问范围投影，检查分支是否共享证据、可否合流和是否需要回访。

## 面向新任务

1. 固定可用信息、损失、开发与终评边界。为新任务提供实现 `EvolutionTask` 的评测器。候选由调用方提供，任务决定允许的程序表达式和评分方式。不要直接执行不受信任的源代码。共享单车示例使用[受限数组表达式解释器](../lib/array_program.py)。
2. 生成和验证分开。在开发期按误差定位失败条件，提出可被推翻的解释。用 [calibrate](../lib/residual_operators.py) 搜索修正树。跨任务只传运算和输入结构，在新任务重新学习阈值及叶子值。需要 28 天历史、连续六个双月校准块和一致的特征含义。
3. 在首次提名窗口锁定名单。调用 `portfolio(rows, prev, init, lo, {"risk": 0.05})` 时，`prev` 和 `init` 分别指前任与起点，`lo` 是本代首个候选索引。每行提供提名均值 `a`、六个时间块 `periods`、各对象误差 `by`、预测标识 `prediction` 和非零改动量 `effect`，以及批准均值 `b`、四个季度 `audit_blocks` 和分对象误差 `risk`。两个季度预审后只对一名入选者做后两季确认，失败不递补。终评标签和终评分数不传入。见[可执行用例](../tests/unit/test_temporal_evolution.py)。
4. 冻结所有候选及选择后再开封终评。对照固定算法、随机搜索、盲进化和上一版本。用[迁移评估](../lib/transfer_programs.py)、[机会分析](../lib/opportunity.py)、[价值校准](../lib/transfer_value.py)和[迁移保护](../lib/transfer_guard.py)区分没有机会、没有发现和选错冠军。
5. [决策逻辑](../lib/research_decision.py)读取收益区间、风险、剩余预算和可用证据。[只读复核](../lib/research_shadow.py)可以并列比较新旧建议。建议本身不会启动下一轮、授权停研或替换默认策略。

## 验证与边界

```bash
python -m pytest -q tests/unit/test_research_governance.py tests/unit/test_research_shadow.py tests/unit/test_transfer_policy.py tests/unit/test_opportunity.py tests/unit/test_native_evolution.py tests/unit/test_temporal_evolution.py tests/unit/test_program_evolution.py
```

常规测试使用构造的时序，验证回退、并发预算、候选去重、跨期条件、结构投影与冠军确认。准备好[共享单车数据](evidence/program-evolution-bike-20261130/README.md)后，可额外逐代重算全部 19 个真实程序的分数与谱系。未提供数据时该项测试跳过，运行示例不会隐式联网。

命令行 `evolve` 和 MCP 的 `program_evolution` 共享内置评测任务。其他研究模块作为 Python 接口提供，需由调用方显式选用。跨期加权和多候选裁决还没有证明能在所有新任务中稳定获益。
