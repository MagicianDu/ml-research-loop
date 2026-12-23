# 共享单车提前 24 小时需求预测的程序进化实验

用华盛顿 Capital Bikeshare 的真实记录做了 6 代搜索。最终程序在第四季度每小时平均差 **56.34 次租借**，四周均值为 **61.60 次**，岭回归为 **54.20 次**。这次搜索改善了季节性预测，留出期表现最好的是岭回归。

## 任务与数据

- 输入为 Hadi Fanaee-T 发布的 UCI Bike Sharing 数据。使用原始 `hour.csv` 中 2011–2012 年的 17,379 条租借总量记录，以及 `day.csv` 中的工作日日历。仓库附有数据署名和文件摘要，原始压缩包需自行从 UCI 获取。[数据与许可](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) · [本地署名与校验值](../../../lib/benchmarks/bike_sharing_uci.LICENSE.txt)
- 每次预测一个目标小时，已知信息截止目标前 24 小时。程序可读取目标日历、24 至 672 小时前的租借量和历史工作日标志。时间差按日历小时计算。缺失的历史输入沿用此前最近同一小时的观测。缺少真实目标的时刻跳过。滚动到下一个预测时点时，此前已经观测到的需求可用。原始天气实况及用户分类计数不进入输入。
- 开发集为 2012 年 1 月 1 日至 9 月 29 日，共 6,542 个目标小时。9 月 30 日留作 24 小时间隔。留出集为 10 月 1 日至 12 月 31 日，共 2,168 个目标小时。评测预算、分割、指标和四项基线在搜索开始前确定。
- 岭回归使用 7 个历史需求值，以及小时与工作日的交叉特征。正则系数固定为 1。开发集评测前使用 2011 年 2 月 1 日至 12 月 30 日拟合。留出评测前用截至 2012 年 9 月 29 日的可用数据重新拟合一次。两次均只用各自训练期标准化。

## 六代实际结果

主指标为平均绝对误差（MAE），单位为每小时租借次数，越小越好。提案来自实际 Codex 会话，每代读取上一代开发集误差、父程序和参考程序后，编写 3 个完整的新函数。随机种子为 42，控制父程序抽样。共评测 18 个不同的新程序和 1 个初始程序，全部留下源码与评分。冻结开发集冠军后才打开第四季度。

| 代次 | 当代最低开发集 MAE | 截至该代最低 | 观察 |
|---|---:|---:|---|
| 初始 | 76.86 | 76.86 | 采用昨天同一小时的租借量 |
| 1 | 46.37 | 46.37 | 最近四周同一时刻的中间两个观测比单日稳定 |
| 2 | 44.07 | 44.07 | 加入最近同类型日的观测后，误差继续下降 |
| 3 | 44.82 | 44.07 | 三个子程序均未超过第二代冠军，原冠军继续参与搜索 |
| 4 | 43.46 | 43.46 | 汇集多个近期同类日，并限制极端观测的影响 |
| 5 | 42.79 | 42.79 | 工作周内的节假日改用近期休息日参考 |
| 6 | 42.54 | 42.54 | 按四周需求的分散程度调整近期数据权重 |

| 预测方法 | 开发集 MAE | 留出集 MAE | 留出集均方根误差 | 留出集平均偏差（预测减实际） |
|---|---:|---:|---:|---:|
| 昨日同小时（初始程序） | 76.86 | 76.61 | 127.40 | +1.92 |
| 上周同小时 | 57.33 | 72.18 | 119.99 | +17.24 |
| 过去四周同星期、同小时均值 | 48.34 | 61.60 | 106.11 | +33.25 |
| 岭回归 | 51.65 | **54.20** | **91.68** | +24.01 |
| 第六代冠军 | **42.54** | 56.34 | 98.54 | +37.80 |

冠军相对初始程序降低留出 MAE **26.46%**，相对开发集表现最好的对照（四周均值）降低 **8.55%**。后者的配对改善为每小时 **5.27 次**。以连续 7 天为块、循环重抽 2,000 次，95% 区间约为 **0.64 至 10.71 次**。相对岭回归，冠军的留出误差高 **2.14 次（3.95%）**。冠军在第四季度平均高估 **37.80 次/小时**，在开发集则平均低估 3.06 次。该区间只反映这段测试期内的波动，本次只运行了一个城市、一种预测时距和一条搜索轨迹。

Python 3.10 和 3.13 重放了包含初始程序在内的 19 个版本，得到同一个冠军和全部归档指标。另从 UCI 原始文件逐小时调用冠军 Python 函数，并用 scikit-learn 独立拟合岭回归，在 2,168 个留出小时上分别得到 56.337560 和 54.199376，与主评测器一致。

## 实现与复现

程序库每代选出开发集冠军，再从结构不同的程序中抽取父版本。每个槽位另外挑最多两个程序作参考。默认任务的候选是含局部变量、条件分支、数值运算和历史查询的 Python 函数。评测器逐元素解释允许的语法，统一处理数据和评分。所有候选按代一起提交。重复提交可恢复原结果，语法错误和重复程序保留在记录中。任务适配器可以提供自己的初始源码、开发集评分和冻结冠军后的最终评测。[程序库实现](../../../lib/program_evolution.py) · [预测评测器](../../../lib/benchmarks/bike_demand.py)

### 准备本地数据

从 [UCI 官方下载地址](https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip) 获取原始压缩包，保存到 `lib/benchmarks/bike_sharing_uci.zip`。无需解压。仓库与发布包均排除该文件。可在源码目录按下述方式准备，已有文件不会被覆盖。

```bash
python - <<'PY'
import hashlib
from urllib.request import urlopen
from lib.benchmarks.bike_demand import DATA_FILE, DATA_SHA256

with urlopen("https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip", timeout=90) as response:
    content = response.read()
if hashlib.sha256(content).hexdigest() != DATA_SHA256:
    raise ValueError("下载内容与归档摘要不符")
with DATA_FILE.open("xb") as output:
    output.write(content)
PY
```

### 离线重放

从仓库根目录使用当前源码与项目依赖。第一条命令用归档中的 18 份提案重新选择每一代父版本、重新评测、重新选择冠军，并核对完整归档。第二组命令开始一次新搜索。

```bash
python -m scripts.cli evolve replay --archive docs/evidence/program-evolution-bike-20261130/archive.json

ml-loop evolve start --runtime-root .demo_runs --run-id my-bike --generations 6 --width 3 --seed 42
ml-loop evolve ask --runtime-root .demo_runs --run-id my-bike
ml-loop evolve tell --runtime-root .demo_runs --run-id my-bike --batch-file batch.json
ml-loop evolve finish --runtime-root .demo_runs --run-id my-bike
ml-loop evolve report --runtime-root .demo_runs --run-id my-bike
```

每代重复 `ask`、`tell`。提交文件含 `ticket`（来自本代 ask）、`proposer` 和 `candidates` 数组。每个候选含 `slot`、`source`、`reason`。也可让 Codex 或 Claude 使用 MCP 的 `program_evolution` 工具执行相同阶段。在已有接口凭据的环境，`ml-loop evolve drive --runtime-root .demo_runs --run-id my-bike --provider openai` 能自动驱动一个已启动的任务，也支持 `minimax` 和显式 `--model`。这次实测由当前 Codex 会话逐代提案。

已有预测函数可在 `start` 时通过 `--seed-file` 指定。接入其他任务时，在 Python 中向 `evolve(..., task=adapter)` 和 `replay(archive, task=adapter)` 传入同一评测器。适配器提供任务名、数据及评测代码指纹、提案说明、初始程序、开发集评分函数和冠军终评函数。开发集返回的 `loss` 越小越好，可同时返回分组误差。当前命令行和 MCP 内置的任务是共享单车预测。

[冠军源码](winner.py) · [包含源码、谱系、分数和区间的完整归档](archive.json) · [DeepMind 对程序进化流程的说明](https://arxiv.org/html/2506.13131v1#S2)
