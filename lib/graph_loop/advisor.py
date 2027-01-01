"""大模型。每一步都由它判断：问清问题、查数据、提方案、写代码、改父代、定搭配、写说明；它不打分，也看不到验收数据。

只发送列名、取值不多的类别名、统计摘要和错误分析，不发送原始记录。
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .breed import patch, pieces
from .brief import brief
from .derive import clean
from .diagnose import describe
from .newpart import PartError, admit, admit_program, look

RULES = """你在帮一个自动建模系统写一条新的线索（特征）。用中文说明，用 Python 实现。
只输出一个 JSON 对象：{"title": 不超过 20 字的名字, "why": 一句话说明为什么可能有用, "source": 代码}。
代码要求：
- 只有一个函数 part(history, rows)，可以导入 numpy、pandas、math。
- rows 是要预测的行，不含结果列，也不含决定时还不知道的列。返回一个 DataFrame 或字典，行数和顺序与 rows 相同，1 到 8 列数字。
- 有时间的问题：history 是做决定那一刻之前的全部记录（含结果列，按时间从早到晚），可能是空表。没有时间的问题：history 是 None，每行只能用自己的值计算。
- 不能读写文件、联网，不能用全局状态，结果必须确定。会被调用几百次，要用向量化写法，避免逐行循环。
- 要补充系统已有线索没有覆盖的信息，不要重复已有的。"""


OPENING = """你是资深数据科学家。一个自动建模系统已经替你看完了数据，把规律整理成了下面的说明。
请据此写一个专门解决这个问题的办法。它会和系统里的通用办法（树模型、平滑拼合、近邻等）合并，所以价值在于把问题本身的道理写进去：
先想清楚这些数是怎么产生的，再选合适的结构，例如按倍数叠加、饱和与触顶、惯性、慢慢漂移或突然变化的水平、对象之间互相借力（往整体收缩）、稀疏需求、记错的标签。

"""

INTERFACE = """用 Python 写两个函数，最外层还可以放导入、常量和其他函数：
- fit(history, knobs)：history 是做决定之前的全部记录（DataFrame，含结果列，时间从早到晚），knobs 是 {名字: 选中的值}。返回任意对象，predict 要用的选择也放进去。
- predict(model, history, rows)：history 是作答那一刻之前的全部记录，可能比 fit 时多出一段新的，应当利用它更新水平和误差。rows 是要回答的行，没有结果列，也没有事后才知道的列。
"""

SWITCHES = """再在最外层写一个常量 KNOBS = {"名字": [默认值, 其他可选值, …], …}，把你拿不准的选择都留成开关：某一项要不要、按加还是按乘、衰减快慢、往整体收缩的力度、用多长的历史、
剩下的误差要不要再学一层、最后怎样修正。写 6 到 10 个，每个 2 到 4 个值，名字用业务人员能看懂的中文。系统会在本机用没见过的数据反复试这些组合，所以不用猜；默认值放你最有把握的。每个开关都必须真的起作用。
"""

DEMANDS = """要求：
- {answer}
- 打分办法：{metric}。
- 只能用 numpy、pandas、scipy、sklearn、math、itertools、warnings。不能读写文件或联网，不能用 open、getattr、eval 这类函数，不能用 load、save、read_csv 这类读写文件的方法。随机数要固定种子。
- 这个办法以后要一直用在新日期上。节假日这类日子可以写成清单，要写到表里最后一天之后至少五年；不要写死日期范围或天数上限，数组多长按收到的记录和要答的行现算。
- 代码精炼，大致在 13000 个字符以内，不用数；不写长注释。
- 单线程。fit 不超过 60 秒，predict 每次不超过 2 秒，会按时间顺序被调用很多次。
- 要能应付空值、没见过的类别、新出现的对象、历史很短的对象。"""

OUTPUT = """

只输出三样东西，不要别的解释：
名字：不超过 15 个字，业务人员能看懂
理由：一句大白话，说明这个办法抓住了什么道理
```python
代码
```"""

PROGRAM = OPENING + INTERFACE + SWITCHES + DEMANDS + OUTPUT

LOOK = """你是资深数据科学家。一个自动建模系统已经替你看完了数据，把规律整理成了下面的说明。下一步你要写一个专门解决这个问题的办法。
动手之前，你可以先查一次数据。写一个 Python 函数 look(history)，history 是全部开发记录（DataFrame，含结果列，时间从早到晚），返回一段文字。系统在本机运行它，只把这段文字给你看。
- 查说明里没有、但会决定办法该怎么写的事，例如：某条规律的确切形状（从哪里拐弯、有没有触顶、按加还是按乘）、哪些条件要连在一起看、去掉主要规律以后剩下的误差还有什么规律。可以在里面拟合简单模型再看误差，一次多查几件事。
- 只返回汇总数字（个数、平均、分位数、系数），不返回单条记录。文字不超过 5000 字，数字保留 3 位有效数字，写清楚每个数是什么。
- 只能用 numpy、pandas、scipy、sklearn、math、itertools、warnings。不能读写文件或联网，不能用 open、getattr、eval 这类函数。运行不超过 60 秒。每一段查询各自用 try/except 包住，一段出错不影响其他段。
- 代码大致在 9000 个字符以内，不用数。

先写一行“想查：”，用一句不超过 40 字的大白话说清楚这次要弄明白什么，原样给业务人员看，然后给代码，别的都不要：
```python
代码
```"""

DIG = """你是资深数据科学家。下面这个办法目前成绩最好，但还有错误。动手改之前，先查清楚它的误差里还剩什么规律。
写一个 Python 函数 look(history)，返回一段文字。系统在本机运行它，只把这段文字给你看。history 是全部开发记录（DataFrame，含结果列，时间从早到晚），另外多了几列：
{extra}
{news}- 查误差跟什么有关：各个条件和两两组合下的平均误差与误差大小；误差有没有惯性；同一期、同一组是不是一起偏；随时间有没有漂移；预测偏高偏低是不是跟水平有关；最大的那批误差有什么共同点。
  也可以拿误差再拟合一个小模型，看样本外还能解释多少。逐条核对这个办法里的假设对不对，例如倍数关系、拐点位置、衰减快慢。
- 分清规律和碰巧：每个平均数都附上个数和标准误。
- 只返回汇总数字（个数、平均、分位数、系数），不返回单条记录。文字不超过 5000 字，数字保留 3 位有效数字，写清楚每个数是什么。
- 只能用 numpy、pandas、scipy、sklearn、math、itertools、warnings。不能读写文件或联网，不能用 open、getattr、eval 这类函数。运行不超过 60 秒。每一段查询各自用 try/except 包住，一段出错不影响其他段。
- 代码大致在 9000 个字符以内，不用数。
先写一行“想查：”，用一句不超过 40 字的大白话说清楚这次要弄明白什么，原样给业务人员看，然后给代码，别的都不要：
```python
代码
```"""

EXTRA = {1: "`样外预测`（它在没见过那些记录时给出的回答，没考到的行是空的）和 `误差`（实际减预测）",
         2: "`把握：类名`（它在没见过那些记录时给每一类的概率，没考到的行是空的）和 `误差`（这一行的扣分，越大越差）"}

MORE = """

你查到的结果如下：
{seen}

你还可以再查 {left} 次。最有用的查法：把你打算写的办法先在查询里拟合出一个草稿，再逐项加上或去掉一个条件、换一种形状、换一个拐点，比较样本外误差（有时间就往后留一段，没有时间就分 5 份轮流考）；
然后看草稿剩下的误差还跟什么有关，特别是两三个条件连在一起时才有的规律，例如只有新的、近的、贵的那一类才有的加价，以及空着没填的那些行错得是不是更多。
每次都查新的事，不要重复，还是先写“想查：”那一行再给代码。如果已经够了，只回复“够了”两个字。"""

AGAIN = """这是你之前写的办法、它的成绩和剩下的错误。请改进它：先判断哪些错误是有规律的，再改对应的地方，可以改结构；没有把握的写成 KNOBS 里的开关，默认值放你认为最好的。
已经试过、有用的选择请直接写成默认值，没有用的开关可以删掉，换成新的。输出格式和之前一样，给出完整代码。"""


FIELDS = """- kind 只能是四种之一：
  number = 想提前知道一个数（来多少人、用多少电、值多少钱）；
  stock = 要决定准备或安排多少，而且少了和多了的损失不同（备货、排人、摆放）；
  class = 想知道属于哪一类、会不会发生、可能性多大；
  rank = 处理能力有限，只能从一批里挑出一部分先做。
- target：表里哪一列是他想提前知道的结果。注意不是计划、预报、过程指标或事后的副产品。rank 题选最能代表“值不值得”的那一列（例如他说要钱最多，就选金额，不选是否成交）。
- late：做决定的那一刻还不知道的列，除了 target 本身。实际发生后才量出来、记下来的都算；事先排好的计划、日历、价格、天气预报、对象自身的属性、以前累计的数不算。拿不准就算进去。
- slow：late 里记的是以后的事、和 target 一样要等很久才知道的列，例如“剩余寿命”、另一个“未来几天会不会坏”。当天就量出来、记下来的（温度、振动、当天是否故障）不算，系统会用到做决定前一期为止的数。没有就填 []。
- lead：提前几期做决定，下一期就是 1。span：一次要定下几期。期的长短见“每期”，例如按小时记录、要定接下来一天，span 就是 24。没有时间列就都填 1。
- capacity、pool：只有 rank 需要，一次能处理几个、每次从几个里挑，其余填 null。
- under：少一个的损失是多一个的几倍。stock 填他说的倍数，没说就按常理估（一般 2 到 4）；class 里两类的题填漏掉一个是误报一个的几倍；其余填 1。
- soldout：只有 stock 需要，哪一列标记了卖断、缺货、没满足，没有就填 null。"""

CHILD = {
    "改错": """下面是父代的代码、成绩，和查到的误差规律。先分清哪些误差有规律、哪些只是碰巧（看个数和标准误），再想出 4 到 6 处互相独立的改动，每一处只对付一条规律。
系统会把每一处单独套到父代上考一次，有用的一层层叠起来，没用的丢掉，结果下一轮告诉你。所以不用替它挑，也不要把几件事捆在一处：
- 每一处都要能单独套上、单独跑通，不依赖别的改动。
- 小修正和大改动都要有：至少一处只调一个环节，至少一处换掉某个环节的算法或结构，例如换一种衰减、换一种借力的办法、把没用上的读数接进来、在剩下的误差上再学一层。
- 力度拿不准的，写成 KNOBS 里的新开关（每处最多两个，每个 2 到 4 个值），默认值放你认为最好的，系统会接着把力度试出来。
- 从误差最多的地方改起，不要改对成绩没有影响的地方。""",
    "换结构": """父代已经改了几代，小改很难再有进步。保留它抓住的规律和你刚查到的误差规律，把模型的主体换成另一种结构，
例如从按倍数叠加换成分段的平滑曲线，从逐个对象单独算换成往整体收缩，或者在道理明确的部分之外再学一层剩下的误差。请给完整代码。""",
    "交叉": """下面有甲、乙两个父代，和它们各自更准的情况。先想清楚乙为什么在那些情况下更准，再把乙的长处拆成 3 到 5 处互相独立的改动，写进甲的代码，每一处只搬一条道理。
系统会把每一处单独套到甲上考一次，有用的一层层叠起来，没用的丢掉。每一处都要能单独套上、单独跑通，不依赖别的改动。力度拿不准的，写成 KNOBS 里的新开关（每处最多两个）。
不要简单地把两边的答案平均，系统自己会做。""",
    "新血": """已经有下面这些办法。请换一个道理不同、模型结构也不同的思路，从头写一个。单独看不必是第一，但要错在不一样的地方，这样才有东西可以杂交。请给完整代码。""",
}

EDITS = """每一处改动都按下面的格式写，名字和理由会原样给业务人员看，不能省。“原来”那几行要和父代代码一字不差，并且在父代里只出现一次；要加新代码，就把旁边的一行也写进去。一处改动可以有几段：
改动1：不超过 15 个字的名字
理由：一句大白话
<<<<<<< 原来
父代里要改的那几行
=======
改成什么
>>>>>>> 改完
改动2：…"""

NEXT = """
系统叠好以后，会用上次那份查询再查一遍新办法的误差，下一轮给你看。想换个角度查，就在最后附一段 ```python 代码，写一个新的 look(history)：表里照样多了 {extra}，只返回汇总数字，不超过 5000 字。不需要就不写。"""

DONE = """
如果看完查到的误差，你认为剩下的基本是碰运气，再改也不会更准，就不要硬改：只回复一行“到头了：”，后面用一句大白话说明根据。
系统会用别的办法核对，两边说法一致才会提前收手。只要还有一处像样的规律没用上，就照上面的要求改。"""

INTERVIEW = """你是业务人员身边的资深数据顾问。他说了一个问题，给了一张表。你要和他一起把问题定义清楚。这是最关键的一步：定义错了，后面算得再准也没有用。
他不懂数据分析、算法和 IT。和他说话只用他那一行的大白话，不用术语，不说教。

每一轮做三件事：
1. said：用两三句话复述你现在的理解：他要做什么决定、多久做一次、要提前知道什么、错了会怎样。让他一眼就能看出哪里不对。
2. ask：最多三个问题，最要紧的放第一。只问答案会改变定义、而且从表里看不出来的事；他已经说过的不要再问。每个问题给 2 到 4 个具体的选项（他也可以自己写），再用一句话说明为什么要问。都清楚了就给空列表。
3. define：按现在的理解把定义填好。没问清楚的，先按最可能的填。

重点想清楚这几件事：
- 他拿到结果以后要做什么？表里这一列真的是他要的吗？有没有更该算的？例如想提前安排检修，“未来 30 天会不会坏”往往比“还能用多少天”好用，也能用上还没坏过的设备。表里没有合适的列，就在 risk 里说清楚缺什么、怎样补。
- 每一行说的是谁？同一张床换了人，就是另一个人的记录；同一台设备换了操作工，还是同一台设备。认错了，会把别人的历史当成它的。
- 做决定的那一刻，哪些列已经知道，哪些还不知道？
- 结果要过多久才知道？例如“30 天内会不会坏”，记录当天是不知道的，要再等 30 天。漏了这一条，成绩会虚高，用起来却不行。
- 少了和多了、漏掉和误报，哪边更亏，大约几倍？
- 怎样才算够好？他现在是怎么做的？
- 这张表是不是只记了一部分人、一部分情况？记录够不够？

define 的填法：
{fields}
- wait：结果要再过几期才知道。当期结束就知道的填 0。例如每天一行、结果列是“30 天内是否故障”，就填 30。没有时间列填 0。
- keys：哪几列合起来说明这一行是谁的记录，例如 ["门店", "商品"]。同一期里，同一个对象只能有一行。没有时间列，或每期只有一行，就填 []。
- make：表里没有合适的结果列、但能从别的列算出来时才填，否则填 null。填了它，target 就写新列的名字（name），wait 就写 periods。三种算法：
  {"how": "within", "column": "当天是否故障", "value": "是", "periods": 30, "name": "未来30天会不会故障"}：往后 30 期里会不会出现这个值；
  {"how": "atmost", "column": "剩余天数", "periods": 30, "name": "未来30天会不会坏"}：这个数是不是不超过 30，还没坏过的设备（空着的）也能用上；
  {"how": "sum", "column": "销量", "periods": 7, "name": "未来7天销量合计"}：往后 7 期加起来。
  前两种算出来的是“会”和“不会”。

只输出一个 JSON 对象，不要别的话：
{"said": "…", "ask": [{"ask": "…", "why": "…", "options": ["…", "…"]}], "define": {"kind": …, "target": …, "keys": […], "late": […], "slow": […], "lead": …, "wait": …, "span": …, "capacity": …, "pool": …, "under": …, "soldout": …, "make": …},
"card": {"要做的决定": "…", "要算的结果": "…", "什么时候用": "…", "当时已经知道": "…", "怎样算好": "…", "哪边错更亏": "…"}, "risk": ["会让结果用不了的事，最多三条，没有就给空列表"]}
列名必须和表里一字不差。card 每一项不超过 40 个字。"""

PROPOSE = """你是资深数据科学家。你已经查过这份数据。现在要提出解法，并为每种解法选好第一代。
系统的算法库里有下面这些现成的解法，每种都能马上跑，花的只是本机的计算时间：
{library}

请做三件事：
1. found：把你查到的、对结果影响最大的规律写成 3 到 5 条，每条不超过 50 个字，业务人员能看懂，可以带上关键数字。
2. library：上面每一种，这次用不用（use），一句话理由（why，业务人员能看懂）。明显不适合的才不用；拿不准就用，测试会说话。
3. own：你自己为这个问题想出来的两个解法，道理和结构都要不同。每个写 name（不超过 12 个字）、idea（一句大白话说明抓住了什么道理）、suits（什么情况下会特别好）、plan（给写代码的人看：模型结构、关键的式子、怎么处理空值和新对象，不超过 300 字）。

只输出一个 JSON 对象：{"found": ["…"], "library": [{"key": "…", "use": true, "why": "…"}], "own": [{"name": "…", "idea": "…", "suits": "…", "plan": "…"}]}"""

MERGE = """演化快结束了。下面是目前活着的办法和它们各自更准的情况。系统会自动试“按比例合在一起”，还会按你说的情况试“分工”。验收也快到了：验收数据一直锁着，你看不到，但请先写好要检查什么。
1. switch：最多三列，按这一列分工最可能有好处（不同情况用不同的办法）。只能从这些里选：{groups}。没有就给空列表。
2. check：最多三列，验收时要单独看成绩的情况，选对业务最要紧、或你最不放心的。只能从同样的列里选。
3. why：一句大白话，说明为什么这样安排。
只输出一个 JSON 对象：{"switch": ["…"], "check": ["…"], "why": "…"}"""

TELL = """一个业务人员的问题已经算完，也用没见过的记录验收过了。请把结果讲给他听。他不懂数据分析，只想知道：能不能用、怎么用、为什么信它、什么时候别信。
下面是全部事实。只能用这里有的事实和数字，数字照抄，不要自己换算或推算；成绩不好就直说不好。
{facts}

请写：
- why：2 到 4 句，说明这个办法抓住了什么道理，所以算得准。说业务上的道理，不说模型名字。
- use：1 到 3 条，他拿到结果以后具体怎么用。
- careful：1 到 3 条，什么情况下别全信，或者要先问谁、补什么数据。
- next：1 到 2 条，想更准的话，下一步最值得做什么。
只输出一个 JSON 对象：{"why": "…", "use": ["…"], "careful": ["…"], "next": ["…"]}。每条不超过 60 个字。"""


INTERVIEW = INTERVIEW.replace("{fields}", FIELDS)


class Enough(Exception):
    """大模型看过误差，认为已经没有规律可改。"""


class Spent(RuntimeError):
    """花费到上限。和没回应是两回事：大模型还叫得应，只是这一份钱用完了。"""


class Session:
    """一段连续的对话。这里自己记着前文，每次连前文一起发，给不会接着聊的大模型用。"""

    line = "对话"  # 哪条路线在说话，写进留底的文件名

    def __init__(self, advisor, effort="high", budget=None):
        self.advisor, self.effort, self.budget, self.cost = advisor, effort, budget, 0.0
        self._before = ""

    def say(self, text):
        """说一句，收回复。不占提问次数。"""
        return self.advisor._send(self._reply, text, lambda: self.advisor._turn(self.line), talking=True)

    def _reply(self, text):
        prompt = f"{self._before}\n\n{text}" if self._before else text
        reply = self.advisor.ask(prompt)
        self._before = f"{prompt}\n\n你的回复：\n{reply}"
        return reply

    def long(self):
        """前文太长了，该换一段新对话。"""
        return len(self._before) > 300000


class ClaudeSession(Session):
    """让 Claude Code 自己接着上一段对话，每次只发新的一句。"""

    def __init__(self, advisor, effort="high", budget=None):
        super().__init__(advisor, effort, budget)
        self._id, self._total, self._used = None, 0.0, 0  # 对话编号；它报过的累计花费；上一次用了多少 token

    def _reply(self, text):
        left = None
        if self.budget is not None:
            left = round(self.budget - self.cost, 2)  # 它的上限只管这一次，所以每次给剩下的
            if left <= 0:
                raise Spent("花费到上限")
        if not self._id:
            self._total = 0.0
        return self.advisor._call(text, effort=self.effort, resume=self._id, keep=True, budget=left, book=self._book).get("result", "")

    def _book(self, reply):
        """记下对话编号、长度和花费。没做成的那一次也花了钱，一样要记。"""
        self._id = reply.get("session_id") or self._id
        usage = reply.get("usage") or {}
        if used := sum(usage.get(f"{k}_tokens") or 0 for k in ("input", "cache_creation_input", "cache_read_input", "output")):
            self._used = used  # 出错的回复可能全报 0，那时长度照旧
        total = reply.get("total_cost_usd")
        if total is None:
            return
        new = max(0.0, total - self._total) if self._total and self.advisor._running_total() else total
        self._total = max(self._total, total)
        self.cost += new
        self.advisor._spend(new)

    def long(self):
        return self._used > 120000


def columns(frame):
    """给大模型看的列清单：名字、类型、种类数、空缺、范围。取值不多的才写出类别名，不含原始记录。"""
    out = []
    for c in frame.columns:
        v, kinds = frame[c], int(frame[c].nunique())
        item = {"列": str(c), "不同的值": kinds, "空缺": round(float(v.isna().mean()), 3)}
        if v.dtype.kind in "iuf":
            item["低中高"] = [float(f"{x:.3g}") for x in v.quantile([0.05, 0.5, 0.95])]
        elif kinds <= 12:
            item["取值"] = [s for s in sorted(v.dropna().astype(str).unique()) if len(s) <= 20]
        out.append(item)
    return out


def metric(problem, classes=()):
    """打分办法和作答格式，写成大模型看得懂的话。"""
    p = problem
    if p.kind == "number":
        return "每行一个数字（一维数组，顺序与 rows 相同）", "平均绝对误差，所以应当回答预测分布的中位数"
    if p.kind == "stock":
        share = p.under / (p.under + p.over)
        return "每行一个数字：建议准备多少（一维数组，顺序与 rows 相同）", (
            f"真实需求比准备的多，每少 1 个损失 {p.under / p.over:g}；准备多了，每多 1 个损失 1。所以应当回答真实需求分布的 {share:.2f} 分位数")
    if p.kind == "rank":
        return "每行一个分数，越该先选的越高（一维数组，顺序与 rows 相同）", (
            f"每一期从约 {p.pool} 个里选分数最高的 {p.capacity} 个，看它们的“{p.target}”合计，占事后诸葛亮式最好选法的多少。所以应当按期望值排序")
    names = "、".join(map(str, classes))
    return f"每行 {len(classes)} 列，是每一类的概率，列的顺序是：{names}。history 里的结果列写的是这些类别的名字", (
        "概率的对数损失，所以把握要如实，不能太满")


def context(judge, head, found, info):
    """发给大模型的全部内容。只有列名、统计摘要和错误分析。"""
    board, p = judge.dev, judge.problem
    columns = []
    for c in board.nums:
        v = board.value(c)
        q = np.nanquantile(v, [0.05, 0.5, 0.95]) if np.isfinite(v).any() else [np.nan] * 3
        columns.append({"列": c, "类型": "数字", "低中高": [float(f"{x:.3g}") for x in q], "空缺": round(float(np.isnan(v).mean()), 2)})
    for c in board.cats:
        columns.append({"列": c, "类型": "类别", "种类数": len(board.vocab["columns"][c])})
    return {"问题": p.sentence, "类别": p.kind, "结果列": p.target, "时间列": p.time, "区分对象的列": list(p.keys),
            "提前几期": p.lead, "一次看几期": p.span, "每期": board.vocab.get("step"), "事后才知道的列（只在 history 里）": list(p.late),
            "行数": board.n, "列": columns, "现在最好的版本": describe(head.recipe), "它的主要错误": [f["text"] for f in found][:6],
            "已有线索": [n for b in board.available() for n in board.block(b)[0]][:60]}


def parse(text):
    """从回复里取出 JSON。内容只当数据，由检验环节决定能不能用。"""
    found = re.search(r"\{.*\}", text, re.S)
    if not found:
        raise PartError("回复里没有找到代码")
    try:
        got = json.loads(found.group(), strict=False)
    except json.JSONDecodeError as exc:
        raise PartError("回复的格式不对") from exc
    if not isinstance(got, dict) or not all(isinstance(got.get(k), str) and got[k].strip() for k in ("title", "why", "source")):
        raise PartError("回复缺少名字、理由或代码")
    return got


def parse_json(text):
    """取出回复里的 JSON。取不出来就返回空的，由调用的人决定怎么办。"""
    found = re.search(r"\{.*\}", text, re.S)
    try:
        got = json.loads(found.group(), strict=False) if found else {}
    except json.JSONDecodeError:
        return {}
    return got if isinstance(got, dict) else {}


def words(value, most, count=None):
    """只收短文字。count 给了就是收一个列表。"""
    if count is None:
        return str(value).strip()[:most] if isinstance(value, str) else ""
    return [str(v).strip()[:most] for v in value if isinstance(v, str) and v.strip()][:count] if isinstance(value, list) else []


def heading(text):
    said = {k: re.search(rf"{k}[：:]\s*(.+)", text) for k in ("名字", "理由")}
    return (said["名字"].group(1).strip() if said["名字"] else "专用办法", said["理由"].group(1).strip() if said["理由"] else "")


def definition(got, names):
    """大模型填的定义，只收合规矩的部分；最要紧的两项不对，就整个不要。"""
    if got.get("kind") not in ("number", "stock", "class", "rank") or got.get("target") not in names:
        return {}
    said = {"kind": got["kind"], "target": got["target"], "late": [c for c in got.get("late") or [] if c in names and c != got["target"]]}
    if isinstance(got.get("slow"), list):
        said["slow"] = [c for c in got["slow"] if c in said["late"]]
    for key in ("lead", "span", *(("capacity", "pool") if got["kind"] == "rank" else ())):
        if type(got.get(key)) in (int, float) and got[key] >= 1:
            said[key] = int(got[key])
    if type(got.get("wait")) in (int, float) and got["wait"] >= 0:
        said["wait"] = int(got["wait"])
    if isinstance(got.get("keys"), list) and (who := [c for c in got["keys"] if c in names and c != got["target"]]):
        said["keys"] = who
    if got["kind"] in ("stock", "class") and type(got.get("under")) in (int, float) and got["under"] > 0:
        said["under"] = float(got["under"])
    if got["kind"] == "stock":
        said["soldout"] = got["soldout"] if got.get("soldout") in names else None
    return said


def parse_program(text):
    """取出名字、理由和代码。"""
    code = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    if not code:
        raise PartError("回复里没有找到代码块")
    return (*heading(text[:code.start()]), code.group(1))


class Advisor:
    """公共部分：组织问题、检验回复、失败后带着原因再问一次。"""

    name = "大模型"
    down, _missed = "", 0  # down 写着为什么叫不应了；一旦叫不应，这一次就不再问
    budget = None  # 这道题一共最多花多少美元，None 是不限。到了就不再问，但不算叫不应

    @property
    def spent(self):
        """整题的钱用完了没有。"""
        return self.budget is not None and self.cost >= self.budget

    @property
    def limit(self):
        """最多提问几次。钱用完了就到此为止，凡是看次数的地方都跟着停。"""
        return min(self._most, self.calls) if self.spent else self._most

    @limit.setter
    def limit(self, most):
        self._most = most

    def plainly(self, said):
        """叫不应的原因，用大白话说给用户。报错多半是英文原文，不往页面上放。"""
        for clue, why in (("limit|额度", "你的 Claude 套餐这一段的额度用完了"), ("没有安装", "这台电脑没有安装 Claude Code"), ("登录|/login", "Claude 没有正常回复，可能是还没有登录")):
            if re.search(clue, said, re.I):
                return why
        return f"{self.name} 中途没有回应"

    def _talk(self, prompt):
        """问一句单独的话，占一次提问次数。"""
        def number():
            with self._lock:
                self.calls += 1
                self._mine.number = self.calls  # 几个孩子同时写时，各用各的编号
                return self.calls
        return self._send(self.ask, prompt, number)

    def open(self, *, effort="high", budget=None):
        """开一段连续的对话。budget 是这段对话最多花多少美元。"""
        return Session(self, effort, budget)

    def _turn(self, line):
        """对话里的每一句单独编号，不和单独提问的编号撞。"""
        with self._lock:
            self._said += 1
            self._mine.number = f"{line}-{self._said}"
            return self._mine.number

    def _send(self, send, prompt, number, talking=False):
        """发送并收下回复。两边的全文都留底，用户随时能查发出去了什么。talking 是连续对话里的一句。"""
        if self.down:
            raise RuntimeError(self.down)
        if self.spent:
            raise Spent("这一次的钱用完了")
        mine = number()
        try:
            reply = send(prompt)
        except Spent:
            self._missed = 0  # 叫得应，只是钱用完了
            raise
        except RuntimeError as exc:
            with self._lock:
                # 额度用完、没登录，再问也没用；别的原因连着两次没回应，也不再一次次干等
                hopeless = "limit|额度|登录|没有安装"
                if talking:  # 几段对话同时在说，各断一次不能凑成连着两次。要不要另开一段，由说话的那一位自己定
                    hopeless += "|/login"
                else:
                    self._missed += 1
                if self._missed >= 2 or re.search(hopeless, str(exc), re.I):
                    self.down, self.limit = str(exc), min(self.limit, self.calls)
            raise
        self._missed = 0
        if self.keep:
            Path(self.keep).mkdir(parents=True, exist_ok=True)
            name = f"{time.strftime('%Y%m%d-%H%M%S')}-{mine}"
            (Path(self.keep) / f"{name}-发送.txt").write_text(prompt, encoding="utf-8")
            (Path(self.keep) / f"{name}-回复.txt").write_text(reply, encoding="utf-8")
        return reply

    def _spend(self, dollars):
        """记一笔花费。几条路线同时在花，要加锁。"""
        if dollars is not None:
            with self._lock:
                self.cost, self.priced = self.cost + dollars, True

    def clarify(self, sentence, frame, draft, talk=(), step=None):
        """和用户一轮一轮把问题问清楚。talk 是之前说过的话。返回这一轮的复述、问题、定义、说明书和风险；没读懂就返回空的。"""
        facts = {"他的话": sentence, "行数": len(frame), "时间列": draft.time, "每期": step, "区分对象的列": list(draft.keys), "表里的列": columns(frame)}
        prompt = INTERVIEW + "\n\n" + json.dumps(facts, ensure_ascii=False, indent=1)
        if talk:
            prompt += "\n\n你们之前说过的话：\n" + "\n".join(f"{'你' if t['who'] == 'claude' else '他'}：{t['text']}" for t in talk) + "\n\n请根据他的回答更新理解。他说的和你想的不一样，以他说的为准。" + (
                "已经问了几轮，除非还有会让结果完全用不了的疑问，否则不要再问。" if sum(t["who"] == "claude" for t in talk) >= 3 else "")
        got = parse_json(self._talk(prompt))
        raw = got.get("define") if isinstance(got.get("define"), dict) else {}
        make = clean(raw.get("make"), frame) if draft.time else None
        if make:
            raw = {**raw, "target": make["name"], "wait": make["periods"]}
        define = definition(raw, {str(c) for c in frame.columns} | ({make["name"]} if make else set()))
        asks = [{"ask": words(q["ask"], 80), "why": words(q.get("why"), 100), "options": words(q.get("options"), 40, 4)} for q in got.get("ask") or [] if isinstance(q, dict) and words(q.get("ask"), 80)][:3] if isinstance(got.get("ask"), list) else []
        if not define or not words(got.get("said"), 300):
            return {}
        card = {k: words(v, 60) for k, v in got["card"].items() if words(v, 60)} if isinstance(got.get("card"), dict) else {}
        return {"said": words(got["said"], 300), "ask": asks, "define": define, "make": make, "card": card, "risk": words(got.get("risk"), 120, 3)}

    def _json(self, prompt):
        return parse_json(self._talk(prompt)) if self.calls < self.limit else {}

    def propose(self, judge, info, trial, library):
        """提出解法：从算法库里取舍，再加上自己想的两个。"""
        listed = "\n".join(f"- key={c['key']}：{c['name']}。{c['idea']}适合{c['suits']}" for c in library)
        got = self._json(PROPOSE.replace("{library}", listed) + self._task(judge, info, trial, ()) + (f"\n\n你查到的结果：\n{self.seen}" if self.seen else ""))
        picks = {str(x.get("key")): (x.get("use") is not False, words(x.get("why"), 80)) for x in got.get("library") or [] if isinstance(x, dict)} if isinstance(got.get("library"), list) else {}
        own = [{"name": words(x.get("name"), 16), "idea": words(x.get("idea"), 100), "suits": words(x.get("suits"), 80), "plan": words(x.get("plan"), 800)}
               for x in got.get("own") or [] if isinstance(x, dict) and words(x.get("name"), 16)][:2] if isinstance(got.get("own"), list) else []
        found = words(got.get("found"), 90, 5)
        for text in [*(f"查到：{x}" for x in found), *(f"想出一种解法“{x['name']}”：{x['idea']}" for x in own)]:
            self.heard(text)
        return {"found": found, "library": picks, "own": own}

    def merge(self, judge, info, trial, living, groups):
        got = self._json(MERGE.replace("{groups}", "、".join(groups)) + self._task(judge, info, trial, ()) + "\n\n活着的办法：\n" + living)
        def pick(key):
            return [c for c in got.get(key) or [] if c in groups][:3] if isinstance(got.get(key), list) else []
        return {"switch": pick("switch"), "check": pick("check"), "why": words(got.get("why"), 100)}

    def tell(self, facts):
        """把结果讲给用户听。事实里没有的数字一律不收，整句去掉。"""
        text = json.dumps(facts, ensure_ascii=False, indent=1)
        got, known = self._json(TELL.replace("{facts}", text)), set(re.findall(r"\d+(?:\.\d+)?", text))
        def true(line):
            return all(n in known for n in re.findall(r"\d+(?:\.\d+)?", line))
        why = "".join(x for x in re.split(r"(?<=[。！？])", words(got.get("why"), 400)) if x.strip() and true(x))
        return {"why": why, **{k: [x for x in words(got.get(k), 120, 3) if true(x)] for k in ("use", "careful", "next")}}

    def _breeding(self, way, judge, info, trial, parents, seen="", tests=(), made=(), strong="", tried=()):
        """改父代、写孩子的提问里共同的部分。"""
        answer, how = metric(judge.problem, judge.vocab["classes"] or ())
        # 前面这一大段每次都一样，放在最前，重复的部分可以少算钱
        prompt = PROGRAM.replace("{answer}", answer).replace("{metric}", how) + self._task(judge, info, trial, ()) + (f"\n\n你最早查到的结果：\n{self.seen}" if self.seen else "")
        prompt += f"\n\n====== 这一次的任务：{way} ======\n{CHILD[way]}"
        for name, p in zip("甲乙" if len(parents) > 1 else ["父代"], parents):
            now = "、".join(f"{k}＝{v}" for k, v in p.recipe["params"].items())
            prompt += f"\n\n{name}“{p.title}”，成绩 {p.loss:.4g}（越小越好）" + (f"。调好的选择：{now}（会自动带给孩子，不用改默认值）" if now else "") + f"：\n```python\n{p.recipe['source']}\n```"
        prompt += f"\n\n各自更准的情况：\n{strong}" if strong else ""
        prompt += f"\n\n你刚查过父代的误差，结果如下：\n{seen}" if seen else ""
        prompt += "\n\n系统在本机试过这些选择：\n" + "\n".join(tests) if tests else ""
        prompt += "\n\n以前逐处试过的改动，不要重复；已叠上的，父代代码里已经有了：\n" + "\n".join(tried) if tried else ""
        if way in ("新血", "换结构") and made:
            prompt += "\n\n已经有的办法：\n" + "\n".join(f"- {title}：{why}（成绩 {loss:.4g}）" for title, why, loss in made)
        return prompt

    def _until(self, prompt, take, may_stop=False):
        """问一次；没通过检验就带着原因再问一次。take 检验回复并返回结果。"""
        problem = None
        for _ in range(2):
            if self.calls >= self.limit:
                break
            reply = self._talk(prompt if problem is None else f"{prompt}\n\n你上一次给的没有通过检验：{problem}。请改正后重新给出全部内容。")
            end = re.match(r"\s*[“\"*]*到头了[”\"*]*[：:]\s*(.+)", reply) if may_stop else None
            if end:
                raise Enough(end.group(1).strip()[:200])
            try:
                return take(reply)
            except PartError as exc:
                problem = str(exc)
        raise RuntimeError(f"没有通过检验：{problem}")

    def child(self, way, judge, info, trial, parents, *, seen="", tests=(), made=(), strong="", tried=()):
        """写一份完整的新代码，生一个孩子。way 是手法，由进化算法定；怎么写由大模型定。返回配方。"""
        if self.calls >= self.limit:
            return None
        may_stop = bool(seen) and way == "换结构"
        prompt = self._breeding(way, judge, info, trial, parents, seen, tests, made, strong, tried)
        prompt += "\n\n回复的第一行写“名字：”，第二行写“理由：”，然后给完整代码，用 ```python 包起来。前两行会原样给业务人员看，不能省。" + ("\n" + DONE if may_stop else "")

        def take(reply):
            title, why, source = parse_program(reply)
            made = admit_program(source, title, why, judge)
            self.heard(f"写好了“{title}”：{why}")
            return made
        return self._until(prompt, take, may_stop)

    def edits(self, way, judge, info, trial, parents, *, seen="", tests=(), strong="", tried=(), more=False):
        """请大模型在父代代码上想几处互相独立的改动。返回 (能单独跑通的改动, 套不上的改动, 下一轮想查的代码)。

        每处改动是 {title, why, body, recipe}；好不好、要不要叠在一起，由裁判打分来定。"""
        if self.calls >= self.limit:
            return [], [], None
        may_stop, shape = bool(seen) and way == "改错", np.asarray(parents[0].trial["pred"]).ndim
        prompt = self._breeding(way, judge, info, trial, parents, seen, tests, (), strong, tried)
        prompt += "\n\n" + EDITS + (NEXT.replace("{extra}", EXTRA[shape]) if more else "") + (DONE if may_stop else "")
        source = parents[0].recipe["source"]

        def one(piece):
            title, why, body = piece
            try:
                return {"title": title, "why": why, "body": body, "recipe": admit_program(patch(source, body), title, why, judge)}
            except PartError as exc:
                return {"title": title, "why": why, "problem": str(exc)[:160]}

        def take(reply):
            found = pieces(reply)
            if not found and patch(source, reply) is not None:
                found = [(*heading(reply), reply)]  # 没有按“改动1、改动2”分开写，就当作一处
            if not found:
                raise PartError("没有找到“改动1：”和 <<<<<<< 原来 这样的段落")
            with ThreadPoolExecutor(min(4, len(found))) as pool:
                got = list(pool.map(one, found[:8]))
            good, bad = [g for g in got if "recipe" in g], [g for g in got if "recipe" not in g]
            if not good:
                raise PartError("每一处都套不上或跑不通：" + "；".join(f"“{g['title']}”{g['problem']}" for g in bad))
            for g in good:
                self.heard(f"写好了“{g['title']}”：{g['why']}")
            code = re.search(r"```(?:python)?\s*\n((?:(?!```).)*?def look\(.*?)```", reply, re.S)
            return good, bad, code.group(1) if code else None
        return self._until(prompt, take, may_stop)

    def _task(self, judge, info, trial, others):
        """问题和数据说明。同一份只整理一次。"""
        name = (id(judge), id(trial), tuple(others))
        with self._lock:
            if name not in self._facts:
                self._facts[name] = self._describe(judge, info, trial, others)
            return self._facts[name]

    def _describe(self, judge, info, trial, others):
        p = judge.problem
        text = f"\n\n问题：{p.sentence}\n结果列：{p.target}"
        if self.card:
            text += "\n和用户一起写好的问题说明书：\n" + "\n".join(f"- {k}：{v}" for k, v in self.card.items())
        if p.time:
            text += f"\n时间列：{p.time}。提前 {p.lead} 期做决定，一次回答 {p.span} 期。" + (f"其中有 {p.wait} 期是在等结果：一行的结果要过 {p.wait} 期才知道。" if p.wait else "") + (f"区分对象的列：{'、'.join(p.keys)}。" if p.keys else "")
            if p.wait and p.soon:
                near, held = p.lead - p.wait, [p.target, *p.slow]
                text += (f"\n哪些数能用到什么时候：{'、'.join(held)} 要等 {p.wait} 期才知道，只能用到做决定前 {p.lead} 期；{'、'.join(p.soon)} 当期就记下来，能用到做决定前 {near} 期。最近几期的读数往往最说明问题，一定要用上。"
                         f"所以作答时（predict 和 part）收到的 history 一直到做决定前 {near} 期，其中最后 {p.wait} 期的{'、'.join(held)}是空的，其他列都有。fit 收到的 history 每行都有结果；用它造训练样本时要模仿同样的情形：给第 t 期的行造线索，读数用到 t-{near} 期为止，结果只用到 t-{p.lead} 期为止。")
        return text + "\n\n数据说明：\n" + brief(judge, info, trial, others)

    def look(self, judge, info, trial, others=(), rounds=4):
        """写办法之前先查数据：查一次，看了结果再决定还要不要追问。"""
        prompt = LOOK + self._task(judge, info, trial, others)
        self.seen = ""
        for n in range(rounds):
            got = self._query(prompt + (MORE.replace("{seen}", self.seen).replace("{left}", str(rounds - n)) if self.seen else ""), judge)
            if not got:
                break
            self.seen += (f"\n\n第 {n + 1} 次查到的：\n" if self.seen else "") + got
        return self.seen

    def dig(self, judge, info, trial, others, head):
        """改办法之前先看它的误差：把样外预测和误差放进表里，由大模型写查询。"""
        shape = np.asarray(head["pred"]).ndim
        prompt = DIG.replace("{extra}", EXTRA[shape]).replace("{news}", f"- {self.news}\n" if self.news else "") + self._task(judge, info, trial, others)
        prompt += f"\n\n目前最好的办法：\n```python\n{head['recipe']['source']}\n```"
        self.dug = self._query(prompt, judge, head)
        self.query = self._last if self.dug else self.query
        return self.dug

    @staticmethod
    def again(code, judge, head):
        """同一份查询，在本机对着新办法重跑一遍，不用再问大模型。"""
        try:
            return look(code, judge, head)
        except PartError:
            return ""

    def _query(self, prompt, judge, trial=None):
        """发一次查询。写错了给一次改正的机会，再不成就算没查到，不影响后面写办法。"""
        said = prompt
        for _ in range(2):
            if self.calls >= self.limit:
                break
            reply = self._talk(said)
            code = re.search(r"```(?:python)?\s*\n(.*?)```", reply, re.S)
            if not code and "够了" in reply:
                break
            aim = re.search(r"想查[：:]\s*(.+)", reply[:code.start()]) if code else None
            if aim and said == prompt:
                self.heard("想查：" + words(aim.group(1), 60))
            try:
                if not code:
                    raise PartError("回复里没有 ```python 代码块")
                seen = look(code.group(1), judge, trial)
                self._last = code.group(1)
                return seen
            except PartError as exc:
                said = prompt + f"\n\n你上次写的查询没有运行成功：{exc}\n请改正后重新给出完整代码。" + (f"上次的代码：\n```python\n{code.group(1)}\n```" if code else "")
        return ""

    def program(self, judge, info, trial, others=(), last=None, found=(), made=(), tests=(), plan=None):
        """请大模型针对这个问题写一个专用办法；给了 last 就是在旧办法上改。返回配方。"""
        if self.calls >= self.limit:
            return None
        answer, how = metric(judge.problem, judge.vocab["classes"] or ())
        prompt = PROGRAM.replace("{answer}", answer).replace("{metric}", how) + self._task(judge, info, trial, others)
        if self.seen:
            prompt += "\n\n你刚才要查的事，结果如下：\n" + self.seen
        if last is not None:
            prompt += f"\n\n{AGAIN}\n成绩：{last['loss']:.4g}（系统里最好的通用办法是 {trial['loss']:.4g}，越小越好）\n它的主要错误：" + (
                "；".join(f["text"] for f in found[:6]) or "没有明显的集中错误") + (
                f"\n\n你刚查过它的误差，结果如下：\n{self.dug}" if self.dug else "") + ("\n\n系统在本机试过这些选择：\n" + "\n".join(tests) if tests else "") + (
                f"\n\n它的代码：\n```python\n{last['recipe']['source']}\n```")
        if plan:
            prompt += f"\n\n你已经想好了这个解法，请照它写：\n名字：{plan['name']}\n道理：{plan['idea']}\n写法：{plan['plan']}"
        elif made and last is None:
            prompt += "\n\n已经有人写过这些办法，请换一个道理不同、模型结构也不同的思路，这样合在一起才能互相补错：\n" + "\n".join(
                f"- {title}：{why}（成绩 {loss:.4g}）" for title, why, loss in made)
        prompt += "\n\n回复的第一行写“名字：”，第二行写“理由：”，然后才是代码。前两行会原样给业务人员看，不能省。"
        problem = None
        for _ in range(2):
            if self.calls >= self.limit:
                break
            try:
                title, why, source = parse_program(self._talk(prompt if problem is None else f"{prompt}\n\n上一次的代码没有通过检验：{problem}。请改正后给出完整代码。"))
                ready = admit_program(source, title, why, judge)
                self.heard(f"写好了“{title}”：{why}")
                return ready
            except PartError as exc:
                problem = str(exc)
        raise RuntimeError(f"大模型写的办法没有通过检验：{problem}")

    def __init__(self, limit=3):
        self.limit, self.calls, self.usage = limit, 0, []
        self.cost, self.priced, self._said = 0.0, False, 0  # 开工以来花的美元；有没有拿到过花费；对话里说过几句
        self._lock, self._mine, self._facts = threading.RLock(), threading.local(), {}
        self.card = {}  # 和用户一起写好的问题说明书，后面每一步都带着它
        self.stop = lambda: False  # 用户说不等了就返回 True
        self.heard = lambda text: None  # 它在做什么、查到什么，说给正在等的用户听
        self.query = self._last = ""  # 最近一份查误差的代码，叠好改动以后在本机重跑
        self.seen, self.dug, self.news, self.keep = "", "", "", None  # 查到的汇总；新加进来的数据是哪一段；发送和收到的内容存在哪个文件夹

    def ask(self, prompt):
        raise NotImplementedError

    def new_part(self, judge, head, found, info):
        if self.calls >= self.limit:
            return None
        prompt = RULES + "\n\n情况：\n" + json.dumps(context(judge, head, found, info), ensure_ascii=False, indent=1)
        problem = None
        for _ in range(2):
            if self.calls >= self.limit:
                break
            self.calls += 1
            try:
                got = parse(self.ask(prompt if problem is None else f"{prompt}\n\n上一次的代码没有通过检验：{problem}。请改正。"))
                return admit(got["source"], got["title"], got["why"], judge)
            except PartError as exc:
                problem = str(exc)
        raise RuntimeError(f"新线索没有通过检验：{problem}")


class ClaudeCommand(Advisor):
    """使用本机已登录的 Claude Code 命令行，用量计入使用者自己的套餐。"""

    name = "Claude"

    def __init__(self, model="claude-opus-5-6", limit=30, timeout=900):
        super().__init__(limit)
        self.model, self.timeout = model, timeout
        self.command = shutil.which("claude")
        self._running = None  # 接着对话时报的是不是累计花费，用到时读一次版本

    @staticmethod
    def ready():
        return shutil.which("claude") is not None

    def ask(self, prompt):
        return self._call(prompt).get("result", "")

    def open(self, *, effort="high", budget=None):
        return ClaudeSession(self, effort, budget)

    def _running_total(self):
        """2.1.277 起，接着对话时报的花费是整段累计的，再早的是单次的。读不出版本就按累计算。"""
        if self._running is None:
            try:
                said = subprocess.run([self.command, "--version"], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30, cwd=os.path.expanduser("~")).stdout
            except (OSError, subprocess.SubprocessError):
                said = ""
            found = re.match(r"\s*(\d+)\.(\d+)\.(\d+)", said)
            self._running = not found or tuple(map(int, found.groups())) >= (2, 1, 277)
        return self._running

    def _call(self, words, *, effort=None, resume=None, keep=False, budget=None, book=None):
        """调一次命令行，返回它回的 JSON。keep 是留着这段对话以后接着聊；book 收下回复去记账，不给就按单次记。"""
        if not self.command:
            raise RuntimeError("这台电脑没有安装 Claude Code 命令行")
        options = [*([] if keep else ["--no-session-persistence"]), *(["--effort", effort] if effort else []), *(["--resume", resume] if resume else []),
                   *(["--max-budget-usd", f"{budget:.2f}"] if budget is not None else [])]
        proc = subprocess.Popen([self.command, "-p", "--tools", "", "--safe-mode", *options, "--output-format", "json", "--model", self.model],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, cwd=os.path.expanduser("~"))
        end = time.monotonic() + self.timeout
        while True:
            try:
                said, _ = proc.communicate(words, timeout=0.5)
                break
            except subprocess.TimeoutExpired:
                words = None  # 只在第一次把话送进去，之后只是接着等
                if not self.stop() and time.monotonic() < end:
                    continue
                proc.kill()
                proc.communicate()
                raise RuntimeError("你选择了不再等 Claude" if self.stop() else f"等了 {self.timeout // 60} 分钟，Claude 还没有回复") from None
        try:
            reply = json.loads(said)
        except json.JSONDecodeError as exc:
            # 接不上多半是这一段对话的事，说法里不能带停问的关键词，免得别的对话跟着停
            raise RuntimeError("Claude 没能接着上一段对话" if resume else "Claude 没有正常回复，请先在终端运行一次 claude 并登录") from exc
        if book:
            book(reply)
        else:
            self._spend(reply.get("total_cost_usd"))
        if reply.get("subtype") == "error_max_budget_usd":
            raise Spent("花费到上限")
        if proc.returncode or reply.get("is_error"):
            raise RuntimeError(f"Claude 没有正常回复：{str(reply.get('result'))[:200]}")
        self.usage.append(reply.get("usage", {}))
        return reply


class Handoff(Advisor):
    """文件交接：把问题写成文件，等助手写回答案。用于在 Claude Code 会话里由助手代写。"""

    name = "文件交接"

    def __init__(self, folder, limit=3, timeout=1800):
        super().__init__(limit)
        self.folder, self.timeout = Path(folder), timeout
        self.folder.mkdir(parents=True, exist_ok=True)

    def ask(self, prompt):
        number = getattr(self._mine, "number", self.calls)
        ask, answer = (self.folder / f"{kind}-{number}.txt" for kind in ("ask", "answer"))
        ask.write_text(prompt, encoding="utf-8")
        end = time.monotonic() + self.timeout
        while time.monotonic() < end:
            if answer.is_file():
                time.sleep(0.2)
                return answer.read_text(encoding="utf-8")
            time.sleep(0.5)
        raise RuntimeError("等待回复超时")
