"""把一句话和一张表变成问题定义，并列出必须由用户确认的业务问题。"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field, replace

import numpy as np
import pandas as pd

from .table import TableError, as_time, finite, numeric, step_of

KINDS = {
    "number": "预测数量",
    "class": "判断类别",
    "rank": "排序挑选",
    "stock": "安排数量",
}
_WORDS = {
    "stock": r"备货|备多少|备几|补货|订货|进货|库存|积压|断货|缺货|排班|[排配派上安留][排]?(?:多少|几)[个名位]?|准备多少|准备几|采购量|stock|inventor",
    "rank": r"名单|优先|挑出|挑选|选出|打给谁|先联系|先处理|先(?:打|查|看|去|找)[^，。]{0,4}[谁哪]|排序|排名|最值得|最可能|前\s*\d+|top\s*\d+|target list",
    "class": r"会不会|是否|是不是|能不能|可能性|流失|违约|欺诈|故障|合格|哪一[类种组个]|哪[类种组]|分类|识别|判断|诊断|良性|恶性|churn|default|fraud",
    "number": r"多少|预测|预计|销量|客流|用量|金额|价格|数量|几个|forecast|predict|how many",
}
_ALIAS = [
    ("销量", "销售", "卖", "sales", "sold", "qty", "quantity", "units", "demand", "需求"),
    ("流失", "离网", "跑了", "跑掉", "churn", "leave", "left"),
    ("违约", "逾期", "default", "overdue"),
    ("故障", "坏", "failure", "fault", "broken"),
    ("购买", "成交", "转化", "响应", "buy", "purchase", "convert", "response", "deal"),
    ("金额", "收入", "价值", "amount", "revenue", "value"),
    ("客流", "人数", "客人", "visitors", "traffic", "passengers"),
    ("用电", "负荷", "用量", "load", "usage", "consumption", "power"),
    ("价格", "房价", "price"),
    ("租金", "该租", "房租", "rent"),
    ("结果", "标签", "target", "label", "outcome", "y"),
]


@dataclass(frozen=True)
class Problem:
    """一个可以测试的问题。字段都能用业务语言向用户解释。"""

    sentence: str
    kind: str
    target: str
    time: str | None = None
    keys: tuple = ()
    lead: int = 1
    span: int = 1
    late: tuple = ()
    drop: tuple = ()
    over: float = 1.0
    under: float = 1.0
    capacity: int | None = None
    pool: int | None = None
    soldout: str | None = None
    positive: str | None = None
    current: str | None = None
    asis: tuple = ()  # 数看着像写错了单位，用户说其实没错的列
    wait: int = 0  # 结果要再过几期才知道，例如“30 天内会不会坏”要等 30 天。已经算在 lead 里
    slow: tuple = ()  # late 里和结果一样要等很久才知道的列，例如“剩余天数”。其余的 late 当期就记下，下一期就能用
    ahead: tuple = field(default=(), compare=False)  # drop 里装着以后的事的列：算出来的结果，或算它用的那一列。专用办法也不能看。不存，读回来时由项目补上

    def payload(self):
        out = {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(self).items() if k != "ahead"}
        return {k: v for k, v in out.items() if k not in ("asis", "wait", "slow") or v}

    @property
    def soon(self):
        """当期就记下来的事后列：做决定时，能用到前一期为止的数。"""
        return tuple(c for c in self.late if c not in self.slow)

    @classmethod
    def load(cls, payload):
        data = {k: tuple(v) if isinstance(v, list) else v for k, v in payload.items()}
        return cls(**data)

    def check(self, frame):
        """定义与表不符时，用业务语言说明，而不是带着错误往下跑。"""
        if self.kind not in KINDS:
            raise TableError("没有认出这是哪一类问题。")
        for name in (self.target, self.time, self.soldout, *self.keys, *self.late, *self.drop, *self.asis):
            if name is not None and name not in frame.columns:
                raise TableError(f"表里没有“{name}”这一列。")
        if self.current and self.current.startswith("col:") and self.current[4:] not in frame.columns:
            raise TableError(f"表里没有“{self.current[4:]}”这一列。")
        y = frame[self.target]
        if y.notna().sum() < 60:
            raise TableError(f"“{self.target}”只有 {int(y.notna().sum())} 条有结果的记录，至少要 60 条才能分出好坏。")
        if y.nunique() < 2:
            raise TableError(f"“{self.target}”只有一种取值，没有东西可以学。")
        if self.kind in ("number", "stock") and not numeric(y):
            raise TableError(f"“{self.target}”不是数字，不能预测数量。")
        if self.kind == "class" and y.nunique() > 30:
            raise TableError(f"“{self.target}”有 {y.nunique()} 种取值，太多了，不适合判断类别。")
        if self.kind == "rank" and not numeric(y) and y.nunique() > 2:
            raise TableError("要排出先后，结果列应该是数字，或只有“是／否”两种。")
        if not (self.over > 0 and self.under > 0 and np.isfinite([self.over, self.under]).all()):
            raise TableError("多一件和少一件的损失都要大于 0。")
        if type(self.lead) is not int or self.lead < 1 or type(self.span) is not int or self.span < 1:
            raise TableError("提前量和一次要看的期数都至少是 1。")
        if type(self.wait) is not int or not 0 <= self.wait < self.lead:
            raise TableError("“结果要过多久才知道”要填 0 或更大的整数。")
        if self.kind == "rank" and (self.capacity is None or self.capacity < 1):
            raise TableError("请填写名单一次能容纳多少个。")
        if self.kind == "rank" and self.pool is not None and self.pool < self.capacity:
            raise TableError("可以挑的总数不能比名单还少。")
        return self


_DIGIT = {c: i for i, c in enumerate("零一二三四五六七八九")} | {"两": 2, "〇": 0}
_UNIT = {"十": 10, "百": 100, "千": 1000}


def numerals(text):
    """把话里的中文数字换成阿拉伯数字：“接下来七天”变成“接下来7天”，“两百个”变成“200个”。

    只换后面跟着量词的，免得把“一些”“万一”这类词拆坏。
    """
    def turn(found):
        total = part = digit = 0
        for c in found[1]:
            if c in _DIGIT:
                digit = _DIGIT[c]
            elif c in _UNIT:
                part, digit = part + (digit or 1) * _UNIT[c], 0
            else:
                total, part, digit = (total + part + digit) * 10000, 0, 0
        return str(total + part + digit)

    text = re.sub(r"(前|第)([零〇一二两三四五六七八九十百千万]+)(?=[，。、\s个名家位]|$)", lambda m: m[1] + turn([None, m[2]]), text)
    return re.sub(r"([零〇一二两三四五六七八九十百千万]*[零〇一二两三四五六七八九十百千][零〇一二两三四五六七八九十百千万]*)"
                  r"(?=\s*(?:天|周|个|小时|家|人|名|位|户|单|条|台|张|件|份|月|期|星期))", turn, text)


def _purpose_off(text):
    """去掉说明用途的后半句。“每天大概来多少人，好排班”要的是人数，不是排班。全句只剩用途时保留原话。"""
    kept = re.sub(r"[，,；;]?\s*(?:好让|好把|好跟|好决定|好提前|好安排|好排|好准备|以便|方便|用来)[^，。；;？?！!]*", "", text)
    return kept if len(kept) >= 6 else text


def _room(sentence):
    """名单能放多少个。有“只”“最多”“打得完”这些字的数优先；否则取最小的，因为总数总比名单大。"""
    size = r"(\d+)\s*(?:个|家|人|名|位|户|单|条|台|张|件|份)"
    tight = re.search(r"(?:只|最多|至多|顶多|仅|前)[^，。\d]{0,8}" + size, sentence)
    every = [int(n) for n in re.findall(size, sentence)]
    return int(tight[1]) if tight else min(every) if every else None


def _grams(text):
    text = re.sub(r"[\s_\-]+", "", str(text).lower())
    return {text[i:i + 2] for i in range(max(1, len(text) - 1))}


def _affinity(sentence, name):
    low, col = sentence.lower(), str(name).lower()
    score = 3.0 if col in low else 0.0
    grams = _grams(name)
    score += len(grams & _grams(sentence)) / max(1, len(grams))
    # 量词：问“多少件”，要的多半是“到件量”；问“哪一组”，多半是“处理组”；问“百分之几”，多半是某个“率”
    asked = set(re.findall(r"(?:多少|几|哪[1一]?)([\u4e00-\u9fff])", _purpose_off(sentence))) - set("个的是要好钱人种类天时小")
    score += 2 * any(c in col for c in asked)
    if "百分之" in sentence or "比例" in sentence:
        score += 1.5 * bool(re.search(r"率|占比|比例|percent|ratio|rate|pct", col))
    for group in _ALIAS:
        said = any(w in low for w in group if len(w) > 1)
        named = any(w in col for w in group if len(w) > 1) or col in group
        score += 1.5 * (said and named) + 0.3 * named
    return score


_NUMBERED = r"编号|代码|id$|no$|code|店|store|item|sku"


def _twice(stamps, frame, keys):
    """同一期、同一个对象出现不止一行的比例。0 就是分得开。"""
    return float(pd.concat([stamps, frame[list(keys)]], axis=1).duplicated().mean())


def _keys(frame, time, stamps, target=None):
    """找出哪几列合起来能区分每条时间线，例如门店加商品。"""
    if not stamps.duplicated().any():
        return ()
    names = [c for c in frame.columns
             if c not in (time, target) and 1 < frame[c].nunique() <= max(2, len(frame) // 8)
             and (not numeric(frame[c]) or re.search(_NUMBERED, str(c), re.I))]
    chosen, dup, left = [], _twice(stamps, frame, []), list(names)
    while left and dup > 0.002 and len(chosen) < 4:
        best = min(left, key=lambda c: (_twice(stamps, frame, [*chosen, c]), frame[c].nunique()))
        now = _twice(stamps, frame, [*chosen, best])
        if now > dup - 0.01:
            break
        chosen.append(best)
        left.remove(best)
        dup = now
    # 先挑中的列，后来可能就多余了，例如每次来送货的司机。去掉以后照样分得开的，就不要
    for c in list(chosen) if len(chosen) > 1 else []:
        rest = [k for k in chosen if k != c]
        if rest and _twice(stamps, frame, rest) <= max(dup, 0.002):
            chosen = rest
    if dup > 0.02:
        # 对象也可能就用 1、2、3 编号，列名又看不出是编号：每期都是同一批整数，而且从不重复
        most = int(stamps.value_counts().max())
        whole = [c for c in frame.columns if c not in (time, target, *names) and numeric(frame[c]) and frame[c].notna().all() and (frame[c] == frame[c].round()).all()
                 and 2 <= frame[c].nunique() <= 2 * most and frame[c].value_counts().median() >= 5 and _twice(stamps, frame, [c]) <= 0.002]
        return tuple(whole[:1])
    return (_owner(frame, stamps, chosen[0], target, names),) if len(chosen) == 1 else tuple(chosen)


def _owner(frame, stamps, key, target, names):
    """床位和住民都能把每天的行分开时，这一行说的是谁？看换人那一刻：好几样读数一起跳，说的就是人；照旧，说的就是床。"""
    order = pd.DataFrame({"k": frame[key].astype(str), "t": stamps}).sort_values(["k", "t"], kind="stable").index
    same = frame[key].astype(str).loc[order].eq(frame[key].astype(str).loc[order].shift())
    for c in [c for c in names if c != key and frame[c].nunique() > frame[key].nunique()]:
        if _twice(stamps, frame, [c]) > 0.002 or (frame.groupby(c)[key].nunique() <= 1).mean() < 0.9:
            continue
        name = frame[c].astype(str).loc[order]
        moved = same & name.ne(name.shift())
        stay = same & ~moved
        if moved.sum() < 10 or stay.sum() < 10:
            continue
        jumps = []
        for x in [x for x in frame.columns if x not in (target, key, c) and numeric(frame[x]) and frame[x].nunique() > 1]:
            low, high = frame[x].quantile([0.01, 0.99])
            step = frame[x].loc[order].clip(low, high).diff().abs()
            jumps.append(step[moved].mean() > 1.5 * step[stay].mean())
        if jumps and sum(jumps) >= max(1, len(jumps) / 3):
            return c
    return key


def understand(sentence, frame):
    """返回 (问题定义草稿, 需要确认的问题)。规则推断只是草稿，由用户确认后才生效。"""
    original, sentence = str(sentence or "").strip(), numerals(str(sentence or "").strip())
    stamps = {c: s for c in frame.columns if (s := as_time(frame[c])) is not None and s.nunique() > 2}
    time = max(stamps, key=lambda c: (bool(re.search(r"日期|时间|date|time|day|month", str(c), re.I)),
                                      stamps[c].nunique())) if stamps else None

    wanted = _purpose_off(sentence)
    hits = {k: len(re.findall(p, wanted, re.I)) or 0 for k, p in _WORDS.items()}
    if not any(hits.values()):
        hits = {k: len(re.findall(p, sentence, re.I)) for k, p in _WORDS.items()}
    kind = next((k for k in ("stock", "rank", "class", "number") if hits[k]), None)

    # 表里既有当时定下的数（备货量），又有真实发生的数（销量）时，要学的是后者。学前者只会照搬过去的决定
    settled = [str(c) for c in frame.columns if c not in stamps and re.search(_SETTLED, str(c), re.I) and numeric(frame[c])] if kind in ("stock", "number") else []
    if not any(numeric(frame[c]) and re.search(_HAPPENED, str(c), re.I) for c in frame.columns if c not in stamps and str(c) not in settled):
        settled = []
    options = []
    for c in frame.columns:
        col = frame[c]
        if c in stamps or col.nunique() < 2:
            continue
        few = col.nunique() <= 30
        if kind in ("number", "stock") and not numeric(col):
            continue
        if kind == "class" and not few:
            continue
        ident = bool(re.search(r"编号|代码|(^|_)id$|序号", str(c), re.I)) or (
            not numeric(col) and col.nunique() > 0.5 * len(frame))
        late_hint = 0.4 if list(frame.columns).index(c) == len(frame.columns) - 1 else 0
        holes = 0.5 * float(col.isna().any())
        counted = 1.0 if kind in ("number", "stock") and any(w in str(c).lower() for w in _ALIAS[0]) else 0
        flat = 6 if kind in ("number", "stock") and col.nunique() <= 5 else 0
        # “是否掉块”这种列，名字就说自己是一个结果；话里又提到同一件事，多半就是它
        event = 0.6 if kind in ("class", "rank") and re.search(r"是否|会不会|有没有|^is_|^has_", str(c), re.I) and _grams(re.sub(r".*(?:是否|会不会|有没有)|^is_|^has_", "", str(c))) & _grams(sentence) else 0
        # 计划、价格这类事先定好的数，除非话里点了名，否则不会是要算的结果
        fixed = 2.5 if re.search(_PLANNED, str(c), re.I) and str(c).lower() not in sentence.lower() else 0
        options.append((_affinity(sentence, c) + late_hint + holes + counted + event - 5 * ident - flat - fixed - 5 * (str(c) in settled), c))
    # “哪些点最可能掉块”说的是点，要算的却是掉不掉块。用来区分对象的列不会是结果
    who = _keys(frame, time, stamps[time]) if time else ()
    options = [o for o in options if o[1] not in who] or options
    if not options:
        raise TableError("没有找到可以预测的列。请确认表里有一列是你想知道的结果，例如“销量”或“是否流失”。")
    options.sort(key=lambda p: -p[0])
    target = options[0][1]
    y = frame[target]
    if kind is None:
        kind = "class" if (not numeric(y) or y.nunique() == 2) else "number"
    if kind == "number" and (not numeric(y) or y.nunique() == 2):
        kind = "class"

    step = step_of(stamps[time])[0] if time else None
    keys = _keys(frame, time, stamps[time], target) if time else ()
    said = re.search(r"提前\s*(\d+)\s*(天|周|个?月|个?小时)", sentence)
    lead = int(said.group(1)) if said else 1
    if said and said.group(2) == "周" and step == "天":
        lead *= 7
    batch = re.search(r"(?:未来|接下来|今后|后面)\s*(\d+)\s*(天|周|个?月|个?小时)", sentence)
    span = int(batch.group(1)) if batch else 1
    if batch and batch.group(2) == "周" and step == "天":
        span *= 7
    if not batch and step == "天" and re.search(r"下1?周|下1?个?星期|未来1?周|整周|1周的?(计划|安排)", sentence):
        span = 7
    if step == "小时":
        unit = {"天": 24, "周": 168}.get(batch.group(2), 1) if batch else 1
        span *= unit
        if not batch and re.search(r"第[2二]天|次日|明天|24\s*小时|1整天", sentence):
            span = 24
    capacity = _room(sentence) or max(1, int(0.1 * len(frame))) if kind == "rank" else None
    # 历史不够长时，等待时间最多占到五分之一，否则没法测试
    room = stamps[time].nunique() // 6 if time else 0
    wait = min(_wait(target, y, step), room)
    late = ()
    if kind in ("class", "rank"):
        # 名字一看就是事情办完才有的列，先勾上，请用户确认
        late = tuple(c for c in frame.columns if c not in (target, time) and re.search(_AFTER, str(c), re.I) and not re.search(r"上次|历史|过去|累计|last|prev", str(c), re.I))
    if time and (kind in ("number", "stock") or wait and keys):
        # 默认当作“还不知道”，除非名字明显是计划或对象自身的属性。猜错时成绩偏低，不会虚高
        late = tuple(c for c in frame.columns if c not in (target, time, *keys, *stamps)
                     and (c in late or not re.search(_PLANNED, str(c), re.I) and not _fixed(frame, c, keys)))
    drop = tuple(c for c in frame.columns if c not in (target, time, *keys, *late) and (
        frame[c].nunique() <= 1 or (not numeric(frame[c]) and frame[c].nunique() > 0.5 * len(frame))
        or (numeric(frame[c]) and frame[c].nunique() == len(frame) and re.search(r"编号|序号|(^|_)id$", str(c), re.I))))
    positive = None
    if y.nunique() == 2:
        rare = y.value_counts().index[-1]
        yes = [v for v in y.dropna().unique() if re.fullmatch(r"1|1\.0|是|yes|true|y|有|流失|违约|恶性", str(v), re.I)]
        positive = str(yes[0] if yes else rare)
    under = _under(kind, y, positive)
    lead += wait
    draft = Problem(sentence=original, kind=kind, target=target, time=time, keys=keys, lead=lead, late=late,
                    drop=drop, under=under, capacity=capacity if kind == "rank" else None, positive=positive,
                    wait=wait, span=span, pool=_pool(frame, time) if kind == "rank" else None,
                    soldout=_soldout(frame) if kind == "stock" else None)
    if kind == "stock" and settled and target not in settled:
        draft = replace(draft, current=f"col:{settled[0]}")  # 过去定的数就是现在的做法，拿来比
    if wait:
        draft = replace(draft, slow=tuple(c for c in late if _ahead(c, draft, frame)))
    return draft, questions(draft, frame, [c for _, c in options[:6]], step)


def _wait(name, y, step):
    """看列名猜结果要过多久才知道。“未来30天是否故障”要等 30 天，“剩余天数”要等到真的用完。猜不出就是当期知道。"""
    if step is None:
        return 0
    said, name = _within(name), numerals(str(name))
    if said:
        return max(1, int(round(int(said[1]) * _days(said[2]) / {"小时": 1 / 24, "天": 1, "周": 7, "月": 30}.get(step, 1))))
    if re.search(r"剩余(?!.*(?:票|座|库存|数量|件))|还能用|剩下.*(?:天|小时)|寿命|remaining|(^|_)rul($|_)", str(name), re.I) and numeric(y):
        return max(1, int(np.nanquantile(y.astype(float), 0.9)))
    return 0


def _within(name):
    """名字里说了只看往后多久，例如“未来30天是否故障”“7天内用量”。"""
    name, span = numerals(str(name)), r"(\d+)[\s_]*(天|日|周|个?月|个?小时|days?|hours?|weeks?|months?|d|h)"
    return re.search(r"(?:未来|今后|接下来|往后|next|within)[\s_]*" + span, name, re.I) or re.search(span + r"\s*(?:之?内|以内|后)", name, re.I)


def _days(unit):
    unit = unit.lower().removeprefix("个")
    return 1 / 24 if unit[0] in "小h" else 7 if unit[0] in "周w" else 30 if unit[0] in "月m" else 1


def countdown(p, frame, seconds):
    """要算的结果是不是倒计时，例如“还能用多少天”：这一行就写明了以后哪一期发生。是就返回它的 1 等于几期，不是返回 0，是但量不出来返回无穷。

    seconds 是一期有多长，按月是空的。名字说的是还剩多久，或每期正好少一，就当是；名字里只有“未来”“下次”的，要数据真的在往下走才算。
    “往后 7 天的合计”只说到第 7 天，“剩余库存”说的是眼下，只填 0 和 1 的说的是会不会，都不算。
    """
    name, y = numerals(str(p.target)), frame[p.target]
    if not p.time or not numeric(y) or p.kind in ("class", "rank") and set(y.dropna()) <= {0, 1}:
        return 0.0
    falling, left = _falling(p.target, p, frame), re.search(r"剩余|剩下.*(?:天|小时)|还能|还有几|寿命|倒计时|倒数|until|remain|countdown|(^|_)rul($|_)", name, re.I)
    if not falling and (_within(name) or re.search(r"剩余.*(?:票|座|库存|数量|件)", name) or not (left or _ahead(p.target, p, frame))):
        return 0.0
    word = re.search(r"天|日|周|月|小时|day|hour|week|month", name, re.I)
    runs = _runs(p, frame, seconds)
    pace = _pace(runs, _days(word[0]) * 86400 / (seconds or 30 * 86400) if word else 0.0)
    sinking = (runs["fell"] > 0).sum() >= 2 * max(1, (runs["fell"] < 0).sum())  # 普通的数升降各半，倒计时降得多、升得少
    return pace or (np.inf if falling or left or sinking else 0.0)


def _runs(p, frame, seconds):
    """把结果按对象、按先后排好：第几期 t、结果 y、比上一行过了几期 went、降了多少 fell、属于第几段连续下降 run（持平也算在段里）。"""
    when = as_time(frame[p.time])
    t = np.floor((when - when.min()).dt.total_seconds() / seconds + 1e-6) if seconds else (when.dt.year - when.min().year) * 12 + when.dt.month - when.min().month
    who = frame.groupby(list(p.keys), dropna=False, sort=False).ngroup() if p.keys else 0
    use = pd.DataFrame({"who": who, "t": t, "y": finite(frame[p.target])}).dropna().sort_values(["who", "t"], kind="stable")
    last = use.groupby("who").shift()
    use["went"], use["fell"] = use["t"] - last["t"], last["y"] - use["y"]
    return use.assign(run=(~(use["fell"] >= 0)).cumsum())


def _pace(runs, named):
    """倒计时的 1 等于几期：每段从第一次降到最后一次降，过了几期、降了多少，取偏大的。named 是照名字换算出来的，两个里用大的。量不出来返回 0。

    短的段正好跨个周末，比值就偏得厉害，所以只看降得较多的那一半。没说到头就往上走的多了，说明它不是一天天倒数的，量出来的不作数。
    """
    down = runs[runs["fell"] > 0]
    ends = down.groupby("run").agg(t0=("t", "first"), t1=("t", "last"), y0=("y", "first"), y1=("y", "last"))
    ends = ends[ends["y0"] > ends["y1"]]
    if len(down) < 30 or ends.empty:
        return 0.0
    fell = ends["y0"] - ends["y1"]
    unit = max(named, float(((ends["t1"] - ends["t0"]) / fell)[fell >= fell.median()].max()))
    early = (runs["fell"] < 0) & ((runs["y"] + runs["fell"]) * unit > runs["went"])
    return unit if early.sum() <= 0.1 * len(down) else 0.0


def farthest(p, frame, unit, seconds):
    """这些行的倒计时最远说到第几期。周末、取整会让实际比“数 × 单位”晚一点，晚多少也照数据里最多的算。"""
    runs = _runs(p, frame, seconds)
    ends = runs["t"] + runs["y"] * unit
    return float(ends.max() + (ends - ends.groupby(runs["run"]).cummin()).max())


def echo(p, frame):
    """相邻两期的结果几乎一样，又说当期就知道，多半是结果要过一阵才知道。返回一句提醒，没有问题就返回空的。"""
    if not p.time or p.wait or p.kind == "rank":
        return ""
    use = frame[[p.time, *p.keys, p.target]].dropna(subset=[p.target])
    use = use.assign(**{p.time: as_time(use[p.time])}).sort_values([*p.keys, p.time], kind="stable")
    before = use.groupby(list(p.keys), dropna=False)[p.target].shift(1) if p.keys else use[p.target].shift(1)
    both = before.notna()
    if both.sum() < 60:
        return ""
    if p.kind == "class":
        now, last = use[p.target][both].astype(str), before[both].astype(str)
        near = float((now == last).mean()) > 0.95 and float((now == last).mean()) > float((now.value_counts(normalize=True) ** 2).sum()) + 0.02
    else:
        now, last = use[p.target][both].astype(float), before[both].astype(float)
        step = (now - last).round(6)
        # 几乎不动，或每期都减掉同样多（倒计时）
        near = float(step.abs().median()) < 0.02 * float(now.std() or 1) or float((step == step.mode().iloc[0]).mean()) > 0.8 and step.mode().iloc[0] != 0
    return f"“{p.target}”和前一期几乎一样。它如果要过一阵才知道，例如“还能用多少天”，请在“结果要过多久才知道”里填上，否则成绩会虚高。" if near else ""


def _under(kind, y, positive):
    """默认的损失倍数。情况越少见，漏掉一个越可惜，否则系统会选择几乎不提醒。"""
    if kind == "stock":
        return 3.0
    if kind != "class" or positive is None:
        return 1.0
    share = float((y.dropna().map(lambda v: str(v)) == positive).mean())
    return float(np.clip(round((1 - share) / max(share, 1e-3)), 1, 20))


_PLANNED = (r"促销|活动|折扣|计划|排期|节假日|假日|假期|寒暑假|周末|星期|价格|售价|定价|标价|电价|开学|是否开放|是否营业|班次|值班|上限|容量|在用|"
            r"预报|预订|promo|holiday|plan|sched|price|discount|event|weekday|weekend|campaign|forecast|tariff|firmware|version|capacity")
_SETTLED = r"备货|订货|进货|补货|采购|备餐|排班|安排|预留|stocked|ordered|prepared|rostered"
_HAPPENED = r"销量|销售|卖出|需求|用量|用掉|领用|消耗|客流|人数|人次|到店|就餐|sales|sold|demand|usage|consum|visitors"
_AFTER = r"本次通话|通话时长|用时|耗时|本次.*(?:时长|结果)|处理结果|处理时长|完成时间|关闭时间|解决时间|实际|事后|call.?duration|resolved|closed.?at|^actual"


def _fixed(frame, name, keys):
    """同一个对象上从不变化的列，是对象自身的属性，例如门店面积。"""
    if not keys:
        return False
    return bool((frame.groupby(list(keys), dropna=False)[name].nunique() <= 1).mean() > 0.98)


def _pool(frame, time):
    return max(1, int(frame.groupby(as_time(frame[time])).size().median())) if time else len(frame)


def _soldout(frame):
    for c in frame.columns:
        if re.search(r"缺货|断货|售罄|卖完|sold.?out|stock.?out", str(c), re.I) and frame[c].nunique() <= 2:
            return c
    return None


def questions(p, frame, targets=None, step=None):
    """每个问题都说明为什么要问，并带默认答案。"""
    others = [c for c in frame.columns if c not in (p.target, p.time, *p.keys, *p.drop)]
    if step is None and p.time:
        step = step_of(as_time(frame[p.time]))[0]
    step = step or "期"
    asks = [
        {"id": "kind", "ask": "你想要的是哪一种结果？", "type": "choice", "value": p.kind,
         "options": [
             {"value": "number", "label": "一个数量，例如明天卖多少"},
             {"value": "stock", "label": "该安排多少，例如备多少货、排多少人"},
             {"value": "class", "label": "属于哪一类，例如会不会流失"},
             {"value": "rank", "label": "一份名单，例如先联系哪 200 个客户"}],
         "why": "这决定了怎样才算好。"},
        {"id": "target", "ask": "表里哪一列是你想知道的结果？", "type": "choice", "value": p.target,
         "options": [{"value": c, "label": c} for c in (targets or [p.target])], "why": "系统会学着提前算出这一列。"},
    ]
    if p.time and as_time(frame[p.time]).duplicated().any():
        maybe = [c for c in frame.columns if c not in (p.target, p.time) and (c in p.keys or 1 < frame[c].nunique() <= max(2, len(frame) // 8) and (
            not numeric(frame[c]) or re.search(_NUMBERED, str(c), re.I)))]
        if maybe:
            asks.append({"id": "keys", "ask": "每一行说的是谁？", "type": "many", "value": list(p.keys), "options": [{"value": c, "label": c} for c in maybe],
                         "why": "例如每一行是一家门店的一种商品，就勾“门店”和“商品”。系统会把同一个对象前后的记录连起来看。勾错了，就会把别人的历史当成它的。"})
    if p.time:
        early = p.lead - p.wait
        asks.append({"id": "lead", "ask": f"要提前几{step}知道结果？", "type": "number", "value": early,
                     "why": f"提前 {early} {step}，就只能用 {early} {step}之前的记录，这样测出来的成绩才算数。"})
        asks.append({"id": "wait", "ask": f"“{p.target}”要过几{step}才知道？", "type": "number", "value": p.wait,
                     "why": f"当{step}结束就知道的填 0。“30 天内会不会坏”要等 30 天才知道，就填 30。漏填会让成绩虚高，实际用不了。"})
        asks.append({"id": "span", "ask": f"每次要一起定下几{step}？", "type": "number", "value": p.span,
                     "why": "例如每周一定好整周，就填 7。一次看得越远越难，测试会按同样的条件进行。"})
    if others:
        asks.append({"id": "late", "ask": "做决定的时候，哪些列还不知道？", "type": "many", "value": list(p.late),
                     "options": [{"value": c, "label": c} for c in others],
                     "why": "想象你正在做决定：这一格已经能填上了吗？填不上就勾上，例如打完电话才有的通话时长。漏勾会让成绩虚高，实际用不了。"})
    if p.kind == "stock":
        asks.append({"id": "under", "ask": "少一件的损失，是多一件的几倍？", "type": "number", "value": p.under / p.over,
                     "why": "断货少赚的钱通常比积压的成本高。倍数越大，系统会建议多备一些。"})
        flags = [c for c in frame.columns if c not in (p.target, p.time, *p.keys) and frame[c].nunique() <= 2]
        asks.append({"id": "soldout", "ask": "有没有卖断货的时候？哪一列能看出来？", "type": "choice", "value": p.soldout or "",
                     "options": [{"value": "", "label": "看不出来，或从不断货"}] + [{"value": c, "label": f"“{c}”"} for c in flags],
                     "why": "断货那天的销量比真实需求少。不告诉系统，它会一直建议少备。"})
    if p.kind == "rank":
        asks.append({"id": "capacity", "ask": "名单一次最多放多少个？", "type": "number", "value": p.capacity,
                     "why": "系统只看名单里的命中情况，名单外的不影响成绩。"})
        asks.append({"id": "pool", "ask": "每次是从多少个里面挑？", "type": "number", "value": p.pool or len(frame),
                     "why": "从 2000 个里挑 200 个，和从 400 个里挑 200 个，难度完全不同。"})
    if p.kind == "class" and p.positive is not None:
        asks.append({"id": "under", "ask": "漏掉一个的损失，是误报一个的几倍？", "type": "number",
                     "value": p.under / p.over, "why": f"倍数越大，提醒越多，漏掉的“{p.positive}”越少，误报也会多一些。"})
    now = [{"value": "", "label": "没有固定办法"}]
    if p.kind in ("number", "stock"):
        if p.time:
            now += [{"value": "rule:same", "label": "参考上周或去年同期"}, {"value": "rule:roll", "label": "参考最近的平均"}]
        now += [{"value": f"col:{c}", "label": f"表里的“{c}”就是现在的做法"} for c in others if _alike(frame[c], frame[p.target])][:4]
    elif p.kind == "rank":
        now += [{"value": f"col:{c}", "label": f"按“{c}”从大到小挑"} for c in others if numeric(frame[c])][:12]
    if len(now) > 1:
        asks.append({"id": "current", "ask": "你们现在是怎么做的？", "type": "choice", "value": p.current or "",
                     "options": now, "why": "最后会告诉你比现在的做法好多少。"})
    return asks


def _alike(column, target):
    """这一列像不像“现在的做法”：和结果差不多大，也跟着结果一起变。门票价格、气温这类不像。"""
    if not numeric(column) or not numeric(target) or column.nunique() <= 5:
        return False
    both = pd.DataFrame({"a": column, "b": target}).dropna()
    if len(both) < 30 or both["b"].std() == 0 or both["a"].std() == 0:
        return False
    size = (both["a"].abs().mean() + 1e-9) / (both["b"].abs().mean() + 1e-9)
    return bool(0.4 < size < 2.5 and both["a"].corr(both["b"], method="spearman") > 0.5)


def about(p, frame):
    """确认页上那句“我会告诉你什么”要用到的几个词。"""
    y, yes = frame[p.target] if p.target in frame.columns else None, None
    if p.kind == "rank" and y is not None:
        yes = p.positive if not numeric(y) else ("是" if re.search(r"是否|会不会|有没有", str(p.target)) else "1") if set(y.dropna().unique()) == {0, 1} else None
    return {"keys": list(p.keys), "time": p.time, "step": step_of(as_time(frame[p.time]))[0] if p.time else None,
            "yes": yes}


def confirm(draft, answers, frame):
    """把用户的回答写回定义。未知字段一律拒绝。"""
    changes = {}
    for key, value in answers.items():
        if key == "kind":
            changes["kind"] = str(value)
        elif key == "target":
            changes["target"] = str(value)
        elif key == "keys":
            changes["keys"] = tuple(dict.fromkeys(str(v) for v in value))
        elif key in ("lead", "wait", "span", "capacity", "pool"):
            try:
                changes[key] = int(float(value))
            except (TypeError, ValueError) as exc:
                raise TableError("这里要填一个整数。") from exc
        elif key == "under":
            try:
                changes.update(under=float(value), over=1.0)
            except (TypeError, ValueError) as exc:
                raise TableError("损失倍数要填数字。") from exc
        elif key == "late":
            changes["late"] = tuple(str(v) for v in value)
        elif key in ("drop", "asis", "slow"):
            changes[key] = tuple(str(v) for v in value)
        elif key in ("current", "soldout"):
            changes[key] = str(value) if value else None
        else:
            raise TableError(f"没有“{key}”这个问题。")
    if "lead" in changes or "wait" in changes:
        # 用户说的提前量不含等结果的时间，合起来才是真正能用的记录离现在多远
        wait = changes.get("wait", draft.wait)
        changes["lead"] = changes["lead"] + max(0, wait) if "lead" in changes else draft.lead - draft.wait + max(0, wait)
        if changes["lead"] - max(0, wait) < 1:
            raise TableError("提前量至少是 1。")
    out = replace(draft, **changes)
    if out.time and out.time in frame.columns:
        when = as_time(frame[out.time])
        if changes.get("keys"):
            if {out.target, out.time} & set(out.keys) or not set(out.keys) <= set(frame.columns):
                raise TableError("“每一行说的是谁”不能选时间，也不能选要算的结果。")
            if _twice(when, frame, out.keys) > 0.02:
                raise TableError(f"只按“{'、'.join(out.keys)}”分不开：同一期里，同一个还有好几行。请再勾上一列。")
        elif "keys" not in changes and (out.target != draft.target or out.target in out.keys):
            out = replace(out, keys=_keys(frame, out.time, when, out.target))  # 结果列改了，对象要重新认
    if out.keys != draft.keys and "late" not in changes:
        out = replace(out, late=tuple(c for c in out.late if not _fixed(frame, c, out.keys)))
    if out.kind == "rank" and out.capacity is None:
        out = replace(out, capacity=max(1, int(0.1 * len(frame))))
    if out.kind == "rank" and out.pool is None:
        out = replace(out, pool=max(out.capacity, _pool(frame, out.time)))
    if out.target != draft.target or out.kind != draft.kind:
        y = frame[out.target] if out.target in frame.columns else pd.Series(dtype=float)
        positive = str(y.value_counts().index[-1]) if y.nunique() == 2 else None
        yes = [v for v in y.dropna().unique() if re.fullmatch(r"1|1\.0|是|yes|true|y", str(v), re.I)]
        out = replace(out, positive=str(yes[0]) if yes and positive else positive)
        if out.time and "wait" not in answers and out.target != draft.target:
            wait = min(_wait(out.target, y, step_of(as_time(frame[out.time]))[0]), as_time(frame[out.time]).nunique() // 6)
            out = replace(out, wait=wait, lead=out.lead - out.wait + wait)
        if "under" not in answers:
            out = replace(out, under=_under(out.kind, y, out.positive), over=1.0)
        if out.time and "late" not in answers and out.target != draft.target and draft.target in frame.columns and not re.search(
                _PLANNED, draft.target, re.I):
            out = replace(out, late=(*out.late, draft.target))  # 原来的结果列同样要事后才知道
    clash = {out.target, out.time, *out.keys}
    if out.soldout and out.soldout not in clash and out.soldout not in out.late and out.time:
        out = replace(out, late=(*out.late, out.soldout))
    out = replace(out, late=tuple(c for c in out.late if c not in clash),
                  drop=tuple(c for c in out.drop if c not in clash and c not in out.late))
    out = replace(out, slow=tuple(c for c in out.late if c in out.slow or _ahead(c, out, frame)) if out.wait else ())
    return out.check(frame)


def _ahead(name, p, frame):
    """这一列记的是不是以后的事：名字里说了，或者每期正好少一（倒计时）。宁可当成要等，也不能当成昨天就知道。"""
    many = r"[\d一二两三四五六七八九十半]+\s*个?(?:天|日|周|星期|月|小时|days?|weeks?|months?|hours?)\s*(?:之?内|以内|后)"
    if _wait(name, frame[name], "天") or re.search(r"未来|今后|接下来|往后|剩余|还能|还有几|下一?次|until|next|remain|" + many, str(name), re.I):
        return True
    return _falling(name, p, frame)


def _falling(name, p, frame):
    """每期正好少一。"""
    if not numeric(frame[name]) or not p.time:
        return False
    use = frame[[p.time, *p.keys, name]].assign(**{p.time: as_time(frame[p.time])}).sort_values([*p.keys, p.time], kind="stable")
    step = (use.groupby(list(p.keys), dropna=False)[name].diff() if p.keys else use[name].diff()).dropna()
    return len(step) >= 30 and float((step == -1).mean()) > 0.6
