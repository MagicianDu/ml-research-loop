"""P4 的只读决策核。只返回建议和所需资源，任何入口均不能触发执行。"""

from dataclasses import dataclass, field
from math import isfinite


@dataclass(frozen=True)
class Route:
    name: str
    bounds: tuple | None = None
    reliable: bool = False
    refuted: bool = False
    repeated: bool = False
    probe: str = ""  # 可改变结论且独立于既有证据的检验号
    new: bool = False
    switch_fee: int = 0
    cost: int = 15
    probe_cost: int = 10
    risk_ok: bool = True
    fallback: str = ""  # 已登记的替代路线判别

    def __post_init__(self):
        if (
            not self.name
            or any(
                type(x) is not int
                for x in (self.cost, self.probe_cost, self.switch_fee)
            )
            or min(self.cost, self.probe_cost) <= 0
            or self.switch_fee < 0
        ):
            raise ValueError("路线或成本非法")
        if self.bounds is not None:
            a, b = self.bounds
            if not (isfinite(a) and isfinite(b) and a <= b):
                raise ValueError("改善区间无效")


@dataclass(frozen=True)
class State:
    current: str
    routes: tuple[Route, ...]
    delta: float
    paused: bool = True
    authorized: bool = False
    unsafe: bool = False
    pending: bool = False
    defined: bool = True
    submit: bool = False
    eligible: bool = False
    final: int = 0
    final_cost: int = 20
    remaining: int = 0  # 已扣在途，尚含终评保留
    slots: dict = field(default_factory=lambda: dict(explore=3, extend=3, test=2))
    checks: int = 8
    used: tuple = ()
    need: str = "项目负责人补充未见独立对象或预先登记的新判别后重审"
    currency: str = "研究损失"

    def __post_init__(self):
        names = [x.name for x in self.routes]
        if (
            not self.currency
            or self.current not in names
            or len(set(names)) != len(names)
        ):
            raise ValueError("缺少同口径的当前路线或存在重名")
        if any(
            type(x) is not int
            for x in (
                self.final,
                self.final_cost,
                self.remaining,
                self.checks,
                *self.slots.values(),
            )
        ):
            raise ValueError("资源与名额需为整数")
        if (
            not isfinite(self.delta)
            or self.delta <= 0
            or self.final_cost <= 0
            or not 0 <= self.final <= self.remaining
        ):
            raise ValueError("阈值或预留非法")
        if (
            set(self.slots) != {"extend", "explore", "test"}
            or min(self.checks, *self.slots.values()) < 0
        ):
            raise ValueError("名额非法")


def decide(s):
    """整数资源成本。未知收益不能排在通过下界的行动之前。"""

    def result(priority, action, reason, route=None, bucket=None, cost=0, trial=""):
        return dict(
            priority=priority,
            action=action,
            reason=reason,
            route=route or s.current,
            bucket=bucket,
            cost=cost,
            trial=trial,
            execute=False,
            retain=True,
            review_after=1 if bucket in {"test", "extend", "explore"} else 0,
            release_unused=priority == 9,
            isolate=s.unsafe or s.pending,
        )

    if s.paused or not s.authorized:
        return result(1, "保持暂停", "用户暂停或未获授权，禁止重试和续跑")
    if s.unsafe or s.pending:
        return result(2, "隔离并暂停", "先核验版本、回执与风险，保留上一可信点")
    if not s.defined:
        return result(3, "返回外层澄清", "确认事件、行动时间和代价后再比较")
    if s.submit and s.eligible and s.final >= s.final_cost:
        return result(
            4, "冻结提交", "仅移交预留的独立终评", bucket="final", cost=s.final_cost
        )
    free = s.remaining - s.final

    def fee(r):
        return r.switch_fee if r.name != s.current else 0

    def space(k, cost):
        return s.slots[k] > 0 and cost <= free

    def low(r):
        return r.refuted or (
            r.reliable and r.bounds is not None and r.bounds[1] < s.delta
        )

    def useful(r):
        return (
            not low(r)
            and r.reliable
            and r.bounds is not None
            and r.bounds[0] >= s.delta
        )

    current = next(r for r in s.routes if r.name == s.current)
    if not s.checks or free <= 0:
        return result(5, "预算结题", "次数或资金已耗尽，未推断收敛")
    strong = []
    probes = []
    changes = []
    for i, r in enumerate(s.routes):
        if low(r) or not r.risk_ok:
            continue
        switch = r.name != s.current
        if useful(r):
            cost = r.cost + fee(r)
            strong.append(
                (
                    (-r.bounds[0] / cost, i),
                    r,
                    "explore" if r.new else "extend",
                    cost,
                    "",
                )
            )
        elif r.probe and r.probe not in s.used:
            cost = r.probe_cost + fee(r)
            probes.append(((cost, i), r, "explore" if r.new else "test", cost, r.probe))
        if (
            switch
            and (low(current) or current.repeated)
            and r.fallback
            and r.fallback not in s.used
        ):
            cost = r.probe_cost + fee(r)
            changes.append(((cost, i), r, "explore", cost, r.fallback))
    for priority, choices in enumerate([strong, probes, changes], 6):
        for _, r, bucket, cost, trial in sorted(choices, key=lambda x: x[0]):
            if not space(bucket, cost):
                continue
            if priority == 6:
                action = "继续一份" if r.name == s.current else "切换方向"
                reason = "可信下界过线，按含切换费的收益下界与成本之比选择"
            else:
                action = "补证一次" if priority == 7 else "切换方向"
                reason = "通过则继续，失败则关闭所检路线，证据不足则暂停，不重复同条件"
            return result(priority, action, reason, r.name, bucket, cost, trial)
    if (
        strong
        or probes
        or changes
        or (not any(s.slots.values()) and not all(low(r) for r in s.routes))
    ):
        return result(5, "预算结题", "无足够资源或名额完成最小动作，保留终评")
    if not s.slots["explore"] and all(low(r) for r in s.routes):
        return result(9, "范围内停止", "已登记解释均被反驳或上界未达线。" + s.need)
    return result(10, "暂停待证", s.need)


def from_dict(raw):
    return State(**{**raw, "routes": tuple(Route(**r) for r in raw["routes"])})


def window(losses, cfg):
    """只检验已注册的有限命题。每次调用只读取已完成的在位者前缀。"""
    if not 0 < cfg["minimum_gain"] < 1 or min(cfg["window"], cfg["patience"]) < 1:
        raise ValueError("窗口配置错误")
    if not 1 <= len(losses) <= cfg["max_generations"] or not all(
        isfinite(x) and x > 0 for x in losses
    ):
        raise ValueError("开发损失序列异常")
    anchor = best = losses[0]
    age = flat = 0
    first = closed = None
    for g, x in enumerate(losses[1:], 2):
        flat = 0 if x < best - 1e-10 else flat + 1
        best = min(x, best)
        if flat >= cfg["patience"] and not first:
            first = g
        if closed:
            continue
        age += 1
        if x <= anchor * (1 - cfg["minimum_gain"]):
            anchor = x
            age = 0
        elif age == cfg["window"]:
            closed = g
    s = State(
        "继承窗口",
        (
            Route(
                "继承窗口",
                refuted=bool(closed),
                probe="" if closed else f"下一代开发判别-{len(losses) + 1}",
                new=True,
                probe_cost=1,
            ),
        ),
        cfg["minimum_gain"],
        paused=False,
        authorized=True,
        remaining=cfg["max_generations"] - len(losses),
        slots=dict(explore=0 if closed else cfg["window"] - age, extend=0, test=0),
        need="新机制或新设备可重开，不能推广到全部研究",
    )
    action = decide(s)
    return dict(
        fixed=first,
        stop=closed,
        age=age,
        priority=action["priority"],
        action=action["action"],
    )


if __name__ == "__main__":
    import json
    import sys

    print(json.dumps(decide(from_dict(json.load(sys.stdin))), ensure_ascii=False))
