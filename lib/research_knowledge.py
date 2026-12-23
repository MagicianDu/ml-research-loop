"""P3。证据、方法和使用记录以不可变 K 版本写入；撤销属于不能随分支回退的事实。"""

import ast
from math import isfinite
from .version_store import key, require


def proposal(model, source, rule, receipt, mode, control, declared):
    """接收留存提案，检查合同。只编译检查，不执行模型给出的代码。"""
    require(
        model == "gpt-6.3-astra" and receipt and control and mode in (0, 1),
        "缺少回执、模式或原库对照",
    )
    require(
        set(rule) == set("hypothesis risk signal cut side gain max_harm".split()),
        "提案字段不全",
    )
    require(
        rule["hypothesis"]
        and rule["risk"]
        and rule["signal"]
        and rule["side"] in {"low", "high"}
        and isfinite(rule["cut"])
        and 0.005 <= rule["gain"] <= 0.1
        and 0 <= rule["max_harm"] <= 0.08,
        "证伪规则不完整",
    )
    tree = ast.parse(source)
    require(
        len(tree.body) == 1
        and isinstance(tree.body[0], ast.FunctionDef)
        and tree.body[0].name == "predict"
        and [x.arg for x in tree.body[0].args.args] == ["x", "mode"]
        and any(isinstance(x, ast.Return) for x in ast.walk(tree)),
        "缺少预测入口或返回值",
    )
    compile(tree, "<只读提案>", "exec")
    return dict(
        model=model,
        source=source,
        source_digest=key(source),
        mode=mode,
        receipt=receipt,
        control=control,
        expected=rule["hypothesis"],
        alternative=rule["risk"],
        test=rule,
        declared=declared,
        abandon="目标组未过改善线、反例组越过损害线或保护项失败则放弃该片段。声明不清、未触发、覆盖不足均不得升级",
        intervention="只关闭当前段，其余段保持不变。目标和反例分别至少两台设备",
        execute=False,
    )


def falsify(plan, item, confirmed):
    """复算单段实际开关检验。事后补录的声明范围只可收窄证据。"""
    a, b = item["target"], item["counter"]
    covered = all(
        x["devices"] >= 2
        and x["points"] > 0
        and x["gain"] is not None
        and isfinite(x["gain"])
        for x in (a, b)
    )
    rule = plan["test"]
    passed = bool(
        covered and a["gain"] >= rule["gain"] and b["gain"] >= -rule["max_harm"]
    )
    accepted = passed and item["protected"]
    require(
        (covered, passed, accepted)
        == (item["covered"], item["passed"], item["accepted"])
        and (not confirmed or accepted),
        "证伪回执不一致",
    )
    scope = plan["declared"]
    stage = item["phase"] + 1
    if not item["changed"]:
        verdict = "未生效"
    elif not scope:
        verdict = "阶段未明确"
    elif stage not in scope:
        verdict = "越出声明"
    elif not covered:
        verdict = "缺少观测"
    elif not accepted:
        verdict = "局部反例"
    elif not confirmed:
        verdict = "复核未过"
    else:
        verdict = "局部支持"
    return dict(
        verdict=verdict,
        confirmed=confirmed,
        stage=stage,
        upgrade=False,
        measurement=item,
    )


def grade(rows, *, min_entities=2):
    """同一任务族内同一设备不得凭重放增加独立样本。相反方向同时保留。"""
    require(min_entities >= 2, "至少需要两个独立对象")
    seen = {}
    support = set()
    adverse = set()
    local = set()
    for row in rows:
        u = (row["family"], row["origin"], row["entity"])
        require(all(u) and row["effect"] in (-1, 0, 1), "证据缺少来源或方向")
        seen.setdefault(u, set()).add(row["effect"])
        if row["effect"] < 0:
            adverse.add(u)
        elif row["effect"] > 0:
            local.add(u)
            if all(
                row.get(k) is True
                for k in ("independent", "negative_control", "within_scope", "observed")
            ):
                support.add(u)
    families = {
        u[0] for u in support if sum(v[0] == u[0] for v in support) >= min_entities
    }
    status = "假设"
    if local:
        status = "本地观察"
    if families:
        status = "任务内独立复现"
    if len(families) >= 2:
        status = "跨任务支持"
    if adverse:
        status = "收窄或复核"
    return dict(
        status=status,
        units=len(seen),
        support=len(support - adverse),
        counter=len(adverse),
    )


class Knowledge:
    def __init__(self, ledger):
        self.db = ledger

    def add(self, kind, data, at, parents=()):
        require(
            kind
            in ("观察", "主张", "方法", "反例", "假设", "使用", "快照", "证伪", "决策"),
            "未知知识类别",
        )
        require(all(self.get(p)["at"] <= at for p in parents), "未来知识")
        return self.db.put("K", dict(type=kind, at=at, data=data), parents=parents)

    def get(self, ref):
        obj = self.db.version(ref)
        require(obj["kind"] == "K", "版本不是知识")
        return obj["payload"]

    def frozen(self, refs, at):
        valid = sorted(
            {x for x in refs if self.get(x)["at"] <= at and not self.blocked(x)}
        )
        return self.add("快照", dict(refs=valid), at, valid)

    def blocked(self, ref):
        banned = {x for t, x, _ in self.db.status()["facts"] if t == "ban"}
        stack = [ref]
        visited = set()
        while stack:
            item = stack.pop()
            if item in banned:
                return True
            if item not in visited:
                visited.add(item)
                obj = self.db.version(item)
                stack.extend([*obj["parents"], *obj["uses"].values()])
        return False

    def retrieve(self, snapshot, target):
        snap = self.get(snapshot)
        require(
            snap["type"] == "快照" and snap["at"] <= target["start"],
            "启动时点或快照冲突",
        )
        hits = []
        excluded = {}
        for ref in snap["data"]["refs"]:
            obj = self.get(ref)
            if obj["type"] != "方法":
                continue
            m = obj["data"]
            reason = None
            if (
                self.blocked(ref)
                or not m["allowed"]
                or any(
                    t == "ban" and x == snapshot
                    for t, x, _ in self.db.status()["facts"]
                )
            ):
                reason = "已撤销或无权限"
            elif not target["origins"] or not m["origins"]:
                reason = "来源未核实"
            elif set(target["origins"]) & set(m["origins"]):
                reason = "来源或对象重叠"
            elif m["tasks"] and target["task"] not in m["tasks"]:
                reason = "任务不兼容"
            elif not set(m["requires"]) <= set(target["features"]):
                reason = "事件、观测或风险口径不兼容"
            if reason:
                excluded[ref] = reason
            else:
                hits.append(
                    dict(
                        ref=ref,
                        name=m["name"],
                        method=m["method"],
                        supports=m["supports"],
                        counters=m["counters"],
                        match=len(set(m["tags"]) & set(target["tags"])),
                    )
                )
        return dict(
            hits=sorted(hits, key=lambda h: (-h["match"], h["name"])), excluded=excluded
        )

    def use(self, refs, consumer, at, *, applied=False):
        require(
            refs and consumer and all(not self.blocked(r) for r in refs),
            "引用已撤销或为空",
        )
        return self.add("使用", dict(consumer=consumer, applied=applied), at, refs)

    def revoke(self, ref, reason):
        self.db.mark("ban", ref, reason)
        # 扫描全部使用记录，不依赖当前分支是否仍指向它们。
        with self.db._db() as db:
            refs = [r[0] for r in db.execute("SELECT id FROM versions ORDER BY id")]
        alerts = []
        for item in refs:
            obj = self.db.version(item)
            if (
                obj["kind"] == "K"
                and obj["payload"].get("type") == "使用"
                and self.blocked(item)
            ):
                data = obj["payload"]["data"]
                alerts.append(
                    dict(
                        use=item,
                        consumer=data["consumer"],
                        status="进入复核" if data["applied"] else "阻断待执行",
                    )
                )
        return alerts


def transfer(matches, scope):
    """只传入方法标识和目标语义。禁止拷贝原阈值、公式和事后标签。"""
    methods = {x["name"]: x["ref"] for x in matches["hits"]}
    require(
        set(scope) == {"target", "outside", "metric", "baseline", "risk"}
        and all(scope.values()),
        "目标定义不全或含禁用信息",
    )
    if not {"K02", "K03"} <= methods.keys():
        return dict(status="无法迁移", execute=False)
    return dict(
        status="待证",
        execute=False,
        uses=[methods[x] for x in ("K02", "K03")],
        hypothesis=f"只准在{scope['target']}生效的修正，拦截越界后可减少{scope['outside']}的损害",
        alternative="减少替换次数即可产生相同效果",
        test=f"在{scope['baseline']}上逐点开关，固定提名池、接受数和算力，比较{scope['metric']}",
        arms=["无记忆", "随机兼容记忆", "按条件检索", "完整策略", "随机等接受数"],
        abandon=f"未胜随机限额或{scope['risk']}越界则撤销映射，恢复本地对照",
        target_result=None,
    )


def scope_check(contexts, base, candidate, target):
    """迁移后的开关只看声明时能知道的条件，不读目标真值。返回反例位置。"""
    require(
        len(contexts) == len(base) == len(candidate) > 0 and target,
        "输入或目标条件缺失",
    )
    actual = []
    outside = []
    guarded = []
    for i, (context, b, c) in enumerate(zip(contexts, base, candidate, strict=True)):
        require(
            isfinite(b) and isfinite(c) and set(target) <= set(context),
            "不能核对实际生效范围",
        )
        allowed = all(context[k] == v for k, v in target.items())
        if b != c:
            actual.append(i)
            if not allowed:
                outside.append(i)
        guarded.append(c if allowed else b)
    return dict(
        changes=actual,
        outside=outside,
        guarded=guarded,
        eligible=bool(actual) and not outside,
    )
