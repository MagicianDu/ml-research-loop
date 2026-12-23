"""独立实体、分组切分、观测覆盖和数据揭晓契约。"""

from collections import Counter
from statistics import mean

from .version_store import require


def check_splits(folds, identity):
    """identity 使用来源及实体的稳定标识，不能把路径、文件名当独立对象。"""
    require(folds and identity, "缺少切分或实体标识")
    tested = Counter()

    def group(names):
        ids = {identity[n] for n in names}
        require(len(ids) == len(names) and ids and None not in ids, "重复实体或空集合")
        return ids

    universe = group(identity)
    for split in folds:
        subsets = [group(split[k]) for k in ("train", "calibration", "test")]
        require(
            set.union(*subsets) == universe and sum(map(len, subsets)) == len(universe),
            "外折重叠或缺失",
        )
        tested.update(subsets[-1])
        inner_used = Counter()
        for item in split.get("inner", []):
            train, val = group(item["fit"]), group(item["dev"])
            require(train | val == subsets[0] and not train & val, "内折污染")
            inner_used.update(val)
        if split.get("inner"):
            require(inner_used == Counter(subsets[0]), "内折覆盖不一致")
    require(tested == Counter(universe), "独立测试对象须恰好出现一次")


def verify_fit(expected, actual):
    require(
        len(expected) == len(actual) == len(set(actual)) and set(expected) == set(actual),
        "复用了其他折拟合产物",
    )


def support(groups, conditions, splits, horizon):
    """每个实体提供一个已成熟的剩余记录时长序列。每只等权，另报各折类别支持度。"""
    require(type(horizon) is int and horizon > 0, "时域必须为正")
    require(groups and groups.keys() == conditions.keys(), "缺少工况映射")
    require(all(g and all(y >= 0 for y in g) for g in groups.values()), "无有效标签")

    def count(names):
        return {
            "positive": sum(min(groups[n]) <= horizon for n in names),
            "negative": sum(max(groups[n]) > horizon for n in names),
            "units": len(names),
        }

    folds = {
        str(r["fold"]): {k: count(r[k]) for k in ("train", "calibration", "test")} for r in splits
    }
    by_condition = {
        str(k): count([n for n in groups if conditions[n] == k]) for k in set(conditions.values())
    }
    missing = [
        f"折{fold}/{section}"
        for fold, part in folds.items()
        for section, vals in part.items()
        if not vals["positive"] or not vals["negative"]
    ]
    missing.extend(
        f"工况{k}" for k, v in by_condition.items() if not v["positive"] or not v["negative"]
    )
    return {
        "points": sum(map(len, groups.values())),
        "support": count(groups),
        "folds": folds,
        "by_condition": by_condition,
        "horizon": horizon,
        "gaps": missing,
        "negative_units": sorted(n for n in groups if max(groups[n]) > horizon),
        "constant": mean(mean(y <= horizon for y in g) for g in groups.values()),
    }
