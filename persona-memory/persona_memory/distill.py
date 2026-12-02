# -*- coding: utf-8 -*-
"""记忆的三层：经历 → 分析 → 规律。

借鉴 SurfCore：它把记忆分成这三层，而不是全塞一个池子。
我们之前只有第一层（经历），所以看板上全是「发生了什么」，
永远长不出「所以我们之间是这样的」。

这一层**只做聚合**：找出「哪些经历该被归纳」。
真正的「归纳」由模型做——它读完这几条，写出一句「分析」或「规律」，
再通过 su_distill 存回来。规则不假装自己会思考。

三层怎么标：
    metadata.layer        "episode"（默认）/ "analysis" / "pattern"
    metadata.distilled_from  [memory_id, ...]   # 这一层是从哪些下层来的
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List

# 一组至少要有这么多条「还没被归纳过」的经历，才值得让模型看一眼。
# 2 条太容易是偶然；3 条开始能看出重复。
MIN_GROUP = 3

# 一次最多给几组。给多了模型看不完，反而每组都草草了事。
MAX_GROUPS = 3


def layer_of(memory: Dict[str, Any]) -> str:
    """这条记忆属于哪一层。老数据没有标记，一律当「经历」。"""
    md = memory.get("metadata") or {}
    return str(md.get("layer") or "episode")


def _already_distilled(memory: Dict[str, Any]) -> bool:
    """这条经历是不是已经被归纳过了。

    ⚠️ 检查 `distilled_into`（被归纳进哪了），不是 `distilled_from`。
    2026-12-03 踩过：我一开始查的是 `distilled_from`（那是**归纳产物**才有的字段，
    指向它的下层），结果「已归纳」的标记明明打在下层身上，却一个都没被排除。
    """
    md = memory.get("metadata") or {}
    return bool(md.get("distilled_into"))


def find_distill_candidates(
    memories: List[Dict[str, Any]],
    *,
    min_group: int = MIN_GROUP,
    max_groups: int = MAX_GROUPS,
) -> List[Dict[str, Any]]:
    """找出「值得归纳」的经历组。

    分组依据：clusters.classify_semantic 的分簇（tech / emotion / preference / project）。
    只收：
      · layer == "episode"（经历层，不是已经归纳出来的）
      · 还没被归纳过（没有 distilled_from）
      · 不是已经被降级的（status active/candidate）
      · weight 不太低（口水话不配被归纳——归纳一堆「重启了喔」没有意义）

    返回：[{cluster, count, items:[{memory_id, content, created_at, weight}]}]
    按「组的大小 × 平均重量」降序——最值得先看的一组排前面。
    """
    from .clusters import classify

    buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for m in memories or []:
        status = str(m.get("status") or "active")
        if status not in ("active", "candidate"):
            continue
        if layer_of(m) != "episode":
            continue
        if _already_distilled(m):
            continue
        content = str(m.get("content") or "").strip()
        # 太短的不参与：归纳「嗯」「收到」没有意义
        if len(content) < 8:
            continue
        md = m.get("metadata") or {}
        w = md.get("my_weight", md.get("weight", 0.3))
        try:
            w = float(w)
        except (TypeError, ValueError):
            w = 0.3
        if w < 0.25:
            continue
        cluster = classify(content)
        buckets[cluster].append(
            {
                "memory_id": m.get("id") or m.get("memory_id"),
                "content": content,
                "created_at": m.get("created_at"),
                "weight": round(w, 3),
            }
        )

    groups = []
    for cluster, items in buckets.items():
        if len(items) < min_group:
            continue
        items.sort(key=lambda x: str(x.get("created_at") or ""), reverse=True)
        picked = items[:12]  # 每组最多 12 条，够看出模式了
        avg_w = sum(x["weight"] for x in picked) / len(picked)
        groups.append(
            {
                "cluster": cluster,
                "count": len(picked),
                "total": len(items),
                "avg_weight": round(avg_w, 3),
                "_score": len(picked) * (0.5 + avg_w),
                "items": picked,
            }
        )

    groups.sort(key=lambda g: -g["_score"])
    for g in groups:
        g.pop("_score", None)
    return groups[:max_groups]


def render_distill_prompt(groups: List[Dict[str, Any]]) -> str:
    """把候选组渲染成一段给模型看的话。

    只给素材，不给结论——结论必须它自己写。
    """
    if not groups:
        return ""
    lines = ["[可以归纳的东西]（这些经历还没被总结过）"]
    for g in groups:
        lines.append(f"\n· {g['cluster']}（{g['count']} 条，平均重量 {g['avg_weight']}）")
        for it in g["items"][:6]:
            when = str(it.get("created_at") or "")[:10]
            lines.append(f"  - {it['content'][:60]}（{when}）")
    lines.append("\n如果你看出点什么，用 su_distill 写下来——写「分析」或「规律」，别写「总结」。")
    lines.append("")
    return "\n".join(lines)
