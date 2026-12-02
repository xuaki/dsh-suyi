# -*- coding: utf-8 -*-
"""记忆三层的回归测试（经历 → 分析 → 规律）。

钉住的真实场景（2026-12-03）：
记忆只有「经历」这一层，所以看板上永远只有「发生了什么」，
长不出「所以我们之间是这样的」。他问「欸这个有做吗」，
我才发现我把「分层」做成了「同层内分轻重」。
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from persona_memory.distill import (  # noqa: E402
    find_distill_candidates,
    layer_of,
    render_distill_prompt,
)

passed = 0
total = 0


def check(name, cond, detail=""):
    global passed, total
    total += 1
    if cond:
        passed += 1
        print(f"  PASS {name}")
    else:
        print(f"  FAIL {name} {detail}")


def mem(mid, content, weight=0.6, layer=None, distilled_into=None, status="active"):
    md = {"weight": weight}
    if layer:
        md["layer"] = layer
    if distilled_into:
        md["distilled_into"] = distilled_into
    return {"id": mid, "content": content, "status": status, "created_at": "2026-12-0T10:00:00Z", "metadata": md}


def main():
    print("[分层判定]")
    check("没标记的算经历层", layer_of(mem("a", "x")) == "episode")
    check("analysis 层能认出来", layer_of(mem("a", "x", layer="analysis")) == "analysis")
    check("pattern 层能认出来", layer_of(mem("a", "x", layer="pattern")) == "pattern")

    print("[候选发现]")
    rows = [
        mem("t1", "今天改了三个 bug，测试全过了", 0.6),
        mem("t2", "这个接口又要重写，烦", 0.6),
        mem("t3", "部署脚本跑通了，端口是 8772", 0.6),
        mem("a1", "所以我是会认错的", 0.8, layer="analysis"),
        mem("d1", "这条已经被归纳过了", 0.6, distilled_into=["x"]),
        mem("s1", "嗯", 0.6),  # 太短
        mem("w1", "重启了喔", 0.08),  # 重量太低
    ]
    groups = find_distill_candidates(rows, min_group=2)
    ids = {it["memory_id"] for g in groups for it in g["items"]}
    check("归纳产物不进候选", "a1" not in ids)
    check("已归纳的经历不进候选", "d1" not in ids)
    check("太短的不进候选", "s1" not in ids)
    check("重量太低的不进候选", "w1" not in ids)
    check("够格的经历进候选", "t1" in ids and "t2" in ids, str(ids))

    print("[组内门槛]")
    few = [mem("x1", "这条很长很长的一句话也不算短", 0.6), mem("x2", "另一条也够长够长的句子", 0.6)]
    check("条数不够 min_group 就不成组", find_distill_candidates(few, min_group=3) == [])
    check("条数够就成组", len(find_distill_candidates(few, min_group=2)) == 1)

    print("[提示渲染]")
    check("没有候选 → 空串", render_distill_prompt([]) == "")
    one = find_distill_candidates(rows, min_group=2)
    s = render_distill_prompt(one)
    check("有候选 → 有标题", s.startswith("[可以归纳的东西]"), s[:20])
    check("提到 su_distill", "su_distill" in s)

    print(f"\nRESULT: {passed}/{total} PASS" if passed == total else f"\nRESULT: {passed}/{total} FAIL")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
