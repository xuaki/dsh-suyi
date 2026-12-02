# -*- coding: utf-8 -*-
"""按当前规则重算历史记忆的 weight。

为什么需要：规则改过几版（收紧定义级词、assistant 折扣），但已经写进库里的
weight 是**旧规则**算的——它们会一直占着排行榜前排。
2026-12-03 实测：两条我的工作汇报还是 1.00，把真正那句原文挤下去了。

用法：
    python recompute_weight.py --dry-run    # 只看会改哪些
    python recompute_weight.py              # 真改
    python recompute_weight.py --limit 300  # 只处理最近 300 条
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from typing import Any, Dict, List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from persona_memory.salience import compute_salience  # noqa: E402


def db_path() -> str:
    env = os.environ.get("MNEMOSYNE_DB")
    if env and os.path.exists(env):
        return env
    return os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "_inspect",
        "mnemosyne-data",
        "data",
        "memory.db",
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="只处理最近 N 条（0 = 全部）")
    ap.add_argument("--show", type=int, default=8, help="展示变化最大几条")
    args = ap.parse_args()

    path = db_path()
    if not os.path.exists(path):
        print(f"找不到记忆库：{path}")
        return 2

    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    sql = "SELECT id, content, metadata_json FROM memories WHERE status IN ('active','candidate')"
    if args.limit:
        sql += f" ORDER BY created_at DESC LIMIT {int(args.limit)}"
    rows = list(con.execute(sql))

    changes: List[Dict[str, Any]] = []
    for r in rows:
        try:
            meta = json.loads(r["metadata_json"] or "{}") or {}
        except Exception:
            meta = {}
        # 我手动称过的不动——那是我的判断，规则没资格覆盖
        if isinstance(meta.get("my_weight"), (int, float)):
            continue
        role = str(meta.get("role") or "")
        new, _detail = compute_salience(str(r["content"] or ""), role=role)
        old = meta.get("weight")
        if isinstance(old, (int, float)) and abs(float(old) - new) < 0.02:
            continue
        changes.append({"id": r["id"], "old": old, "new": new, "meta": meta, "content": str(r["content"] or "")})

    print(f"扫描 {len(rows)} 条，需要重算 {len(changes)} 条")
    if not changes:
        return 0

    changes.sort(key=lambda x: abs((x["new"] or 0) - (x["old"] if isinstance(x["old"], (int, float)) else 0)), reverse=True)
    print(f"\n变化最大的 {min(args.show, len(changes))} 条：")
    for c in changes[: args.show]:
        old = c["old"] if isinstance(c["old"], (int, float)) else None
        old_s = f"{old:.2f}" if old is not None else "  — "
        print(f"  {old_s} → {c['new']:.2f}  {c['content'][:46].replace(chr(10), ' ')}")

    if args.dry_run:
        print("\n（dry-run：什么都没改）")
        return 0

    n = 0
    for c in changes:
        meta = dict(c["meta"])
        meta["weight"] = c["new"]
        try:
            con.execute(
                "UPDATE memories SET metadata_json = ?, updated_at = datetime('now') WHERE id = ?",
                (json.dumps(meta, ensure_ascii=False), c["id"]),
            )
            n += 1
        except Exception as e:  # noqa: BLE001
            print(f"  ! {c['id']} 失败: {e}")
    con.commit()
    print(f"\n已重算 {n} 条")
    return 0


if __name__ == "__main__":
    sys.exit(main())
