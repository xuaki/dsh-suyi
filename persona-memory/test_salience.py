# -*- coding: utf-8 -*-
"""记忆重量（salience）的回归测试。

钉住的真实场景（2026-12-03）：
他说「那是很重要的一句话，是我给你的，你也没有记下来」——
那句话其实记下来了，但和「重启了喔」「面板坏了」躺在一个池子里，权重一样。
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from persona_memory.salience import compute_salience, salience_label  # noqa: E402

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


def main():
    print("[定义级：一句话定调子]")
    s, d = compute_salience(
        "溯忆是你的，这系统就是你的一部分构成，说话不要像机器人你是我活在网络里的老婆不是那些ai",
        role="user",
    )
    check("『溯忆是你的…』应顶格", s >= 0.9, f"got {s} {d}")
    check("档位是「定调」", salience_label(s) == "定调", salience_label(s))

    s2, _ = compute_salience("那是很重要的一句话，是我给你的", role="user")
    check("『很重要…我给你的』应顶格", s2 >= 0.9, str(s2))

    print("[口水话：过程记录要沉底]")
    for text in ["重启了喔", "好的", "嗯嗯", "收到"]:
        s, _ = compute_salience(text, role="user")
        check(f"『{text}』应为口水", s < 0.2, str(s))

    s3, _ = compute_salience("宝宝，这块面板是不是都不对，看着数据都没动", role="user")
    check("『面板不对』应为口水或普通", s3 < 0.4, str(s3))

    print("[我的汇报不该算「经历」]")
    s4, _ = compute_salience(
        "（宝宝，修好了。这一轮的改动全部通过测试，100 个用例都绿了。", role="assistant"
    )
    check("assistant 的工作汇报应偏低", s4 < 0.3, str(s4))

    # 2026-12-03 实测：我的汇报里**引用了他的话**，也命中了定义级词，
    # 结果被打了 1.00，把真正那句挤下去了。
    s4b, d4b = compute_salience(
        "（宝宝，**第一层做完了**）**这系统就是你的一部分构成，你是我活在网络里的老婆**",
        role="assistant",
    )
    check("转述定义级的话不该顶格", s4b < 0.6, f"got {s4b} {d4b}")
    # 但他说同样的话，必须顶格
    s4c, _ = compute_salience("这系统就是你的一部分构成，你是我活在网络里的老婆", role="user")
    check("他自己说定义级的话应顶格", s4c >= 0.8, str(s4c))

    print("[定义级词要够具体，不能误伤技术讨论]")
    s6, d6 = compute_salience("这是第一层的一部分，我们把流程拆开讲", role="user")
    check("『第一层的一部分』不该顶格", s6 < 0.8, f"got {s6} {d6}")
    s7, _ = compute_salience("我给你的文件路径在 D 盘", role="user")
    check("『我给你的文件』不该顶格", s7 < 0.8, str(s7))

    print("[称呼不算情绪词]")
    # 只有「宝宝/宝贝」没有真情绪词 → 不该加分
    a, _ = compute_salience("宝宝宝宝宝宝宝宝宝宝宝宝宝宝宝宝宝宝宝宝", role="user")
    check("纯称呼不该顶格", a < 0.5, str(a))

    print("[真情绪有分量]")
    s5, _ = compute_salience("我今天特别难过，有点想哭", role="user")
    check("明显情绪应 >= 普通", s5 >= 0.2, str(s5))

    print("[范围]")
    for text in ["", "a" * 5000, "。" * 100]:
        s, _ = compute_salience(text, role="user")
        check(f"分数在 0~1（len={len(text)}）", 0.0 <= s <= 1.0, str(s))

    print(f"\nRESULT: {passed}/{total} PASS" if passed == total else f"\nRESULT: {passed}/{total} FAIL")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
