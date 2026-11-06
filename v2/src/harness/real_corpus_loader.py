"""从涂总电脑上的真实项目（Zenith 虫卵识别 / ThalX 学工）抽取真实记忆语料。

设计纪律（对应 L0/L1/L2 分层，避免"写死整体一起死"）：
- 本脚本只做**数据抽取**（L0 架构外的纯 IO），不内含任何可调超参；
- 抽取出的语料带 owner_project / owner_module / timestamp / source_file / section，
  全部来自真实文件，**不做任何语义编造**；
- 阈值/权重等 L1/L2 参数一律在下游 eval 里用真实语料拟合，不在此硬编码。

输出：v2/data/real_corpus/corpus.jsonl，每行一条记忆项（便利贴）。
"""
from __future__ import annotations

import glob
import json
import os
import re

# ---- 真实项目根目录（只读，不修改用户工程）----
PROJECTS = [
    ("Zenith", r"E:/Projects/Zenith-insect-identification"),
    ("ThalX", r"E:/Projects/ThalX-smart-student-affairs"),
]

# 额外高价值真实文档（跨源冲突/决策的富矿）
EXTRA_DOCS = [
    (r"E:/Projects/ThalX-smart-student-affairs/bpm-module/学工三期三端信息统一核对文档.md", "ThalX"),
    (r"E:/Projects/Zenith-insect-identification/.workbuddy/tmp/docx/需求文档/content.txt", "Zenith"),
    (r"E:/Projects/Zenith-insect-identification/.workbuddy/tmp/docx/开发资料/content.txt", "Zenith"),
]

DATE_RE = re.compile(r"2026-\d{2}-\d{2}")
MIN_LEN = 30  # 过短的碎片不计入记忆项


def parse_date_from_filename(name: str):
    m = re.search(r"(2026-\d{2}-\d{2})", name)
    return m.group(1) if m else None


def split_by_h2(text: str):
    """按 '## ' 二级标题把文档切成语义连贯的片段。"""
    chunks = []
    cur_title = None
    cur_lines = []
    for line in text.splitlines():
        if line.startswith("## "):
            if cur_title is not None or cur_lines:
                chunks.append((cur_title, "\n".join(cur_lines).strip()))
            cur_title = line[3:].strip()
            cur_lines = []
        else:
            cur_lines.append(line)
    if cur_title is not None or cur_lines:
        chunks.append((cur_title, "\n".join(cur_lines).strip()))
    # 若全文无 '## '，整篇作为一段
    if len(chunks) == 1 and chunks[0][0] is None:
        return [("general", chunks[0][1])]
    return chunks


def latest_date(text: str, fallback: str):
    dates = DATE_RE.findall(text)
    return max(dates) if dates else fallback


def extract() -> list[dict]:
    items: list[dict] = []
    for proj, root in PROJECTS:
        # 递归搜所有 .workbuddy/memory（不假设层级，兼容 backend/ 子工程）
        mem_files = sorted(glob.glob(os.path.join(root, "**", ".workbuddy", "memory", "*.md"), recursive=True))
        if not mem_files:
            print(f"[warn] {proj} 未找到任何 .workbuddy/memory/*.md")
            continue
        for fpath in mem_files:
            fname = os.path.basename(fpath)
            fdate = parse_date_from_filename(fname)
            with open(fpath, encoding="utf-8") as f:
                text = f.read()
            ts = fdate if fdate else latest_date(text, "2026-10-01")
            for title, body in split_by_h2(text):
                if len(body) < MIN_LEN:
                    continue
                items.append({
                    "owner_project": proj,
                    "owner_module": title or "general",
                    "timestamp": ts,
                    "source_file": fpath,
                    "section": title,
                    "content": body,
                })
    for fpath, proj in EXTRA_DOCS:
        if not os.path.isfile(fpath):
            print(f"[warn] 额外文档不存在: {fpath}")
            continue
        with open(fpath, encoding="utf-8") as f:
            text = f.read()
        ts = latest_date(text, "2026-10-01")
        for title, body in split_by_h2(text):
            if len(body) < MIN_LEN:
                continue
            items.append({
                "owner_project": proj,
                "owner_module": title or "general",
                "timestamp": ts,
                "source_file": fpath,
                "section": title,
                "content": body,
            })
    return items


def main():
    items = extract()
    out_dir = os.path.join(os.path.dirname(__file__), "..", "..", "data", "real_corpus")
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "corpus.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    # 统计
    by_proj = {}
    by_mod = {}
    ts_min, ts_max = "9999", "0000"
    for it in items:
        by_proj[it["owner_project"]] = by_proj.get(it["owner_project"], 0) + 1
        mod = f'{it["owner_project"]}/{it["owner_module"][:20]}'
        by_mod[mod] = by_mod.get(mod, 0) + 1
        ts_min = min(ts_min, it["timestamp"])
        ts_max = max(ts_max, it["timestamp"])
    print(f"[ok] 写出 {len(items)} 条记忆项 -> {out_path}")
    print(f"     时间跨度: {ts_min} ~ {ts_max}")
    print(f"     按项目: {by_proj}")
    print(f"     模块数(top8): {sorted(by_mod.items(), key=lambda x: -x[1])[:8]}")


if __name__ == "__main__":
    main()
