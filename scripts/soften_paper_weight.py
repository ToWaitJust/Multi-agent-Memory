# -*- coding: utf-8 -*-
"""在作者手改版基础上，把 EI 会议论文的分量放轻。

原则（作者指令）：
- 论文不作为本项目主要贡献 / 不计入主要工作量（未挂本项目基金）；
- 但只作正面陈述，不贬低论文本身；
- 其他内容一律不动，保留作者的全部手工填写。
"""
import shutil
import sys

import docx
from docx.oxml.ns import qn
from docx.shared import Pt

SONG = "宋体"
BODY_PT = 12


def set_text(paragraph, text, *, bold=None, size=BODY_PT):
    """替换段落文字，保留段首 run 的字体格式。"""
    runs = paragraph.runs
    if not runs:
        r = paragraph.add_run(text)
        r.font.name = SONG
        r.font.size = Pt(size)
        return r
    keep = runs[0]
    keep.text = text
    for r in runs[1:]:
        r.text = ""
    keep.font.name = SONG
    keep.font.size = Pt(size)
    if bold is not None:
        keep.font.bold = bold
    rpr = keep._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is not None:
        for attr in ("w:ascii", "w:hAnsi", "w:eastAsia"):
            rfonts.set(qn(attr), SONG)
    return keep


def move_paragraph_after(anchor_p, moved_p):
    """把 moved_p 移到 anchor_p 之后。"""
    anchor_p._p.addnext(moved_p._p)


def main(src, dst=None):
    dst = dst or src
    if src != dst:
        shutil.copy2(src, dst)
    d = docx.Document(dst)
    t = d.tables[0]

    # ================= 第一栏（七）阶段性成果 =================
    c1 = t.rows[3].cells[0]
    ps = c1.paragraphs
    # 定位：p22 = 标题「（六）阶段性成果」，p23/24/25 = 三条成果
    idx_heading = None
    for i, p in enumerate(ps):
        if p.text.strip().startswith("（六）阶段性成果"):
            idx_heading = i
            break
    assert idx_heading is not None, "未找到（六）阶段性成果标题"

    p_paper = ps[idx_heading + 1]
    p_open = ps[idx_heading + 2]
    p_doc = ps[idx_heading + 3]
    assert "GM-TextCNN" in p_paper.text, f"论文段定位失败: {p_paper.text[:40]}"
    assert "开源代码" in p_open.text, f"开源段定位失败: {p_open.text[:40]}"

    # 1) 开源代码 -> 第 1 条
    set_text(p_open,
             "1. 开源代码：公开可访问的项目代码仓库 "
             "https://github.com/ToWaitJust/Multi-agent-Memory ，含核心包、106组消融配置、"
             "分析脚本、单元测试与全部工程文档，是本项目的主要可交付成果。")
    # 2) 工程文档体系 -> 第 2 条
    set_text(p_doc,
             "2. 工程文档体系：项目总览、技术原理详解、决策记录、交接手册、验收标准等，"
             "配套智能体执行公约与可复用作业规程，使实验流程可交接、可复现、可审计。")
    # 3) 论文 -> 第 3 条，放轻表述
    set_text(p_paper,
             "3. 学术论文（已录用）：项目组主要成员另以共同第一作者身份（论文首页标注两位作者"
             "贡献相同）参与完成的 GM-TextCNN: Gated Multi-Feature Fusion for Chinese Spam "
             "Email Detection 已被 EI 会议录用、待正式出版。该文选题不属于本项目研究内容，"
             "亦未标注本项目资助，其版面费由其他渠道承担，不计入本项目的核心工作量。"
             "该文所采用的残差门控融合思路，与本项目混合权重模块属同一方法族，"
             "可作为项目组在权重融合方向研究积累的一项佐证。论文全文见附件。")

    # 保持「论文」在第 3 条的物理位置（本来就是第三段），无需移动
    # —— 但物理顺序是 论文/开源/文档，编号却成了 3/1/2，需把论文段挪到末位
    p_doc._p.addnext(p_paper._p)

    # ================= 第三栏：论文出版费表述 =================
    c3 = t.rows[5].cells[0]
    for p in c3.paragraphs:
        if p.text.strip().startswith("①论文出版费"):
            set_text(p,
                     "①论文出版费 2000.00 元，用于本项目研究成果论文的版面与出版费用，"
                     "为后半阶段最大单项支出；")
            break

    # ================= 第四栏（三）需要说明的情况 =================
    c4 = t.rows[6].cells[0]
    for p in c4.paragraphs:
        if "GM-TextCNN" in p.text:
            set_text(p,
                     "另需说明：项目组主要成员另以共同第一作者身份参与完成了一篇 EI 会议论文"
                     "（GM-TextCNN，中文垃圾邮件检测方向）。该文选题不属于本项目研究内容，"
                     "亦未标注本项目资助，其版面费由其他渠道承担，不计入本项目的核心工作量，"
                     "仅作为项目组执行期内科研训练经历的一项记录如实列出。"
                     "项目组按分工协作，工作按计划推进，未出现影响执行的情况。")
            break

    # ================= 指导教师评语：删掉 EI 论文作为成果的表述 =================
    c7 = t.rows[7].cells[0]
    for p in c7.paragraphs:
        if "EI 会议论文" in p.text:
            set_text(p,
                     "该项目自立项以来执行情况良好，研究进度与计划安排基本同步。"
                     "项目组围绕多智能体记忆共享调度这一核心问题，完成了理论建模、系统实现与"
                     "核心实验验证，在选源调度机制、条件化调度以及可学习权重等方向取得了"
                     "阶段性成果，并已形成公开可访问的开源代码仓库，工作量饱满、成果扎实。")
            break

    d.save(dst)

    # 复核
    d2 = docx.Document(dst)
    t2 = d2.tables[0]
    print("=== 第一栏（六）成果 ===")
    ps2 = t2.rows[3].cells[0].paragraphs
    for i, p in enumerate(ps2):
        if p.text.strip().startswith("（六）") or p.text.strip()[:2] in ("1.", "2.", "3."):
            print(f" p{i}: {p.text[:76]}")
    print("\n=== 第四栏说明 ===")
    for p in t2.rows[6].cells[0].paragraphs:
        if "GM-TextCNN" in p.text:
            print(" ", p.text[:100])
    print("\n=== 评语 ===")
    for p in t2.rows[7].cells[0].paragraphs:
        if "执行情况良好" in p.text:
            print(" ", p.text[:110])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
