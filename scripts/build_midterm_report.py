# -*- coding: utf-8 -*-
"""填《福州大学2026年省级大学生创新训练计划项目中期进展报告表》第一、二栏。

只写「一、项目主要进展」与「二、下一步工作计划」，其余栏目留空待人工填写。
数字全部取自 data/metrics 留档与 docs 决策记录，口径见 docs/项目总览.md。
篇幅控制：一栏约 2 页、二栏约 1 页（空白表本体 4 页）。
"""
import sys

import docx
from docx.oxml.ns import qn
from docx.shared import Pt, Twips

SONG = "宋体"
BODY_PT = 12  # 小四
LINE = 1.0


def set_run(run, *, bold=False, size=BODY_PT, font=SONG):
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = rpr.makeelement(qn("w:rFonts"), {})
        rpr.insert(0, rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia"):
        rfonts.set(qn(attr), font)
    return run


def add_para(cell, text, *, bold=False, size=BODY_PT, indent=True,
             space_before=0, space_after=0):
    p = cell.add_paragraph()
    pf = p.paragraph_format
    pf.line_spacing = LINE
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    if indent and not bold:
        pf.first_line_indent = Pt(size * 2)
    # 关键：模板 docGrid linePitch=312（15.6pt），12pt 宋体自然行高略超一个栅格，
    # 会被吸附到两个栅格（31.2pt）→ 行距翻倍、每页只剩 23 行。关掉栅格吸附。
    pPr = p._p.get_or_add_pPr()
    pPr.append(pPr.makeelement(qn("w:snapToGrid"), {qn("w:val"): "0"}))
    set_run(p.add_run(text), bold=bold, size=size)
    return p


def add_heading(cell, text, *, space_before=4):
    return add_para(cell, text, bold=True, space_before=space_before, space_after=0)


def clear_empty_paragraphs(cell):
    for p in list(cell.paragraphs[1:]):
        if not p.text.strip():
            p._element.getparent().remove(p._element)


def section_one_blocks():
    return [
        ("h", "（一）进度与工作量"),
        ("p", "项目2026年5月立项，执行期至2027年5月。截至2026年12月2日，已完成第一、二阶段"
              "（文献调研与理论框架、核心算法设计与原型开发），现处第三阶段系统集成，"
              "并已提前启动部分验证实验。代码仓库累计提交156次、受版本控制文件720个，"
              "核心包单元测试92项全部通过，实验结果留档134份。"),

        ("h", "（二）理论建模：界定「调度」与「分配」的边界"),
        ("p", "把课题收敛为一个可证伪的问题：多个智能体各自分仓存储记忆，新问题到来时先决定"
              "「去哪几个仓借记忆」（选源），再决定「借哪几条、以什么形态注入」（排序与渐进式披露）。"
              "关键界定是按智能体身份静态路由属于「分配」、不属于本课题，"
              "查询驱动的动态选源加打分加配额才是「调度」，该界定已成为全部实验的设计红线。"),
        ("p", "已完成的形式化内容：防污染双池架构（完整池只读、共享池不超过10条）、"
              "四维注意力打分（时间、语义、频率、任务）、混合权重 w=α·LLM先验+β·可学习MLP"
              "（α=0.6、β=0.4）、条件化嵌入（仅语义与任务两维随条件漂移）、"
              "图结构选源（节点为话题会话、边强度静态、沿入边深度1选源）。"),

        ("h", "（三）工程实现"),
        ("p", "核心包 srtp_memory 为 headless 实现，含调度总入口、协调层管线、双池、四维注意力、"
              "混合权重、图选源与四层插件面；以 YAML 为唯一配置真源，已积累106组消融配置、"
              "34个分析脚本与三页可视化演示。embedding 全部真实接口调用并落盘缓存，"
              "274条向量快照摘要值写入可复现档案，防止供应商静默更新同名模型导致向量不可比。"),

        ("h", "（四）核心实验进展"),
        ("s", "1. 选源可达性（创新点一）：2×2 析因 n=1650 全量成立"),
        ("p", "四格各10段对话共1650个episode，唯一变量为候选源数（1或3）与倾斜系数μ（0.2或2.0）。"
              "多源无倾斜：recall +1.33pt（p=0.22）、MRR -0.20pt（p=0.83），无增益——覆盖确实扩大"
              "（source_hit 0.3698→0.5561），但错误源挤占 K=3 名额，召回涨而精度跌。"
              "单源有倾斜：效应精确为0（95%CI [0,0]、p=1.0000），构成教科书级安慰剂对照。"
              "二者组合：recall +3.69pt、MRR +2.39pt、nDCG +2.67pt，三项 p<0.0001。"
              "种子检验（42/7/2024）最大波动0.65pt，与核心效应相差7倍以上。"),
        ("p", "核心主张定稿：跨智能体记忆共享调度的有效性不来自「多源」本身，"
              "而来自「多源 + 源置信度倾斜」的组合——缺的不是源，是调度。"),
        ("s", "2. 条件化调度：阶段性显著正结果"),
        ("p", "针对「同一记忆在不同阶段重要性相反」的冲突结构专门构造考场。332个格子"
              "（156折留一法×3种子×150轮）上，条件化学习臂0.4792显著反超最强静态基线0.4578，"
              "差值+0.0214、95%CI [+0.0034,+0.0394]、p=0.0085，主判据首次通过；"
              "扩容轨迹单调改善、p值单调压降，门控系数在156折间稳定于0.70至0.75，未见过拟合。"),
        ("s", "3. LLMs 可学习权重（创新点二）：方向可学、幅度受钳"),
        ("p", "先修正工程缺陷：早期 fast 档 MLP 从未真正训练（随机初始化），β 项实为噪声；"
              "改为「采集 LLM 先验→离线蒸馏→加载检查点」后「可学习」才落地，"
              "且离线蒸馏效果与在线先验持平、延迟低约264倍。随后构造权重敏感考场"
              "（标准答案/语义陷阱/时间陷阱三类竞争者拔河），结构验证三判据全过，"
              "首次把「权重分配」变为可测量对象。"),
        ("p", "在此基础上做了六臂对照（含 β 解锁可学习、输出层改 log-ratio 直出等），"
              "方向层面六臂全部 8/8 逐条正确，说明「往哪个方向调」确已学会；"
              "幅度层面学生探针跨度为教师的 0.57 至 0.79，接入线上 fast 档后进一步降至 0.24 至 0.30。"
              "单变量归因确认：幅度钳制源于与网络结构无关的「常量化先验融合」"
              "（fast 档下先验退化为默认常量权重），而非 MLP 结构、损失或蒸馏数据，"
              "据此否定「加大隐层、扩蒸馏主题」路线，并把可学习融合开关做成配置项、"
              "新增6项回归测试锁定默认行为。"),
        ("p", "如实说明：端到端管线对照未达显著（MRR 0.5417 对 0.5482，差值-0.0066，"
              "95%CI [-0.0351,+0.0197]，p=0.7998）。经考场饱和诊断，该考场76格中仅18格可动"
              "（22格候选池命中为0、36格已满分），理论位移上限约0.237、实测仅占2.8%，"
              "应归因为考场不足以判定而非方法无效，当前定位为机制已定位、端到端待换考场复核。"),
        ("s", "4. 渐进式披露（副线）：已通过"),
        ("p", "把「被用上才展开」改为「压缩注入但若未答上则下轮强制展开」后，16000 token 预算档"
              "取得+0.015、95%CI [+0.006,+0.025]、p<0.001，预算比≤1.15、轨迹单调上升；"
              "预算低于10000 token 三档未通过，属成本物理限制（单篇全文约4400 token无法装入），"
              "非算法失败，适用边界已明确。"),

        ("h", "（五）可复现性与过程管理"),
        ("p", "已建立可复现档案（5实验、22个数据指纹、判据、主结果与 embedding 环境快照）；"
              "全部失败与证伪结论均写入决策记录（D-001至D-084、基建类W-001至W-011），"
              "不删除、不美化，结果只认留档文件，不凭记忆转述。"),

        ("h", "（六）阶段性成果"),
        ("p", "1. 学术论文（已录用）：GM-TextCNN: Gated Multi-Feature Fusion for Chinese Spam "
              "Email Detection，本人为共同第一作者（论文首页标注两位作者贡献相同），"
              "已被 EI 会议录用、待正式出版。该文作者中仅本人为项目组成员，"
              "指导教师与其他组员均未参与该文工作，其选题、实验与写作由本人独立完成。"
              "该文场景为中文垃圾邮件检测，与本项目方向不同，"
              "但其核心机制是以残差门控对文本与结构两路表示做逐样本加权、避免固定权重放大误导信号，"
              "与本项目「LLM先验+可学习权重」的混合权重模块属同一方法族，"
              "为本项目权重融合模块的设计取舍提供了独立验证。论文全文见附件。"),
        ("p", "2. 开源代码：https://github.com/ToWaitJust/Multi-agent-Memory ，含核心包、"
              "106组消融配置、分析脚本、单元测试与全部工程文档。"),
        ("p", "3. 工程文档体系：项目总览、技术原理详解、决策记录、交接手册、验收标准等，"
              "配套智能体执行公约与可复用作业规程，使实验流程可交接、可复现、可审计。"),

        ("h", "（七）阶段性判断"),
        ("p", "机制级证据链已较扎实（9组消融、条件化调度 p=0.0085、2×2析因三项 p<0.0001），"
              "但端到端绝对分数尚未达标：最优配置 LoCoMo overall recall 0.4097，"
              "主要缺口在选源可达性而非排序（oracle 选源上界0.9029、排序天花板仅0.0377）。"
              "部分场景级数字样本量偏小（multi_hop 仅28个episode），已修正口径并标注、暂不用于结论。"
              "下阶段重点收敛为两件事：换考场复核可学习权重、修数据口径。"),
    ]


def section_two_blocks():
    return [
        ("p", "按进度安排，2026年11月至2027年1月为第三阶段系统集成，2至3月为第四阶段实验验证与"
              "性能优化，4月论文撰写，5月结题。下一阶段工作据此排定如下。"),

        ("h", "（一）技术攻坚：可学习权重换考场复核（2026.12—2027.01，最高优先）"),
        ("p", "①在条件化调度已验证的332格多阶段冲突考场上重跑「可学习融合 对 常量融合」对照实验"
              "——这是目前唯一被证明会奖励权重幅度的考场；②若仍不显著，则把「方向可学、幅度受钳」"
              "作为创新点二的边界结果正式成稿，与条件化调度的显著结果互补成一对（一个有效、"
              "一个划界），不再追加算力；③统一蒸馏教师与部署先验的模型来源（当前二者不同源，"
              "历史一致性数字需重估）。"),

        ("h", "（二）修数据与指标口径（2026.12）"),
        ("p", "①修复标准答案映射缺陷：dia_id 到 observation 映射在 multi_hop 上失败率18.7%"
              "（单对话场景达27%），导致证据条漏计、标准答案偏松，修复后重算该场景指标；"
              "②在修好的口径上做「选源损失对收编损失」定量拆分——离线纯语义全库检索 recall@3 "
              "为0.257、高于现有管线，说明当前选源策略在拖后腿，据此决定改选源策略还是"
              "承认该场景结构性不适配。"),

        ("h", "（三）系统集成与功能完善（2027.01 前完成）"),
        ("p", "①将现有三页演示整合为完整可交互原型，支持真实对话下的多窗口协同；"
              "②补齐开源工程门槛：许可证、可 pip 安装的打包配置、完善文档与持续集成；"
              "③固化双池记忆存储系统与注意力机制模块接口，供上层应用直接调用。"),

        ("h", "（四）实验验证、论文撰写与结题（2027.02—2027.05）"),
        ("p", "①端到端真实语料基准测试与对比（基线含固定长度上下文、关键词检索、单源语义检索）；"
              "②渐进式披露预算扫描，明确适用边界与部署建议档位；③在完整原型上复核延迟与成本，"
              "验证离线蒸馏的延迟优势能否在真实链路保持；④论文主线定为「可学习性的价值由考场结构"
              "决定」，以2×2析因为核心主张、以条件化调度的显著结果为正面证据、以可学习权重的边界"
              "结果为诚实划界，消融章素材已齐备可直接起草；⑤2027年5月整理最终报告并完成结题验收。"),

        ("h", "（五）关键里程碑"),
        ("p", "2026年12月：完成可学习权重换考场复核，完成标准答案映射修复与 multi_hop 重算，"
              "形成对照实验结果留档与修正后指标。"),
        ("p", "2027年1月：第三阶段收口，产出完整可交互原型，补齐许可证与可 pip 安装的打包配置。"),
        ("p", "2027年2月至3月：完成端到端基准测试与对比实验、渐进式披露预算扫描与性能优化，"
              "形成实验报告与部署建议档位。"),
        ("p", "2027年4月至5月：完成论文成稿投稿、结题验收与成果展示，形成论文稿件、"
              "结题材料与演示。"),
    ]


MILESTONES = [
    ("时间", "工作内容", "交付物"),
    ("2026.12", "可学习权重换考场复核；标准答案映射修复与 multi_hop 重算",
     "对照实验结果留档；修正后指标"),
    ("2027.01", "第三阶段收口：完整可交互原型；开源工程门槛补齐",
     "可演示原型；许可证与打包配置"),
    ("2027.02—03", "端到端基准测试与对比实验；渐进披露预算扫描；性能优化",
     "实验报告；部署建议档位"),
    ("2027.04—05", "论文成稿投稿；结题验收与成果展示", "论文稿件；结题材料与演示"),
]


def _set_table_borders(tbl):
    """模板无 Table Grid 样式，手写边框。"""
    tblPr = tbl._tbl.tblPr
    borders = tblPr.makeelement(qn("w:tblBorders"), {})
    for edge in ("top", "start", "bottom", "end", "insideH", "insideV"):
        el = borders.makeelement(qn("w:" + edge), {})
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "4")
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), "000000")
        borders.append(el)
    tblPr.append(borders)


def add_milestone_table(cell, rows):
    tbl = cell.add_table(rows=len(rows), cols=3)
    _set_table_borders(tbl)
    widths = [1200, 4200, 3600]
    for ri, row in enumerate(rows):
        tr = tbl.rows[ri]._tr
        trPr = tr.get_or_add_trPr()
        trPr.append(trPr.makeelement(qn("w:cantSplit"), {}))
        for ci, txt in enumerate(row):
            c = tbl.rows[ri].cells[ci]
            c.width = Twips(widths[ci])
            p = c.paragraphs[0]
            pf = p.paragraph_format
            pf.line_spacing = 1.0
            pf.space_before = Pt(1)
            pf.space_after = Pt(1)
            pPr = p._p.get_or_add_pPr()
            pPr.append(pPr.makeelement(qn("w:snapToGrid"), {qn("w:val"): "0"}))
            # 整表不跨页：除最后一行外全部 keepNext
            if ri < len(rows) - 1:
                pPr.append(pPr.makeelement(qn("w:keepNext"), {}))
            set_run(p.add_run(txt), bold=(ri == 0), size=10.5)
    return tbl


def main(src, dst):
    d = docx.Document(src)
    table = d.tables[0]

    cell1 = table.rows[3].cells[0]
    clear_empty_paragraphs(cell1)
    for kind, text in section_one_blocks():
        if kind == "h":
            add_heading(cell1, text)
        elif kind == "s":
            add_para(cell1, text, bold=True, space_before=3)
        else:
            add_para(cell1, text)

    cell2 = table.rows[4].cells[0]
    clear_empty_paragraphs(cell2)
    for kind, text in section_two_blocks():
        if kind == "h":
            add_heading(cell2, text)
        elif kind == "t":
            add_milestone_table(cell2, MILESTONES)
        else:
            add_para(cell2, text)

    d.save(dst)

    d2 = docx.Document(dst)
    t2 = d2.tables[0]
    c1, c2 = t2.rows[3].cells[0], t2.rows[4].cells[0]
    print("row3 paras:", len(c1.paragraphs), "chars:", sum(len(p.text) for p in c1.paragraphs))
    print("row4 paras:", len(c2.paragraphs), "chars:", sum(len(p.text) for p in c2.paragraphs))
    print("nested tables:", len(c2.tables))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
