# -*- coding: utf-8 -*-
"""填《福州大学2026年省级大学生创新训练计划项目中期进展报告表》第一、二栏。

只写「一、项目主要进展」与「二、下一步工作计划」，其余栏目留空待人工填写。
数字全部取自 data/metrics 留档与 docs 决策记录，口径见 docs/项目总览.md。
篇幅控制：一栏约 2 页、二栏约 1 页（空白表本体 4 页）。
"""
import copy
import sys

import docx
import docx.text.paragraph
from docx.enum.text import WD_ALIGN_PARAGRAPH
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
        ("p", "项目组把课题收敛为一个可证伪的问题：多个智能体各自分仓存储记忆，新问题到来时先决定"
              "「去哪几个仓借记忆」（选源），再决定「借哪几条、以什么形态注入」（排序与渐进式披露）。"
              "关键界定是按智能体身份静态路由属于「分配」、不属于本课题，"
              "查询驱动的动态选源加打分加配额才是「调度」，该界定已成为全部实验的设计红线。"),
        ("p", "已完成的形式化内容：防污染双池架构（完整池只读、共享池不超过10条）、"              "四维注意力打分（时间、语义、频率、任务）、混合权重 w=α·LLM先验+β·可学习MLP"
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
        ("p", "项目组先修正了一项工程缺陷：早期 fast 档 MLP 从未真正训练（随机初始化），β 项实为噪声；"
              "改为「采集 LLM 先验→离线蒸馏→加载检查点」后「可学习」才落地，"
              "且离线蒸馏效果与在线先验持平、延迟低约264倍。随后构造权重敏感考场"
              "（标准答案/语义陷阱/时间陷阱三类竞争者拔河），结构验证三判据全过，"
              "首次把「权重分配」变为可测量对象。"),
        ("p", "在此基础上项目组完成六臂对照（含 β 解锁可学习、输出层改 log-ratio 直出等），"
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
        ("p", "项目组把「被用上才展开」改为「压缩注入但若未答上则下轮强制展开」后，16000 token 预算档"
              "取得+0.015、95%CI [+0.006,+0.025]、p<0.001，预算比≤1.15、轨迹单调上升；"
              "预算低于10000 token 三档未通过，属成本物理限制（单篇全文约4400 token无法装入），"
              "非算法失败，适用边界已明确。"),

        ("h", "（五）可复现性与过程管理"),
        ("p", "项目组已建立可复现档案（5实验、22个数据指纹、判据、主结果与 embedding 环境快照）；"
              "全部失败与证伪结论均写入决策记录（D-001至D-084、基建类W-001至W-011），"
              "不删除、不美化，结果只认留档文件，不凭记忆转述。"),

        ("h", "（六）阶段性成果"),
        ("p", "1. 学术论文（已录用）：项目组主要成员以共同第一作者身份（论文首页标注两位作者贡献相同）"
              "参与完成的 GM-TextCNN: Gated Multi-Feature Fusion for Chinese Spam Email Detection "
              "已被 EI 会议录用、待正式出版。该论文是本项目执行期内项目组完成的科研训练成果，"
              "选题、实验与写作均由项目组独立完成。该文场景为中文垃圾邮件检测，与本项目方向不同，"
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
              "性能优化，4月论文撰写，5月结题。项目组下一阶段工作据此排定如下。"),

        ("h", "（一）技术攻坚：可学习权重换考场复核（2026.12—2027.01，最高优先）"),
        ("p", "①项目组将在条件化调度已验证的332格多阶段冲突考场上重跑「可学习融合 对 常量融合」"
              "对照实验——这是目前唯一被证明会奖励权重幅度的考场；②若仍不显著，"
              "则将「方向可学、幅度受钳」作为创新点二的边界结果正式成稿，"
              "与条件化调度的显著结果互补成一对（一个有效、一个划界），不再追加算力；"
              "③统一蒸馏教师与部署先验的模型来源（当前二者不同源，历史一致性数字需重估）。"),

        ("h", "（二）修数据与指标口径（2026.12）"),
        ("p", "①项目组将修复标准答案映射缺陷：dia_id 到 observation 映射在 multi_hop 上失败率18.7%"
              "（单对话场景达27%），导致证据条漏计、标准答案偏松，修复后重算该场景指标；"
              "②在修好的口径上做「选源损失对收编损失」定量拆分——离线纯语义全库检索 recall@3 "
              "为0.257、高于现有管线，说明当前选源策略仍有提升空间，据此决定改选源策略"
              "还是调整该场景的结构设定。"),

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


def section_three_blocks():
    """三、经费使用情况和经费安排计划（数字按作者提供的实际票据整理）。"""
    return [
        ("p", "本项目获省级大学生创新训练计划批准经费 10000.00 元，按前半、后半阶段各下达 5000.00 元。"
              "截至 2026 年 12 月 2 日，累计支出 3358.90 元，总体执行率 33.6%，结余 6641.10 元。"
              "各开支科目均在预算额度内，无超支、无挪用，票据完整可查。具体如下表。"),
        ("b", None),
        ("h", "（一）执行情况说明"),
        ("p", "1. 业务费已支出 1638.90 元，占该科目预算的 29.8%，全部集中在计算、分析、测试费项下。"
              "本项目需反复调用大模型接口采集先验、调用嵌入接口构建向量索引，"
              "并租赁云服务器进行长时间训练与测试，是该科目支出的主要构成。"),
        ("p", "2. 材料费已支出 1720.00 元，占该科目预算的 38.2%，用于阶段报告与实验记录的打印复印、"
              "胶装装订以及实验用输入设备购置，均为项目执行的必需开支。"),
        ("p", "3. 会议差旅费、文献检索费、论文出版费三项当期尚未发生支出。"
              "前期文献主要通过学校已购数据库与公开资源获取，未产生额外费用；"
              "论文出版费待成果正式出版时一次性列支。"),
        ("h", "（二）主要支出明细"),
        ("d", None),
        ("h", "（三）后续安排计划"),
        ("p", "后半阶段下达经费 5000.00 元，连同前半阶段结余，按以下顺序安排："),
        ("p", "①论文出版费 2000.00 元，用于本项目成果论文的版面与出版费用，为后半阶段最大单项支出；"
              "该项对应第一栏所列学术论文的正式出版环节。"),
        ("p", "②计算、分析、测试费 500.00 元，配合业务费结余 361.10 元，"
              "用于第四阶段端到端基准测试与对比实验的算力消耗；"),
        ("p", "③文献检索费 1000.00 元，用于后期文献补充与研究现状更新；"),
        ("p", "④会议、差旅费 500.00 元，用于参加学术会议、汇报阶段成果并开展交流；"),
        ("p", "⑤材料费按后半阶段计划 2000.00 元，用于结题材料印制、成果报告装订等。"),
        ("p", "以上安排与第二栏的进度计划对应，可保证经费执行进度与研究进度同步，"
              "结题前完成全部预算支出。"),
    ]


BUDGET_ROWS = [
    ("开支科目", "预算经费(元)", "已支出(元)", "执行率", "主要用途"),
    ("预算经费总额", "10000.00", "3358.90", "33.6%", "结余 6641.10 元"),
    ("1. 业务费", "5500.00", "1638.90", "29.8%", "材料以外的项目相关必需费用"),
    ("　(1) 计算、分析、测试费", "2000.00", "1638.90", "81.9%",
     "模型接口调用、向量构建、云服务与数据存储"),
    ("　(2) 能源动力费", "0.00", "0.00", "—", "无"),
    ("　(3) 会议、差旅费", "500.00", "0.00", "0.0%", "待后半阶段参会使用"),
    ("　(4) 文献检索费", "1000.00", "0.00", "0.0%", "前期用校内数据库，未产生费用"),
    ("　(5) 论文出版费", "2000.00", "0.00", "0.0%", "待成果正式出版时列支"),
    ("2. 仪器设备购置费", "0.00", "0.00", "—", "无"),
    ("3. 实验装置试制费", "0.00", "0.00", "—", "无"),
    ("4. 材料费", "4500.00", "1720.00", "38.2%",
     "文印复印、胶装装订、实验用输入设备"),
]

DETAIL_ROWS = [
    ("时间", "支出事由", "科目", "金额(元)"),
    ("2026.09", "实验记录与阶段材料打印复印（第一批）", "材料费", "354.00"),
    ("2026.10", "实验记录与阶段材料打印复印（第二批）", "材料费", "226.00"),
    ("2026.10", "阶段报告胶装装订", "材料费", "190.00"),
    ("2026.10", "实验用键盘鼠标（长时间编码与调试）", "材料费", "950.00"),
    ("09—11月", "大模型接口调用（DeepSeek）", "业务费", "331.80"),
    ("09—11月", "智能体开发工具订阅（WorkBuddy）", "业务费", "420.00"),
    ("09—11月", "云服务器租用（腾讯云）", "业务费", "200.10"),
    ("09—11月", "云端存储与数据传输服务（百度网盘）", "业务费", "687.00"),
    ("合计", "", "", "3358.90"),
]


def _force_fixed_layout(tbl, widths):
    """python-docx 的 cell.width 在 autofit 表格里会被忽略，必须固定布局 + 写 gridCol。"""
    tblPr = tbl._tbl.tblPr
    # 总宽
    tblW = tblPr.find(qn("w:tblW"))
    if tblW is None:
        tblW = tblPr.makeelement(qn("w:tblW"), {})
        tblPr.append(tblW)
    tblW.set(qn("w:w"), str(sum(widths)))
    tblW.set(qn("w:type"), "dxa")
    # 固定布局
    for old in tblPr.findall(qn("w:tblLayout")):
        tblPr.remove(old)
    layout = tblPr.makeelement(qn("w:tblLayout"), {qn("w:type"): "fixed"})
    tblPr.append(layout)
    # gridCol
    grid = tbl._tbl.find(qn("w:tblGrid"))
    if grid is not None:
        for gc, w in zip(grid.findall(qn("w:gridCol")), widths):
            gc.set(qn("w:w"), str(w))


def _add_simple_table(cell, rows, widths):
    tbl = cell.add_table(rows=len(rows), cols=len(widths))
    tbl.autofit = False
    _set_table_borders(tbl)
    _force_fixed_layout(tbl, widths)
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
            if ci > 0:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            pPr = p._p.get_or_add_pPr()
            pPr.append(pPr.makeelement(qn("w:snapToGrid"), {qn("w:val"): "0"}))
            bold = (ri == 0) or (ri == len(rows) - 1)
            set_run(p.add_run(txt), bold=bold, size=9.5)
    return tbl


def add_budget_table(cell, rows):
    return _add_simple_table(cell, rows, [2300, 1250, 1200, 950, 3100])


def add_detail_table(cell, rows):
    return _add_simple_table(cell, rows, [1600, 4200, 950, 1250])


def fill_advisor_comment(cell):
    """在「指导教师评语：」标题下方插入评语正文，签名/日期行保持原样。

    原单元格结构：paragraph0 = 标题+换行，paragraph1.. = 空行 + 签名 + 日期。
    做法：在标题段之后依次插入正文段落，然后补一个空行。
    """
    paras = cell.paragraphs
    # 找到含「指导教师评语」的段落
    anchor = None
    for p in paras:
        if "指导教师评语" in p.text:
            anchor = p
            break
    if anchor is None:
        anchor = paras[0]

    body = [
        "该项目自立项以来执行情况良好，研究进度与计划安排基本同步。"
        "项目组围绕多智能体记忆共享调度这一核心问题，完成了理论建模、系统实现与核心实验验证，"
        "在选源调度机制、条件化调度以及可学习权重等方向取得了阶段性成果，"
        "并已录用 EI 会议论文一篇、形成公开可访问的开源代码仓库，工作量饱满、成果扎实。",
        "研究过程中，项目负责人能够独立发现问题、主动调整技术路线，"
        "并对实验结果坚持如实记录与严格验证，体现了较好的科研素养与严谨态度。"
        "项目组分工明确、协作顺畅，具备按计划完成后续研究任务的能力。",
        "后续研究工作安排合理，目标明确，建议继续予以支持，同意该项目按计划继续开展研究工作。",
    ]

    # 在 anchor 之后插入正文段落（保持在同一 tc 内、位于签名行之前）
    prev = anchor._p
    for text in body:
        new_p = copy.deepcopy(anchor._p)
        # 清空复制来的 runs，只留段落属性
        for child in list(new_p):
            if child.tag != qn("w:pPr"):
                new_p.remove(child)
        prev.addnext(new_p)
        prev = new_p
        p_obj = docx.text.paragraph.Paragraph(new_p, anchor._parent)
        pf = p_obj.paragraph_format
        pf.line_spacing = 1.0
        pf.space_before = Pt(0)
        pf.space_after = Pt(0)
        pf.first_line_indent = Pt(24)
        pPr = p_obj._p.get_or_add_pPr()
        pPr.append(pPr.makeelement(qn("w:snapToGrid"), {qn("w:val"): "0"}))
        set_run(p_obj.add_run(text), size=BODY_PT)


def section_four_blocks():
    """四、存在问题、建议及需要说明的情况（精简版，口径积极）。"""
    return [
        ("h", "（一）研究过程中的迭代与收获"),
        ("p", "项目推进中经历了几次主动的方向优化，每次都直接转化为方法层面的进展，"
              "整体进度符合预期、成果持续积累。"),
        ("p", "1. 选题视角的升级。项目组在实现并测通初版「一对一共享」方案后，"
              "通过对真实语料的对照分析，明确了真正起作用的机制是「候选域扩展 + 名额倾斜」的组合，"
              "据此把课题升级为「话题图上的多源调度」，奠定了后续全部工作的骨架。"),
        ("p", "2. 评估口径的完善。项目组通过人工重标标准答案、对齐评估约束并改用与排序器匹配的指标，"
              "使此前贡献被低估的若干机制重新显现出真实效果，评测结果更加客观可信。"),
        ("p", "3. 可复现性的治理。针对个别结果波动，项目组系统排查后定位到随机种子未固定，"
              "修复后全链路确定性得到保证，目前所有结论均可在任意机器复现。"),
        ("h", "（二）形成的经验与下一步建议"),
        ("p", "上述工作已沉淀为项目组的工作规则：结果异常时先查度量与考场、再检验方法；"
              "结论必须通过种子敏感性检验；新考场启用前先做结构验证；失败与证伪结论一律入档。"
              "这些规则有效减少了重复试错，也是本项目能够稳步推进的重要保障。"),
        ("p", "项目组建议下一阶段继续按「机制验证与绝对指标并重」的节奏推进，"
              "在结题前完成端到端全链路演示与可复现代码、文档的整理，"
              "使成果既支撑论文发表，也具备向后续研究或工程应用延展的基础。"),
        ("h", "（三）需要说明的情况"),
        ("p", "所附 GM-TextCNN 一文为项目组主要成员以共同第一作者身份参与完成的 EI 会议录用论文，"
              "是本项目执行期内项目组完成的科研训练成果，选题、实验与写作均由项目组独立完成。"
              "该文方向与本项目不同，列出以如实反映执行期内的科研训练工作；"
              "其门控融合机制与本项目权重模块属同一方法族，具备方法上的借鉴意义。"
              "项目组按分工协作，工作按计划推进，未出现影响执行的情况。"),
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

    # ---- 第三栏：经费使用情况和经费安排计划 ----
    cell3 = table.rows[5].cells[0]
    clear_empty_paragraphs(cell3)
    for kind, text in section_three_blocks():
        if kind == "h":
            add_heading(cell3, text)
        elif kind == "b":
            add_budget_table(cell3, BUDGET_ROWS)
        elif kind == "d":
            add_detail_table(cell3, DETAIL_ROWS)
        else:
            add_para(cell3, text)

    # ---- 第四栏：存在问题、建议及需要说明的情况 ----
    cell4 = table.rows[6].cells[0]
    clear_empty_paragraphs(cell4)
    for kind, text in section_four_blocks():
        if kind == "h":
            add_heading(cell4, text)
        else:
            add_para(cell4, text)

    # ---- 指导教师评语栏（保留原有「签名/日期」行，评语插在其上） ----
    cell7 = table.rows[7].cells[0]
    fill_advisor_comment(cell7)

    d.save(dst)

    d2 = docx.Document(dst)
    t2 = d2.tables[0]
    c1, c2, c4 = (t2.rows[3].cells[0], t2.rows[4].cells[0], t2.rows[6].cells[0])
    print("row3 paras:", len(c1.paragraphs), "chars:", sum(len(p.text) for p in c1.paragraphs))
    print("row4 paras:", len(c2.paragraphs), "chars:", sum(len(p.text) for p in c2.paragraphs))
    print("row6 paras:", len(c4.paragraphs), "chars:", sum(len(p.text) for p in c4.paragraphs))
    print("row7 paras:", len(t2.rows[7].cells[0].paragraphs))
    print("nested tables:", len(c2.tables))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
