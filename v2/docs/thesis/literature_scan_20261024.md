# 多智能体记忆共享调度（Multi-Agent Memory Sharing / Scheduling）领域文献扫描报告

> 扫描日期：2026-10-24
> 职能：科研文献扫描专家（literature-bot）
> 目标：在课题重构期帮助确定研究方向与自建 benchmark 的设计
> 方法：WebSearch / WebFetch 多轮检索，覆盖 NeurIPS/ICML/ICLR/ACL/EMNLP/AAAI、arXiv 与知名开源仓库（GitHub）。
> 证据等级说明：**VERIFIED**（读到原文摘要/官方说明/可信详述）、**METADATA**（仅标题/摘要二手来源或综述转述）、**UNVERIFIED**（推断或搜不到原始证据）。

---

## 0. 核心结论速览（TL;DR）

1. **专用 benchmark 缺口（用户预判"暂无对标" → 基本 VERIFIED）**。目前**没有**一个公开 benchmark 的**首要目的**是评测"多智能体记忆共享调度"这一决策本身（即：从哪些记忆源、给多少预算、按什么顺序注入到哪个 agent）。现有的"多智能体记忆"相关 benchmark 要么聚焦**协作/竞争与通信拓扑**（MultiAgentBench、MAFBench/AGENTSNET、HiddenBench、COMMA），要么聚焦**单 agent 长程对话记忆**（LoCoMo、MemoryAgentBench、GroupMemBench），要么是**隐私/可披露性**（MAGPIE），要么是**系统层上下文共享性能**（MCPContextShare、Tokencake）。最贴近"调度"的是**方法** RCR-Router 与 LEGOMem，但它们在通用 QA/工作流 benchmark 上评测，而非在"记忆调度质量"专用基准上。
2. **最该拿来当基线的方法**：Full-Context（无调度）、单 agent 独立检索（无共享）、Static/round-robin/fair-share、纯相似度 RAG、LEGOMem 三变体、RCR-Router（最强现有调度方法）、MEMCOLLAB（异构共享记忆）。
3. **差异化切入点**：上下文预算调度（位置感知注入 / "lost in the middle"）、跨 agent 的"源选择 × 角色 × 任务阶段"可学习路由、预算压力下的淘汰/驱逐策略、异构 agent 记忆分配、拓扑感知调度、冲突/冗余消解、隐私感知的选择性披露调度、长程/跨平台记忆获取与选择。

---

## 1. 现有 benchmark / 数据集盘点

下表逐条列出检索到的、与本方向相邻或相关的 benchmark / 数据集，并判断它们**是否聚焦"记忆调度"**。

| # | 名称 | 真实多智能体? | 规模 | Ground Truth 获取方式 | 聚焦记忆调度？还是仅检索/长上下文/协作？ | 证据等级 | 来源 |
|---|------|--------------|------|----------------------|----------------------------------------|----------|------|
| 1 | **MEMTRACK** | 多平台环境（含 agent 间异步事件；论文称"为多智能体记忆评测铺路"） | 专家设计 + agent 合成的可扩展实例 | 基于真实软件开发流程的专家/合成标注；指标 Correctness/Efficiency/Redundancy | **否**。聚焦长期记忆的**获取、选择、冲突解决**（acquisition/selection/conflict resolution），非"跨 agent 的记忆分配/调度" | VERIFIED | arXiv:2510.01353（2025-10） |
| 2 | **MAGPIE** | 是（多 agent、多轮协商） | 158 / 200 个高风险场景，15 领域；含 shareable 与 private 偏好 | LLM 生成 + LLM-judge 评分；仅 25/158 人工标注（弱一致） | **否（相邻）**。聚焦**上下文隐私/可披露性**（什么该共享、什么该保密），不是"如何优化调度分配" | VERIFIED | arXiv:2506.20737 / 2510.15186（2025）；HuggingFace `jaypasnagasai/magpie` |
| 3 | **MultiAgentBench / MARBLE** | 是 | 6 类场景（共同目标：科研共著、Minecraft、D-Bot、Coding；冲突目标：Werewolf、Bargaining） | 里程碑式 KPI + Task Score + LLM 评判的 Coordination Score | **否（相邻）**。聚焦**协作/竞争与通信拓扑**（star/chain/tree/graph），含"shared memory"组件但未将其作为被评测的调度决策 | VERIFIED | arXiv 2025（MultiAgentBench，github.com/MultiagentBench/MARBLE） |
| 4 | **MAFBench**（含 MemoryAgentBench、AGENTSNET） | 是（框架级评测） | 大：MATH/GSM8K/CSQA/CatDB/AGENTSNET 等 | 各子基准自动化指标；固定模型/提示，仅变框架 | **否（相邻）**。统一框架基准，Memory 维度测**保留/检索/遗忘**等单 agent 能力；拓扑维度测协调。非"跨 agent 共享调度" | VERIFIED（主摘要）；MemoryAgentBench 子项 METADATA | arXiv:2602.03128（2026-02）；github.com/CoDS-GCS/MAFBench |
| 5 | **COMMA** | 是（2 agent 多模态） | 通信谜题（ATM/Telehealth 等） | 部分成功率 + 效率分（concise 与 partial score 的调和均值） | **否**。聚焦**多模态 agent 通信**与隐私泄露；含 episodic memory 组件但非调度 | VERIFIED | arXiv:2410.07553（2024） |
| 6 | **HiddenBench** | 是 | 65 个任务（Hidden Profile 范式） | 准确率；对比"完整信息单 agent"基线 | **否（相邻）**。聚焦**分布式信息下的集体推理/通信**，不是记忆调度 | VERIFIED | arXiv:2505.11556（2025） |
| 7 | **GroupMemBench** | 是（多方对话） | 多方对话记忆场景 | 记忆保留/回忆/反思指标（评 Hindsight、HippoRAG 等系统） | **否**。聚焦**群体对话记忆的保留与多跳推理**，非跨 agent 分配 | METADATA（alphaXiv 综述转述；原始 ID 存疑，未取到一手） | alphaXiv 2605.14498（2025） |
| 8 | **MCPContextShare-data** | 是（5–100 agent 的 MCP 系统） | 758 组配置；MS MARCO 通道；上下文 100–2000 tokens | 仿真性能指标（延迟/吞吐/陈旧度/冲突） | **否（相邻，系统层）**。评测 5 种**上下文共享策略**（Broadcast/Pub-Sub/Pull/Hierarchical-Caching/Hybrid）的**性能/开销/一致性**，非语义层记忆调度 | VERIFIED | IEEE DataPort（2025-10），关联 ACM 论文 doi:10.1145/3793653.3793773 |
| 9 | **Multi-Agent Crafter** | 是（1/2/6 agent） | Minecraft 式分层任务（收集钻石） | 任务成功率（环境可验证） | **否**。聚焦**战略协调与（物理）资源共享**，非记忆调度 | METADATA（数据集站点摘要） | arXiv 2025-09；github.com/happyeureka/damcs |
| 10 | **LoCoMo** | 否（单 agent 长对话） | 长程对话、多跳/时间问答 | 问答标注 | **否**。单 agent 长期对话记忆基准，是记忆系统的通用标尺 | METADATA（综述转述） | Maharana et al. 2024 |
| 11 | **OfficeBench**（作为评测载体） | 是（multi-agent 工作流团队） | 300 个办公自动化任务（148 训练/152 测试） | 任务成功率（环境 API 验证） | **否（任务基准）**。被 LEGOMem 用作评测 harness，本身不是记忆基准 | VERIFIED（经 LEGOMem 论文描述） | 被 LEGOMem（AAMAS 2026）使用 |

### 1.1 判定：是否确实缺少"多智能体记忆共享调度"专用 benchmark？

**结论：用户预判"暂无对标"基本成立（VERIFIED）。**

- 现有 benchmark 都没有把"记忆调度决策"（决定**从哪些源、给多少、排第几**注入到哪个 agent）当作**被评测对象**。它们要么把 shared memory 当作一个不可拆解的组件（MultiAgentBench），要么在单 agent 层面评记忆能力（MemoryAgentBench/LoCoMo/GroupMemBench），要么评协作/通信（HiddenBench/COMMA），要么评隐私可披露性（MAGPIE），要么评系统性能（MCPContextShare/Tokencake）。
- 真正在做"调度/路由"的是**方法**而非 benchmark：
  - **RCR-Router**（AAAI 2025，arXiv:2508.04903）：按角色与任务阶段、在严格 token 预算下为每个 agent 动态筛选记忆子集——这是目前**最贴近"记忆调度"的方法**，但它在 HotPotQA/MuSiQue/2WikiMultihop/WebShop 等**通用 QA/agent 基准**上评测，并未提供"记忆调度质量"专用基准。
  - **LEGOMem**（AAMAS 2026，arXiv:2510.04851）：研究记忆"放在哪（orchestrator vs task-agent）、怎么检索、给哪个 agent"，用 OfficeBench 评测——是"记忆放置/分配"方法，但同样没有专用调度基准。
- 因此：**"多智能体记忆共享调度"专用合成 benchmark 属于真实空白**，自建有明确立题价值。

---

## 2. 相关方法分类

### A. 检索式记忆（Retrieval-Augmented / Generative-Agent Memory）
> 奠定"记忆如何被存储与检索"的基础子系统；多为单 agent。

- **Generative Agents**（Park et al., 2023, arXiv:2304.03442）：记忆流（memory stream）+ recency/importance/relevance 三因子检索打分 + 周期性 reflection。一句话贡献：奠定"记忆流 + 三因子检索 + 反思"的 episodic memory 范式，被后续大量系统复制。
- **MemoryBank**（Zhong et al., 2023）：以自然语言存交互，引入心理学动机的**艾宾浩斯遗忘曲线**做记忆增强/衰减。一句话贡献：把"遗忘"建模为受重要性/新鲜度驱动的衰减规则。
- **HippoRAG**（Gutiérrez et al., 2024）：构建开放知识图谱，用 Personalized PageRank 检索，实现单步多跳回忆。一句话贡献：用类海马索引的图结构检索突破扁平向量检索的多跳短板。
- **Mem0**（Chhikara et al., 2025）：跨会话动态抽取/整合显著事实，在 LoCoMo 上较全上下文大幅降本提效。一句话贡献：面向部署的"事实级"记忆 Consolidation，把记忆的约束从准确率扩展到成本。

### B. 多智能体编排 / 协作（Orchestration / Collaboration）
> 关注 agent 如何分工、规划、协调；记忆常作为隐含组件。

- **Magentic-One / AutoGen / CrewAI / LangGraph**（框架级）：orchestrator–worker 委托式多 agent 架构（LEGOMem 将其作为基础架构范例）。一句话贡献：确立"中心规划 + 子任务委托"的主流多 agent 设计模式。
- **MultiAgentBench / MARBLE**：在 6 类场景中系统评测 star/chain/tree/graph 等协调拓扑与认知规划。一句话贡献：把"协调协议/拓扑"作为显式变量，证明去中心化图结构在部分场景优于层级。
- **MAFBench**：统一执行流水线，固定模型/提示仅变框架，量化编排/记忆/规划/专业化/协调五维的架构效应。一句话贡献：证明"架构设计而非仅模型智能"决定多 agent 性能（拓扑错配时协调成功率从 90%+ 跌到 <30%）。

### C. 记忆共享 / 池化（Memory Sharing / Pooling）—— 最相关一类
> 直接处理"记忆在 agent 之间如何共享/分配"，是自建 benchmark 的核心对照区。

- **MEMCOLLAB**（ICLR 2025，标题 "Breaking the One Agent, One Memory Silo via Contrastive Distillation"）：用**对比轨迹蒸馏**从强弱 agent 的成功/失败路径中提取**模型无关的推理约束**，形成跨异构模型共享的记忆库。一句话贡献：打破"一个 agent 一个记忆"孤岛，证明共享"为什么有效"的约束比共享原始轨迹更通用（跨架构迁移，MATH500 上 Llama-3-8B 27.4%→42.4%）。*注：本项仅经二手博客（wispaper.ai）确认，未取到一手 PDF，arXiv ID 未核实，证据等级 METADATA。*
- **RCR-Router**（AAAI 2025, arXiv:2508.04903）：角色感知的**上下文路由**，含 Token Budget Allocator + Importance Scorer（Role Relevance / Task Stage Priority / Recency）+ 贪心打包。一句话贡献：**首个**在严格 token 预算下按角色与任务阶段为每个 agent 动态筛选相关记忆子集的路由方法（最接近"记忆调度"）。
- **LEGOMem**（AAMAS 2026, arXiv:2510.04851）：把成功执行蒸馏为结构化（任务级 full-task / 子任务级 subtask）记忆，研究记忆"放置位置（orchestrator vs task-agent）"与三种检索策略（vanilla / dynamic / query-rewrite）。一句话贡献：把"记忆放在哪、检索多细、哪个 agent 受益"系统化为可研究的维度，joint placement 在 OfficeBench 达 58.44% 成功率。
- **MaaS: Memory as a Service**（arXiv:2506.22815）：把记忆重构为面向服务的模块，提出 sharing 的"访问/抽象"治理（relevance 不等于授权、abstraction 优于二元披露）。一句话贡献：把多 agent 记忆共享从"检索"提升到"治理/披露策略"层面（偏隐私治理，非调度）。*证据等级 METADATA（经 tomesphere 详述，未取一手）。*

### D. 智能体通信（Communication Topologies）—— 相邻但需与"调度"区分
> 用户要求不硬碰"通信"，此类仅作边界界定：通信是"消息在 agent 间如何传递"，而记忆调度是"上下文注入的内容/数量/顺序决策"，二者正交。

- **MultiAgentBench**：star/chain/tree/graph 拓扑对协调的影响。
- **MAFBench / AGENTSNET**：拓扑受控的协调任务（Coloring/Matching/VertexCover/LeaderElection/Consensus）。
- **HiddenBench**：轻量结构化通信协议显著改善分布式信息下的集体推理（说明"通信协议"与"记忆调度"是可分离的两个旋钮）。
- **COMMA**：多模态 agent 通信中隐私泄露问题。

---

## 3. 自建合成 benchmark 应对照的 SOTA 基线

为让"多智能体记忆共享调度"合成 benchmark 有说服力，建议设置由弱到强的对照基线（每类均可在合成数据上精确构造 ground truth）：

1. **Full-Context / 无调度（暴力基线）**：每个 agent 看到全部共享记忆。
   - 价值：成本上界、质量天花板；直观显示"不调度"在预算/注意力上的代价（呼应 RCR-Router 的 Full-Context 基线，token 浪费 25–47%）。
2. **单 agent 独立检索（无共享）**：每个 agent 各自从共享记忆池 top-k 检索，互不协调。
   - 价值：隔离"协调式共享"带来的增益，证明调度（而非单纯检索）的必要性。
3. **Static / Round-Robin / Fair-Share（简单启发式调度）**：按角色固定配额或轮转分配（对应 RCR-Router 的 Static Routing、LEGOMem 的 vanilla placement）。
   - 价值：代表"无自适应"的最简调度，作为方法改进的参照线。
4. **纯相似度 RAG（Relevance-only）**：只按 query–memory 相似度取 top-k，不引入角色/阶段/预算。
   - 价值：证明除相似度外，recency/importance/role/stage 等信号确实带来增量（呼应 Generative Agents 三因子、RCR-Router 打分）。
5. **LEGOMem 三变体（vanilla / dynamic / query-rewrite）**：多 agent 记忆放置/检索的代表性方法。
   - 价值：最强的"记忆放置/分配"对照；验证本 benchmark 能否区分其变体差异。
6. **RCR-Router（角色感知 + 预算）**：目前最贴近"记忆调度"的现有方法。
   - 价值：必须 beat 的 SOTA；若本 benchmark 上 RCR-Router 仍强，说明需更难的调度设定。
7. **MEMCOLLAB（共享对比记忆）**：当任务涉及**异构 agent / 跨模型**时加入。
   - 价值：共享记忆"蒸馏"路线的对照；检验调度框架对异构性的处理。
8. **消融/负基线**：Random 分配、No-Memory、Recency-only、Importance-only。
   - 价值：拆解各打分信号（角色/阶段/新鲜度/重要性）的独立贡献。

> 设计建议：合成数据天然可构造"最优分配"的 ground truth（例如每条记忆标注其"应注入的 agent / 应占预算 / 应排位次 / 是否冲突/隐私"),从而把"调度质量"从"任务成功率"中解耦出来单独度量（这是现有 benchmark 普遍缺失的能力）。

---

## 4. 记忆调度的潜在切入点（不硬碰"通信"的差异化方向）

下列切入点均可在"决定从哪些源、给多少、排第几注入上下文"的语义调度层立住差异化贡献，而不与"通信协议/消息传递"直接竞争：

1. **上下文预算即调度问题（Token Budget as Scheduling）**：把上下文窗口当作受限 RAM，做 per-component 预算上限与**位置感知注入**（"lost in the middle"——中段 token 注意力衰减 30%+，Chroma 上下文衰减研究）。现有工作多在单 agent 层讨论；**多 agent 层的位置感知调度几乎空白**。
2. **跨 agent 的"源选择 × 角色 × 任务阶段"可学习路由**：RCR-Router 用 TF-IDF 角色词典做**启发式**打分，其作者明确把"learned routing policies"列为未来工作。切入点：用可学习策略（而非手工启发式）预测"哪条记忆对哪个角色、在哪个阶段最关键"。
3. **预算压力下的淘汰/驱逐（Eviction under Pressure）**：当预算超限时"什么被 paged out"的优先级策略。系统层的 Tokencake 只做 GPU-KV 驱逐；**语义层记忆淘汰策略未被研究**。
4. **异构 agent 的记忆分配**：MEMCOLLAB 揭示"把大模型的记忆直接给小模型反而负迁移"。切入点：调度器感知 agent 能力/规模，做"能力感知的记忆配给"（大 agent 给概要、小 agent 给精炼约束）。
5. **拓扑感知的记忆调度**：MAFBench 证明拓扑错配使协调成功率从 90%+ 跌到 <30%；临界路径上的 agent 应获更高记忆预算（类比 Tokencake 的 critical-agent 保留池，但移到语义层）。
6. **冲突 / 冗余消解调度**：MEMTRACK 显示跨源冲突信息极难处理；调度器可在注入前检测相互矛盾的记忆并去重/标注，而非无差别堆叠。
7. **隐私感知的选择性披露调度**：MAGPIE 显示模型在协作中频繁泄露隐私（泄露率 50.5%–60%）。切入点：把"共享 vs 保留"建模为**每项的预算/披露决策**（隐私–效用权衡），与通信协议正交。
8. **长程 / 跨平台记忆的获取与选择**：MEMTRACK 角度——在长 horizon、多平台下"该获取什么、保留什么"本身就是一个调度问题，现有系统正确率仅 ~60%（GPT-5）。

**最推荐的主切入组合**：以 **(2) 可学习角色×阶段路由** 为主轴，叠加 **(1) 位置/预算感知注入** 与 **(3) 压力驱逐策略**，并在合成 benchmark 中显式构造这三类 ground truth。这一组合既紧邻 RCR-Router/LEGOMem 的最新前沿，又因"可学习 + 位置感知 + 压力驱逐"三者尚未被同一工作覆盖而具备清晰差异化。

---

## 5. 结论与对课题的启示

- **结论 1（缺口真实）**：多智能体记忆共享调度**专用 benchmark 确属空白**，用户"暂无对标"的预判成立。相邻 benchmark 多停留在协作/通信/隐私/系统性能层，未把"调度决策"作为评测对象。
- **结论 2（方法已就位）**：调度类方法已有雏形（RCR-Router 的角色×阶段×预算路由、LEGOMem 的记忆放置/检索），但它们**在通用 QA/工作流基准上评测**，缺乏"调度质量"专用度量。自建合成 benchmark 可直接填补"度量"这一环。
- **结论 3（基线可行）**：从 Full-Context→单 agent 检索→Static/fair-share→纯 RAG→LEGOMem→RCR-Router 的梯度基线链可清晰建立；合成数据可构造"最优分配" ground truth，把调度质量从任务成功率中解耦。
- **结论 4（差异可立）**：避免与"通信"正面竞争，聚焦**语义层上下文调度**（位置感知注入、可学习角色×阶段路由、压力驱逐、异构/拓扑/隐私感知分配），其中"可学习路由 + 位置/预算感知 + 压力驱逐"的组合尚未被单一工作覆盖，是稳妥的差异化立题点。

**对课题的启示**：建议把课题定位为"面向多智能体系统的**语义记忆调度器（Memory Scheduler）** + 其**专用合成评测基准**"，以 RCR-Router、LEGOMem 为最直接的对标与方法起点，以"可学习路由 + 位置/预算感知 + 压力驱逐"作为方法创新主轴，并以可构造 ground truth 的合成数据作为核心贡献之一。
