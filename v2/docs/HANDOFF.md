# 滚动交接文档（防失忆）

> **规则**：每轮在文件末尾追加一节，固定格式：
> 状态 → 决策 → 证据/产物 → 下一步 → 待涂总拍板。
> 配套：`.workbuddy/memory/YYYY-MM-DD.md` 每日日志。
> 涂总要求：重构阶段（尤其课题确定）**经常沟通**，不擅自大步推进。
>
> ⚠️ **路径说明（2026-11-24）**：本文是历史留痕，文中出现的 `v2/archive/` 已迁到项目根
> `archive/2026-10-19_v2_snapshot/v2-archive/`；`.workbuddy/memory/` 已迁到
> `archive/2026-11-24_workbuddy_memory/`。现行交接入口是 `docs/项目总览.md` 与
> `docs/交接手册_20261124.md`。对照表见 `archive/README.md`。

---

## 2026-10-24 · 工作区基建 + 课题重构启动

- **状态**：旧工程停在 `fbfd2ae`（D-092），处于课题重构阵痛期。涂总判断"课题尚未确定"，希望以高信心方法快速定题，核心关键词=「智能体、记忆」，最好研究「多智能体的通信与记忆共享调度」。
- **决策**：
  1. 新工作区位置 = 原仓库内 `v2/` 子目录（沿用 git，archive 作子目录）【涂总拍板 A】
  2. 开工顺序 = 搭骨架后立即进「课题确定工作流」（侧重 literature / topic 专家，低频调用），且**此阶段常沟通**【拍板 A】
  3. 归档 = 旧材料完整快照入 `v2/archive/`，剔除大 `data/` 与密钥类；可迁移资产提取到 `EXTRACTED_ASSETS.md`
  4. 防失忆 = 单一滚动 `HANDOFF.md` + 每日 memory 日志
- **证据/产物**：`v2/` 骨架、`v2/archive/` 快照（已密钥扫描，无明文）、`v2/docs/EXTRACTED_ASSETS.md`、`v2/data/POINTERS.md`、`v2/README.md`、`v2/archive/README.md`。
- **下一步**：进入课题确定工作流 ——
  - 文献扫描（literature-bot 侧重）：定位「多智能体通信 + 记忆共享调度」领域 gap、相关工作（QReplay / MemInsight / 检索式记忆 / 多 agent 编排）、是否有现成 benchmark。
  - topic-bot 出课题候选 + 可证伪假设，交涂总拍板锁定。
- **待涂总拍板**：
  - 课题确定工作流首个动作：是否现在就调 literature-bot 扫领域？（我建议先扫，因为"高信心定题"必须先知道领域里有什么、缺什么）
  - 课题 claim 边界倾向：先按"跨会话/跨时间聚合调度"保底，还是直接冲"跨 agent 通信+记忆"？（影响数据集与实验设计）
- **注意**：不代决方向性决策；所有假设、claim 边界、方法选型均交涂总拍板。

---

## 2026-10-24 · 方向拍板（续基建）

- **涂总拍板**：
  1. **git 铁律改为本地 commit 即可，不再推送 github**（去掉"每批立即 push"）。
  2. 原"旧工程定位"那段**本身已是重构过程产物**，非最终，需重写而非"供参考"。
  3. 课题方向约束：**允许合成框架**；**先偏记忆调度**（通信暂轻带）；**暂无对标**；claim **直接冲"多智能体/跨智能体"**，"跨智能体/跨会话"作**保底**。
- **对齐**：这对应此前 C 方案（合成 agent 集升级为公开新 benchmark 坐实跨 agent）；LoCoMo 退为跨会话保底对照。此前担心的"benchmark 叙事错配"由此化解——不再退缩到跨会话，正面冲多智能体。
- **证据/产物**：已更新 `v2/README.md`（课题定位）、本文件；`MEMORY.md` 铁律已改。
- **下一步提案（待涂总确认）**：启动文献扫描（literature-bot 侧重）确认「多智能体记忆共享调度」领域 gap、相关方法（检索式记忆 / multi-agent 编排 / memory sharing）、有无现成 benchmark，为自建合成 benchmark 找对照基线。

---

## 文献扫描完成（2026-10-24）

- 文献 agent 报告落盘 `v2/docs/thesis/literature_scan_20261024.md`（VERIFIED / METADATA 分级，无编造）。
- **核心结论**：
  1. **专用 benchmark 缺口成立（验证"无对标"预判，VERIFIED）**：MEMTRACK / MAGPIE / MultiAgentBench / MAFBench / COMMA / HiddenBench / MCPContextShare / Tokencake / LoCoMo 均**不以"记忆调度决策"为评测对象**。最贴近方法：RCR-Router（AAAI25，角色×阶段×预算路由）、LEGOMem（AAMAS26，记忆放置），但二者在通用 QA/工作流基准评测，缺"调度质量"专用度量。
  2. 方法四类：检索式记忆 / 多 agent 编排 / 记忆共享·池化 / 通信拓扑（通信与调度正交，不硬碰）。
  3. 基线梯度：Full-Context → 单 agent 检索 → Static/fair-share → 纯 RAG → LEGOMem → RCR-Router(+MEMCOLLAB)。
  4. 差异化切入点（避开通信）：位置/预算感知注入、可学习角色×阶段路由、压力驱逐、异构/拓扑/隐私感知分配。最推荐主轴「**可学习路由 + 位置预算感知 + 压力驱逐**」。
- **课题启示**：我们的"选源/打分/配额"机制恰好落在"记忆调度决策"缺口；自建合成 benchmark（可构造"最优分配" ground truth，把调度质量从任务成功率解耦）+ 该方法可立差异化贡献，与"冲多智能体、允许合成、无对标→自建 benchmark"完全对齐。
- **下一步提案（待涂总拍板）**：草拟 `thesis/02_hypothesis_and_benchmark_design.md`（可证伪假设 + 自建 benchmark 设计：合成场景 / ground truth 构造 / 指标 / 基线对照），交涂总拍板。

---

## 涂总深度追问：benchmark 认可方案 + 纯多智能体可行性 + 通信低效根因（2026-10-24）

- **涂总原问**：① 自建 benchmark 被认可标准很高吧？有没有方案？② 纯多智能体没有办法了吗？多智能体之间不能调度记忆吗？③ 当前多智能体通信都是简单给提示词，耗主 agent token、易丢信息、执行差，分析一下。
- **分析结论（已答，待拍板真实锚点）**：
  1. **benchmark 认可方案（4 支柱落成可执行）**：真实任务锚点（OfficeBench+AgentScope 作壳，叠加合成调度评测层）/ GT 程序化可验证+抽样人工校验 / 完整基线复现 LEGOMem+RCR-Router / Scope 只 claim 调度质量层。红线：纯玩具合成·无真实锚点·无完整基线·GT 不可验证·一锅端 claim。**核心套路=真实任务壳+合成调度评测层（RCR-Router/LEGOMem 范式）**。
  2. **纯多智能体完全可行且是主场**：文献 VERIFIED 缺口=多智能体记忆共享调度专用 benchmark 空白；RCR-Router/LEGOMem 仅通用基准评测缺调度质量度量。主轴与保底=同一机制两尺度（节点=agent/topic，边=共享），直接冲无额外机制成本。
  3. **通信低效根因（prompt 转发范式）**：① token 超线性膨胀（双重负担+转发链累积）② 丢信息（无结构筛选→lost in the middle；快照衰减；无持久化）③ 执行差（路由靠拍脑袋；主 agent 自身也 lost in the middle；逐跳衰减）。**破局=把记忆调度从通信传输解耦**：共享池+调度器做选源/打分/配额/压力驱逐，对应我们机制与"可学习路由+位置预算感知+压力驱逐"主轴，咬合"通信暂轻带、偏记忆调度"拍板。
- **涂总拍板（2026-10-24）**：选 **A（真实任务+框架作壳，最稳）**，且**框架可改、不被原生机制束缚**（AgentScope 作执行壳，记忆调度中间件由我们接管）。→ 已据此起草 `thesis/02_hypothesis_and_benchmark_design.md`。

---

## 02 设计文档起草完成（2026-10-24）

- **产物**：`v2/docs/thesis/02_hypothesis_and_benchmark_design.md`（v1，待涂总 review）。
- **内容结构**：0 任务理解（五维）/ 1 研究问题与动机（通信低效根因→机制 gap）/ 2 可证伪假设 H0–H5（每条带证伪条件）/ 3 课题定位与 Scope（A 锚点+框架可改落档）/ 4 自建 benchmark 设计（真实壳+合成评测层、OfficeBench+AgentScope、程序化 GT、5 场景、指标、8 类基线）/ 5 方法机制（共享池+调度器、选源/打分/配额/驱逐、可学习路由主轴）/ 6 可信度保障专节（4 支柱+红线+与 RCR-Router/LEGOMem 范式对齐+审计门禁）/ 7 风险缓解（继承硬教训）/ 8 里程碑 M1–M6。
- **关键决策落档**：框架可改声明写入 §3 + §4.2 + §5.1（Scheduler 接管记忆模块，不被 AgentScope 原生机制束缚）；源粒度矛盾统一为"源=agent 稳定、选源=查询选子集"（§5 开头）；λ 默认 0 作起点（继承 D-068）非结论。
- **创新界定**：Scientific=记忆调度质量是可度量独立维度+填补 VERIFIED 空白；Technical=可学习路由+位置预算感知+压力驱逐组合（文献未覆盖）。
- **下一步（待涂总拍板）**：是否按 M1–M2 进入实现规划（出 `03_implementation_plan.md`），或先调整某条假设/场景。

---

## 认知对齐：什么算科研 / 研究性 / 算法（2026-10-24）

- **背景**：涂总问"什么样算科研/研究性/算法，我们算吗"——本质是对"科研信心"的地基不清，要求先理清楚再上路。
- **算法**：解决某类问题的明确、有限、可机械执行的步骤序列（输入→确定变换→输出），性质可证明/度量；≠ 整个系统（只是系统里做决策的可形式化规则）。我们四阶段（选源/打分/配额/驱逐）每个都是**算法设计**。
- **算算法吗**：✅ 已"设计"调度算法（规格说明）；⬜ 尚未"实现+验证"。设计是科研一部分，但停在设计不算完成；实现后若不优于 RCR-Router 仍只是算法、非有贡献的算法。
- **研究性**：含"可证伪的知识增量"。工程=把已知落地（不产生新知识）；研究性=提假设+可控可复现可对比实验+产出"什么条件下 X 优于 Y"的可迁移结论。假设层是、实现层是工程、验证层才是完整研究性。
- **科研**：用系统方法生产可验证可累积知识并接受同行检验。四支柱=Question/Hypothesis/Evidence/Contribution&Scrutiny。**科研≠写论文**（论文只是传播载体）；与工程区别在回答"本质/边界/什么条件下成立"而非"怎么做成"。
- **当前状态自评**：✅ 缺口 VERIFIED / ✅ 假设可证伪(H0–H5) / ✅ 方法+benchmark 设计 = 科研"前半段"(研究设计)；⬜ 实现(M1–M2)/⬜ benchmark+GT(M3–M4)/⬜ 8 类基线+bootstrap(M5)/⬜ 结论闭环/⬜ 同行检验 = 后半段未做。
- **信心来源与陷阱**：信心来自"路径正确+每步可验证判据"，非"已算科研"。最大陷阱=把"设计了算法/调通了系统"误当"有研究了"——硬通货是证据不是设计。此节为认知锚点，防失忆后重理。

---

## 03 实现规划起草完成（2026-10-24）

- **产物**：`v2/docs/thesis/03_implementation_plan.md`（v1，待涂总 review）。
- **内容**：总体架构（共享池 + 调度器接管 AgentScope 记忆后端插槽）/ v2/src 包结构 / 核心数据结构 / 四阶段接口+伪代码（选源/打分/配额/驱逐）/ AgentScope 接管适配器 / 复刻映射表(archive→v2/src) / Benchmark Harness(真实壳+合成评测层) / 8 类基线 / 复现审计纪律 / M1–M2 详细任务分解(含验收门禁) / 风险回退。
- **关键落档**：框架可改=「记忆后端插槽」统一替换(公平对照)；复刻纪律=从 archive 复刻已验证机制不重写；λ=0 起点、α=0.6/β=0.4 锁死、condition 32 维、fast.lambda=None 不绑架、种子 fork_rng、退化阈值暴露等硬约束全部继承。
- **下一步**：按 §9 起手 M1（infra+骨架→AgentScope 接管→共享池），每完成一个 T 更新 HANDOFF 并本地 commit；M2 门禁=复现旧工作点+种子三跑一致。

---

## 环境探测（M1 前，2026-10-24）

- srtp-memory env 实测：**numpy/torch/faiss/dashscope OK**；**agentscope MISSING**；scipy/sklearn/jieba/reme 亦 MISSING。.env 有 DASHSCOPE_API_KEY + DEEPSEEK_API_KEY。
- **关键冲突（待涂总拍板）**：02/03 假设 AgentScope 作执行壳，但 agentscope 未装、旧工程本就 headless 跑通（缺它唯一后果=agent 降级 headless）→ 此前实验从没用 AgentScope 跑过。
  - A. 装 agentscope 作壳（忠于设计，但引入版本/网络/稳定不确定依赖）。
  - **B.（推荐）headless 自实现轻量多 agent 运行时**（旧工程验证可行；最符合"框架可改不被束缚"；真实锚点核心=OfficeBench 真实任务+可复现 agent 运行时；公平对照靠统一记忆后端插槽，与框架无关）。
- 次要缺失（scipy/sklearn/jieba）：不阻塞，M3/M5 补装，记可补项。
- **待拍板**：A vs B。定后更新 03 执行壳章节并起手 M1。OfficeBench 可获取性下一轮探。

### agentscope 定位结果 + A/B 校准（2026-10-24）

- 遍历 E:\dev-tools 全部 8 个 python（全局 python + srtp-memory 等 7 env）：**agentscope 全 MISSING（8/8，确实没装，非没找到）** → 印证旧工程 headless 跑通、从没用 agentscope。（用户曾以为 E 盘有，实为记混；torch/faiss/dashscope 确在 srtp-memory。）
- **第 2 点结论校准**：框架提升说服力但**前提是能用**；现 agentscope 不存在 → 真实选择 = 要不要为主路线先投入装+验证 agentscope。
- **三选项**：A 全程（装 agentscope 作主壳，说服力最高但 M1 新增安装/版本/依赖/网络风险）；**B 为主 + 投稿前补 A 对接（推荐）**；纯 B。
- **推荐 B 为主 + 投稿前补 A**：① 科研硬通货是实验证据非框架（第 2 点自证）② agentscope 没装，主路线背它不划算 ③ 框架背书后补 ROI 更高 ④ 符合"不被束缚"拍板。
- **待涂总拍板**：A 全程 / B 为主 + 补 A（推荐）/ 纯 B。可选：uv dry-run 评估装 agentscope 依赖成本。次要缺失 scipy/sklearn/jieba M3/M5 补。OfficeBench 可获取性待探。

### 执行壳定 A：agentscope 装好（2026-10-24）

- 清华镜像源 uv 正式装 **agentscope==2.0.6 进 srtp-memory** 成功；验证 **torch 2.14.0+cpu / faiss / dashscope / agentscope 2.0.6 全部 import OK**（未破坏现有包）。
- 成本结论：默认 PyPI 源超时 = 沙箱网络限制，**换清华镜像即通**；py3.13 兼容 OK。印证"装框架工程成本最低"（涂总判断）。
- **执行壳定为 A**：AgentScope 作真实壳 + Memory Scheduler 接管记忆（03 §4.2 / §5.1 / agentscope_shell 本就按 A 设计，现环境就绪）。
- **镜像源备忘**：`--index-url https://pypi.tuna.tsinghua.edu.cn/simple`（uv 装包必带，否则沙箱超时）。
- 待办：M1 T1.2（AgentScope 接管适配器）可起手；E 盘可复用物迁移待涂总点明具体清单（agentscope/reme 在 E 盘两层扫描无）。

### SRTP 依赖全齐 + 阿里源固化（2026-10-24）

- 阿里云源可达（561ms check）；agentscope==2.0.6 already satisfied → **E 盘"疑云"解除**（不是被删，是本来没装过，已装好）。
- 阿里源补装 **jieba 0.42.1 / scipy 1.18.1 / scikit-learn 1.9.1**（+joblib/threadpoolctl/cloudpickle/narwhals）成功，import 全 OK。
- **SRTP Python 依赖全齐**：numpy / torch 2.14.0+cpu / faiss / dashscope / agentscope 2.0.6 / jieba / scipy / scikit-learn；.env 有 DASHSCOPE_API_KEY + DEEPSEEK_API_KEY。
- **固化**：`v2/scripts/install_deps.sh`（阿里源一条命令装齐+验证）。**镜像源备忘更新为阿里云** `https://mirrors.aliyun.com/pypi/simple/`（淘宝 PyPI 源已停用）。
- 无害警告：jieba SyntaxWarning（转义序列）、dashscope Assistants API DeprecationWarning（我们只用 text-embedding-v4，不碰 Assistants/Responses）。
- **环境完全就绪 → 起手 M1**。E 盘若还有别的要移，涂总随时插话。

### M1-T1.1 完成（2026-10-24）

- 搭好 `v2/src` 骨架：`scheduler/{config,models}`、`infra/{rng,embedding,vector_index}`、`harness/__init__`。
- `config.py`：α=0.6/β=0.4 锁死、condition 32、λ=0 起点、μ=2.0、`TIER_SPEC`(fast.lambda=None)、`REL_VAR_THRESHOLD=5e-4`、seed=42/三跑、feedback ±1——硬约束全继承。
- `models.py`：MemoryItem/QueryContext/ScheduleDecision(diagnostics 强制)/GraphNode/Edge；源粒度统一 = agent 稳定 + 查询选子集。
- `infra/rng.py`：fork_rng save/restore torch+numpy+random；`infra/embedding.py`：DashScope v4 + 落盘缓存(hash key)；`vector_index.py`：faiss + 精确余弦。
- **T1.1 自测通过**（`v2/scripts/test_t1_1.py`）：fork_rng 逐位一致 + 外部 RNG 隔离；embedding 缓存命中 + 逐位一致。
- 踩坑修正：test 路径 parents[2]→parents[1]；外部 RNG 验证基准写错（应比重建的第 2 个 rand）——fork_rng 实现本身正确。
- `v2/.gitignore`：忽略 `__pycache__/.cache/*.pyc/*.npy`。
- **下一步**：T1.3 shared_pool（1 实体池 + N 视图 owner_agent 倒排）→ T1.2 AgentScope 接管适配器。

### M1-T1.3 完成（2026-10-24）

- `scheduler/shared_pool.py`：SharedMemoryPool（1 实体池 + N 视图 owner_agent 倒排；视图 = 实体池同一对象引用；fetch 跨源去重；重复 mem_id 报错）。
- 自测通过（`test_t1_3.py`）：倒排正确 + 池视图一致性 + fetch 去重。
- **M1 进度**：T1.1 ✅ infra、T1.3 ✅ shared_pool；剩 **T1.2**（AgentScope 接管适配器 + OfficeBench Full-Context 跑通）。
- **T1.2 前置待探**：① AgentScope 2.0.6 的 agent/memory 后端 API；② OfficeBench 可获取性（一直未确认，关系"真实锚点"是否成立）。

### T1.2 前置探查结果（2026-10-24）

- **AgentScope 2.0.6 顶层模块**：agent / embedding / rag / middleware / message / model / state / app / tool / ...（**无独立 memory 顶层**；接管点候选 = agent 内 memory 中间件或 rag，待深入）。
- **OfficeBench（VERIFIED）**：github.com/zlwang-cs/OfficeBench，arXiv 2407.19056，300 tasks（Single93 / Two95 / Three112），Exact/Fuzzy/Execution 评估。
- **关键现实**：OfficeBench 原版 = Docker + py3.10 + intercode 框架 + OpenAI/Gemini/vLLM（Linux）；与 srtp-memory(py3.13) + AgentScope + Windows 不匹配，直接跑原版成本高（Docker/py3.10/clone 需代理）。
- **务实方案（待涂总确认 = LEGOMem 思路 + 框架可改）**：不跑原版 Docker；取 OfficeBench 公开 tasks JSON（纯数据）作"真实任务锚点种子"，在自己 AgentScope 壳里抽任务依赖 → 构造共享池 + GT → 评调度质量；端到端 office 操作仅辅助权衡（02 本就"不 claim 端到端"）。既拿真实锚点可信度，又不被 Docker/py3.10 束缚。
- **待涂总拍板**：① OfficeBench 取数据(推荐) vs 跑原版 Docker；② tasks 数据获取方式（clone 需代理，沙箱 github 直连超时 → 或涂总本地提供）。

---

## 2026-11-05 · 长程模式复述 + DeepSeek Super-agent 调研 + 初步科研 #1（阶段收口）

- **长程模式复述**（涂总要求先做）：授权原话 `2026-09-28.md:3`「一直推进、自主决策、决策写文档、效果不好就找原因多测方案」；10 条含「**阶段收口才汇报**」「**方向性决策不代决**」（`2026-10-24.md:66`）「自主跑实验验证」「只做最要紧的事」「课题确定期常沟通」；beam search 五标准 + 负面结果如实记录。历史检索服务只保留近一周/放宽报 400，定义以项目日志为准。
- **产物**：`v2/docs/thesis/04_superagent_investigation.md`（Part A 生动形象区 / Part B 严肃调查区 / Part C 分析报告 / Part D 初步科研结果）、`v2/experiments/exp_superagent_schedule.py`。
- **调研（V1 官方全文 + V2 仓库 docs + M 媒体交叉）**：2026-10-31 20:29 DeepSeek Harness《Super-agent 设计探索》+ MIT 原型 `dsh-superagent-prototype`。四特征/五模块/五原语(Source/Trigger/Thread/Mandate/Ticket)/Eval 无状态/Engine 唯一写者。官方实验 p50 12.4 / p95 15.7 vs 29.5 min、去直通 +30% 决定 +37% token(2323万→3177万)、批处理 6.4s→1.6s。**合成负载、5 次、无独立复现、以更多 token 换时间**。
- **★ 核心分析结论**：官方 8.1「跨月长程记忆是主要瓶颈」「全局记忆问题未解前 Router 切分权衡始终存在」、8.3「上下文边界与 A2A」、8.4 安全隐私 = **我们课题的权威缺口背书**。他们调度任务/消息路由，我们调度记忆/上下文注入；订阅=结构绑定=「分配」，我们做查询驱动「调度」，差异化干净；他们无 GT/无调度质量指标/无基线 → 我们补「度量」。
- **初步科研 #1（自主选点，不改 claim/锚点）**：20 seeds 机制同向性验证。**v1 负结果保留**：structured ≡ relevance（图选源零增量）→ 根因是合成数据缺「语义相似但归属错误源」干扰项（D-068 重演，先疑实验设置）。**v2 修正后**：结构化 vs 纯语义 RAG recall +0.0612 / MRR +0.3372，token 降 98.9%，位置感知 +0.0035/+0.0075，直通省开销与官方**方向同向**（+500%/+172.2% 为未校准代理，只比方向）。诚实边界：机制演示级，不进 Results；recall 0.3327 远低于天花板 → 选源可达性仍是主天花板。
- **待涂总拍板（不代决，3 项）**：① 是否把 Super-agent 原型升为 benchmark 真实锚点（替代/补充 OfficeBench）；② 是否新增「跨月长程记忆」场景；③ 是否纳入「上下文边界/A2A 隔离实例间共享」。
- **未动（当时）**：课题 claim、主指标族、自变量族、H0–H5、8 类基线均未改（决策 1 为换壳不换核）。

---

## 2026-11-05（续）· 追问「3 有价值吗 / 会不会宽泛」→ 聚焦度判据 + 决策 1/2 落地

- **PI 判断（3 建议 Kill）**：「上下文边界 / A2A」有价值但**不是本课题的研究内容**。理由：① 属访问控制/授权治理而非调度质量，项目历史红线「不把访问边界当贡献点」、旧工程 D-084 已做过 `enforce_access_boundary`；② 引入 +1 自变量（边界划分）+1 指标族（越界率/泄露率）+1 claim → 课题从 1 个变 2 个；③ H1–H5 证据链未闭环即开第二战场 = scope creep；④ 审稿风险 "bag of tricks / lacks focused contribution"。
- **★ 聚焦度判据（新增，供后续所有取舍用）**：课题宽不宽泛**不看模块数**，看是否「**一个可证伪主 claim + 一个主指标族 + 一个自变量族**」；凡引入新自变量/新指标族/新 claim 即另开课题。按此尺：决策 1 = 0 新增（换壳）、2 = 0 新增（自变量取值域扩展）、3 = 各 +1（故建议 Kill）。**1+2 采纳后不宽泛；3 纳入则变两个课题。**
- **涂总拍板**：1 ✅ 采纳、2 ✅ 采纳（带硬边界）、3 ⏳ **待最终拍板**（我建议 Kill）。
- **已落地（长程模式自主执行）**：
  - `02` v1.1：§0 Constraints + Scope 新增④「不研究边界/A2A」、§3 框架约束、§4.2 整段换 Super-agent 锚点（含**三层映射** `Trigger→MemoryItem` / `Thread→GraphNode` / `Subscription·Correlation→GraphEdge` / `Ticket 所属 Worker→owner_agent` + 原型≠产品的可信度缓解）、§4.5 新增第 6 场景 `long_horizon`、§6.1①/§6.2 红线、§8 M1/M5、文末 v1.1 修订节。
  - `03` v1.1：架构图、包结构（`superagent_shell.py`/`event_loader.py`）、关键设计、接管段、复刻映射表新增一行、§6 harness、§9 T1.2 验收、§10 风险表、§11 起手路径、文末修订节；明确**接入方式 = 只读原型 SQLite 领域对象 + 记忆后端插槽，不跑 Docker/Node**（设计决策，T1.2 须实测验证）。
  - `04` C4/C6/D4 状态同步（1/2 已拍板落地、3 待拍板建议 Kill、新增聚焦度判据表）。
- **防宽泛硬边界**：2 只加 1 个场景、挂 H5/H3、**不新增假设 / 不新增指标族**、时间跨度写死；3 的 `owner_agent`/`privacy_flag` 降级为**给定前置条件**（§5.6 硬约束过滤），不作为被优化输出。
- **下一步（当时）**：按新锚点落地 `event_loader.py` 三层映射并单测 → 再谈 GT；3 等涂总最终拍板。

---

## 2026-11-05（续 2）· 涂总确认 Kill 3 + 长程模式自主推进（睡前授权）

- **涂总 00:48 确认**：决策 3 **Kill ✅ 定稿**（02/03 v1.1 修订节 + 04 C6 表格状态已同步）；"按照长程模式走吧，我睡觉了晚安" → 本轮自主连续推进、中间不请示、阶段收口。
- **T1.2 三层映射落地**：新增 `v2/src/harness/event_loader.py`（按官方 `001-domain` 领域概念，**不猜 SQLite schema**）+ `v2/scripts/test_t1_2_event_loader.py`（**5 项自测全过**：三层映射 / 幂等 / 多对多 + Correlation 不路由 / 决策 3 边界为前置条件 `hard_filter` / `long_horizon` 程序化 GT（跨月 90 天 + 陈旧·冲突·淘汰三类干扰））。**诚实**：本地检索原型 schema 被权限拒绝、未绕道；`from_sqlite()` = `NOT_IMPLEMENTED`，接真实库仍是 T1.2 未完成项；`importance` 为确定性代理。
- **★ μ × 干扰强度扫描（负结果及其转化）**：10 seeds × 5 μ × 4 lift。固定 μ **仅 14/20 为正 → D2 的 +0.0612 不稳健、是单点**；**μ=0 时增益恒为 0 → 增益完全由 `μ·src_score` 驱动，不是图结构本身**（旧工程 D-052/D-068「多源扩展 + 源偏置组合才产生交互效应」在新设定重验成立）。根因 = 固定 μ 是超参、干扰强度一变就失手 → 假设「μ 应由 query/场景自适应」= 可学习路由主轴。
- **v3 自适应 μ 验证**：只用**可观测的池内外分数差**（不含 GT、不含 lift 真值）→ **4/4 干扰档全为正**，每档不劣于固定 μ；lift=1.2 时固定 μ=0.3 转负 −0.0047，自适应仍 **+0.1273**。完整科研循环：负结果 → 根因 → 假设 → 验证 → 支持主轴。**诚实**：是手工可观测公式、**不是训练出的可学习模型**，只能算机制验证，不进 Results。
- **产物/文档**：04 新增 Part D5（扫描 + 机制解读）、D6（T1.2 落地与诚实边界）；03 §9 T1.2 状态标注「契约层已过、SQLite adapter 未实现」；exp 脚本加 `--sweep` 与自适应 μ 分支。
- **下一步**：① `from_sqlite()` 接真实原型库实测（T1.2 唯一未完成项）；② 把自适应 μ 接进 `scorer.py` 的 MLP/条件化分支，用真实 embedding + 新锚点 GT 重验；③ 之后才谈 GT 生成器与 M3。

---

## 2026-11-05（续 3）· M2/M3 实现后实测诊断（长程模式连续推进，阶段收口）

- **M2 完成并 commit b6de925**：四阶段模块 `graph/source_selector/scorer/budget/coordinator/feedback` + T2 自测全过（管道可跑 / 三跑逐位一致 / 隐私硬过滤 / 驱逐路径）；D5「自适应 μ」工程化进 `budget.py`。
- **M3 完成并 commit 85fbdb9**：`gt_generator.py`（程序化 GT + recall/MRR/nDCG/ceiling）+ `exp_e2e_scheduler.py`（full/rel/struct 对比，--real 接 DashScope）。
- **真实 DashScope 接入成功**：`embedding.py` 补 `.env` fallback（项目根 `.env` 读 key），真实调用 + 落盘缓存验证通过（**M1 核心承诺兑现**）。
- **★ M2/M3 实测（负结果，如实保留）**：
  - mock 下 struct MRR/nDCG 略优于 rel（0.33/0.36 vs 0.14/0.28），recall 持平 0.6。
  - **real 下 rel=1.0（合成场景太易，纯语义已满分），struct recall 0.4 < rel**（且比改 source_conf 前 0.6 更差）→ source_conf 偏置引入噪声。
- **根因链（见 `05_implementation_findings.md` E5）**：① 合成 query/relevant 文本同构→纯语义满分，无增量空间；② **λ=0 图拓扑零参与**（D-068 旧数据集结论，新场景须重标定）；③ time 禁用+冲突靠语义→缺非语义区分信号（long_horizon 难点恰在此）；④ source_conf 偏置实现 real 下负作用。
- **待拍板/待做（E6，方向性不代决）**：λ 重新标定扫描；构造"语义近似但归属错"难例（D5-v2 教训）；是否新增新鲜度/冲突感知机制（触碰 time 维红线）；修正 source_conf 偏置；selector node topic 补全摘要。
- **结论**：工程成功、未证实机制增量；问题大概率在**实验设置**（继承"指标不动先疑设置"纪律 D-036/040/043）。负结果保留不美化。
- **未 commit（本轮改动）**：embedding.py(.env fallback) / scorer.py(source_conf) / coordinator.py(source_conf top-k+max) / 新建 05_implementation_findings.md。下轮起手先 commit 这批 + 按 E6 修设置。
