# 03 · 实现规划（Memory Scheduler + Benchmark Harness）

> 状态：v1 起草（待涂总 review）
> 日期：2026-10-24
> 上游：`02_hypothesis_and_benchmark_design.md`（2026-11-06 已整合为 **v3.0**：拍板条款融入正文；机制=§5 数学形式化（子模贪心+λ内生+L0–L3分层）、benchmark=§4（双锚点）、假设=§3（主假设 H1'，主指标 C@B）。本文 v2.0 影响清单所述接口改造以 02 v3.0 §5 为准）
> 定位：把 02 的算法设计展开为**可编码的接口 + 包结构 + 复刻映射 + 任务分解 + 验收门禁**。本文只定接口与规格，不含逐行实现。
> 复刻纪律：**能复用的已验证机制从 `archive/2026-10-19_v2_snapshot/v2-archive/srtp_memory/`（原 `v2/archive/srtp_memory/`）复刻改造，不重写**；每阶段标注「复刻起点」。

---

## 1. 总体架构（共享池 + 调度器接管）

```
                        ┌──────────────────────────────────────────┐
   多 agent 工作流         │ dsh-superagent-prototype（真实壳：Router+Worker）│
   (Trigger/Thread/Ticket)→ │  ┌────────────────────────────────────┐  │
                        │  │ 记忆后端插槽 (Memory Backend Slot)   │  │  ← 接管点
                        │  │   由 MemoryScheduler 提供             │  │
                        │  └───────────────┬────────────────────┘  │
                        └──────────────────┼───────────────────────┘
                                           │ 查询驱动
                        ┌──────────────────▼───────────────────────┐
                        │        SharedMemoryPool（共享记忆池）      │
                        │  1 实体池 + N 视图（owner_agent 倒排）        │
                        └──────────────────┬───────────────────────┘
                                           │
              ┌────────────┬───────────────┼───────────────┬────────────┐
              ▼            ▼               ▼               ▼            ▼
          [1 选源]     [2 打分]        [3 配额]         [4 驱逐]     [反馈 bandit]
          SourceSelector HybridScorer  BudgetController  Evictor    FeedbackLoop
          (图入边+语义)  (α·LLM+β·MLP)  (位置/预算感知)  (可学习优先级)  (reward ±1)
```

**关键设计（框架可改落档，v1.1 修订）**：`dsh-superagent-prototype` 只提供**真实多智能体系统骨架与事件语义**（Router / Worker / Thread / Ticket / Subscription）；不评它的 agent 能力或 coding 质量。**记忆的存取/选源/打分/配额/驱逐全部由 MemoryScheduler 接管**。评测时所有基线走**同一个"记忆后端插槽"**，只替换插槽实现（我们的 Scheduler / Full-Context / RAG / LEGOMem…），保证公平对照。

---

## 2. v2/src 包结构（新课题）

```
v2/src/
  scheduler/            # 新核心：记忆调度中间件
    __init__.py
    models.py           # MemoryItem / QueryContext / ScheduleDecision / GraphNode/Edge
    shared_pool.py      # SharedMemoryPool（1 实体池 + N 视图）
    source_selector.py  # Stage A 选源
    scorer.py           # Stage B 混合权重打分
    budget.py           # Stage C 配额 BudgetController
    evictor.py          # Stage D 压力驱逐
    feedback.py         # bandit 在线更新
    coordinator.py      # MemoryScheduler 四阶段编排
    config.py           # 常量（α/β/λ/μ/seed/tier…）
  harness/              # benchmark 评测（真实壳 + 合成调度层）
    __init__.py
    superagent_shell.py # Super-agent 原型接管适配器（记忆后端插槽）
    event_loader.py     # Trigger/Thread/Ticket → 记忆条目的三层映射（GT 生命线）
    pool_builder.py     # 共享池构造（标注 owner/type/ts/importance/privacy/deps）
    gt_generator.py     # 程序化最优分配 GT + 抽样校验
    metrics.py          # recall@K/MRR/nDCG/budget_util/eviction_corr/token_cost
    baselines/          # 8 类基线（见 §7）
    runner.py           # 实验跑批（规避 runner 老坑，见 §8）
  infra/                # 复刻旧工程 infra
    embedding.py        # DashScope text-embedding-v4 + 落盘缓存
    vector_index.py     # faiss（仅全池粗召回；范围内精确余弦）
    rng.py              # fork_rng() 隔离 + 播种
```

---

## 3. 核心数据结构（models.py）

```python
@dataclass
class MemoryItem:
    mem_id: str
    content: str
    owner_agent: str                 # 源 = agent 稳定逻辑源（配额载体）
    type: str                        # observation | subtask_result | qa | fact
    timestamp: float
    importance: float
    privacy_flag: bool = False
    dependencies: list = field(default_factory=list)  # 依赖的 mem_id / 子任务
    embedding: object = None         # 真实 DashScope，落盘缓存

@dataclass
class QueryContext:
    query: str
    agent_role: str
    task_stage: str
    budget: int                      # 剩余 token 预算
    condition_emb: object = None     # 32 维条件向量（个性化）

@dataclass
class ScheduleDecision:
    selected_sources: list           # 入选源 agent id
    injected: list                   # [(mem_id, weight), ...]
    injection_order: list            # mem_id 有序，首尾放高置信（治 lost-in-middle）
    evicted: list                    # 预算超限被驱逐的 mem_id
    scores: dict                     # 审计：{mem_id: score}
    diagnostics: dict                # 审计：rel_var / 退化率 / λ / tier 等暴露值
```

> 诊断字段 `diagnostics` 为**强制**——继承 D-067 教训（退化阈值判据必须暴露到输出供审计）。

---

## 4. 四阶段接口 + 伪代码

### Stage A · 选源 SourceSelector（复刻起点：archive/graph/source_selector.py）
```python
class SourceSelector:
    def __init__(self, graph, emb, lam=0.0, semantic_topk=8, depth=1):
        # λ 默认 0.0（D-068 实测纯语义最优，作为起点非结论）
    def select(self, query_emb, node_id) -> list:
        # 候选池 = 图入边邻居(depth=1) ∪ 语义 top-N
        # src_score = lam*strength + (1-lam)*cos(topic_emb, query_emb)
        # 自身不作为源；返回排序后候选源 agent id
```

### Stage B · 打分 HybridScorer（复刻起点：archive/weights.py + condition.py）
```python
class HybridScorer:
    def __init__(self, llm_prior_fn, mlp, alpha=0.6, beta=0.4):
        # α/β 锁死不可学；MLP 蒸馏目标 = LLM 先验（MSE）
    def score(self, item, qctx) -> float:
        return self.alpha * llm_prior_fn(item, qctx) \
             + self.beta  * self.mlp(item, qctx.condition_emb)   # 可学习路由主轴
```

### Stage C · 配额 BudgetController（复刻起点：archive/graph/budget.py）
```python
class BudgetController:
    TIER_SPEC = {"full": {...}, "balanced": {...}, "fast": {"lambda": None}}  # fast 的 λ=None 不绑架（D-067）
    def allocate(self, scored_items, budget, position_aware=True) -> ScheduleDecision:
        # 软偏置 mu * src_score 全模式叠加；高置信源放首尾；硬配额只在 kept 阶段约束
        # 超预算部分移交 Evictor
```

### Stage D · 驱逐 Evictor（新建，文献空白点）
```python
class Evictor:
    def evict(self, items_over_budget, budget) -> tuple:
        # 可学习优先级；临界路径 agent / 高置信源进保留池
        # 退化阈值先标定（rel_var_threshold≈5e-4），判据暴露到 decision.diagnostics
```

### 编排 MemoryScheduler（coordinator.py）+ 硬约束过滤
```python
class MemoryScheduler:
    def schedule(self, qctx: QueryContext) -> ScheduleDecision:
        sources = self.source_selector.select(qctx.embed(query), node_id)
        cand    = self.pool.fetch(sources)
        cand    = self.hard_filter(cand, qctx)          # 硬约束（预算/隐私/冲突）先过滤，不打分
        scored  = [(m, self.scorer.score(m, qctx)) for m in cand]
        dec     = self.budget.allocate(scored, qctx.budget)   # 内部触发 evictor
        self.logger.log(dec)                            # diagnostics 强制落盘供审计
        return dec
    def feedback(self, decision, reward):               # bandit ±1，只调条件化维
        self.feedback_loop.update(decision, reward)
```

### Super-agent 原型接管（superagent_shell.py，v1.1 修订）
```python
class SchedulerMemoryAdapter:
    # 挂在 Worker Session 的上下文组装处，内部调用 scheduler.schedule(qctx)
    # 统一插槽：基线只需替换 adapter 实现，评测逻辑不变 → 公平对照
    # 上游 event_loader 先完成三层映射，adapter 只消费 MemoryItem/GraphNode/GraphEdge
```
**三层映射（GT 构造生命线）**：`Trigger → MemoryItem`、`Thread → GraphNode`、`Subscription / Correlation → GraphEdge`、`Ticket 所属 Worker → owner_agent`。**必须先落地映射再生成 GT**，否则「相关源集合」无从定义（继承"先验证因果链"纪律）。

---

## 5. 复刻映射表（archive → v2/src）

| archive 模块 | v2/src 目标 | 改造点 |
|---|---|---|
| `graph/source_selector.py` | `scheduler/source_selector.py` | λ 默认 0.0 起点；候选池加语义 top-N（D-069 开关） |
| `weights.py` + `condition.py` | `scheduler/scorer.py` | 保留 α=0.6/β=0.4 锁死 + 32 维 condition；MLP 接可学习路由主轴 |
| `graph/budget.py` | `scheduler/budget.py` | `fast.lambda=None` 不绑架；加位置感知注入（H2） |
| `graph/models.py` + `shared_pool.py` | `scheduler/models.py` + `shared_pool.py` | `owner_node` → `owner_agent`；N 视图改按 agent |
| `attention.py` | （不整体复刻） | time 维已证伪禁用；只保留 semantic/task 条件漂移 |
| `train/feedback_loop.py` | `scheduler/feedback.py` | reward ±1 bandit 一步更新，只调条件化维 |
| `graph/builder.py` | `harness/pool_builder.py` | 改为多 agent 共享池构造 |
| `coordinator.py` | `scheduler/coordinator.py` | 四阶段 pipeline + diagnostics 落盘 |
| `plugins/algorithms/*` | 按需复刻到 `scheduler/` | 作为算法插件的起点 |
| `vector_index.py` + embedding | `infra/` | DashScope 落盘缓存 + faiss；范围内精确余弦 |
| `dsh-superagent-prototype` 领域对象（v1.1 新增） | `harness/event_loader.py` → `scheduler/models.py` | Trigger→MemoryItem、Thread→GraphNode、Subscription/Correlation→GraphEdge、Ticket 所属 Worker→owner_agent |

---

## 6. Benchmark Harness（真实壳 + 合成调度评测层）

- **superagent_shell + event_loader**：读取 `dsh-superagent-prototype` 的 Trigger/Thread/Ticket 领域对象（其持久化在 SQLite），经三层映射生成共享记忆池；记忆后端插槽统一替换。**不跑其 Docker 环境、不评 coding 能力**。
- **pool_builder**：从任务 DAG 抽取候选记忆块，标注 `owner_agent/type/timestamp/importance/privacy_flag/dependencies`。
- **gt_generator**：程序化生成"最优分配" = 覆盖子任务全部依赖 ∩ 不超预算 ∩ 排除冲突/隐私项；随机抽 10–20% 人工校验一致率。
- **metrics**：
  - 主：`recall@K`(K≈|relevant|)、`MRR`、`nDCG`；报 `ceiling=min(1,K/|relevant|)`。
  - 辅：`budget_utilization`、`eviction_correctness`、`token_cost`(相对 Full-Context)、`position_gain`、端到端 `task_success_rate`(仅权衡参考)。
- **规模**：≥1000 调度决策实例，跨多任务/多 agent 配置（继承"单对话骗人，须全量大样本"）。

---

## 7. 基线梯度（8 类，harness/baselines/）

1. Full-Context（无调度，成本上界/质量天花板）
2. 单 agent 独立检索（无共享）
3. Static / Fair-Share（按角色固定配额）
4. 纯相似度 RAG（relevance-only）
5. LEGOMem 三变体（vanilla/dynamic/query-rewrite）——**必须复现**
6. RCR-Router（角色×阶段×预算）——**必须复现**
7. MEMCOLLAB（异构/跨模型共享，涉异构 agent 时）
8. 消融/负基线：Random / No-Memory / Recency-only / Importance-only

---

## 8. 复现与审计纪律（硬约束，继承 EXTRACTED_ASSETS）

1. **随机源**：全部显式播种 + `fork_rng()` 隔离（`DEFAULT_MLP_SEED=42`）；核心 2 组跑 `seed∈{42,7,2024}`，确认结论不依赖初始化。
2. **退化阈值**：先标定再上线，判据值暴露到 `decision.diagnostics`（`rel_var_threshold≈5e-4`，D-067）。
3. **单对话骗人**：任何结论须全量大样本重验（不只看 conv0/单任务）。
4. **评估口径**：`K≈|relevant|` + `--warmup` + 报 `ceiling`；多维硬约束用"过滤"不用"打分"。
5. **runner 老坑（必须规避）**：
   - 每次跑**覆盖** `data/metrics/graph_schedule.jsonl`；
   - `--out` **只取文件名**写到 `data/runs/`；
   - **每组跑完立刻 cp 留档**再跑下一组。
6. **环境**：解释器 `E:\dev-tools\envs\srtp-memory\Scripts\python.exe`（torch/faiss-cpu/pytest）。

---

## 9. 任务分解（M1–M2 详细，验收门禁）

### M1 · 框架改造（管道先通）
- **T1.1** `infra/`：embedding 落盘缓存 + faiss + `rng.fork_rng`。
  - 验收：缓存命中生效；`fork_rng` 下 n=20 两次**逐位一致**。
- **T1.2** `superagent_shell` 记忆后端插槽 + `event_loader` 三层映射。
  - 验收：Super-agent 原型在 Full-Context（空调度）下跑通 Trigger→Thread→Ticket 事件流，且三层映射可复现、无报错。
  - **状态（2026-11-05）**：`event_loader.py` **契约层已落地 + 5 项自测通过**（三层映射/幂等/多对多/边界前置条件/`long_horizon` 程序化 GT）；`from_sqlite()` 接真实原型库**未实现、未实测**（`diagnostics["sqlite_adapter"]="NOT_IMPLEMENTED"`），仍是 T1.2 未完成项。详见 `04` Part D6。
- **T1.3** `models` + `shared_pool`（1 实体池 + N 视图）。
  - 验收：`owner_agent` 倒排正确；池与视图一致性。

### M2 · 调度中间件（四阶段落地）
- **T2.1** `source_selector`（复刻 + λ=0 起点）。
  - 验收：D-068 扫描复现（λ=0 0.3968 > λ=0.3 0.3432 > λ=0.7 0.2206）。
- **T2.2** `scorer`（混合权重 + 条件化 MLP + 播种）。
  - 验收：α/β 锁死生效；MLP `seed=42`；`fork_rng` 隔离。
- **T2.3** `budget`（位置/预算感知）。
  - 验收：位置感知 vs 自然排序 recall 差（H2）；`mu` 叠加生效；`fast.lambda=None` 不绑架。
- **T2.4** `evictor`（压力驱逐）。
  - 验收：预算 30% 下 eviction vs random-drop 差（H3）；退化阈值标定+暴露。
- **T2.5** `coordinator` 四阶段编排 + `feedback` bandit。
  - 验收：pipeline 端到端跑通；reward ±1 一步更新只调条件化维；diagnostics 落盘。
- **T2.6** 复现冒烟：LoCoMo conv0 复现旧工作点（recall 0.4097 / 全量 0.3633）。

**M2 总门禁**：T2.6 复现旧工作点 + 种子三跑一致 → 才算 M2 过，否则先修复现再谈新机制。

---

## 10. 风险与回退

| 风险 | 缓解 |
|---|---|
| 接口与 archive 对不上 | 以机制为准逐步复刻，先跑通再对齐签名 |
| Super-agent 原型版本/API 变化、TS 与 Python 跨语言 | 只读其 SQLite 领域对象 + 隔离适配层，不依赖运行时 API；三层映射单独可测 |
| DashScope 限流 | 落盘缓存 + 重试 + 批量 |
| 复现不出旧工作点 | 停在 M2 门禁，排查种子/阈值/评估口径，不进入新机制 |
| 打分可学习性不成立 | H1 主假设可能被证伪 → 退回"图+多源配额"实证结论（旧工程已验），保底叙事 |

---

## 11. 下一步

- 按 §9 起手 **M1**（先 `infra` + 包骨架 → **Super-agent 原型接管 + 三层映射** → 共享池），每完成一个 T 立即更新 `HANDOFF.md` 并本地 commit。
- 每阶段跑通即验证对应验收项，不堆叠未验证代码。
- M3–M6（GT 生成器 / 基线复现 / 全量消融 / 可信度审计）在 M2 门禁通过后展开为 `04_experiments.md`。

---

## v1.1 修订（2026-11-05，涂总拍板执行）

> 覆盖前文冲突条款；前文保留作决策历史。依据：`02_hypothesis_and_benchmark_design.md` v1.1 修订 + `04_superagent_investigation.md` Part C。

- **锚点替换（决策 1 采纳）**：`OfficeBench + AgentScope` → **`dsh-superagent-prototype`**（MIT 真实多智能体系统骨架）。§1 架构图、§2 包结构（`agentscope_shell.py`/`officebench_loader.py` → `superagent_shell.py`/`event_loader.py`）、§4 接管段、§6 harness、§9 T1.2、§10 风险表、§11 起手路径的旧表述均以本节为准。**换壳不换核**：主 claim / 主指标族 / 自变量族 / H0–H5 / 8 类基线不变。
- **接入方式（工程事实）**：原型是 TypeScript/Node，我们 Python。方案 = **只读其 SQLite 持久化领域对象**（Trigger/Thread/Ticket/Subscription）+ 提供「记忆后端插槽」适配层，**不要求跑它的 Docker/Node 环境**。此方案为设计决策，T1.2 验收时须实测验证。
- **三层映射（GT 构造生命线）**：`Trigger → MemoryItem`、`Thread → GraphNode`、`Subscription/Correlation → GraphEdge`、`Ticket 所属 Worker → owner_agent`。`event_loader.py` 必须先落地并单测这层映射，再谈 GT。
- **第 6 场景 `long_horizon`（决策 2 采纳，带硬边界）**：`pool_builder.py` 增加跨月时间跨度 + 陈旧/冲突/淘汰三类干扰的构造分支；GT 仍由 `gt_generator.py` 程序化生成；**沿用现有 metrics，不新增指标族、不新增假设**（挂 H5/H3）；时间跨度写死上限。
- **3（上下文边界 / A2A）不纳入（2026-11-05 涂总确认 Kill ✅，定稿）**：`owner_agent`/`privacy_flag` 仅作**给定前置条件**，放在 §5.6 硬约束过滤里当前置输入，不是被优化输出；不新增越界率/泄露率指标族、不新增边界划分自变量。理由见 02 v1.1 修订（聚焦度判据：会 +1 自变量 / +1 指标族 / +1 claim）。
- **环境事实**：AgentScope 2.0.6 仍已装在 srtp-memory，可作补充对照，但**不再是主执行壳**。
- **可信度缓解**：原型是 research prototype、非产品 → 可信度靠「真实系统结构 + 程序化 GT + 完整基线」三支柱，不靠框架名气；论文 Scope 明确「评调度质量层，不评 coding 能力」。

---

# v2.0 影响清单（2026-11-06，依据 02 v2.0 课题重定位）

> 本节只列**接口/模块级改动点**，详细算法设计（子模论证、伪代码）在 02 §5 重写时展开。前文与 02 v2.0 冲突的条款以 02 v2.0 为准。

| 模块 | 改动 | 依据 |
|---|---|---|
| `scheduler/source_selector.py` | λ 从固定超参 → **内生量**（验证集学习 / 在线自适应）；候选池评分接入成本维度 | R5 超参内生化 |
| `scheduler/scorer.py` | α/β 锁死条款**重审**（旧基准结论不约束新课题，新考场重标定）；预留 time 判定依据模块入口 | R3 / R5 |
| `scheduler/coordinator.py` | 硬过滤阶段新增**冲突组裁决**（同主题异结论 → 新鲜优先硬规则，可开关）；source_conf 改造为**来源级成本闸门**（前置粗筛，不再作为加分项） | R3 / R1 |
| `scheduler/budget.py` | 新增成本计量探针：LLM 调用次数 / token、向量计算量、时延（wall-clock），随 decision.diagnostics 落盘 | R1 子指标体系 |
| `harness/metrics.py` | 新增主指标 **C@B**（多预算档）+ 干扰项混入率 + 冲突/新鲜度裁决正确率 + **Pareto 前沿输出**；recall/MRR/nDCG 降为辅助 | R1 |
| `harness/pool_builder.py` | 双考场语料接入：真实项目 corpus（232 条，Zenith+ThalX）与 Super-agent 事件流并存 | R4 |
| `harness/gt_generator.py` | GT 构造兼容真实语料（冲突组/新鲜度标注来自真实时间戳与真实回滚记录） | R4 |
| `config.py` | 参数三级标注：L0 架构常量 / L1 数据标定（`calibration.json`）/ L2 可学习；**清除一切旧基准遗留的绑架值** | R5 |

**顺序**：先 02 §5 数学形式化重写 → 再按上表逐模块改造 → 每改一个模块跑对应冒烟，不堆叠未验证代码。
