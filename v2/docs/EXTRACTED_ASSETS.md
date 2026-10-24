# 从旧工程提取的可迁移资产（v2 基建归档）

> 提取时间：2026-10-24。来源：`SRTP_Multi_Agent_Memory @ fbfd2ae`（D-092，2026-10-19）。
> 旧工程处于「课题重构阵痛期」。**以下为与具体实现解耦、可迁移到新课题的硬资产**；
> 逐字溯源见 `archive/`。

---

## 1. 方法论硬教训（最宝贵，必须带到新课题）

1. **评估口径三原则**：`K≈|relevant|` 约束真实召回 + 排序器用 MRR/nDCG + 报 `ceiling=min(1, K/|relevant|)`。此前"指标不动"大半是评估设置错了，不是算法错了。
2. **"指标不动先怀疑实验设置，再怀疑算法"**（多次验证的教训）。
3. **单对话会骗人**：conv0 单跑 +4.5pt(p=0.087) 边缘不显著，全量 10 对话 +3.7pt(p<0.0001) 显著 → **结论必须在全量数据重验**。
4. **退化 / 降级阈值必须先标定再上线**，且判据值要暴露到输出供审计（曾因 `rel_var_threshold=0.02` 占位值导致退化率 100%，正确机制完全失效）。
5. **所有随机源显式播种 + `fork_rng()` 隔离**（MLP 未播种曾导致确定性链路两次跑结果不同，n=20 三次逐位一致才是真复现）。
6. **第一性原则**：正确机制在正确条件下生效，而非放弃模式（曾靠它坚持"确定性链路必可复现"才挖出未播种 MLP）。
7. **多维硬约束用"过滤"不用"打分"**（加权融合稀释语义序）。

## 2. 已证伪清单（别再重试）

禁用：time 维 / `source_topk_full_cover` / `f_interact` / `attention.normalized`（噪声放大）/ 常量维门控（回收权重给无效维反而更差）/ 加宽 `edge_topk`（近乎均匀）/ **λ>0（Jaccard 边有害）** / 时序边 / 实体共现边 / LLM 判定依赖边 / 记忆级 relevance 作为全局默认 / 增大 `source_topk`（稀释名额）。

## 3. 数据集与实验结构（LoCoMo 适配）

- **LoCoMo**（ACL 2024, Snap Research）：10 对话 / 272 session / 2541 事实 / 1986 QA；**memory 级 ground truth** 由 `qa.evidence.dia_id` join `observation.dia_id` 得到，**零人工标注**（多数记忆研究做不到）。
- **结构同构**：`session_k → topic 节点`、`observation → 记忆`、`dia_id → owner_node`、`qa.evidence → relevant`。
- **分配 ≠ 调度（论文红线）**：分配=按身份/应用类型静态路由；调度=查询驱动动态选源+打分+配额。课题名「LLMs 可学习权重的记忆共享调度」即此定义。
- **源的定义（需在新课题重对齐）**：旧工程内部有两处矛盾——`研究主线速记 §11` 说源=agent 记忆集合（稳定，配额落 agent）；`彻夜思考 L0` 说源=查询驱动的可跨 agent 记忆簇。**新课题须先统一这一基本定义。**

## 4. 已验证的核心结论（需在新课题重验，不默认成立）

- **多源候选扩展 + 源置信度倾斜名额（μ）的组合存在交互效应**，单独任一项都无增益；全量（n=1650）recall +3.69pt / MRR +2.39pt / nDCG +2.67pt，p<0.0001；`source_hit` +18.63pt（效应量 d=0.508，远大于 recall 的 0.114）。
- 工作点：`λ=0 + 语义池 8 + source_topk=3 + quota_mu=2.0`（conv0 recall 0.4097 / 全量 0.3633）。
- **oracle 上界（conv0）recall 0.8185 / MRR 0.7527** → 选源可达性是主要天花板，排序天花板仅 0.0377；任何"优化排序"必须排在"修选源可达性"之后。
- **四维在 LoCoMo 上零贡献**（task≡1.0、frequency≡0、time 与相关性正交）；G2→G4 增益全部来自图与多源配额。

## 5. 关键开发信息

- **解释器**：`E:\dev-tools\envs\srtp-memory\Scripts\python.exe`（torch / faiss-cpu / pytest）。
- **检索 / LLM**：DashScope `text-embedding-v4`（1024d，落盘缓存）+ DeepSeek；`DEEPSEEK_API_KEY` 在 `.env`（已 gitignore，归档剔除）。
- **数据集路径**：`data/locomo_conv0~9.jsonl`（~130MB，见 `v2/data/POINTERS.md`）、`data/graph_dataset(_agent).jsonl`。
- **评估 / 诊断脚本**：`analysis/run_graph_ablation.py`、`stat_significance.py`（配对 bootstrap B=10000，`--scenes` 分层）、`compute_metrics.py`、`calibrate_rel_var.py`、`repro_check.py`。
- **git 铁律**：直连 443 超时，走代理（`scripts/push_retry.sh`）；分支名禁用斜杠。
- **可视化 / 前端坑**（仅当新课题做 demo 时参考，见 `archive/static` 与 `docs/优化方案_*`）：虚线与箭头不能共存；CSS `--bg: var(--bg)` 自引用=失效；Cytoscape 无 `fromArray`。

## 6. 待解子问题（旧工程遗留，新课题重新评估）

1. **对外 claim 边界**：课题名=跨 agent，但 LoCoMo=人机对话（owner_node=dia_id=会话），叙事错配；要么限缩 claim 到「跨会话/跨时间聚合」，要么把合成 agent 集升级为公开 benchmark 坐实跨 agent。
2. **打分因子是否替换**：原四维 time 反向、task≈随机；是否换 novelty/feedback 等新因子做多方案测试选最优。
3. **源粒度统一**：见 §3 末，agent 稳定 vs 查询驱动簇的两处矛盾。
4. **多轮会话评估器**：条件化 / 反馈是多轮累积效应，单轮评估原理上测不出。
5. **"可学习权重"真正可学**：MLP 需显式 `fit()` 蒸馏 LLM 先验后再测增量；优先场景粒度自适应（temporal 用 topic 级、single_hop 用记忆级）。
6. **种子敏感性**：`mlp_seed` 未接到配置，须 seed=42/7/2024 各跑核心 2 组确认结论不依赖初始化（写论文前必做）。

## 7. 一句话给新课题的提醒

> 旧工程的**最大遗产不是某套权重或某个模块，而是这套"先验证因果链、再下结论、绝不靠猜"的实验纪律**，以及一份已被反复证伪的路线清单——它们能让新课题少走大量弯路。
