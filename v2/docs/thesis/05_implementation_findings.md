# 05 实现后实测诊断（M2/M3 科研循环笔记）

> 阶段：M2 四阶段调度器落地 + M3 GT 生成器 + 端到端对比之后。
> 目的：诚实地记录「实现跑通后，机制到底有没有增量」的实测结果，不美化负结果，先查根因。
> 证据等级：**全部机制演示级（合成数据 + 代理/真实 embedding）**，不进论文 Results。

---

## E1 M2 完成（代码事实）

- `src/scheduler/`：`graph.py`（图邻接+懒算 node emb）、`source_selector.py`（Stage A 选源）、
  `scorer.py`（Stage B 混合权重 + 源置信度偏置）、`budget.py`（Stage C 配额 + Stage D 驱逐 + 自适应 μ）、
  `coordinator.py`（四阶段编排 + 硬约束过滤 + diagnostics）、`feedback.py`（bandit 占位）。
- `src/infra/embedding.py`：补 `.env` fallback（真实 DashScope key 从项目根 `.env` 加载，已验证可用）。
- 自测 `scripts/test_t2.py`：管道可跑 + 三跑逐位一致 + 隐私硬过滤 + 驱逐路径，全过。

## E2 M3 完成（代码事实）

- `src/harness/gt_generator.py`：程序化 GT（episode 标注 + 图可达性 proxy）+ recall@K/MRR/nDCG/ceiling 评估。
- `experiments/exp_e2e_scheduler.py`：full / relevance-only（纯语义 RAG）/ structured（四阶段）三策略对比，
  支持 `--real` 接真实 DashScope、-seed 可控。

## E3 真实 DashScope 接入成功（VERIFIED）

- `.env` 有 `DASHSCOPE_API_KEY`；`embedding.py` 加 fallback 后真实调用成功，落盘缓存命中正常。
- 这是 M1 核心承诺（真实 embedding + 落盘缓存）的工程兑现。

## E4 实测结果（核心，如实记录）

| 设置 | full | rel(纯语义RAG) | struct(四阶段) |
|---|---|---|---|
| mock（确定性） | 1.0 / 1.0 / 1.0 | 0.4 / 0.14 / 0.28 | **0.6 / 0.33 / 0.36** |
| real（DashScope，seed 小） | 1.0 / 1.0 / 1.0 | **1.0 / 0.50 / 0.72** | 0.4 / 0.50 / 0.35 |

- mock 下 struct 的 MRR/nDCG 略优于 rel（排序改进），recall 持平。
- **real 下 struct recall 反而低于 rel（0.4 < 1.0）**，且比改 source_conf 前（0.6）更差。

## E5 根因链（为什么调度器没显出增量）

1. **合成场景太易（real 下 rel 已满分）**：long_horizon 的 query 文本与 relevant 项高度同构
   （"relevant fact X for the current query"），真实 text-embedding-v4 下余弦极高 → 纯语义 RAG 直接满分。
   干扰项（stale/conflict/low）文本与 query 差异明显，纯语义自然排除。**没有留给调度器的增量空间**。
2. **λ=0 让图拓扑零参与**：`src_score = λ·strength + (1-λ)·cos`，λ 默认 0.0（D-068 在 LoCoMo 的结论「纯语义最优」）。
   但 D-068 是**旧数据集特定结论**；在新场景若图结构能区分源归属，λ=0 反而丢掉了图信息，选源阶段与 RAG 无异。
3. **缺乏非语义区分信号**：time 维已证伪禁用、conflict 留给语义——当前调度器**没有"陈旧/冲突"的可利用信号**。
   而 long_horizon 的难点本来就是"跨月陈旧/冲突"，恰好落在我们禁用的维度上。
4. **source_conf 偏置实现引入噪声**：top-k + max 余弦偏置在真实语义近似场景下，把"最大余弦高但属干扰源"的项
   提上来，挤掉相关项 → recall 反降。说明当前偏置的权重/方向需重新设计（不应无脑加分）。

## E6 下一步（待拍板 / 待做，不擅自代决方向）

1. **重新标定 λ**：在 long_horizon 场景扫 λ ∈ {0, 0.3, 0.7}（D-068 是旧数据集结论，新场景须重验；λ 扫描本身是合法实验）。
2. **构造难例**：按 D5-v2 教训，造"语义近似但归属/冲突错"的干扰项，让纯语义 RAG 也会错，调度器的非语义信号才有用武之地。
3. **时间/冲突机制（方向性决策，待涂总拍板）**：long_horizon 的难点在陈旧/冲突，而当前禁用 time 维、冲突靠语义。
   是否新增"新鲜度/冲突感知"作为**可学习特征**（非旧工程的粗糙 time 维）？触碰红线，须涂总定。
4. **修正 source_conf 偏置**：当前实现 real 下负作用，需重新设计（降权 / 仅对 top-1 源 / 与 item 语义分联合门控）。
5. **selector 选源质量**：node topic 过短（"topic-i"），真实 embedding 下与 query 余弦都低 → 选源信号弱；
   真实场景 node 应带内容摘要（事件_loader 构造时补全）。

## E7 诚实结论

- **M2/M3 工程成功**：四阶段调度器真实跑通、真实 embedding 接入、GT 程序化、端到端可复现。
- **但未证实机制增量**：当前合成场景太易 + λ=0 丢图信息 + 缺非语义信号，调度器在真实设置下**不优于纯语义 RAG**。
- 这是**预期的科研常态**（D-036/D-040/D-043 三次验证过"指标不动先疑实验设置"）：问题大概率在实验设置，不在算法。
- 下一步按 E6 修正设置后重验；负结果如实保留，不删除不美化。

> 与 D5 实验的关系：D5 验证的是「若已知相关源（oracle scope），加源偏置能提升」的**上限**；
> 真实调度器要"自己"判断相关源，当前 selector（λ=0 纯语义）判断力不足 → 偏置用错地方。
> 这恰是"可学习路由主轴"应解决的——MLP 应学会预测"哪个源/哪项记忆对当前 query 关键"，而非靠语义余弦。

## E8 链路实测：图死 + source_conf 负作用（2026-11-05 深夜）

> 动机：涂总要求解释 freshness/conflict 后，实测发现 e2e 调度器长期"图不参与"。
> 方法：按 D-063 纪律"报功能通不通先实测链路"，逐层读 `coordinator.py` / `shared_pool.py` / `budget.py` / `source_selector.py`。

### E8.1 根因 A：e2e 的图是死的（E6#5 部分修复）
- `make_long_horizon_episode` 构造的 `qctx` **从没设 `node_id`**，而 `SourceSelector.select` 只有拿到 `node_id` 才走「图入边邻居」分支。
- 后果：`src_score = λ·strength + (1-λ)·cos` 里 strength 恒为 0 → **λ 怎么调都无效**（图拓扑零参与），我们核心创新（图跨 agent 共享调度）在 e2e 从未被跑过。
- 修复：① threads 给真实 topic（"topic-i" 在真实 embedding 下余弦趋同，选源信号全丢）；② `qctx.node_id="thr:T0"`；③ 给 T0 加 T1–T4 的入边（references 0.5），使图选源真正参与。
- 实测：图分支激活，但 **λ 扫描 {0,0.3,0.7} 仍逐位相同** → 见 E8.2。

### E8.2 根因 B：场景太小，图选源冗余（E6#1 暂失意义）
- `SEMANTIC_TOPK=8` 在只有 6 个 topic 的小图里**已覆盖全部节点** → 图选源没带来任何新候选源。
- 故 λ 改变 agent 排序，但 `pool.fetch(sources)` 取的候选池不变 → recall 不变。λ 重标定须等 E6#2 难例（场景够大/够难）才有意义。

### E8.3 根因 C：source_conf 负作用（E6#4 已修）
- `coordinator.py:66` 把「某源里**最相关记忆**的最大余弦」广播给该源**所有**记忆（含陈旧/冲突/低质干扰项）。
- 后果：与 REL0 同属 worker-0 的干扰项被一并抬高 → 把 REL1/2/3 挤出 top-K → **struct recall 0.4 < RAG 1.0**。正是 E5#4。
- 修复（`scorer.py`）：源置信度只放大「自身也相关」的项（乘子 `max(prior,0)`），不再全局广播。
- 实测（real，1 seed）：struct recall **0.4 → 0.6**，mrr 0.5 持平，ndcg 0.345→0.515。仍低于 RAG 1.0。

### E8.4 诚实结论
- 当前 struct 0.6 < RAG 1.0 的根因是 **E5#1（合成场景太易）**：纯语义余弦已最优，没有给"非语义信号"留增量空间。
- 因此：① E6#2 难例（让 RAG 也会错）是让调度器显增量的**前提**；② E6#3 新鲜度/冲突机制是**唯一**能在 stale/conflict 场景打败 RAG 的杠杆——因为它落在禁用的 time 维度上，须涂总拍板。
- 已修（非方向性）：E6#5（图接线+真实 node topic）、E6#4（source_conf 乘子修正）。
- 待涂总拍板/设计：E6#2（难例构造，scene 设计有取舍）、E6#3（触碰 time 红线做新鲜度/冲突机制）。
- 证据等级：机制演示级（合成 + 真实 embedding），**不进论文 Results**。

## E6 状态表（2026-11-05 更新）
| 项 | 状态 | 说明 |
|---|---|---|
| E6#1 λ 重标定 | ⏸ 暂失意义 | 场景太小，图选源冗余；待 E6#2 难例后重扫 |
| E6#2 构造难例 | ⏳ 待设计 | 须让纯语义 RAG 也错，调度器非语义信号才有用武之地；scene 设计有取舍，待涂总确认方向 |
| E6#3 新鲜度/冲突机制 | ✅ **已批准（假设检验式）** | 涂总 2026-11-05 19:xx 拍板：新课题大胆摒弃旧 LoCoMo 的 time 红线结论，time 不再禁区、当待重验假设；在 long_horizon stale/conflict 难例下测增量。形式（可学习特征 vs 冲突时硬规则新鲜优先）待 E6#2 难例后定 |
| E6#4 source_conf 修正 | ✅ 已修 | 乘子门控，struct recall 0.4→0.6 |
| E6#5 selector node 补全 | ✅ 部分已修 | 接线 node_id + 真实 topic + 入边；selector 仍需在真实场景带内容摘要 |
