# 滚动交接文档（防失忆）

> **规则**：每轮在文件末尾追加一节，固定格式：
> 状态 → 决策 → 证据/产物 → 下一步 → 待涂总拍板。
> 配套：`.workbuddy/memory/YYYY-MM-DD.md` 每日日志。
> 涂总要求：重构阶段（尤其课题确定）**经常沟通**，不擅自大步推进。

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
