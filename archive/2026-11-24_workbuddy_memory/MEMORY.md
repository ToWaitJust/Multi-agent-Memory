# 项目长期记忆 (SRTP_Multi_Agent_Memory)
> 课题：基于注意力引导和 LLMs 可学习权重的多智能体记忆共享调度方法研究（SRTP，福州大学）
> 2026-10-15 重写（去重压缩）。只留**决策结论与硬坑点**；全过程见 `docs/决策记录_v2优化.md`
> （D-028~D-083）、`docs/科研迭代过程总览.md`（五阶段时间线）。
> **近期大捷**：E5 阶段考场 332 格 learned−static +0.0214 p=0.0085 显著反超（07 文档 §8.7）；
> e7v3 缺口驱动展开 16000 档 +0.015 p<0.001（§7.4）；D-083 合成考场对权重分配无区分度（65/68 逐位同）。
> **★ 交接入口（2026-11-24）**：`docs/交接手册_20261124.md` —— 结果总账 + 环境配置 + 铁律 + 复现命令，接手先读这一份。

## 0. 铁律与应急
- **活跃实验链路＝项目根**（analysis/ + data/ + srtp_memory/ + 根 .env）；`v2/archive/` 只是 10-24 归档副本。
  在 archive 下跑 → 读不到 .env → **embedding 静默降级占位向量 → 全场景崩盘**（D-082 实测）。
  跑前必查日志 `real embedding|offline`；合成集正确跑法见 `scripts/run_d081.sh`（cd 项目根 + --real --warmup --injection-cap 3）。
- **严禁在项目目录内用 `rm` / `Remove-Item -Recurse`**（2026-09-22 事故：`.git` 丢失、15 个未推送提交不可恢复；根因未定位）。删东西一律移到项目外。抢救 `E:\_SRTP_rescue_20260922\`。
- 新增文件必须 `git add -A`（`commit -am` 不含未跟踪）；**本地 commit 即可，不再推送 github**（2026-10-24 涂总定：以后不用一直推）。

## 1. 核心机制（定稿常量）
- 创新点＝**跨智能体记忆共享调度**（图上的跨节点选源），不是多智能体辩论。
- 四维注意力 time/semantic/frequency/task，`DEFAULT_WEIGHTS={time:.25, semantic:.35, frequency:.15, task:.25}`。
- 混合权重 `w = α·LLM先验 + β·MLP`，**α=0.6 β=0.4 锁死不可学**；MLP 蒸馏目标＝LLM 先验（MSE）。
- 个性化＝**条件化**（一份 MLP 拼 condition_emb 32 维），**仅 semantic/task 随条件漂移**。
- 反馈 reward ±1，bandit 一步更新，只调条件化维。embedding＝DashScope text-embedding-v4 + 落盘缓存。
- **术语定稿（D-057）**：主节点 / 下游节点 / 共享的记忆（来自 N 个源）/ 节点私有记忆。
  **禁用"主副线"**（一对一共享遗留）；**记忆标签（profile/tech_stack…）已废弃**，真实维度是 `owner_node`。
- **★ 一切随机源必须显式播种 + `torch.random.fork_rng()` 隔离**（D-066，见 §3）。

## 2. 图架构（`srtp_memory/graph/`，`graph.enabled` 默认 false 可回退）
- 节点＝**topic 会话**（非记忆条目，论文须写明）；边 typed 且参与计算：derives_from .9 / depends_on .8 / references .5 / similar_to .3。
- **边强度静态**：只在「建边/反馈/summary」三时机变，**绝不 per-query 重算**。
- Stage A 选源：`src_score = λ·strength + (1−λ)·cos(emb(topic),emb(q))`，λ 默认 0.7；沿**入边**、depth=1、自身不作为源。
- **D-052 语义源扩展**：候选源池 = 图邻域 ∪ 语义 top-N（`graph.semantic_source_topk`，默认 0=关）。
  **⚠️ 语义源 strength=0 → 高 λ 下永远排不进 top-k（D-068 实测 g4 ≡ sem5 ≡ sem10 逐位相同）**。
  D-069 加 `semantic_strength_fill=relevance`（用内容证据填补，与 λ 解耦）与
  `use_graph_neighbors`（关图邻域做决定性对照）两个开关，默认保持旧行为。
- 配额四模式；**软偏置 μ·src_score 全模式叠加**；硬配额只在 **kept 阶段**约束。强制 DAG。
- 存储：**1 实体池 + N 视图**（`owner_node` + `NodeIndex` 倒排）；范围内用**精确余弦**召回，
  **不能用全池 faiss**（静默丢范围内条目）。
- `BudgetController` 三档 full/balanced/fast；默认 **fast**（LLM 先验 ~1.5s 只换 1.42pt）。

## 3. 实验与评估（现行）
- **评估设置固定**：K=3 ≈ |relevant|；**主指标 MRR/nDCG**（recall 辅助）；必须 `--warmup`；报 `ceiling`。
- **主数据集 LoCoMo conv0**（D-049）：155 episodes，真实 embedding。合成集（50 ep）只作机制演示。
- **优先级铁律（D-051 oracle 实测）**：oracle 选源 recall 0.9029 vs 实际 0.2303 →
  选源可提升 **0.6726**，排序天花板仅 **0.0377**。**任何"优化排序"都必须排在"修选源可达性"之后**。
- **D-050 决定性发现**：**G4 ≡ 纯语义逐位相同** → LoCoMo 上 time/task/frequency **三维零贡献**
  （task≡1.0、frequency≡0、time 与相关性正交）。→ G2→G4 的增益**全部来自图与多源配额**，归因干净。
  修法 `attention.adaptive_time`（`λ_eff=2.0/span_hours`）；`attention.normalized` 已废弃。
- **D-052 主张精确化**：不要写笼统"多对多>一对一"，改写为
  「**跨会话/跨时间的共享调度才产生价值**」（multi_hop 2.9×、temporal +17pt，single_hop 反而不如单源）。
- **D-066 实验不可复现真凶**：`_ConditionedMLP` 建 `nn.Linear` **未播种**，吃 torch 全局 RNG
  → 跨进程权重不同 → top-K 翻转。修法：`DEFAULT_MLP_SEED=42` + `fork_rng()` 隔离。n=20 三次逐位一致。
  **⚠️ 连带：此前所有含 β 项的实验数值全部作废，必须在新基线重跑。**
- **D-067 两个"配了没生效"**：① `rel_var_threshold=0.02` 而实测 rel_var 量级 2.7e-4~5.9e-3
  → **退化率 100%**，语义项从未参与；改 **5e-4**（退化率 ~12%），并暴露 `rel_var`/`rel_var_threshold` 供审计。
  ② `TIER_SPEC["fast"]["lambda"]=1.0` **硬编码绑架** → 此前所有 `--tier fast` 实验 λ 配置全无效；改 `None`。
- **D-068 λ×语义池扫描（K=3，155 ep）**：λ 越小越好 —— λ=0 **0.3968** > λ=0.3 **0.3432** > λ=0.7 **0.2206**。
  λ=0.7 下语义扩展**完全无效**（被 strength=0 压制）。最优 = `sem5+λ=0`（recall 0.3968 / MRR 0.3323 / src_hit 0.6529）。
  分场景：single_hop 0.4565、temporal 0.5429 大涨，**multi_hop 仅 0.1607（提升最小，仍是弱点）**。
- **已证伪勿重试**：禁用 time 维（D-034）｜`source_topk_full_cover`（D-028）｜`f_interact`（D-037）｜
  `attention.normalized`（噪声放大 28 倍）｜**常量维门控**（回收权重给了无效的 time，反而更差）｜加宽 edge_topk（D-052 实测近乎均匀分布）。
- **E3/E4**：机制级通过（D-047 修两个真 bug）；**场景级端到端无差异**（D-048）——
  条件化/反馈是**多轮累积效应**，单轮评估原理上测不出 → 需**多轮会话评估器**（下一步首要）。
- **runner 两个坑**：每次跑**覆盖** `data/metrics/graph_schedule.jsonl`；`--out` **只取文件名**
  写到 `data/runs/`。显著性检验必须**每组跑完立刻 cp 留档**（`scripts/run_d069.sh` 是模板）。

## 4. 方法论（踩过的坑，勿重犯）
1. **指标不动 → 先怀疑实验设置，再怀疑算法**（D-036/D-040/D-043 三次验证）。
2. **"指标变好"先验证因果链**（D-036 靠"边强度全趋近 1.0"识破假象）。
3. **第一性原则**：逻辑通顺的正确模式在错误条件下体现不出价值 → **修环境和条件，不是放弃模式**
   （D-066 正是靠它坚持"确定性链路必可复现"才挖出未播种 MLP）。
4. **退化/降级类保护阈值必须先用数据标定**，且**判据值要暴露到输出里**供审计（D-067）。
5. **报"功能坏了"先实测证明链路通不通**，再找让它"看起来坏了"的缺陷（D-063/D-064）。
6. 评估必须**约束真实（K≈|relevant|）+ 指标对口**；ground truth 过松造天花板假象。
7. **多维硬约束用"过滤"不用"打分"**（加权融合稀释语义序）。
8. 探针/体检脚本写演示数据**必须自己还原**；`TaskOutput(block=true)` 长等会切断后台任务。
9. **bash 里别用 `GROUPS` 作变量名**（内置数组，展开成组 ID）—— `scripts/run_d069.sh` 踩过。

## 5. 环境与命令
- 解释器：`E:\dev-tools\envs\srtp-memory\Scripts\python.exe`（torch / faiss-cpu / pytest）。
- 消融：`python -m analysis.run_graph_ablation --dataset data/locomo_conv0.jsonl --real --warmup --tier fast --injection-cap 3 --groups ...`（`--n` 限样本数冒烟）。
- 诊断：`diag_graph_episode` / `diag_episode_twice` / `repro_check` / `calibrate_rel_var` / `stat_significance`（配对 bootstrap B=10000，`--scenes` 分层）。
- 演示：`BIND_HOST=127.0.0.1 python app_dashboard.py`（8787；`/` 控制台 `/canvas` 画布 `/graph` 图拓扑）。
- `git config --global --add safe.directory '*'`；**分支名不能用斜杠**（本机 git 2.55 静默失败）。

## 6. GitHub / 部署
- ~~public 仓库 `github.com/ToWaitJust/Multi-agent-Memory`~~（2026-10-24 起**不再推送**，本地 git 即可；以下代理/push 流程仅作历史参考）
  直连 443 必超时，用 `git -c http.proxy=... -c https.proxy=... push <token-url> main`。
- 代理端口瞬态（优先 `http://127.0.0.1:64238`，备选 `socks5h://127.0.0.1:3067`，**必须 socks5h**）；
  推送前逐个 `curl -x <proxy> -m 6` 探测。`scripts/push_retry.sh` 可后台自动重试。
- 令牌：ctypes 调 `CredReadW` 读 Windows 凭据管理器（gho_ 开头）。
- 服务器：腾讯云 150.158.26.158 `/opt/srtp-demo`，systemd `srtp-demo.service`，
  `ssh -i E:/DevKeys/.ssh/workbuddy_deploy_club root@...`；公网端口不通＝**腾讯云安全组**。

## 7. 前端 / 可视化（详见决策文档 D-053~D-065，此处只留高频坑）
- **虚线与箭头不能共存**（D-056）：`arrow-scale` 缩线终点，dash 仍按原长铺 → 末段错开。
  核心边＝实线+箭头；`similar_to`/降级＝虚线无箭头；"流动"用**宽度呼吸**而非 `line-dash-offset`。
- **CSS 变量两条铁律**（D-058b）：① **同名自引用 `--bg: var(--bg)` = guaranteed-invalid**（全部使用处失效、读出空串）；
  ② 改令牌前先 `grep -n ":root{"` —— 曾有两处第二段硬编码 `:root` 整体覆盖令牌。
- 主题排查：看 `getComputedStyle(...).getPropertyValue('--bg')` **是否空串**，空串＝定义被覆盖。
- `data-contrast="high"` 是**独立于 data-theme 的第三维**（4 态）；验证用 `scripts/check_contrast.py`。
- 色板：主色靛蓝 `#6b74f0` + 电光青 `#22d3ee`，默认暗色；改默认主题须同时改 `theme.js:resolve()` + 三页 `<head>`。
- Cytoscape：无 `fromArray`；选择器不认祖先 DOM 属性；断言配色用 `renderedStyle` 不用 `style`。
- SVG 拖拽坐标**必须钳制在 viewBox 内**（负坐标=消失且拖不回）；Playwright `bounding_box()` 可能返回视口外坐标。

## 8. API 依赖真相（D-059/D-060，别再误判为故障）
- `DEEPSEEK_API_KEY` 在 `.env`（已 gitignore）；**模型名只有 `deepseek-flash` / `deepseek-v4-pro`**。
- **★ 关思考参数两后端不兼容**：DashScope `extra_body={"thinking_enable":bool}`；
  DeepSeek `{"thinking":{"type":"disabled"}}`。传错**不报错直接忽略** → reasoning 吃光 max_tokens → content 空串。
- `model.deepseek` 无 key 时自动降级 qwen-plus（`app_dashboard.py:169`）。
- jieba / sklearn / reme **全项目零 import**；`agentscope` 缺失唯一后果＝`agent_mode="headless"`。
- **`create_sub` / `chat` 是 SSE 端点**：按 `data: {...}\n\n` 逐帧读；`from_round` 要 **`round_id` 字符串（"R11"）不是序号**。
- `scripts/health_check.py` 会写脏 `data/demo/canvas_history.json`，跑完须清理并**重启服务**。
- **服务启动铁律**：`nohup &` 会被回收 → curl 立刻 **502（沙箱代理返回，非应用故障）**；只能用受管后台任务。
