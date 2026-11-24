# 决策记录 · W-011（LoCoMo multi_hop 口径修正 + 事故级数据问题）

> **定位**：`source-router` 只读诊断（2026-11-24）推翻了两个长期被当事实沿用的数字口径，并把 multi_hop 的归因从「算法问题」改判为「**口径 + 可达性 + GT 三个工程问题**」。
> 编号 `W-011`（工程/方法论类）。
> **结论先行**：`0.1607` 与 `0.4097` **来自两个不同配置，历史上被并列引用**；μ=2.0 下 multi_hop 实际是 **0.0893**，且该场景只有 28 个 episode、两配置**仅 3 个 episode 不同**、bootstrap CI 触零。

---

## 1. 被推翻的三个假设

| 假设 | 裁决 | 证据 |
|---|---|---|
| 「multi_hop 的锅在**仓划分不适配**（relevant 不跨仓）」 | ❌ **证伪** | conv0 **64.3%**（18/28）、10 conv **78.3%**（213/272）、**原始 GT 96.3%** 的 multi_hop episode 的 relevant **真的跨 ≥2 个源**；对照 single_hop 只有 0.2% |
| 「0.4097 与 multi_hop 0.1607 是同一配置的两个读数」 | ❌ **证伪** | `d069`（μ=0.2）overall 0.3839 / mh 0.1607；`d074`（μ=2.0）overall 0.4097 / mh **0.0893** |
| 「`d074_oracle.jsonl` 是 oracle 跑」 | ❌ **证伪（谎标）** | 155 行逐字段与 `d074_graph_g4_sem8_lam0_mu20.jsonl` 相同，**仅 latency 字段不同**；group 字段也是 `graph_g4_sem8_lam0_mu20`；`data/runs/d074_oracle.json` 里只有这一个组，没有 `graph_g4_oracle` |

**真实的 oracle 留档**是 `data/runs/locomo_oracle.json`：`graph_g4_oracle` recall **0.9029** / src_hit 0.9974，
但**没有 `by_scene`** → 「multi_hop 的 oracle 上界」在现有留档里**查不到**（不能拿 overall 冒充）。

## 2. 场景级数字为什么撑不起结论

lead 独立复算（`B=10000`，seed=42，按 `episode_id` 配对，n=28）：

```
μ=0.2 mean = 0.1607    μ=2.0 mean = 0.0893    Δ = +0.0714
两配置**只有 3 个 episode 不同**：
  lc0_0011  0.5 → 0.0
  lc0_0023  1.0 → 0.0
  lc0_0071  0.5 → 0.0
bootstrap 95% CI = [0.0000, 0.1607]    p = 0.0814
```

**CI 下界正好压在 0 上**，p>0.05。也就是说：**「multi_hop 差」这个判断只由 3 条 episode 撑着**，
把它写成场景级结论（更别说写进论文）不成立。

> 这不是说 multi_hop 没问题，而是说：**现有留档不足以支撑场景级归因**。
> 要谈这个场景，必须先补 `analysis/diag_locomo_mh_attribution.py`（见 §5）。

## 3. 损失到底在哪（离线对照，不改任何文件）

同一份 embedding 缓存（`text-embedding-v4`），不下发任何 API 调用：

| 策略 | multi_hop recall@3 | 说明 |
|---|---|---|
| **全池纯语义**（184 条事实直接检索，无图无选源） | **0.2571**（conv0）/ 0.3049（10 conv） | **比管线还高** |
| **oracle 源 + 纯语义排序** | **0.6452**（conv0） | 选源的上界 |
| 管线实际 | 0.1607（μ=0.2）/ 0.0893（μ=2.0） | `d069` / `d074` |
| ceiling（GT 上限） | 0.9768 | 天花板不是问题 |

**读法**：`纯语义 0.257 > 管线 0.161` → 现在这套「图邻域 ∪ 语义池 8 → 只留 3 源 → 候选 20 条」
**把本来可达的相关记忆主动排除在外了**。损失不是排序造成的，是**可达范围被裁剪**造成的。

按 `cand_hit_rate` 反推的分解（conv0，K=3）：

| 环节 | 损失 | 占 ceiling |
|---|---|---|
| 取源 / 进候选池 | **0.574** | 59% |
| 收编 / 排序 | 0.242 | 25% |
| 实际 recall | 0.1607 | 16% |

## 4. GT 定义确实有伤（方向与直觉相反：**偏松**）

`analysis/locomo_adapter.py` 用 `dia2mem.setdefault(dia_id, mid)` 映射 evidence，
而 LoCoMo 有大量 `dia_id` **不在 observation 里**：

| scene | 证据未映射率 | 跨源率（原始 → 映射后） | 整丢一个源 |
|---|---|---|---|
| multi_hop（conv0） | **27.0%** | 84.4% → **56.2%** | **16/32 QA** |
| multi_hop（10 conv） | 18.7% | 96.3% → 78.3% | — |
| single_hop | 35.2% | 0% → 0% | — |

conv0 另有 **4 个 multi_hop QA 因映射后 relevant 为空被整条丢弃**。
→ GT **不是太严，是太松**：它低估了「必须跨仓」的比例，同时也削弱了分子分母。

## 5. 要补的诊断（未做，需拍板）

`analysis/diag_locomo_mh_attribution.py`（本次**没有创建**）：

```
输入: --dataset data/locomo_conv0.jsonl --raw data/datasets/locomo10.json
      --runs d069,d074mu20 --cache data/embed_cache/DashScopeEmbedding.jsonl
四档 recall@K 并列（唯一变量是 GT 与候选池）：
  r_actual      = 复用 archive 行的 recall_kept
  r_gtraw       = 用原始 dia_id GT 重算（隔离 GT 丢条）
  r_poolbound   = min(K, round(cand_hit*|rel|))/|rel|（隔离排序）
  r_oraclesem   = oracle 源 + 纯语义（选源上界）
  r_fullsemoool = 全池纯语义（无选源上界）
判据: Δ(r_oraclesem − r_actual) > 3×Δ(r_poolbound − r_actual) → 归因选源
输出: data/runs/diag_mh_attribution.json
```

## 6. 本轮已做的修正（文档层，代码未动）

| 文件 | 改了什么 |
|---|---|
| `AGENTS.md` §1 | 战况段改为**分配置表格**，标注 28 episode / 3 ep 差异 / CI 触零 |
| `docs/项目总览.md` §2 §3.1 §7.2 §9 | 同上；§7.2 重写为「先修口径」并列出 W-011 四条发现 |
| `docs/交接手册_20261124.md` | §0 / §4.1 加 W-011 补注；§7.2 改为「先修口径 + GT 修法」 |
| `docs/决策记录_v2优化.md` | 「阶段性最优配置」段加 W-011 补注 |

## 7. 待办（按优先级）

1. **先修数据事故**：把 `data/metrics/d074_oracle.jsonl` 重命名或加 `.INVALID` 标记，
   并在 `data/metrics/README.md`（若无则新建）记录「这不是 oracle 跑」。
2. **跑 §5 的诊断脚本**（只读，约 1 分钟，不调 API），拿到 conv0 / 10-conv 的选源 vs 收编定量拆分。
3. **GT 修法实验**：映射失败时回退到「同 session 内语义最近事实」而非丢弃，
   用**同一批 episode** 重算 —— 预期 mh 的 |rel| 从 1.93 回到 2.31、跨源率从 64% 回到 84%。
4. **不要回退合成考场**：跨源率 64%/78% 说明 LoCoMo multi_hop 是**合格的多源考场**，
   问题在可达性与口径，不在考场本身。

## 8. 待 `evaluator` 复核的点

- ① 0.4097 与 0.1607 混报是否已进论文正文或 `run_manifest`；
- ② `d074_oracle.jsonl` 谎标是否被别的会话/文档引用过；
- ③ §3 的离线 recall 用真实缓存重算，但**未复现图邻域**，数值只能当**上界参考**，不能当管线结果。
