# SRTP 实验台账（srtp-lab）

> 一个只属于本项目的 Host 插件：把「跑实验前后最容易做错的两件事」变成工具调用。

## 它解决什么问题

本项目有两个反复踩、代价明确的坑：

| 坑 | 后果 | 依据 |
|---|---|---|
| `analysis/run_graph_ablation.py` **每次运行都覆盖** `data/metrics/graph_schedule.jsonl` | 忘记 copy 就丢一整组结果，事后无法做显著性检验 | 交接手册 §5 |
| 在 `archive/` 或缺 `.env` 的目录跑 runner | embedding **静默降级为哈希占位向量** → 检索变随机 → 全场景指标崩盘，而日志看着像"跑成功了" | D-082 实测 fact 0.129 / SA MRR 0.000 |

## 两个工具

### `srtp_lab_check`

开跑前体检，返回 `verdict` ∈ `ready | degraded | wrong-root`：

- 根目录判定：`srtp_memory/`、`analysis/`、`config/`、`tests/` 是否都在；
- `.env` 是否存在，且 `DASHSCOPE_API_KEY` / `DEEPSEEK_API_KEY` **是否有非空值**（只报布尔，不回显值）；
- `data/embed_cache/` 的文件数与占用（空 = 每次现算，不可复现）；
- `data/metrics/` 已归档份数、活文件是否还在（在 = 下次会覆盖，记得归档）。

### `srtp_lab_archive`

把活文件归档成 `data/metrics/<name>.jsonl`，并写同名的 `<name>.meta.json`：

```json
{
  "schema": "srtp-lab-archive/1.0",
  "archivedName": "d084_mu10ckpt_76ep",
  "archivedAt": "...",
  "sha256": "...",
  "bytes": 60312,
  "lines": 76,
  "group": "graph_g4_sem8_lam07_mu10_ckpt",
  "episodes": 76,
  "scenes": { "fact": 35, "SA_time": 16, "SB_task": 12, "SW_tug": 8, "SC_chain": 3, "SF_skew": 2 },
  "mean": { "recall_kept": 0.62, "mrr": 0.77, "ndcg_at_k": 0.71, "source_hit_rate": 0.82 },
  "rowsWithEmbeddingMiss": 0,
  "warnings": []
}
```

- 默认**不覆盖**同名留档（防手滑），确实要覆盖时显式传 `overwrite: true`。
- `rowsWithEmbeddingMiss > 0` 会给出警告：这批可能用了占位向量，引用前先确认日志里有 `real embedding`。

## 配置

```yaml
- id: srtp-lab
  name: '@local/dsh-plugin-srtp-lab'
  config:
    defaultRoot: 'E:\Projects\SRTP_Multi_Agent_Memory\.agents\worktrees\dsh-16791af5-3a76'
    metricsDir: 'data/metrics'
    embedCacheDir: 'data/embed_cache'
```

省略 `root` 参数时按 `defaultRoot` → 当前工作目录的顺序解析。

## 限制

- **只读体检 + 复制归档**，不跑实验、不改 metrics 内容、不删任何文件。
- 不解析 `config/*.yaml` 的语义（参数口径仍以配置文件的注释为准）。
- `mean` 是对该文件所有 episode 的简单算术平均，**不是**分层/加权指标；写论文请用 `analysis/stat_significance.py` 的口径。
- 不做 git 操作（留档只写 `.meta.json`，提交仍由 agent 用 `git add -A` 完成）。

## 安装

在 DSH 里由 `plugin_manager` 以本地目录安装：`target` = 本目录绝对路径。装完在 **Plugins** 页确认 `srtp-lab` 行已激活；新会话才带新工具。
