---
name: srtp-experiment
description: 在本 SRTP 项目里跑任何实验（消融 / 诊断 / 蒸馏 / 显著性检验）前必读。给出正确启动方式、留档纪律、崩盘判别锚点与常见假故障识别，避免「跑了但结果作废」。当任务是启动 runner、复现某组数字、批量跑消融或排查指标异常时加载。
---

# SRTP 实验执行规程

## 0. 开跑前必查（三条，缺一条就别跑）

1. **cwd 是项目根**（`E:\Projects\SRTP_Multi_Agent_Memory\.agents\worktrees\dsh-16791af5-3a76`），不是 `archive/`、不是 `v2/archive`。
   - 在归档目录跑 → 读不到根 `.env` → embedding **静默降级为哈希占位向量** → 检索变随机 → 全场景崩盘。
   - **判别锚点**：日志里必须出现 `real embedding`；若 `embed_calls_miss=0` 但缓存目录为空，就是占位向量在作怪。
2. **解释器**：`E:\dev-tools\envs\srtp-memory\Scripts\python.exe`（不是全局 python）。
3. **根 `.env` 存在且可读**（两个键：`DASHSCOPE_API_KEY`、`DEEPSEEK_API_KEY`）。缺 key 时先失败，不要靠降级跑。

## 1. 标准跑法

```powershell
$PY = "E:\dev-tools\envs\srtp-memory\Scripts\python.exe"

# 消融（合成集）
& $PY -m analysis.run_graph_ablation --dataset data/graph_dataset.jsonl `
      --real --warmup --tier fast --injection-cap 3 `
      --groups graph_g4_sem8_lam07_mu10 --out <组名>.json

# 消融（LoCoMo 主集）
& $PY -m analysis.run_graph_ablation --dataset data/locomo_conv0.jsonl `
      --real --warmup --tier fast --injection-cap 3 --groups <...> --out <...>.json

# 冒烟（限样本）
... --n 20

# 诊断单条 episode
& $PY -m analysis.diag_graph_episode graph_g4 48

# 结构验证（S-W 权重敏感考场）
& $PY analysis/diag_sw_weights.py

# 显著性
& $PY analysis/stat_significance.py --help

# 离线蒸馏
& $PY -m analysis.pretrain_mlp --train data/distill_diverse.jsonl --test data/locomo_conv1.jsonl `
      --n-train 96 --n-test 50 --epochs 120 --out data/mlp_ckpt/<名字>.pt

# 单测
& $PY -m pytest tests/ -q
```

`v2/experiments/` 下的 E5 / e7v3 脚本**从 `v2/` 目录启动**：

```powershell
Set-Location v2
& $PY experiments/exp_e5_phase.py
& $PY experiments/exp_e7_long.py
```

## 2. 留档纪律（最容易犯的错）

- **runner 每次都覆盖 `data/metrics/graph_schedule.jsonl`**。每组跑完，**立刻**：
  ```powershell
  Copy-Item data/metrics/graph_schedule.jsonl data/metrics/<有意义的名字>.jsonl -Force
  ```
  名字带决策编号与关键参数，例如 `d084_mu10ckpt_76ep.jsonl`。
- `--out` 只取**文件名**，写到 `data/runs/`，不是任意路径。
- 显著性检验**必须在留档文件上做**，不要在 `graph_schedule.jsonl` 上做。

## 3. 长任务的正确姿势

- 用**受管后台任务**（`run_in_background: true`），不要 `nohup &`：
  `nohup` 起的进程会被沙箱回收，随后的 `curl` 得到 **502 是沙箱代理返回，不是应用故障**。
- stdout 重定向到 `logs/*.log`；**不要把长任务直接接 grep 管道**（块缓冲会造成「20 分钟无输出」的假象）。
- 收尾必须**校验产物**：行数、关键字段、`real embedding` 锚点。中断会留下「看着跑了其实没结果」的空文件。

## 4. 实验期间的红线

- **不许改被 import 的源码**。后台实验跑着的时候改 `srtp_memory/`，后续新进程会读到改动过的代码，结果作废（D-069 两组 FAIL 就是这么来的）。
- 要改就先等跑完，或用独立 worktree / 独立配置目录。

## 5. 崩盘速查表

| 现象 | 最可能原因 | 排查 |
|---|---|---|
| 全场景指标暴跌（fact 0.13 / MRR 0.000） | 占位向量（在归档目录跑 / 无 key） | 日志找 `real embedding`；查 `data/embed_cache/` 是否为空 |
| 两组结果逐位完全相同 | 配置没生效（插件一次性装配）/ 考场无区分度 | 查 `config/ablation/*.yaml` 是否真被读到；查是否已知无区分度考场（D-083） |
| 同一配置两次跑不同 | 有随机源未播种 | 查新增代码是否 `manual_seed` + `fork_rng()`（D-066） |
| `--tier fast` 下 λ 配置无效 | `TIER_SPEC["fast"]["lambda"]` 绑架（历史 bug，已改 `None`） | 确认代码是修后版本 |
| 语义源扩展零增益 | `strength=0` 被高 λ 压制 / `rel_var_threshold` 过高 | D-067/D-068 |
| 服务 curl 502 | 用了 `nohup &`，进程被回收 | 改受管后台任务 |

## 6. 报数字的口径（缺一不可）

数据集名 + episode 数 · K（现 3）· 种子 · `--tier` 档位 · commit hash · 留档文件名。
