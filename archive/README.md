# 归档区（archive/）

> **唯一职责**：存放**历史版本**与**历史材料**，只读，不参与当前研究链路。
> 建立于 2026-11-24（DSH 工作区接手）。整理原则：**只移不删**，全部保留，可随时追溯。

## 铁律

1. **archive/ 下不跑任何实验、不改任何文件**。要跑从项目根启动（`analysis/` + `data/` + `srtp_memory/` + 根 `.env`）。
   在归档目录跑 runner 读不到 `.env` → embedding 静默降级哈希占位向量 → 全场景指标崩盘（D-082 实测）。
2. 归档里**没有** `.env`、`data/`、`logs/`；它们只在项目根（`data/`、`logs/`、`.cache/` 通过目录联接指向主目录，见 `docs/工作区整理方案_20261124.md`）。
3. 新增归档一律新建**带日期的子目录**，不改动既有归档内容。

## 目录索引

| 目录 | 是什么 | 什么时候产生的 | 备注 |
|---|---|---|---|
| `2026-10-19_v2_snapshot/v2-archive/` | 2026-10-19 的**全工程只读快照**（旧 `v2/archive/`）：docs 26 份、srtp_memory 47 py、analysis 28 py、config、tests、static、root | 2026-10-19 冻结于 `fbfd2ae` | 逐字溯源用；其 `README.md` 有内容清单 |
| `2026-08-18_docs/_archive_20260818/` | 早期四份被替代的方案文档（AgentScope 基座落地、AgentScope 使用说明、记忆模块算法解析与调度重构、监控与实验数据采集） | 2026-08-18 | 已被现行主工程文档取代 |
| `2026-09-22_incident/_archive_incident/` | 2026-09-22 `.git` 丢失事故的 reflog 取证材料 | 2026-09-22 | 事故恢复已结案；应急流程见 `docs/事件报告与恢复指南.md` |
| `2026-11-24_workbuddy_memory/` | WorkBuddy 时代的项目记忆（`memory/*.md` 逐日留痕 + 两份被文档取代的交付物） | 2026-11-24 迁移 | **已提炼的长期铁律不在这里**——见 `docs/项目长期记忆.md` |

## 与当前链路的关系

```
现行正本（活）                         归档（死）
docs/项目总览.md                       archive/2026-10-19_v2_snapshot/
docs/项目长期记忆.md                   archive/2026-11-24_workbuddy_memory/
docs/决策记录_v2优化.md（D-001~D-090）  archive/2026-08-18_docs/
docs/交接手册_20261124.md
v2/docs/thesis/（论文设计正本）
v2/experiments/（E5/e7v3 实脚本）
```

> 论文设计文档正本（`v2/docs/thesis/02~07` + `run_manifest.json`）与 E5/e7v3 实脚本（`v2/experiments/`）**不是归档**，仍在活跃链路，不要移进来。

## 旧路径 → 新路径对照（2026-11-24 迁移）

历史文档里出现的旧路径，按此表换算，不要按旧路径找：

| 旧路径（历史文档中） | 现路径 |
|---|---|
| `v2/archive/` | `archive/2026-10-19_v2_snapshot/v2-archive/` |
| `v2/archive/docs/` | `archive/2026-10-19_v2_snapshot/v2-archive/docs/` |
| `v2/archive/srtp_memory/` | `archive/2026-10-19_v2_snapshot/v2-archive/srtp_memory/` |
| `docs/_archive_20260818/` | `archive/2026-08-18_docs/_archive_20260818/` |
| `docs/_archive_incident/` | `archive/2026-09-22_incident/_archive_incident/` |
| `.workbuddy/memory/` | `archive/2026-11-24_workbuddy_memory/`（长期铁律已提炼至 `docs/项目长期记忆.md`） |

> 迁移只做**移动**（`git mv`，历史全保留），内容一字未改。
