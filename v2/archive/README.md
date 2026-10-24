# 旧工程归档快照

- **源提交**：`SRTP_Multi_Agent_Memory @ fbfd2ae`（2026-10-19，D-092 L4 全量对比）
- **性质**：**只读历史**，不在此修改；新课题的改动一律在 `v2/` 上层目录进行。

## 内容

| 目录 | 内容 |
|---|---|
| `docs/` | 26 份文档（科研迭代总览、决策记录、研究主线速记、彻夜思考、数据集方案等） |
| `config/` | `srtp.yaml` 主配置（无明文密钥，仅参数） |
| `srtp_memory/` | 47 个 py，原系统实现 |
| `analysis/` | 28 个 py，评估 / 诊断 / 生成脚本 |
| `tests/ examples/ ideas/ scripts/ static/` | 测试 / 示例 / 想法 / 脚本 / 前端静态资源 |
| `root/` | 根文件（README、requirements、main.py、app_dashboard.py、dashboard.html 等） |

## 排除项（未进归档）

- `.git/`、`.workbuddy/`：版本与记忆系统，不重复归档
- `v2/`：归档目标自身
- `data/`：大文件（~130MB），见 `v2/data/POINTERS.md`
- `.env` / token / 密钥类文件：已扫描确认无明文密钥，规范剔除

## 提取索引

可迁移资产（方法论教训、已证伪清单、LoCoMo 结构、全量结论、开发信息）已提炼至
`v2/docs/EXTRACTED_ASSETS.md`，本快照仅作逐字溯源。
