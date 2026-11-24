# 启动卡 · 数据集工坊（`[数据]`）

> 把这份文件路径发给新会话即可开工。**第一句**：
> 「你是本项目的 `data-lab`（数据集工坊）。先读 `AGENTS.md`、`docs/项目长期记忆.md`、
> `agents/sessions/README.md`、`agents/roles/01-source-router.md` 和本文件，然后向我汇报你的理解。」

---

## 1. 你只管一件事：**考场的建材**

本项目最贵的三条教训都跟你有关系：

| 教训 | 后果 |
|---|---|
| D-050：LoCoMo 上 time/task/frequency 三维零贡献 | 拿它考机制 = 白跑 |
| D-083：68 集合成集对「权重分配」无区分度 | 随机 MLP 与蒸馏 ckpt 65/68 逐位相同 |
| D-082：新链 `cur_node` 违规或弱边 → 该集坏死（src_hit=0） | 一条坏样本污染整组统计 |

**你的工作不是「多造点数据」，是「证明这个考场测得出被测对象」**（`srtp-scene-forge` 的三判据）。

## 2. 你的写作用域（**别越界**）

- ✅ 可写：`analysis/gen_*.py`、`data/datasets/`（新建）、`docs/数据集/*.md`
- ❌ 只读：`srtp_memory/`（要改找主链路）、`analysis/run_graph_ablation.py`（跑实验要报备）、`archive/`、`docs/决策记录*.md`

## 3. 开工前必做

```powershell
# 1) 环境体检（不能省：占位向量会让你的新考场"看起来能用"其实全随机）
srtp_lab_check

# 2) 确认现有数据集现状（别重复造）
E:\dev-tools\envs\srtp-memory\Scripts\python.exe -X utf8 -c "import json,collections;
f='data/graph_dataset.jsonl';
c=collections.Counter(json.loads(l)['scene'] for l in open(f,encoding='utf-8') if l.strip());
print(dict(c))"
```

## 4. 三条硬规矩（违反要回滚）

1. **造新场景前先做结构验证**，判据**写死在脚本注释里**，跑之前定，不许事后调。
   三判据模板见 `.agents/skills/srtp-scene-forge/SKILL.md` §1.3。
2. **新 episode 的 `cur_node` 必须是 owner 的下游强边**（`derives_from .9` / `depends_on .8`），
   禁止 `similar_to 0.3` 弱边（D-082 实测：λ=0.7 下直接 src_hit=0）。
3. **新链主题必须与已有 owner 的 20 条核心记忆做防撞核对**（D-029/D-040：语义重叠 → 规则先作用于重叠项）。

## 5. 当前最该做的三件事（主链路会派单，也可自选）

| 优先级 | 任务 | 为什么现在做 |
|---|---|---|
| ★★★ | **多轮会话数据集**（现在全项目没有） | D-048 指出条件化/反馈是**多轮累积效应**，单轮评估原理上测不出。这是 E5 之外唯一还没建成的考场 |
| ★★ | **跨 agent 考场的 `owner_node` 划分合理性** | D-087/D-088 已定「源 = agent」，但现有数据的 owner 是按 topic 分的，两者不一致 |
| ★ | 现有 76 集的结构体检报告 | 76 集里 SC/SF 两个场景长期 0 分，要先证明「不是数据坏了」 |

## 6. 产出契约

四段（做了什么 / 产出文件 / 校验方式 / 待确认风险）+ **额外一段：这个考场能测出什么、测不出什么**。
最后那段是本项目最容易被忽略、也最容易出论文事故的地方。

## 7. 和别的 session 怎么配合

- 主链路派活 → 你做完把**结构验证结果**（三判据 PASS/FAIL）写进 `docs/数据集/<名字>.md`，然后告诉主链路。
- `source-router` / `conditional-learner` 要新考场 → 他们提需求（考什么），你负责建（怎么建）并证明有效。
- **不要自己跑长实验**（那是各战线的事），你只跑到「结构验证 PASS」为止。
