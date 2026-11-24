"""调度层配置模型（§4.1）。

对应 config/srtp.yaml。所有可调参数集中于此，缺失字段用默认值。
V2.1：无 store_impl —— 双池（常驻池/共享池）为内核具体类，不做存储后端插件化。
"""
from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class GraphConfig(BaseModel):
    """Topic 图配置（优化方案 §7.3）。`enabled=False` 时全链路行为与改造前一致。"""

    enabled: bool = False             # ★ 默认关，保证既有 5 组消融不受影响
    source_mode: str = "auto"         # auto（邻域扩散）| manual（用户勾选源节点）
    depth: int = 1                    # 邻域扩散深度（P1 封顶）
    source_topk: int = 3              # 最多取几个源
    #: ~~D-028~~ **已撤销**：邻域源数 ≤ 此值时不做 top-k 裁剪。
    #: 撤销原因（F1 实测）：① 对 G3/G4 零收益 —— n_paper 被裁掉的 n_deploy(0.3 弱边) 里
    #:   根本没有相关记忆；② **破坏实验对照** —— source_topk=1 的 G2（主下游节点等价物）
    #:   被绕过而取了全部 4 个源，"单源"语义失效，S-C 的 G2 vs G3 对比不再成立。
    #: 保留字段并默认 0（关闭），仅为将来在**大图**（源数 >8）场景重新评估留口子。
    source_topk_full_cover: int = 0
    quota_mode: str = "soft_bias"     # none | uniform | strength | soft_bias
    quota_tau: float = 0.5            # softmax 温度
    quota_lambda: float = 0.7         # 静态 strength vs 动态 relevance 的融合系数（固定超参）
    quota_mu: float = 0.2             # 软偏置系数
    min_quota: int = 1                # 保底配额，防源被饿死
    edge_topk: int = 4                # 建边候选 top-k（边密度第二道阀）
    edge_types: list[str] = Field(
        default_factory=lambda: ["derives_from", "depends_on", "references", "similar_to"])
    strength_min: float = 0.0         # 邻域展开的边强度下限
    summary_refresh_n: int = 20       # summary 重算触发：新增记忆数
    # ★ D-067 标定（analysis/calibrate_rel_var.py，LoCoMo conv0 60 条实测）：
    #   源相关度（余弦）方差的实际量级是 2.7e-4 ~ 5.9e-3，而原阈值 0.02 →
    #   **退化率 100%**：所有样本都被判为"区分度不足"→ λ 强制置 1.0（纯静态）
    #   → 语义扩展补进来的候选（strength=0，只靠 relevance）永远排不进 top-k，
    #     D-052 的 sem5 增益被整个吃掉（g4 ≡ g4_sem5）。
    #   取 p10 分位 5e-4：退化率降到 ~12%，保留"真无区分度时才退化"的保护。
    rel_var_threshold: float = 5e-4
    #: D-051：语义源扩展 —— 图邻域之外，再按 cos(emb(topic), emb(q)) 补进 N 个候选源。
    #: 默认 0（关闭，行为与改动前完全一致，保证既有消融结论可复现）。
    #: 背景：LoCoMo 实测入边邻居恒为 3（建边 top-3 所致）→ source_topk=3 等于全选
    #:   → src_score 从未参与选择（src_hit 恒 0.2744）；oracle 选源 recall 0.9029 vs 实际 0.2303。
    #:   实测上界：语义 top-3 覆盖 67.7%、top-5 覆盖 80.6%（Jaccard 建边 top-3 仅 32.3%）。
    #: 注意：语义近邻的 strength 视为 0，只靠 relevance 竞争，不篡改图边强度语义。
    semantic_source_topk: int = 0
    #: D-069：是否把"图邻域（入边上游）"纳入候选源池。默认 True。
    #: 置 False → 候选源池**只剩语义近邻**，用于做「图结构是否有独立贡献」的决定性对照。
    #: 这是回答"λ=0 时图还有没有用"的唯一干净实验（λ=0 下 src_score 纯 relevance，
    #: 若此时关掉图邻域指标不变，则说明图结构在 LoCoMo 上对选源零贡献）。
    use_graph_neighbors: bool = True
    #: D-070：源 relevance 的计算粒度。
    #:   "topic"（默认，D-052 原行为）→ cos(emb(topic_node), emb(q))，只看会话摘要语义；
    #:   "memory_max" → max over m∈node 的 cos(emb(m), emb(q))，直接问"这节点下有没有相关记忆"；
    #:   "memory_top3" → 该节点下 top-3 记忆余弦的均值（抑制单条偶然高分，略微偏好记忆多的节点）。
    #: 动机：选源错了后面全错（候选只在选中源内召回）。topic 级 emb 是**摘要语义**，
    #:   与"哪条记忆真正命中"差一层；oracle 选源 recall 0.9029 vs 纯语义实际 ~0.40，
    #:   这 0.5 的缺口里，相当部分可能是 topic 级表征的分辨率不足造成的可修复损失。
    source_relevance: str = "topic"
    #: D-069：语义近邻缺 strength 时的填补方式。
    #:   "zero"（默认，D-052 原行为）→ src_score = λ·0 + (1-λ)·rel，λ 大时被图邻域源压制；
    #:   "relevance" → src_score = λ·rel + (1-λ)·rel = rel，与 λ 无关，语义源公平竞争。
    #: 语义依据是：没有结构证据的源，其"结构分"应当用**内容证据**填补，而不是判 0 分
    #: —— 判 0 等于凭空引入一个"无结构=无价值"的强先验，这是个未被检验的假设。
    semantic_strength_fill: str = "zero"
    # ---- D-036（F2）：多因素边强度权重 ----
    # strength = clamp01(bias + Σ wᵢ·fᵢ)。默认只给 f_topic 权重 → **退化为现状**（向后兼容）；
    # 给 f_interact 权重即启用"行为证据"（记忆被下游调度真实引用过多少次）。
    # 「内容相似度会说谎，行为不会」——这是 S-C 攻坚的落点（见 D-035）。
    edge_strength_weights: dict = Field(default_factory=lambda: {"topic": 1.0})
    edge_strength_bias: float = 0.1
    #: D-037：typed 基线 与 多因素调制 的融合比。
    #: α=0 -> 纯 typed（等价现状）；α=1 -> 纯多因素（行为证据能完全翻盘）；
    #: α=0.5 -> 半调制（实测 interact 的贡献被 similar_to 的 0.3 基线稀释掉）。
    edge_strength_alpha: float = 0.5
    graph_dir_template: str = "data/graph/{user}"   # 图持久化目录
    auto_link: bool = True            # 建节点时自动粗识别建边
    fallback_all: bool = True         # 邻域内无候选时退回全池（冷启动保护）


class BudgetConfig(BaseModel):
    """成本 / 效果 / 速度三角均衡（优化方案 §5）。"""

    # 默认 fast：实测 LLM 先验用 ~1.5s 只换 1.42pt 效果，性价比极低（见实验报告 §7）
    default_tier: str = "fast"        # full | balanced | fast
    adaptive: bool = False            # 实验/消融必须 false（锁定档位，保可复现）
    latency_budget_ms: float = 900.0  # NFR-1 是 1000，留 100ms 余量
    window: int = 20                  # 分位延迟统计窗口
    llm_prior_cache: int = 512        # LLM 先验 LRU 缓存容量
    llm_calls_per_schedule: int = 1   # 每次调度的 LLM 调用预算（0 = 纯静态）
    min_candidates_for_prior: int = 5  # 候选太少时跳过 LLM 先验（门控 few_cand）
    # 单变量扫描旋钮：设置后覆盖档位自带的同名参数，用于 B 系列做单变量归因
    force_candidate: int | None = None   # 强制候选集规模（None = 用档位默认）
    force_lambda: float | None = None    # 强制 Stage A 的 λ（None = 用档位默认）


class SchedulingConfig(BaseModel):
    """调度层全部可调参数（对应 config/srtp.yaml）。"""

    # ---- 动作选择 / 双池 ----
    threshold: float = 0.6            # 动作选择初始阈值（FR-5）
    max_shared: int = 10              # 共享池上限（FR-6）

    # ---- 混合权重（FR-4）----
    alpha: float = 0.6                # LLM 先验权重占比
    beta: float = 0.4                 # 可学习权重占比
    #: 路线 A（2026-11-24）：**没有真实 LLM 先验时怎么融合**。
    #: `constant`（默认，历史行为）= 用常量 DEFAULT_WEIGHTS 当先验，
    #:   `w = α·常量 + β·学生` —— 六成权重是个不动的常数，会把学生的比值拉回 1.4，
    #:   实测把 S-W 探针上的幅度比从 0.72 压到 0.28（D-084 的"幅度被钳"）。
    #: `learnable` = 没有真实先验时**不做常量融合**，直接用可学习输出（β=1）。
    #: 默认保持 `constant` 以免改写历史实验口径；要用新语义请在消融 YAML 里显式写。
    weight_fusion_when_prior_absent: str = "constant"   # constant | learnable
    top_k: int = 5                    # 共享池注入上限保护（FR-2）
    # ---- D-034：禁用的注意力维度 ----
    # 动机：`time = exp(-0.01·t_h)` 是**绝对年龄**，会系统性偏袒"产生较晚的模块"的记忆。
    # 实测（S-C 链式依赖 sc_01）：n_demo（模块索引 10）的 time 分 0.80，
    # 而 n_config（索引 0）只有 0.43 → n_config 的相关记忆被整体压低 0.2+ 的 final，
    # 排不进 kept。既然**版本消歧已由级联过滤（基于时间戳的硬规则）保证**，
    # time 就不该再参与打分 —— 与"多维约束用过滤、不用打分"的总体设计哲学一致。
    attention_disabled_dims: list[str] = Field(default_factory=list)

    # D-084 跨 agent 本体：是否强制执行**访问边界**（调度时剔除当前 agent 无权读的记忆）。
    # 默认 False → 旧数据集（记忆无 access 字段 / 全 public）行为逐位不变。
    # 开启后：private 仅 owner agent 可读、restricted 仅白名单 agent 可读；
    # 越界记忆在打分前即被剔除，不会进入候选与注入集。
    enforce_access_boundary: bool = False
    cascade_task_filter: bool = True      # 口径隔离（异 task_tag 出局）
    cascade_version_filter: bool = True   # 版本消歧（同事实旧版本出局）
    cascade_version_cos: float = 0.9      # "同一事实的多版本"判定阈值
    candidate_override: int = 50      # 调度候选集规模（统一 50，FR-2）
    task_tag: str = "main_task"       # 当前任务标签（任务注意力）
    llm_prior_samples: int = 1        # LLM 先验采样次数（实时小模型，单次，预算 ≤800ms）
    retrieval_mode: str = "pre_schedule"  # pre_schedule（默认）| async_best_effort（实验对照）
    condition_key: str = "u_tu|research|srtp"  # 当前条件键（user|scenario|business）

    # ---- embedding（D-5 / D-11）----
    embedding_provider: str = "dashscope"   # dashscope / openai / local
    embedding_model: str = "text-embedding-v4"   # embedding 模型名
    embedding_dimensions: int = 1024   # 向量维度（DashScope text-embedding-v4=1024）
    embedding_cache: bool = True       # 启用 embedding 缓存
    embedding_cache_dir: str = "data/embed_cache"  # 落盘缓存目录（真实向量写盘复用，可复现；data/ 已 gitignore）

    # ---- 监控 / 实验（FR-9 / FR-10）----
    log_dir: str = "data/metrics"     # L3 埋点目录
    run_id: str | None = None         # 实验登记号

    # ---- 插件选择（config-as-composition，§12.5；无 store_impl，V2.1）----
    retriever_impl: str = "retriever.bm25"
    attention_impl: str = "attention.full"
    weight_impl: str = "weight.full"
    selector_impl: str = "selector.full"
    embedding_impl: str = "embed.dashscope"
    reward_impl: str = "reward.explicit"
    model_impl: str = "model.deepseek"
    factory_impl: str = "factory.role"

    # ---- 个性化（condition，V2.1 确定 V1 即实现）----
    conditioning_dims: tuple[str, ...] = ("semantic", "task")  # 仅这两维随 condition 调制
    condition_emb_dim: int = 32       # condition_emb 维度
    #: D-078：**可复现性种子**。D-066 发现 MLP 初始化未播种会让跨进程权重不同、
    #: 进而 top-K 翻转；修复时把种子固定成 42 并用 `torch.random.fork_rng()` 隔离。
    #: 这个入口是为了做**种子敏感性检查**：结论若只在某个种子下成立，
    #: 说明它依赖初始化噪声而非机制本身，**不能写进论文**。
    mlp_seed: int = 42
    #: D-080：**已蒸馏 MLP 权重的加载路径**（空 = 不加载，用随机初始化）。
    #: 这是让课题第二个创新点「LLMs 可学习权重」真正生效的开关 ——
    #: 之前 fast 档（跳过 LLM 先验，省 ~1.5s/次）用的永远是随机 MLP，
    #: β=0.4 的权重项等于噪声，"可学习"三个字没有落地。
    #: 典型用法：离线 `python -m analysis.pretrain_mlp` 蒸馏 → 存 ckpt → 这里指定路径，
    #: 线上即可**零 LLM 成本**逼近先验质量。
    mlp_ckpt: str = ""

    # ---- 图结构（优化方案；graph.enabled=False 时行为与改造前一致）----
    graph: GraphConfig = Field(default_factory=GraphConfig)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)

    # ---- S0 修复：批级归一化注意力的语义保底权重（仅 attention.normalized 生效）----
    # 取值 0.0 = 纯门控+按比例再分配；0.5 = 语义至少占一半权重。
    attention_semantic_floor: float = 0.5
    # 取值 0.0 = 纯门控+按比例再分配；0.5 = 语义至少占一半权重。
    attention_semantic_floor: float = 0.5

    @classmethod
    def load(cls, path: str | Path) -> "SchedulingConfig":
        """从 YAML 读取配置并校验；缺失字段用默认值。"""
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"配置文件不存在: {p}")
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        # 允许 YAML 顶层直接写字段；`fixed` 块兼容文档示例写法
        if "fixed" in raw and isinstance(raw["fixed"], dict):
            raw = {**raw["fixed"], **raw}
        return cls(**raw)
