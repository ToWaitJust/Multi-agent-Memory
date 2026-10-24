"""SRTP v2 记忆调度器常量配置。

硬约束继承自 EXTRACTED_ASSETS.md / 02 设计文档，逐条标注来源：
- [旧实证]  = 旧工程 LoCoMo 已验证，可作机制起点/对照
- [D-0xx]   = 旧工程决策记录编号
- [待验]    = 本课题 H0-H5 待验假设
"""

# ---- Stage B 混合权重打分 ----
ALPHA = 0.6                 # LLM 先验权重，锁死不可学 [旧实证]
BETA = 0.4                  # MLP 权重，锁死不可学 [旧实证]
MLP_DISTILL_LOSS = "mse"    # MLP 蒸馏目标 = LLM 先验

# ---- 个性化条件化 ----
CONDITION_EMB_DIM = 32      # condition embedding 维度 [旧实证]

# ---- Stage A 选源 ----
LAMBDA_DEFAULT = 0.0        # src_score = λ*strength + (1-λ)*cos；λ=0 纯语义最优 [D-068 起点，非结论]
SEMANTIC_TOPK = 8           # 语义源扩展 top-N [D-068]
SELECTOR_DEPTH = 1          # 沿图入边深度

# ---- Stage C 配额 ----
MU_SOFT_BIAS = 2.0          # 软偏置 μ·src_score [旧实证]
POSITION_AWARE = True       # 位置感知注入，治 lost-in-the-middle [待验 H2]
TIER_DEFAULT = "fast"       # BudgetController 默认档 [旧实证]
TIER_SPEC = {               # fast 的 lambda=None 不绑架配置 [D-067]
    "full":     {"lambda": 1.0},
    "balanced": {"lambda": 0.5},
    "fast":     {"lambda": None},
}

# ---- Stage D 压力驱逐 ----
REL_VAR_THRESHOLD = 5e-4    # 退化阈值，先标定；判据暴露到 diagnostics [D-067 修正]

# ---- 反馈 bandit ----
FEEDBACK_REWARD_POS = 1
FEEDBACK_REWARD_NEG = -1

# ---- 随机源（D-066 硬纪律）----
DEFAULT_MLP_SEED = 42
SEED_SWEEP = (42, 7, 2024)  # 核心组种子敏感性三跑

# ---- embedding ----
EMBED_MODEL = "text-embedding-v4"
EMBED_DIM = 1024
