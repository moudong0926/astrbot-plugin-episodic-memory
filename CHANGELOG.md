# 更新日志

## 1.3.0 — 2026-12-02

### 更名

- 插件标识：`astrbot_plugin_episodic_memory` → `astrbot_plugin_echo`
- 展示名：**回声**
- 旧名保留在仓库历史中；新插件首次启动自动迁移旧数据。

### 修复

- 数据目录不再硬编码旧插件名，改为 `plugin_data/astrbot_plugin_echo`。
- 新增从旧 `memory.db` 的 SQLite backup 一致性迁移，保留旧目录。
- 新增旧配置合并：旧 `embed_key` 等值自动带入，新配置优先。
- `memory_recall` 现在把 `umo` 传入 `_recall`，恢复 open_loops 话题加权。
- `memory_detail` 增加 `archived=0` 过滤，已删除卡片不能再被按 id 读出。

### 兼容

- 旧 `memory.db` 可直接使用；不改表结构。
- 迁移失败不会删除旧数据，会退回新空库并写 warning。

## 1.2.1 — 2026-11-12

### 修复

- **长会话提炼窗口取错方向**：`_extract()` 原来使用 `convo[:3000]`，取的是 pending 对话的**最早** 3000 字；当一批对话超过 3000 字时，最近发生的事落在窗口外，无法被提炼成卡片。
- 现在从最新一条往前装，优先保留最近对话；最新单条超长时取该条尾部。
- 新增日志：`[episodic] 提炼窗口：最近 N/M 条，X 字`，便于确认实际送入模型的内容。

### 兼容

- 不改数据库结构；旧 `memory.db` 直接可用。
- 不影响卡片、检索、转生、梦、归档逻辑。

## 1.2.0 — 2026-10-31

### 新增

- **本地 bge-reranker 重排**：向量 Top10 → `BAAI/bge-reranker-base` 二次排序 → Top3。
- **称呼自学习**：`memory_alias` 工具 + `aliases` 表；按 `(alias, owner_id)` 区分“谁用什么称呼叫她”。
- **32K 转生**：`reset_mode=topic`，`reset_min_tokens` / `reset_max_tokens` / `reset_min_interval_min` 三段式控制。
- **灵魂注入**：`soul.md`（≤3072 字），只对 AstrBot `admins_id` 管理员生效。
- **未完成话题**：`open_loops` 表；召回时 `loop_boost` 加权。
- **卡片链接**：`card_links` 表；相似度 0.72–0.85 建链，支持扩散（`diffuse_enabled`）。
- **夜间做梦**：共现强化、90 天衰减、弱边压权、荒诞联想、梦话、摘要重写、自动归档。
- **可观测表**：`metrics_daily`、`silent_errors`、`history_probe`、`health_actions`、`dream_log`、`summary_history`。
- **会话摘要（可选）**：`digest_enabled`，重置前压成 200 字，存 `session_digest`。
- **更多工具**：`memory_alias`、`memory_soul`；`memory_forget` 改为软删除 + 回读确认。

### 改进

- 召回注入改为临时用户内容（`extra_user_content_parts`），不污染 system prompt。
- 召回预算 2000 字符；前两张卡附一条 facts 原话（≤80 字）。
- 向量去重阈值 0.85；事实二元组 Jaccard ≥0.75 去重。
- `memory_note` 支持相似卡原地更新，避免重复卡片。
- 注入前做前缀指纹，便于诊断 prompt 缓存。
- 失败写入 `silent_errors`，同一错误 10 分钟最多提示一次。

### 兼容

- 数据库自动建表；旧库缺列时自动 `ALTER TABLE`。
- 配置项向后兼容；新增项有代码默认值。
- 仍为单 AstrBot 实例、单 `memory.db`。

## 1.1.0 — 2026-10-28

- 完整版 bge 重排 + 缓存 + 预热。
- 轻量版规则重排，零额外依赖。
- 三因子打分（语义 0.7 / 时间 0.2 / 命中 0.1）。
- 90 天自动归档，`important` 永不归档。

## 1.0.0 — 2026-10-25

- 情景记忆初版：卡片 + 事实 + 向量检索。
- 转生：上下文超限换新会话，记忆卡片保留。
- 基础工具：`memory_note` / `memory_recall` / `memory_detail` / `memory_forget`。
