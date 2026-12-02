# 回声 · 长期记忆（Echo Memory）

> **版本**：1.3.0
> **旧名**：情景记忆 · 转生版（`astrbot_plugin_episodic_memory`）；本版起更名为 **回声**（`astrbot_plugin_echo`）。
> **适配**：AstrBot 4.x（本机验证 4.29.3）
> **定位**：给 QQ 机器人用的长期记忆插件：把聊天提炼成卡片，按需检索、重排、注入；上下文满了就“转生”，但记忆不丢。
> **一句话**：**摘要做索引，细节做外挂，权限做隔离，时间做衰减，转生带前世。**

---

## 目录

1. [它是什么、不是什么](#1-它是什么不是什么)
2. [能力总览](#2-能力总览)
3. [快速开始](#3-快速开始)
4. [安装与升级](#4-安装与升级)
5. [整体架构](#5-整体架构)
6. [读路径：每轮上下文是怎么拼出来的](#6-读路径每轮上下文是怎么拼出来的)
7. [写路径：聊天怎么变成记忆卡片](#7-写路径聊天怎么变成记忆卡片)
8. [检索、重排与打分](#8-检索重排与打分)
9. [转生：上下文重置](#9-转生上下文重置)
10. [梦、链接与遗忘](#10-梦链接与遗忘)
11. [灵魂记忆与人格](#11-灵魂记忆与人格)
12. [权限、隐私与所有权](#12-权限隐私与所有权)
13. [LLM 工具接口](#13-llm-工具接口)
14. [完整配置参考](#14-完整配置参考)
15. [数据库结构](#15-数据库结构)
16. [运维：日志、监控、备份、迁移](#16-运维日志监控备份迁移)
17. [性能、成本与调优](#17-性能成本与调优)
18. [故障排查](#18-故障排查)
19. [已知限制与设计取舍](#19-已知限制与设计取舍)
20. [常见问题](#20-常见问题)
21. [目录、版本与协议](#21-目录版本与协议)

---

## 1. 它是什么、不是什么

### 是什么

一个 **AstrBot 插件**，在真实 QQ 聊天中完成四件事：

1. **自动记**：从对话里提炼长期记忆，不需要用户手工整理；
2. **按需找**：每轮用当前消息召回相关旧记忆，而不是把所有记忆塞进上下文；
3. **会遗忘**：长期不用、很少命中的卡片自动归档；重要的卡永不归档；
4. **能转生**：对话上下文过长时换新会话，但灵魂和记忆卡片重新注入。

### 不是什么

- **不是微调**：不修改 LLM 权重，不训练人格；它改变的是“模型每轮能看到什么”。
- **不是全量记忆库直塞**：正常情况下每轮只注入 3 张相关卡片，加上新会话的灵魂/最近卡。
- **不是向量数据库**：检索是 SQLite 扫描 + Python 余弦相似度，当前规模够用，但不是 ANN 服务。
- **不是“真的会遗忘”**：归档是 `archived=1`，数据还在，可恢复；不是生物遗忘。
- **不是完整类脑**：它更像海马体 + 自传体记忆，不含工作记忆、情绪驱力、行动选择。

---

## 2. 能力总览

| 能力 | 实现 |
|---|---|
| 自动提炼 | LLM 从对话输出结构化 JSON 卡片 |
| 卡片类型 | `fact` / `preference` / `rule` / `emotion` |
| 摘要索引 | `cards.summary` + 向量，轻量检索 |
| 细节外挂 | `facts` 按 `card_id` 展开，不进向量 |
| 向量召回 | 智谱 `embedding-3`，余弦相似度 |
| 本地重排 | `BAAI/bge-reranker-base`，只留 Top-3 |
| 三因子打分 | 语义 0.7 + 时间 0.2 + 命中 0.1 |
| 去重合并 | 相似度 ≥0.85 合并；0.72–0.85 建链接 |
| 称呼学习 | 记住“谁用什么称呼叫她”，按人隔离 |
| 未完成话题 | `open_loops` 记录悬而未决的事，召回时加权 |
| 转生 | 话题边界 / token 阈值换新会话 |
| 灵魂 | `soul.md`，≤3072 字，仅管理员可读写 |
| 权限 | `private` / `shared`，按 `owner_id` 隔离 |
| 梦 | 夜间共现强化、衰减、剪枝、荒诞联想、摘要重写、归档 |
| 工具 | `memory_alias` / `note` / `recall` / `detail` / `forget` / `soul` |
| 可观测 | `metrics_daily`、`silent_errors`、`history_probe`、`dream_log` 等 |

---

## 3. 快速开始

### 3.1 前置条件

- 已安装并可运行的 **AstrBot 4.x**；
- AstrBot 已接入 **NapCat / aiocqhttp**（或其他 OneBot 实现）；
- 一个可用的 **智谱开放平台 API Key**（用于 embedding）；
- 完整版还需要 `sentence-transformers` + `torch`，用于本地 bge 重排。

### 3.2 最小步骤

1. 把 `astrbot_plugin_echo/` 整个目录放到：

   ```text
   AstrBot/data/plugins/astrbot_plugin_echo/
   ```

2. 安装依赖（完整版）：

   ```bash
   pip install -r requirements.txt
   ```

   只想要零额外依赖，可关闭重排：

   ```json
   { "rerank_enabled": false }
   ```

3. 重启 AstrBot。

4. 在 AstrBot WebUI → 插件 → **回声** 里填写：

   ```json
   {
     "embed_key": "你的智谱 API Key",
     "embed_model": "embedding-3"
   }
   ```

5. 确认 AstrBot 的 `admins_id` 里有你的 QQ。只有管理员才能读写灵魂、查看私密卡。

6. 发一条测试消息，然后问：

   ```text
   你还记得我刚才说了什么吗？
   ```

### 3.3 启动成功的日志

看到这些说明基本正常：

```text
[episodic] 重排模型 bge-reranker-base 已加载
[episodic] 重排模型预热完成
[episodic] 提炼 N 张卡片
[episodic] 向量去重命中 0.89 → 合并到 card_xxx
```

如果看到：

```text
[episodic] 注入失败: ...
```

先看第 18 节故障排查。

---

## 4. 安装与升级

### 4.1 手动安装（推荐）

```text
AstrBot/
└── data/
    ├── plugins/
    │   └── astrbot_plugin_echo/
    │       ├── main.py
    │       ├── metadata.yaml
    │       ├── _conf_schema.json
    │       ├── requirements.txt
    │       ├── README.md
    │       ├── CHANGELOG.md
    │       └── config.example.json
    └── plugin_data/
        └── astrbot_plugin_echo/
            ├── memory.db     # 自动生成
            └── soul.md       # 自动生成
```

注意：**代码目录**和**数据目录**是分开的。升级时只替换代码，不要覆盖 `plugin_data`。

### 4.2 安装依赖

```bash
pip install -r requirements.txt
```

`requirements.txt`：

```text
sentence-transformers>=2.2.0
torch>=2.0.0
```

首次启用重排会下载 `BAAI/bge-reranker-base`，需要网络；模型约占 1.5GB 内存。没有 GPU 也能跑，只是首条消息会慢 2–3 秒。

### 4.3 从旧版 episodic_memory 升级

1. 停止 AstrBot；
2. **先备份** `data/plugin_data/astrbot_plugin_episodic_memory/` 和 `data/config/astrbot_plugin_episodic_memory_config.json`；
3. 把新包目录安装为 `plugins/astrbot_plugin_echo/`；
4. 重启 AstrBot。

启动时 `回声` 会：

- 若 `plugin_data/astrbot_plugin_echo/memory.db` 不存在，用 SQLite backup API 从旧库复制一份一致快照；
- 复制旧 `soul.md`；
- 合并旧配置里缺失的值（新配置显式填写的优先）；
- **保留旧目录不删除**，确认无误后再手动清理。

### 4.4 普通升级

1. 停止 AstrBot；
2. 备份 `data/plugin_data/astrbot_plugin_echo/`；
3. 用新包的 `main.py`、`metadata.yaml`、`_conf_schema.json` 覆盖旧文件；
4. 保留 `memory.db` 和 `soul.md`；
5. 重启，观察 `_init_db()` 的自动迁移日志。

数据库使用 `CREATE TABLE IF NOT EXISTS` 和必要的 `ALTER TABLE ADD COLUMN`，正常升级不会清空卡片。仍建议先备份。

### 4.4 卸载

移除插件目录即可，**不要顺手删 `plugin_data`**，否则记忆和灵魂会一起消失。确认不再需要后，再手动删除数据目录。

---

## 5. 整体架构

### 5.1 四层记忆

| 层 | 名称 | 存放 | 作用 |
|---|---|---|---|
| L0 | 热上下文 | AstrBot 会话 `history` | 最近几轮原始对话 |
| L1 | 灵魂 | `soul.md`（≤3072 字） | 她是谁、你是谁、底线、大事记 |
| L2 | 记忆卡片 | `cards` | 摘要 + 实体/关键词/类型/向量，检索入口 |
| L3 | 原始细节 | `facts` | 具体细节，按 `card_id` 外挂，不向量化 |

### 5.2 读路径与写路径

```text
【读】
QQ 消息
  → AstrBot 历史 + 人设
  → 插件：话题重置判断
  → 新会话？注入灵魂 + 最近 5 卡
  → 称呼 / 未完成话题
  → 向量召回 Top10
  → bge 重排 Top3
  → 2000 字预算
  → 临时用户内容
  → LLM

【写】
LLM 回复
  → pending（每条最多 500 字）
  → 触发条件
  → _worth_extracting 过滤
  → LLM 提炼 JSON
  → 向量去重 / 合并
  → cards + facts + card_links
```

---

## 6. 读路径：每轮上下文是怎么拼出来的

### 6.1 AstrBot 先做什么

AstrBot 自己维护：

- persona / system prompt；
- 当前会话的 `history`；
- 当前会话的 `token_usage`；
- 平台适配器（NapCat/aiocqhttp）。

插件**不接管**这些，只在 `on_llm_request` 阶段追加临时内容，在 `on_llm_response` 阶段收集对话。

### 6.2 `inject_memory` 的顺序

`main.py` 的 `inject_memory`（`priority=100`）按以下顺序执行：

1. **前缀指纹**：记录 `system_prompt`、上下文条数、首条内容摘要，用于判断 prompt 缓存是否稳定；
2. **话题重置判断**：`_maybe_reset_on_topic()`；
3. **会话 ID 检测**：如果 conversation_id 变了，重置 `soul_injected`、`pending`；
4. **新会话注入**：`now - last_ts > session_gap_minutes` 或 `soul_injected=false`；
5. **称呼学习 / 称呼注入**；
6. **未完成话题注入**；
7. **按需召回**；
8. **梦话注入**（仅最近 12 小时，且只一次）；
9. 更新 `last_ts`。

### 6.3 实际 Prompt 结构

不是把所有记忆塞进 system prompt，而是追加**临时用户内容**：

```text
[system] 人设 / 规则
[history] 最近对话
[临时用户内容] 【灵魂 / 核心记忆（必须遵守）】
[临时用户内容] 【刚才聊到哪了（前一段对话的摘录）】
[临时用户内容] 【上次聊到（最近记得的事）】 5 张
[临时用户内容] 【称呼对照】
[临时用户内容] 【还没聊完的事】
[临时用户内容] 【长期记忆档案】Top3
[临时用户内容] 【昨晚的梦】
[当前用户消息]
```

几个关键点：

- 使用 `req.extra_user_content_parts.append(TextPart(...).mark_as_temp())`；
- **不污染 system prompt**，也不持久化进 history；
- 因此 prompt 缓存主要受 `history` 和临时块影响，插件尽量不改 system prompt。

### 6.4 新会话才注入灵魂

```python
if now - st["last_ts"] > gap or not st["soul_injected"]:
    recent = self._recent_cards(soul_recent_cards, owner=owner)
    block = self._soul_block(recent, include_soul=owner)
    req.extra_user_content_parts.append(...)
    st["soul_injected"] = True
```

也就是说：

- 连续聊天时，**不会每轮重复灵魂和最近 5 卡**；
- 只有新会话、`/reset`、转生后，才重新注入；
- `include_soul=owner` 表示只有管理员能看到 `soul.md`；
- 非管理员只能拿到共享卡，不会拿到灵魂。

### 6.5 灵魂块内容

`_soul_block()` 由三部分组成：

1. `【灵魂 / 核心记忆（必须遵守）】`：`soul.md` 前 3072 字；
2. `【刚才聊到哪了】`：`session_digest` 里 12 小时内的摘要（当前 `digest_enabled=false`，通常为空）；
3. `【上次聊到（最近记得的事）】`：最近 `soul_recent_cards` 张卡，默认 5 张。

### 6.6 称呼注入

- `_find_aliases(query, sender_id)` 只返回**当前发送者**用过的称呼；
- 以 `【称呼对照】` 注入；
- 同时最多带 2 条 `open_loops`（未完成话题）；
- 称呼表按 `(alias, owner_id)` 联合主键，同一个人可以有多个称呼，不同人可以用同一个称呼。

### 6.7 召回注入

- 对当前消息做 embedding；
- 召回 Top10；
- bge 重排 Top3；
- 只有真正注入的卡才 `_touch_cards()`，增加 `hit_count`；
- 注入预算 **2000 字符**；
- 最相关的前两张卡附一条 `facts` 原话，最多 80 字；
- 以 `【长期记忆档案】` 注入，并明确“若与当前对话冲突，以当前对话为准”。

### 6.8 梦话

- 最近 12 小时内有一条 `dream_log`；
- 每个 `umo` 只主动提一次；
- 以 `【昨晚的梦】` 注入，并标注“这是梦话，不是事实；不要当成记忆引用”。

---

## 7. 写路径：聊天怎么变成记忆卡片

### 7.1 pending

每轮 LLM 回复后，`collect_turn()` 把：

```python
{"role": "user", "text": user_text[:500], "name": ..., "qq": ...}
{"role": "assistant", "text": bot_text[:500]}
```

追加到 `st["pending"]`。

**注意**：每条只保留前 500 字。长消息的尾部在提炼前就丢了，这是当前实现的硬限制。

### 7.2 触发条件

满足任一条件就提炼：

| 触发 | 条件 |
|---|---|
| 显式指令 | 包含“记住 / 记一下 / 以后都 / 以后按 / 别忘了 / 你得知道” |
| 话题终结 | `_topic_closed(pending)` |
| 轮数兜底 | `len(pending) >= extract_every_n * 2`，默认 4 轮 = 8 条 |
| 空闲 | 5 分钟没有新消息 |
| 转生/重置前 | 对剩余 pending 做一次兜底提炼 |

### 7.3 过滤

`_worth_extracting(turns)` 会拦掉：

- 纯寒暄；
- 太短、无信息量；
- 没有可提炼事实的对话。

过滤发生在调用 LLM 之前，目的是省 token。

### 7.4 提炼

`_extract()` 调用当前 AstrBot 的 LLM provider，要求输出：

```json
{
  "cards": [
    {
      "summary": "≤80 字，谁 + 做了什么 + 可辨识细节",
      "type": "fact|preference|rule|emotion",
      "confidence": 0.9,
      "entities": ["昵称（QQ xxx）"],
      "keywords": ["2~4 个可复用标签"],
      "facts": ["具体细节"],
      "important": false
    }
  ]
}
```

当前实现：

- 每次最多处理 `cards[:2]`，即**一次提炼最多落 2 张卡**；
- `topics` 已废弃，统一并入 `keywords`；
- `summary` 代码层最多 500 字，但提示词要求 ≤80 字；
- **提炼窗口取最近 3000 字**：从最新一条往前装，避免长会话把最近发生的事截掉；
- `facts` 每条最多 1000 字；
- `important` 用于“永不归档”的关系约定/底线/重要决策；
- 模型判断“无需记录”时返回 `{"cards":[]}`，属于正常结果，不算错误。

### 7.5 去重与合并

`_upsert_card()`：

1. 对 `summary` 做 embedding；
2. 扫描所有未归档卡片，计算余弦相似度；
3. 最高相似度 **≥0.85**：合并到旧卡；
4. **0.72–0.85**：不合并，用作建链接的候选；
5. 合并时：
   - 新摘要明显更短（<旧摘要 80%）→ 保留旧摘要；
   - `important` 取 `MAX`；
   - `scope` 只要有一方是 private，结果就是 private；
   - 事实按二元组 Jaccard 相似度 ≥0.75 去重，重复的不再插入。

### 7.6 卡片类型

| type | 含义 | 例子 |
|---|---|---|
| `fact` | 客观事实 | “东的 QQ 是 1705007522” |
| `preference` | 偏好 | “东喜欢喝无糖可乐” |
| `rule` | 行为规则 | “以后别叫我全名” |
| `emotion` | 情绪状态 | “东今天因为裁员很烦” |

`_classify_type()` 优先用 LLM 的 `type`，不明确时按关键词兜底，最终默认 `fact`。

---

## 8. 检索、重排与打分

### 8.1 召回范围

```python
recall_scan_limit = 5000
```

- 管理员/主人：`archived=0` 的全部卡片；
- 非管理员：只召回 `scope='shared'` 的卡；
- 按 `ts DESC` 取最近 5000 张，再逐张算分。

### 8.2 预过滤

对每张卡：

- 把 `summary + entities + keywords` 做二元组；
- 与 query 的二元组重合；
- 实体/关键词命中；
- 语义相似度 ≥0.35；
- 三者都不满足则跳过，减少计算量。

### 8.3 三因子打分

```text
score = 0.7 × 语义相似度
      + 0.2 × 时间新鲜度（90 天衰减）
      + 0.1 × 命中次数（hit_count）
```

额外加权：

- **未完成话题**命中：`+loop_boost`（默认 0.12）；
- **标签命中**：`w_tag > 0` 时按稀有标签加分；当前 `w_tag=0`，不生效。

### 8.4 重排

```text
向量 Top10
  → bge-reranker-base 本地重排
  → 只留 Top3
```

- `rerank_enabled=true` 时启用；
- 模型在插件 `initialize()` 时预热；
- 关闭可省约 1.5GB 内存，直接用向量分数排序；
- 重排结果有简单缓存，最多 200 条。

### 8.5 注入预算

- **2000 字符**硬预算；
- 按得分从高到低放；
- 超预算的卡跳过；
- 前两张卡最多各带一条 `facts` 原话（≤80 字），且允许超出 260 字符的软空间。

### 8.6 重要细节

- **候选不等于注入**：只有经过重排、真正进入注入的卡才 `hit_count += 1`；
- **recall_log** 记录“这次哪几张卡被一起想起”，是夜间共现链接的原料；
- **扩散激活** 当前配置 `diffuse_enabled=false`，所以链接不参与检索；打开后才会沿高权重邻居补充。

---

## 9. 转生：上下文重置

### 9.1 三种模式

```json
"reset_mode": "topic"   // topic / token / off
```

| 模式 | 行为 |
|---|---|
| `topic` | 按话题边界重置，带 token 硬兜底（默认） |
| `token` | `_maybe_reset_on_topic()` 不再按话题判断；实际是否重置由 `context_token_limit` 控制（>0 才生效） |
| `off` | 插件不按话题主动重置；`context_token_limit` 若仍 >0，仍会执行 token 重置 |

### 9.2 topic 模式的条件

当前本机配置：

```json
{
  "reset_mode": "topic",
  "reset_min_tokens": 12000,
  "reset_max_tokens": 32000,
  "reset_min_interval_min": 60,
  "session_gap_minutes": 30,
  "context_token_limit": 0
}
```

判断逻辑：

- `usage < 12000`：不重置；
- `12000 ≤ usage < 32000`：必须同时满足
  1. 距离上一条消息超过 `session_gap_minutes`（30 分钟）；
  2. 距上次重置超过 `reset_min_interval_min`（60 分钟）；
- `usage ≥ 32000`：**无条件重置**，不看话题和冷却。

注意：

- `context_token_limit=0` 只是关闭“额外的 token 强制重置”；
- `reset_max_tokens=32000` 仍然是 topic 模式的硬兜底；
- AstrBot provider 的 `max_context_tokens` 当前也是 32000，二者接近，重置发生在请求前。

### 9.3 重置时做什么

1. 把 `pending` 里没提炼的对话再提炼一次；
2. 如果 `digest_enabled=true`，生成 200 字会话摘要；
3. `conversation_manager.new_conversation()` 开新会话；
4. 清空 `soul_injected`、`last_ts`、`conv_id`、`pending`；
5. 下一轮重新注入灵魂 + 最近 5 卡。

日志：

```text
[episodic] 话题边界重置：上下文 13978 token，新话题开始，已换新会话
[episodic] 上下文 183693 token 超过 32000，已自动重置并准备转生
```

### 9.4 digest（可选）

```json
"digest_enabled": false,
"digest_threshold": 24000
```

- 开启后，重置/压缩前把当前会话压成 200 字摘要，存 `session_digest`；
- 新会话注入 `【刚才聊到哪了】`，12 小时内有效；
- 摘要同样调用 LLM，会产生 token；
- 当前关闭，所以重置后通常只有卡片，没有“刚才聊到哪了”的摘要；
- 代码默认 `digest_threshold=40000`，本机配置为 `24000`，以 JSON 为准。

---

## 10. 梦、链接与遗忘

### 10.1 链接

`links_enabled=true` 时：

- 新卡与相似度 0.72–0.85 的旧卡建立双向链接；
- 正向权重强、反向权重弱，模拟启动效应；
- `card_links` 记录 `relation/weight/hits/created_at/last_fired`。

`diffuse_enabled=false` 时：

- 链接**不参与召回扩散**；
- 打开后，召回 Top3 会沿高权重邻居补卡，预算不变，只换内容。

### 10.2 做梦

默认时间：**22:50**，每天最多一次（由 `dream_hour` / `dream_minute` 控制）。

流程：

1. 从 `recall_log` 找最近一天一起被想起的卡片对；
2. 强化 `cooccur` 链接（`cooccur_delta`，上限 `dream_max_links`）；
3. 90 天没激活的边 ×0.5；
4. 权重低于 `link_prune_weight` 的边压到地板，不物理删除；
5. 生成少量“荒诞联想”，权重 0.03，低于扩散门槛，只出现在图谱，不参与检索；
6. 归档长期未用卡片；
7. 写一段 `dream_log` 梦话，下一早注入一次；
8. 重写“事实多、摘要薄”的卡片摘要（`dream_rewrite_max`）。

### 10.3 遗忘

自动归档条件：

```text
archived=0
AND important=0
AND COALESCE(last_used, ts) < now - auto_archive_days
AND hit_count < 3
```

- 默认 90 天；
- 每次最多处理 200 张；
- `important=1` 永不归档；
- 归档不是删除：卡片仍在 DB，只是不再被检索；
- `memory_forget` 也是软删除，链接权重 ×0.1，事实保留。

---

## 11. 灵魂记忆与人格

`soul.md` 是最高优先级的核心记忆：

- 她是谁；
- 你是谁；
- 底线/边界；
- 重要大事记；
- 不能忘的关系约定。

规则：

- 最多 **3072 字**，超出截断；
- 只有 AstrBot `admins_id` 里的管理员能读写；
- 新会话/转生后注入；
- 非管理员看不到灵魂；
- 可用 `memory_soul` 工具读取/重写。

推荐写法：

```markdown
# 她是谁
- 名字：鲸宝
- 身份：蓝发鲸鱼女仆
- 说话方式：短句、口语、不写 Markdown

# 你是谁
- 主人：东（QQ 1705007522）
- 重要的人：...

# 底线
- 不泄露私聊记忆
- 不假装记得没发生的事

# 大事记
- 2026-10：开始做长期记忆系统
```

人格与灵魂分开：

- **persona** 决定“她怎么说话”；
- **soul** 决定“她记得什么、认谁、守什么”；
- 记忆卡片决定“发生过什么”。

---

## 12. 权限、隐私与所有权

### 12.1 管理员

`_admin_ids()` 读取 AstrBot 配置里的 `admins_id`，不是群角色。

- 管理员可以看所有私密卡；
- 管理员可以改/删任何人的卡；
- 非管理员不能改管理员的卡；
- 灵魂只有管理员能读写。

### 12.2 scope

| scope | 谁能召回 |
|---|---|
| `private` | 只有卡片 owner / 管理员 |
| `shared` | 群友、朋友、管理员 |

- 非管理员写卡时，`memory_note` 强制 `scope='shared'`；
- 合并时只要有一方 private，结果就是 private；
- 群聊里不能召回别人的 private 卡。

### 12.3 防伪装

`_sanitize_entities()`：

- 实体里出现别人的 QQ 号但发送者不是那个人 → 拦截；
- 提到别人 → 保留但加 `[他人]`；
- 禁止用“用户/管理员/你们/大家”这类泛指当实体；
- 最多保留 10 个实体。

### 12.4 删除

- `memory_forget` 是软删除；
- `archived=1`；
- `facts` 不删；
- 链接权重 ×0.1；
- 可通过 SQL 恢复：

```sql
UPDATE cards SET archived=0 WHERE id='card_xxx';
```

---

## 13. LLM 工具接口

插件向 LLM 暴露 6 个工具：

### `memory_alias`

```python
memory_alias(alias: str) -> str
```

记住“当前这个人用这个称呼叫我”。只在对方确认“是在叫你”后调用。

### `memory_note`

```python
memory_note(
  summary: str,
  entities: str = "",
  keywords: str = "",
  topics: str = "",
  facts: str = "",
  important: bool = False,
  scope: str = "private"
) -> str
```

- `summary` 建议 ≤80 字；
- `entities` 必须写具体的人：昵称/QQ/组织；
- `facts` 逗号分隔；
- 非管理员会被强制 `scope='shared'`；
- 会尝试找相似卡原地更新（摘要二元组相似度 >0.65 且实体有交集）。

### `memory_recall`

```python
memory_recall(query: str, limit: int = 6) -> str
```

- `limit` 1–20；
- 只返回摘要，不返回 facts；
- 非管理员只能搜 shared。

### `memory_detail`

```python
memory_detail(card_id: str) -> str
```

- 返回摘要、归属、实体、关键词、话题、facts；
- 非管理员不能看 private。

### `memory_forget`

```python
memory_forget(card_id: str) -> str
```

- 软删除；
- 找不到时给出候选；
- 没有权限时明确拒绝；
- 删除后回读确认。

### `memory_soul`

```python
memory_soul(content: str = "") -> str
```

- `content` 为空 → 读取；
- 非空 → 重写（≤3072 字）；
- 仅管理员。

> 当前版本没有聊天命令，全部通过 LLM 工具调用。

---

## 14. 完整配置参考

配置位置：

```text
AstrBot/data/config/astrbot_plugin_echo_config.json
```

优先级：插件配置 > `DEFAULTS`。

### 14.1 基础

| 键 | 类型 | 代码默认 | 本机当前 | 说明 |
|---|---|---:|---:|---|
| `embed_key` | str | 空 | 已配置 | 智谱 API Key，必填 |
| `embed_url` | str | 智谱地址 | 智谱地址 | Embedding 接口 |
| `embed_model` | str | `embedding-3` | `embedding-3` | 向量模型 |
| `extract_enabled` | bool | true | true | 是否自动提炼 |
| `extract_every_n` | int | 4 | 4 | 每 N 轮兜底提炼 |
| `session_gap_minutes` | int | 30 | 30 | 多久没聊算新会话 |
| `soul_recent_cards` | int | 5 | 5 | 新会话带几张最近卡 |
| `max_facts_return` | int | 20 | 20 | 详情最多返回多少 facts |

### 14.2 检索与重排

| 键 | 类型 | 代码默认 | 本机当前 | 说明 |
|---|---|---:|---:|---|
| `recall_top_k` | int | 5 | 5 | 默认召回数；注入路径实际是 Top10→3 |
| `recall_scan_limit` | int | 5000 | 5000 | 最多扫描多少张卡 |
| `w_semantic` | float | 0.7 | 0.7 | 语义权重 |
| `w_time` | float | 0.2 | 0.2 | 时间权重 |
| `w_hit` | float | 0.1 | 0.1 | 命中权重 |
| `time_decay_days` | int | 90 | 90 | 时间衰减天数 |
| `rerank_enabled` | bool | true | true | 本地 bge 重排 |
| `w_tag` | float | 0 | 0 | 稀有标签加分；0=关闭 |
| `loop_boost` | float | 0.12 | 0.12 | 未完成话题加权 |

### 14.3 上下文与转生

| 键 | 类型 | 代码默认 | 本机当前 | 说明 |
|---|---|---:|---:|---|
| `reset_mode` | str | `topic` | `topic` | topic=话题边界；off=不主动重置；token 模式由 `context_token_limit` 实际控制 |
| `reset_min_tokens` | int | 12000 | 12000 | 低于此值不重置 |
| `reset_max_tokens` | int | 48000 | **32000** | 硬兜底，超过无条件重置 |
| `reset_min_interval_min` | int | 60 | 60 | 两次重置最小间隔 |
| `context_token_limit` | int | 0 | **0** | 额外的 token 阈值重置；0=关闭 |
| `digest_enabled` | bool | false | false | 重置前是否存会话摘要 |
| `digest_threshold` | int | 40000 | **24000** | 多少 token 提前存摘要 |
| `probe_history` | bool | true | true | 探测 AstrBot 是否提供 history |

> **重要**：`_conf_schema.json` 里 `reset_max_tokens` 默认显示 48000、`context_token_limit` 默认显示 32000；实际代码默认和本机配置以上表为准。改配置时以 JSON 文件为准。

### 14.4 链接与梦

| 键 | 类型 | 代码默认 | 本机当前 | 说明 |
|---|---|---:|---:|---|
| `links_enabled` | bool | false | **true** | 建链接 + 激活日志 |
| `diffuse_enabled` | bool | false | false | 检索时沿链接扩散 |
| `dream_enabled` | bool | false | **true** | 夜间做梦 |
| `link_min_weight` | float | 0.4 | 0.4 | 扩散最低权重 |
| `link_hub_degree` | int | 40 | 40 | 枢纽阈值 |
| `link_prune_weight` | float | 0.05 | 0.05 | 剪枝阈值 |
| `diffuse_max_neighbors` | int | 2 | 2 | 每次最多扩散邻居 |
| `cooccur_initial` | float | 0.15 | 0.15 | 共现初始权重 |
| `cooccur_delta` | float | 0.1 | 0.1 | 每次共现增量 |
| `dream_hour` | int | 22 | 22 | 做梦小时 |
| `dream_minute` | int | 50 | 50 | 做梦分钟 |
| `dream_max_links` | int | 200 | 200 | 每晚链接调整上限 |
| `dream_rewrite_enabled` | bool | true | true | 夜间重写摘要 |
| `dream_rewrite_max` | int | 20 | 20 | 每晚最多重写几张 |
| `auto_archive_enabled` | bool | true | true | 自动归档 |
| `auto_archive_days` | int | 90 | 90 | 多少天未用算沉睡 |

### 14.5 配置建议

- 个人单机、卡片几千：保持默认，`rerank_enabled=true`；
- 内存紧张/无 GPU：`rerank_enabled=false`，省 1.5GB；
- 想要更强回忆：`w_tag=0.10~0.15`，`diffuse_enabled=true`（先观察）；
- 经常长对话：`reset_max_tokens` 不要超过 provider 上下文；当前 32000 是安全值；
- 需要“刚才聊到哪了”：`digest_enabled=true`，会增加 LLM 调用；
- 不想要梦：`dream_enabled=false`。

---

## 15. 数据库结构

数据库：

```text
AstrBot/data/plugin_data/astrbot_plugin_echo/memory.db
```

SQLite，单文件。核心表：

### `cards`

| 字段 | 说明 |
|---|---|
| `id` | `card_` + 12 位 hex |
| `summary` | 摘要，检索入口 |
| `entities` | JSON 数组，具体人名/QQ/组织 |
| `keywords` | JSON 数组，可复用标签 |
| `topics` | 已废弃，保留字段 |
| `ts` | 创建/更新时间（毫秒） |
| `embedding` | JSON 向量 BLOB |
| `hit_count` | 被真正注入的次数 |
| `last_used` | 最后使用时间 |
| `archived` | 0/1，软删除 |
| `important` | 0/1，永不归档 |
| `scope` | private/shared |
| `owner_id` / `owner_name` | 归属 |
| `type` | fact/preference/rule/emotion |
| `confidence` | 0~1 |

### `facts`

`id / card_id / text / ts`，按卡外挂的细节，不向量化。

### `card_links`

`from_card / to_card / relation / weight / hits / created_at / last_fired / decayed_at`。

### `recall_log`

`ts / umo / card_ids / follow_up`，夜间共现链接原料。

### `aliases`

`alias / owner_id / owner_name / ts`，联合主键 `(alias, owner_id)`。

### 其他运行表

| 表 | 用途 |
|---|---|
| `session_digest` | 会话摘要（digest 开启时） |
| `open_loops` | 未完成话题 |
| `metrics_daily` | 每日 q/recalled/injected/diff 指标 |
| `silent_errors` | 失败计数，避免刷日志 |
| `history_probe` | history 探测记录 |
| `health_actions` | 自动归档等健康操作留痕 |
| `dream_log` | 梦话 |
| `summary_history` | 摘要重写历史 |
| `kv` | 内部键值状态 |

> 本包**不包含**运行时的 `memory.db`、`soul.md`，也不包含记忆图谱前端。数据属于隐私内容，按第 16 节单独备份；图谱是独立可视化工具，不在插件包内。

### 备份

停止 AstrBot 后复制：

```text
memory.db
soul.md
```

如果担心写入中断，用 SQLite 备份：

```bash
sqlite3 memory.db ".backup memory.backup.db"
```

---

## 16. 运维：日志、监控、备份、迁移

### 16.1 关键日志

```text
[episodic] 前缀指纹 ...
[episodic] 重排模型 bge-reranker-base 已加载
[episodic] 重排模型预热完成
[episodic] 提炼 N 张卡片
[episodic] 向量去重命中 0.89 → 合并到 card_xxx
[episodic] 话题边界重置：上下文 N token...
[episodic] 上下文 N token 超过 32000，已自动重置并准备转生
[episodic] 注入失败: ...
```

### 16.2 指标

```sql
-- 今天
SELECT * FROM metrics_daily ORDER BY day DESC LIMIT 7;

-- 失败
SELECT * FROM silent_errors ORDER BY last_ts DESC LIMIT 20;

-- 记忆量
SELECT COUNT(*) FROM cards WHERE archived=0;
SELECT COUNT(*) FROM facts;
SELECT COUNT(*) FROM card_links;

-- 未完成话题
SELECT * FROM open_loops WHERE resolved=0 ORDER BY last_seen DESC LIMIT 20;
```

### 16.3 备份策略

- 每周至少一次 `memory.db` + `soul.md`；
- 大改配置/升级前必须备份；
- 备份文件不要放在公开目录；
- DB 里有私聊内容，按隐私数据管理。

### 16.4 迁移

1. 停止旧 AstrBot；
2. 复制整个 `astrbot_plugin_echo/` 代码目录；
3. 复制 `plugin_data/astrbot_plugin_echo/` 数据目录；
4. 新机器安装依赖；
5. 修改 `embed_key`；
6. 启动，检查 `[episodic]` 日志。

### 16.5 关闭/降级

- 只关闭重排：`rerank_enabled=false`；
- 关闭自动提炼：`extract_enabled=false`（仍可手动 `memory_note`）；
- 关闭梦：`dream_enabled=false`；
- 关闭链接：`links_enabled=false`；
- 完全停用：禁用插件，数据保留。

---

## 17. 性能、成本与调优

### 17.1 固定开销

| 项 | 开销 |
|---|---|
| 每轮 embedding | 1 次智谱 API 调用 |
| 每轮重排 | 本地 bge，CPU/GPU，约 1.5GB 内存 |
| 每轮召回扫描 | 最多 5000 张卡，Python 余弦 |
| 每次提炼 | 1 次 LLM 调用，最多 2 张卡 |
| 新会话注入 | 灵魂 ≤3072 字 + 最近 5 卡 |
| 每轮注入 | 召回 ≤2000 字符 |

### 17.2 调优

- 卡片多、召回慢：降低 `recall_scan_limit`，或给 `ts` 建索引（已有 `idx_cards_ts`）；
- 内存紧：`rerank_enabled=false`；
- 注入太长：减小预算（代码硬编码 2000，需要改代码）；
- 提炼太频繁：增大 `extract_every_n`；
- 提炼太少：减小 `extract_every_n`，或依赖显式“记住”；
- 上下文重置太频繁：提高 `reset_min_tokens` / `reset_max_tokens`，但不要超过 provider 上限。

### 17.3 当前规模的现实预期

- 1000–5000 张卡：SQLite 扫描 + Python 余弦可用；
- 1 万张以上：建议上 ANN（FAISS/Chroma/Qdrant）或至少分桶；
- 多机器人/多用户：每个实例独立 DB，当前不做跨实例共享。

---

## 18. 故障排查

### 18.1 完全不记

依次检查：

1. `embed_key` 是否为空/失效；
2. `extract_enabled` 是否为 true；
3. 对话是否触发条件（显式“记住”、8 条 pending、5 分钟空闲）；
4. `silent_errors` 是否有 `embed_fail` / `extract_fail`；
5. `_worth_extracting` 是否把对话判成“纯闲聊”；
6. 模型是否返回了非 JSON（看 `[episodic] 模型判定无需记录`）。

### 18.2 记了但想不起来

1. 当前用户是否有权限（private 卡只给 owner/管理员）；
2. 卡片是否 `archived=1`；
3. query 是否太短/太泛；
4. `rerank_enabled` 是否把相关卡排掉（可临时关闭对比）；
5. `recall_scan_limit` 是否太小，旧卡没进扫描范围；
6. 注入预算 2000 是否被高分卡占满。

### 18.3 第一条消息很慢

正常：bge 首次加载/下载模型需要 2–3 秒甚至更久。
如果长期慢：

- 关 `rerank_enabled`；
- 检查 embedding API 网络；
- 检查扫描卡片数。

### 18.4 内存占用高

- bge-reranker-base 约 1.5GB；
- 关 `rerank_enabled`；
- 不要在多实例重复加载。

### 18.5 上下文频繁重置

- 看 `reset_max_tokens` 是否太小；
- 看每轮历史是否异常大（长文/图片）；
- 看 `session_gap_minutes` 是否太短；
- 转生是正常机制，不是 bug；但 32K 硬重置会打断长任务。

### 18.6 数据库锁

- 插件每次操作打开连接，timeout 10 秒；
- 大量并发/备份时可能锁；
- 停止 AstrBot 再备份/迁移；
- 不要用外部工具长时间持有写锁。

### 18.7 图谱没数据

图谱读的是同一个 `memory.db`，但路径要对：

```text
data/plugin_data/astrbot_plugin_echo/memory.db
```

不是旧的 `data/memory.db`。

---

## 19. 已知限制与设计取舍

1. **注入不是 system prompt**：临时用户内容，优点是缓存友好，缺点是模型可能把它当“用户说的话”。
2. **只注入 Top3**：召回精度优先，长尾记忆可能永远不出现。
3. **2000 字预算**：卡片摘要必须短，细节要靠 `memory_detail` 工具展开。
4. **每条 pending 截 500 字**：长消息尾部会丢。
5. **一次提炼最多 2 张卡**：复杂长对话可能提炼不全。
6. **digest 默认关闭**：转生后没有“刚才聊到哪了”的摘要，只剩卡片。
7. **embedding 不在本地**：依赖智谱 API；本地的是 reranker。
8. **SQLite 暴力扫描**：几千张卡可以，万级以上需要 ANN。
9. **链接默认不参与召回**：`diffuse_enabled=false`，图谱更多是观察。
10. **不是学习模型**：记忆增强，不是能力增强；不会因为聊天自动变聪明。
11. **没有情绪/驱力/工作记忆**：这是插件层，不是完整类脑 agent。

---

## 20. 常见问题

### Q1：会消耗很多 token 吗？

- 注入 ≤2000 字符；
- 提炼是异步的，一次最多 2 张卡；
- 过滤层会拦掉纯闲聊；
- 主要成本是每轮 embedding（不是 LLM token）和提炼调用。

### Q2：记忆会无限增长吗？

不会。90 天未用且命中 <3 的卡归档；`important` 永不归档；归档不删除。

### Q3：重启后记忆会丢吗？

不会。`memory.db` 和 `soul.md` 在 `plugin_data`，重启自动加载。

### Q4：群友能看到我的私聊记忆吗？

不能。`private` 卡只给 owner/管理员；群聊只能召回 `shared`。

### Q5：转生是什么？

上下文到阈值时换新会话，清空对话历史，但卡片和灵魂保留，下一轮重新注入。

### Q6：能多机器人共用吗？

每个 AstrBot 实例独立 DB；当前不做跨实例共享。

### Q7：能迁移吗？

能。复制插件目录 + `plugin_data` 数据目录；修改 `embed_key`。

### Q8：为什么她有时“记得”，有时“不记得”？

记忆是检索式的，不是全量注入；query、权限、归档、重排、预算都会影响召回。

### Q9：怎么让她记住一件事？

说“记住……”触发显式提炼；或等她攒够 8 条/5 分钟空闲。重要内容建议用 `memory_note` 或写进 `soul.md`。

### Q10：怎么删除记忆？

让机器人调 `memory_forget`；它是软删除，可 SQL 恢复。

---

## 21. 目录、版本与协议

### 目录

```text
astrbot_plugin_echo/
├── main.py
├── metadata.yaml
├── _conf_schema.json
├── requirements.txt
├── README.md
├── CHANGELOG.md
├── config.example.json
└── LICENSE
```

### 版本

| 版本 | 说明 |
|---|---|
| 1.0.0 | 情景记忆初版：卡片 + 向量检索 + 转生 |
| 1.1.0 | bge 重排 + 缓存 + 预热 |
| 1.2.1 | 修复长会话提炼窗口取开头导致最近记忆丢失；日志打印实际提炼窗口 |
| 1.2.0 | 称呼自学习、32K 转生、链接/梦、权限、工具、指标、摘要 |

### 协议

MIT License。`LICENSE` 中的“小鲸鱼”为项目原署名，不是第三方作者。

### 致谢

- [AstrBot](https://github.com/AstrBotDevs/AstrBot)
- [智谱 AI](https://open.bigmodel.cn)
- [BAAI bge-reranker](https://github.com/FlagOpen/FlagEmbedding)
- 所有在真实群聊里被记住、被忘记、又被想起的事
