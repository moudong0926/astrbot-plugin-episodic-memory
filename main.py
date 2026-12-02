# -*- coding: utf-8 -*-
"""
情景记忆 · 转生版（Episodic Memory with Rebirth）
────────────────────────────────────────────────────────────
四层记忆：
  L0 热上下文   最近对话（AstrBot 自己的会话历史）
  L1 灵魂       核心记忆 + 大事记 + 最近卡片摘要（新会话注入）
  L2 记忆卡片   summary + metadata + embedding（检索入口）
  L3 原始细节   facts（按 card_id 外挂，不向量化）

检索：metadata pre-filter → 余弦相似度 → 三因子打分
      语义 0.7 + 时间新鲜度 0.2 + 强化度 0.1

工具：
  memory_note    手动记一张卡片（或追加事实到已有卡片）
  memory_recall  检索记忆卡片
  memory_detail  展开某张卡片的细节
  memory_forget  删除卡片
"""

import asyncio
import json
import math
import os
import re
import shutil
import sqlite3
import time
import uuid
import hashlib
from pathlib import Path

import aiohttp

import astrbot.api.event.filter as filter
from astrbot.api import llm_tool, logger, star
from astrbot.api.event import AstrMessageEvent
from astrbot.api.provider import ProviderRequest, LLMResponse
from astrbot.core.agent.message import TextPart
from astrbot.core.utils.astrbot_path import get_astrbot_data_path

PLUGIN_NAME = "astrbot_plugin_echo"
PLUGIN_DISPLAY_NAME = "回声"
OLD_PLUGIN_NAME = "astrbot_plugin_episodic_memory"

# ── 默认参数（可被插件配置覆盖）──────────────────────────────
DEFAULTS = {
    "embed_url": "https://open.bigmodel.cn/api/paas/v4/embeddings",
    "embed_key": "",
    "embed_model": "embedding-3",
    "session_gap_minutes": 30,
    "extract_every_n": 4,
    "extract_enabled": True,
    "recall_top_k": 5,
    "recall_min_score": 0.18,
    "w_semantic": 0.7,
    "w_time": 0.2,
    "w_hit": 0.1,
    "time_decay_days": 90,
    "soul_recent_cards": 5,
    "max_facts_return": 20,
    "probe_history": True,           # 临时：探测 conv.history 是否有内容
    "digest_enabled": False,          # 压缩/重置前把会话摘要落盘，之后能捞回来
    "digest_threshold": 40000,       # 上下文到这个量就提前存摘要（应小于压缩阈值）
    "reset_mode": "topic",           # topic=按话题边界重置 / token=按 token 数 / off=不重置
    "reset_min_tokens": 12000,       # 上下文小于这个数不重置（重置本身也要钱）
    "reset_max_tokens": 48000,       # 硬兜底：超过就无条件重置
    "reset_min_interval_min": 60,    # 两次重置至少间隔多少分钟
    "context_token_limit": 0,        # 0=关闭（推荐，交给框架压缩）；>0 则到点强制转生
    "recall_scan_limit": 5000,
    "rerank_enabled": True,      # 本地 bge-reranker 重排；关掉可省约 1.5GB 内存
    # ── 类脑扩展（默认全部关闭，先在日志里观察，验证通过再逐项开）──
    "links_enabled": False,      # 建链 + 记录激活日志
    "diffuse_enabled": False,    # 检索时沿链接扩散
    "dream_enabled": False,      # 夜间做梦（强化/衰减/剪枝）
    "link_min_weight": 0.4,      # 低于此权重不参与扩散
    "link_hub_degree": 40,       # 单一枢纽阈值：建链和扩散共用（防枢纽污染）
    "link_prune_weight": 0.05,   # 低于此权重直接删除
    "diffuse_max_neighbors": 2,  # 每次最多扩散几个邻居
    "loop_boost": 0.12,             # 命中"还没聊完的事"时的检索加权
    "auto_archive_enabled": True,    # 夜里把长期未用的卡归档（不删）
    "auto_archive_days": 90,         # 多久没用算"沉睡"
    "dream_rewrite_enabled": True,   # 夜里重写"事实多、摘要薄"的卡
    "dream_rewrite_max": 20,         # 每晚最多重写几张
    "cooccur_initial": 0.15,     # 共现链初始权重（要越过 0.4 的门槛）
    "cooccur_delta": 0.1,        # 每晚每次共现的增量
    "dream_hour": 22,            # 做梦时间（小时）
    "dream_minute": 50,          # 做梦时间（分钟）
    "dream_max_links": 200,      # 每晚最多调整多少条链接（额度控制）
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS cards (
    id          TEXT PRIMARY KEY,
    summary     TEXT NOT NULL,
    entities    TEXT DEFAULT '[]',
    keywords    TEXT DEFAULT '[]',
    topics      TEXT DEFAULT '[]',
    ts          INTEGER NOT NULL,
    embedding   BLOB,
    hit_count   INTEGER DEFAULT 0,
    last_used   INTEGER DEFAULT 0,
    archived    INTEGER DEFAULT 0,
    important   INTEGER DEFAULT 0,
    scope       TEXT DEFAULT 'private',
    owner_id    TEXT DEFAULT '',
    owner_name  TEXT DEFAULT '',
    type        TEXT DEFAULT 'fact',
    confidence  REAL DEFAULT 0.8
);
CREATE TABLE IF NOT EXISTS facts (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    card_id     TEXT NOT NULL,
    text        TEXT NOT NULL,
    ts          INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_facts_card ON facts(card_id);

-- ── 类脑扩展：突触（卡片之间的链接）─────────────────────
CREATE TABLE IF NOT EXISTS card_links (
    from_card   TEXT NOT NULL,
    to_card     TEXT NOT NULL,
    relation    TEXT NOT NULL DEFAULT 'cooccur',
    weight      REAL DEFAULT 0.3,
    hits        INTEGER DEFAULT 0,
    created_at  INTEGER NOT NULL,
    last_fired  INTEGER DEFAULT 0,
    PRIMARY KEY (from_card, to_card, relation)
);
CREATE INDEX IF NOT EXISTS idx_links_from ON card_links(from_card);
CREATE INDEX IF NOT EXISTS idx_links_to   ON card_links(to_card);
CREATE INDEX IF NOT EXISTS idx_links_w    ON card_links(weight);

-- ── 类脑扩展：激活日志（赫布学习的原料）─────────────────
CREATE TABLE IF NOT EXISTS recall_log (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    ts         INTEGER NOT NULL,
    umo        TEXT DEFAULT '',
    card_ids   TEXT NOT NULL,
    follow_up  INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_recall_ts ON recall_log(ts);

-- 称呼表：谁用什么称呼叫她（多个人可以用同一个称呼）
CREATE TABLE IF NOT EXISTS aliases (
    alias       TEXT NOT NULL,
    owner_id    TEXT NOT NULL,
    owner_name  TEXT DEFAULT '',
    ts          INTEGER NOT NULL,
    PRIMARY KEY (alias, owner_id)
);
CREATE INDEX IF NOT EXISTS idx_alias_owner ON aliases(owner_id);
CREATE INDEX IF NOT EXISTS idx_cards_ts ON cards(ts);
"""


def _bigrams(text: str) -> set[str]:
    if not text:
        return set()
    t = re.sub(r"\s+", "", text)
    grams = {t[i : i + 2] for i in range(len(t) - 1)}
    for w in re.findall(r"[a-zA-Z0-9_]{2,}", text):
        grams.add(w.lower())
    return grams


class EpisodicMemoryPlugin(star.Star):
    def __init__(self, context: star.Context, config: dict | None = None) -> None:
        self.context = context
        self.config = config or {}
        data_root = Path(get_astrbot_data_path())
        # 从旧插件名迁移：只复制一次，旧目录保留，失败可回滚。
        self._migrate_old_data(data_root)
        self._migrate_old_config(data_root)
        # [规范] 数据必须放在 data/plugin_data/<plugin_name>，便于迁移和审计
        self.data_dir = data_root / "plugin_data" / PLUGIN_NAME
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "memory.db"
        self.soul_file = self.data_dir / "soul.md"
        self.soul_file.touch(exist_ok=True)
        self._cfg = dict(DEFAULTS)
        self._sessions: dict[str, dict] = {}
        self._tasks: set = set()   # 持有后台任务引用，防止被 GC 回收
        self._rerank_cache: dict = {}   # 重排结果缓存（QPS 低，简单 LRU 即可）
        self._init_db()

    def _migrate_old_data(self, data_root: Path) -> None:
        """把旧 episodic_memory 数据复制到 echo，不删除旧数据。"""
        old_dir = data_root / "plugin_data" / OLD_PLUGIN_NAME
        new_dir = data_root / "plugin_data" / PLUGIN_NAME
        old_db = old_dir / "memory.db"
        new_db = new_dir / "memory.db"
        if not old_db.exists() or new_db.exists():
            return
        try:
            new_dir.mkdir(parents=True, exist_ok=True)
            # 用 SQLite backup API，保证 WAL 状态下也拿到一致快照。
            src = sqlite3.connect(f"file:{old_db}?mode=ro", uri=True, timeout=10)
            dst = sqlite3.connect(str(new_db), timeout=10)
            try:
                src.backup(dst)
            finally:
                dst.close()
                src.close()
            old_soul = old_dir / "soul.md"
            if old_soul.exists():
                shutil.copy2(old_soul, new_dir / "soul.md")
            logger.info(
                f"[echo] 已从旧插件数据迁移到 {PLUGIN_NAME}；旧目录保留在 {old_dir}"
            )
        except Exception as e:
            logger.warning(f"[echo] 旧数据迁移失败，将使用新空库: {e}")

    def _migrate_old_config(self, data_root: Path) -> None:
        """沿用旧配置里的 API key 等值；新配置显式填写的优先。"""
        old_cfg = data_root / "config" / f"{OLD_PLUGIN_NAME}_config.json"
        if not old_cfg.exists():
            return
        try:
            with old_cfg.open("r", encoding="utf-8-sig") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                return
            for k, v in data.items():
                try:
                    if k not in self.config or self.config.get(k) in ("", None):
                        self.config[k] = v
                except Exception:
                    pass
            logger.info("[echo] 已合并旧插件配置（新配置优先）")
        except Exception as e:
            logger.debug(f"[echo] 旧配置迁移失败: {e}")

    async def initialize(self):
        self._migrate_links()
        self._ensure_loops()
        self._ensure_metrics()
        self._ensure_digest()
        self._ensure_errors()
        try:
            with self._conn() as c:
                cols = [r[1] for r in c.execute("PRAGMA table_info(dream_log)").fetchall()]
                if cols and "once" not in cols:
                    c.execute("ALTER TABLE dream_log ADD COLUMN once INTEGER DEFAULT 0")
                    logger.info("[episodic] dream_log 已补 once 列")
        except Exception as e:
            logger.debug(f"[episodic] dream_log 迁移失败: {e}")
        """启动预热：提前加载重排模型，避免第一条消息卡 2~3 秒。"""
        try:
            await asyncio.to_thread(self._get_reranker)
            logger.info("[episodic] 重排模型预热完成")
        except Exception as e:
            logger.warning(f"[episodic] 重排模型预热失败: {e}")

    # ── 配置 ────────────────────────────────────────────────
    def _cfg_get(self, key):
        try:
            c = self.config or {}
            if key in c and c[key] not in ("", None):
                return c[key]
        except Exception:
            logger.debug(f"[episodic] 忽略异常 L196")
        return self._cfg.get(key)

    # ── 数据库 ──────────────────────────────────────────────
    def _conn(self):
        c = sqlite3.connect(str(self.db_path), timeout=10)
        c.row_factory = sqlite3.Row
        return c

    def _init_db(self):
        with self._conn() as c:
            c.executescript(SCHEMA)
            cols = [r[1] for r in c.execute("PRAGMA table_info(cards)")]
            if "scope" not in cols:
                c.execute("ALTER TABLE cards ADD COLUMN scope TEXT DEFAULT 'private'")
            if "owner_id" not in cols:
                c.execute("ALTER TABLE cards ADD COLUMN owner_id TEXT DEFAULT ''")
            if "owner_name" not in cols:
                c.execute("ALTER TABLE cards ADD COLUMN owner_name TEXT DEFAULT ''")
            if "type" not in cols:
                c.execute("ALTER TABLE cards ADD COLUMN type TEXT DEFAULT 'fact'")
            if "confidence" not in cols:
                c.execute("ALTER TABLE cards ADD COLUMN confidence REAL DEFAULT 0.8")
            # 迁移旧 aliases 表（旧版 alias 是单主键，多人不能共用同一称呼）
            try:
                ai = [r[1] for r in c.execute("PRAGMA table_info(aliases)")]
                pk = [r[1] for r in c.execute("PRAGMA table_info(aliases)") if r[5]]
                if len(pk) == 1 and "alias" in pk:
                    logger.info("[episodic] 迁移 aliases 表：改为 (alias, owner_id) 联合主键")
                    c.execute("ALTER TABLE aliases RENAME TO aliases_old")
                    c.execute(
                        "CREATE TABLE aliases (alias TEXT NOT NULL, owner_id TEXT NOT NULL, "
                        "owner_name TEXT DEFAULT '', ts INTEGER NOT NULL, PRIMARY KEY (alias, owner_id))"
                    )
                    c.execute(
                        "INSERT OR IGNORE INTO aliases(alias, owner_id, owner_name, ts) "
                        "SELECT alias, owner_id, owner_name, ts FROM aliases_old"
                    )
                    c.execute("DROP TABLE aliases_old")
                    c.execute("CREATE INDEX IF NOT EXISTS idx_alias_owner ON aliases(owner_id)")
            except Exception as e:
                logger.warning(f"[episodic] aliases 迁移失败（可忽略）: {e}")

    def _maybe_archive(self) -> int:
        """[遗忘机制] 长时间未用 + 命中 < 3 的卡片归档（不删，只是不再被检索）。

        判断依据是「最后使用时间」而不是「创建时间」——
        一张 100 天前创建、昨天刚用过的卡片不应该被归档。
        important=1 的卡永不归档。
        """
        if not self._cfg_get("auto_archive_enabled"):
            return 0
        days = float(self._cfg_get("auto_archive_days") or 90)
        cutoff = int((time.time() - days * 86400) * 1000)
        try:
            with self._conn() as c:
                rows = c.execute(
                    "SELECT id FROM cards WHERE archived=0 "
                    "AND COALESCE(important,0)=0 "
                    "AND COALESCE(NULLIF(last_used,0), ts) < ? "
                    "AND COALESCE(hit_count,0) < 3 LIMIT 200",
                    (cutoff,),
                ).fetchall()
                ids = [r["id"] for r in rows]
                if not ids:
                    return 0
                c.executemany("UPDATE cards SET archived=1 WHERE id=?",
                              [(i,) for i in ids])
                # 留痕：健康面板能看到"机器自己归档了哪些"
                try:
                    c.execute("CREATE TABLE IF NOT EXISTS health_actions "
                              "(id INTEGER PRIMARY KEY AUTOINCREMENT, ts INTEGER, "
                              "kind TEXT, a TEXT, b TEXT, detail TEXT)")
                    now = int(time.time() * 1000)
                    c.executemany(
                        "INSERT INTO health_actions(ts,kind,a,b,detail) VALUES(?,'auto_archive',?,'',?)",
                        [(now, i, f"超过 {int(days)} 天未用且命中<3") for i in ids],
                    )
                except Exception:
                    logger.debug(f"[episodic] 忽略异常 L275")
            logger.info(f"[episodic] 自动归档 {len(ids)} 张长期未用卡片（遗忘，非删除）")
            return len(ids)
        except Exception as e:
            logger.debug(f"[episodic] 自动归档失败: {e}")
            return 0

    def _admin_ids(self) -> set[str]:
        """AstrBot 配置里的管理员 QQ 集合。"""
        try:
            cfg = self.context.get_config() or {}
            return {str(x).strip() for x in (cfg.get("admins_id") or []) if str(x).strip()}
        except Exception:
            return set()

    def _can_modify(self, event, card_owner: str) -> bool:
        """能否修改某张卡片：自己的可以；管理员可以改任何人；非管理员不能改管理员的。"""
        sender = str(getattr(event, "get_sender_id", lambda: "")() or "").strip()
        owner = str(card_owner or "").strip()
        if self._is_owner(event):
            return True
        if owner in self._admin_ids():
            return False
        return owner == sender

    _TAG_STOP = {
        "说的", "记得", "我的", "你的", "他的", "她的", "这个", "那个", "一个",
        "现在", "今天", "昨天", "明天", "时候", "东西", "事情", "知道", "觉得",
        "可以", "应该", "可能", "不是", "就是", "还有", "什么", "怎么", "因为",
        "所以", "但是", "如果", "然后", "已经", "一下", "一点", "有点", "真的",
        "说话", "聊天", "提到", "表示", "认为", "感觉", "看到", "听到", "告诉",
    }

    _TYPE_KEYWORDS = {
        "rule": ["以后", "不要", "必须", "记住", "别忘了", "你得", "禁止", "只能", "不准", "不许"],
        "preference": ["喜欢", "爱", "讨厌", "不喜欢", "偏好", "习惯"],
        "emotion": ["烦", "开心", "难过", "生气", "爽", "累", "崩溃"],
    }

    def _classify_type(self, summary: str, llm_type: str = "") -> str:
        """三层分类：LLM 非 fact 就信它；否则用关键词兜底。"""
        t = (llm_type or "").strip().lower()
        if t in ("preference", "rule", "emotion"):
            return t
        text = summary or ""
        for kw_type, kws in self._TYPE_KEYWORDS.items():
            if any(k in text for k in kws):
                return kw_type
        return "fact"

    _CHATTER = re.compile(
        r"^[\s哈呵嘿嗯哦噢啊呀吧啦呢了噢喔耶…。，！？、~～\.\,\!\?\s]+$"
        r"|^(在吗|在不在|好的?|嗯+|哈哈+|草+|牛|6|666|？{2,}|。{3,})$"
    )

    def _worth_extracting(self, turns) -> bool:
        """过滤层：纯闲聊 / 太短 / 无信息量 → 不提炼，省 API。"""
        user_texts = [str(t.get("text") or "").strip() for t in turns if t.get("role") == "user"]
        text = " ".join(user_texts).strip()
        if len(text) < 8:
            return False
        if self._CHATTER.match(text):
            return False
        if not re.search(r"\d|[A-Za-z]{3,}|[\u4e00-\u9fa5]{4,}", text):
            return False
        return True

    _CLOSING = re.compile(
        r"^(好的?|好|行|可以|谢谢|谢|嗯+|ok|okay|懂了|明白|知道了|收到|就这样|没事了|行吧|好嘞|多谢|辛苦了)$",
        re.I,
    )

    def _topic_closed(self, turns) -> bool:
        """触发层·话题终结：最近 3 条用户消息里至少 2 条是收尾语或短句。"""
        users = [str(t.get("text") or "").strip() for t in turns if t.get("role") == "user"]
        if len(users) < 2:
            return False
        last3 = users[-3:]
        closing = sum(1 for u in last3 if self._CLOSING.match(u) or len(u) <= 4)
        return closing >= 2

    async def _idle_extract(self, umo: str, gap: float = 300):
        """触发层·会话结束：gap 秒无新消息 → 触发提炼。"""
        try:
            await asyncio.sleep(gap)
        except asyncio.CancelledError:
            return
        st = self._st(umo)
        turns = st["pending"][:]
        if not turns:
            return
        st["pending"] = []
        if not self._worth_extracting(turns):
            logger.debug("[episodic] 会话结束触发，但过滤层判定无信息量")
            return
        logger.info("[episodic] 会话结束触发提炼（5 分钟无消息）")
        try:
            await self._extract(
                umo,
                turns,
                st.get("last_scope") or "shared",
                st.get("last_owner_id") or "",
                st.get("last_owner_name") or "",
            )
        except Exception as e:
            # 提炼失败 → 把这批对话放回 pending，避免静默丢记忆
            st["pending"] = turns + st["pending"]
            logger.warning(f"[episodic] 会话结束提炼失败，已回滚 pending（{len(turns)} 条）: {e}")

    def _norm_keywords(self, kws, entities=None) -> list:
        """关键词归一化：去重、去数字、去实体重复、限长限量。

        目标不是"描述这张卡"，而是"能被别的卡复用"——一次性短语对检索毫无价值。
        """
        import re as _re
        out = []
        seen = set()
        ents = set()
        for e in (entities or []):
            s = str(e).strip()
            if s:
                ents.add(s.lower())
                # 「东（QQ 123）」这种人名，拆出名本身
                m = _re.match(r"^(.+?)[（(]", s)
                if m:
                    ents.add(m.group(1).strip().lower())
        known = getattr(self, "_tag_df", {}) or {}
        for k in (kws or []):
            s = str(k).strip().strip('",[]').strip()
            if not s:
                continue
            if len(s) > 8:                      # 太长的一定是句子片段
                continue
            if s in self._TAG_STOP:             # "说的/记得/我的"这类泛化词
                continue
            if s.endswith(("的", "了", "吗", "呢", "吧", "啊")):
                continue
            # 新标签限 6 字；词表里的老标签放宽到 8（向后兼容）
            # 英文/技术名词（SnowLuma、astrbot、win32-x64）不受 6 字限制
            _latin = bool(_re.fullmatch(r"[A-Za-z0-9_.\- ]{1,12}", s))
            if len(s) > 6 and s not in known and not _latin:
                continue
            if _re.search(r"\d", s):                 # 带数字的多半是一次性细节（6点/加6/QQ号）
                continue
            if _re.fullmatch(r"[A-Za-z]{1,2}", s):   # 单字母
                continue
            low = s.lower()
            if low in seen or low in ents:       # 与实体重复
                continue
            seen.add(low)
            out.append(s)
            if len(out) >= 4:                    # 每张卡最多 4 个
                break
        return out
    def _sanitize_entities(self, entities, sender_id: str, sender_name: str = "") -> list:
        """[防伪装] 只拦「昵称撞脸发言人但 QQ 不同」的实体。

        注意：别人提到第三方（如「东是管理员」）是合法信息，不能一律丢弃，
        否则会丢掉真实的关系记忆。只有「A 用 B 的昵称 + B 的 QQ」才判为伪装。
        """
        sender = str(sender_id or "").strip()
        sname = str(sender_name or "").strip()
        out = []
        for e in entities or []:
            e = str(e).strip()
            if not e:
                continue
            ids = re.findall(r"\d{6,12}", e)
            if ids and any(i != sender for i in ids):
                # 剥掉括号里的 QQ，取昵称部分
                name = re.sub(r"[（(].*?[）)]", "", e).strip()
                spoof = bool(sname) and bool(name) and (
                    name == sname or name in sname or sname in name
                )
                if spoof:
                    logger.warning(
                        f"[episodic] 拦截伪装实体: {e} (sender={sender}/{sname})"
                    )
                    continue
                # 否则是「提到别人」→ 保留，但标注为他人
                if not e.endswith("[他人]"):
                    e = f"{e}[他人]"
            out.append(e)
        return out[:10]

    def _is_owner(self, event) -> bool:
        """只认 admins_id 配置里的 QQ。

        注意：不能看 event.role —— 在 aiocqhttp 下那是「群角色」（群主/管理员/成员），
        把群管理员当成机器人管理员会导致任何群管理都能改别人的记忆卡片。
        """
        try:
            sender = str(getattr(event, "get_sender_id", lambda: "")() or "").strip()
            return bool(sender) and sender in self._admin_ids()
        except Exception:
            return False

    @staticmethod
    def _session_scope(event_or_umo) -> str:
        """优先用消息类型判断，退化时再按 umo 字符串猜。"""
        try:
            mt = getattr(event_or_umo, "get_message_type", None)
            if callable(mt):
                return "shared" if "group" in str(mt()).lower() else "private"
        except Exception:
            logger.debug(f"[episodic] 忽略异常 L480")
        return "shared" if "GroupMessage" in str(event_or_umo) else "private"

    # ── 灵魂（核心记忆 + 大事记）─────────────────────────────
    def _read_soul(self) -> str:
        try:
            return self.soul_file.read_text(encoding="utf-8")[:3072]
        except Exception:
            return ""

    def _write_soul(self, text: str):
        self.soul_file.write_text(str(text or "")[:3072], encoding="utf-8")

    # ── 向量 ────────────────────────────────────────────────
    def _http(self) -> aiohttp.ClientSession:
        """复用长连接（避免每条消息都做一次 TLS 握手，省 100~200ms）。"""
        s = getattr(self, "_http_session", None)
        if s is None or s.closed:
            s = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=30),
                connector=aiohttp.TCPConnector(limit=8, ttl_dns_cache=300),
            )
            self._http_session = s
        return s

    async def terminate(self):
        # 退出前把激活日志缓冲刷盘，避免丢最后一次数据
        try:
            self._flush_recall()
        except Exception:
            logger.debug(f"[episodic] 忽略异常 L510")
        s = getattr(self, "_http_session", None)
        if s is not None and not s.closed:
            try:
                await s.close()
            except Exception:
                logger.debug(f"[episodic] 忽略异常 L516")

    async def _embed(self, text: str):
        key = str(self._cfg_get("embed_key") or "").strip()
        if not key:
            return None
        url = str(self._cfg_get("embed_url"))
        model = str(self._cfg_get("embed_model"))
        try:
            s = self._http()
            async with s.post(
                url,
                headers={"Authorization": f"Bearer {key}"},
                json={"model": model, "input": text[:2000]},
            ) as r:
                if r.status != 200:
                    logger.warning(f"[episodic] embedding HTTP {r.status}")
                    return None
                j = await r.json()
                return j["data"][0]["embedding"]
        except Exception as e:
            self._note_error("embed_fail", e)
            return None

    @staticmethod
    def _cos(a, b) -> float:
        if not a or not b:
            return 0.0
        n = min(len(a), len(b))
        dot = sum(a[i] * b[i] for i in range(n))
        na = math.sqrt(sum(x * x for x in a[:n]))
        nb = math.sqrt(sum(x * x for x in b[:n]))
        if na == 0 or nb == 0:
            return 0.0
        return dot / (na * nb)

    @staticmethod
    def _pack(vec):
        return json.dumps(vec).encode("utf-8") if vec else None

    @staticmethod
    def _unpack(blob):
        if not blob:
            return None
        try:
            return json.loads(blob.decode("utf-8"))
        except Exception:
            return None

    # ── 卡片写入 ────────────────────────────────────────────
    async def _upsert_card(
        self,
        summary: str,
        entities=None,
        keywords=None,
        topics=None,
        facts=None,
        card_id: str | None = None,
        important: bool = False,
        scope: str = "private",
        owner_id: str = "",
        owner_name: str = "",
        card_type: str = "fact",
        confidence: float = 0.8,
    ) -> str:
        now = int(time.time() * 1000)
        # [关键词] 归一化：去重、去数字、去实体重复、限 4 个
        try:
            keywords = self._norm_keywords(keywords, entities)
        except Exception:
            keywords = keywords or []
        vec = await self._embed(summary)

        # [归档层] 向量去重：相似度 >= 0.85 → 合并到旧卡片，防止记忆膨胀
        near = []          # 相似但不够合并的卡片（0.72~0.85）→ 用来建链
        if not card_id and vec:
            best_id, best_sim = None, 0.0
            with self._conn() as c:
                rows = c.execute("SELECT id, embedding FROM cards WHERE archived=0").fetchall()
            for r in rows:
                ov = self._unpack(r["embedding"])
                if ov:
                    s = self._cos(vec, ov)
                    if s > best_sim:
                        best_sim, best_id = s, r["id"]
                    if 0.72 <= s < 0.85:
                        near.append((s, r["id"]))
            if best_id and best_sim >= 0.85:
                logger.info(f"[episodic] 向量去重命中 {best_sim:.2f} → 合并到 {best_id}")
                card_id = best_id

        with self._conn() as c:
            if card_id:
                row = c.execute("SELECT id, summary, ts FROM cards WHERE id=?", (card_id,)).fetchone()
                if row:
                    # [保护] 新摘要明显更短（信息更少）就保留旧摘要
                    _old_sum = str(row["summary"] or "")
                    if _old_sum and len(summary) < len(_old_sum) * 0.8:
                        logger.debug(f"[episodic] 新摘要更短，保留旧摘要（{len(summary)} < {len(_old_sum)}）")
                        summary = _old_sum
                    c.execute(
                        "UPDATE cards SET summary=?, entities=?, keywords=?, topics=?, embedding=?, "
                        "scope=CASE WHEN scope='private' OR ?='private' THEN 'private' ELSE 'shared' END, "
                        "important=MAX(COALESCE(important,0), ?), type=?, confidence=?, "
                        "ts=COALESCE(NULLIF(ts,0), ?) "
                        "WHERE id=?",
                        (
                            summary,
                            json.dumps(entities or [], ensure_ascii=False),
                            json.dumps(keywords or [], ensure_ascii=False),
                            json.dumps(topics or [], ensure_ascii=False),
                            self._pack(vec),
                            scope,
                            1 if important else 0,
                            card_type,
                            confidence,
                            now,
                            card_id,
                        ),
                    )
                    # [去重] 已有事实先取出来，和新事实比二元组相似度
                    try:
                        _old_facts = [
                            r["text"] for r in c.execute(
                                "SELECT text FROM facts WHERE card_id=?", (card_id,)
                            ).fetchall()
                        ]
                    except Exception:
                        _old_facts = []
                    _added = 0
                    for f in facts or []:
                        _ft = str(f)[:1000].strip()
                        if not _ft:
                            continue
                        _fg = _bigrams(_ft)
                        _dup = False
                        for _of in _old_facts:
                            _og = _bigrams(_of)
                            if not _fg or not _og:
                                continue
                            _j = len(_fg & _og) / len(_fg | _og)
                            if _j >= 0.75:
                                _dup = True
                                break
                        if _dup:
                            continue
                        c.execute(
                            "INSERT INTO facts(card_id, text, ts) VALUES(?,?,?)",
                            (card_id, _ft, now),
                        )
                        _old_facts.append(_ft)
                        _added += 1
                    if _added < len(facts or []):
                        logger.debug(f"[episodic] 事实去重：跳过 {len(facts or []) - _added} 条")
                    return card_id
            cid = card_id or ("card_" + uuid.uuid4().hex[:12])
            c.execute(
                "INSERT INTO cards(id,summary,entities,keywords,topics,ts,embedding,hit_count,last_used,archived,important,scope,owner_id,owner_name,type,confidence) "
                "VALUES(?,?,?,?,?,?,?,0,0,0,?,?,?,?,?,?)",
                (
                    cid,
                    summary,
                    json.dumps(entities or [], ensure_ascii=False),
                    json.dumps(keywords or [], ensure_ascii=False),
                    json.dumps(topics or [], ensure_ascii=False),
                    now,
                    self._pack(vec),
                    1 if important else 0,
                    scope,
                    owner_id,
                    owner_name,
                    card_type,
                    confidence,
                ),
            )
            for f in facts or []:
                c.execute(
                    "INSERT INTO facts(card_id, text, ts) VALUES(?,?,?)",
                    (cid, str(f)[:1000], now),
                )
        # [类脑] 新卡片 → 和最近的相似卡片建突触（0.72~0.85，够像但还没到合并线）
        if near and self._cfg_get("links_enabled"):
            for sim, oid in sorted(near, reverse=True)[:2]:
                # 双向不对称：正向强、反向弱（启动效应：医生→护士 比 护士→医生 强）
                self._link_bump(cid, oid, "same_topic", initial=sim)
                self._link_bump(oid, cid, "same_topic", initial=sim * 0.7)
        return cid

    # ── 检索 ────────────────────────────────────────────────
    def _score(self, sem: float, ts: int, hit: int) -> float:
        now = time.time()
        days = max(0.0, (now - ts / 1000) / 86400)
        decay = float(self._cfg_get("time_decay_days") or 90)
        fresh = math.exp(-days / max(1.0, decay))
        reinf = min(1.0, math.log1p(max(0, hit)) / math.log(20))
        return (
            float(self._cfg_get("w_semantic")) * sem
            + float(self._cfg_get("w_time")) * fresh
            + float(self._cfg_get("w_hit")) * reinf
        )

    def _ensure_tag_df(self):
        """标签词频（document frequency），用于判断一个标签是否"稀有"。"""
        now = time.time()
        if getattr(self, "_tag_df", None) is not None and now - getattr(self, "_tag_df_ts", 0) < 1800:
            return
        df = {}
        try:
            with self._conn() as c:
                rows = c.execute("SELECT keywords FROM cards WHERE archived=0").fetchall()
            for (k,) in rows:
                try:
                    arr = json.loads(k or "[]")
                except Exception:
                    continue
                if not isinstance(arr, list):
                    continue
                for t in set(str(x).strip() for x in arr if str(x).strip()):
                    df[t] = df.get(t, 0) + 1
        except Exception:
            df = {}
        self._tag_df = df
        self._tag_df_ts = now

    async def _recall(self, query: str, top_k: int | None = None, owner: bool = False, umo: str = ""):
        query = (query or "").strip()
        if not query:
            return []
        top_k = int(top_k or self._cfg_get("recall_top_k") or 5)
        qvec = await self._embed(query)
        qgrams = _bigrams(query)

        self._ensure_tag_df()

        scan = int(self._cfg_get("recall_scan_limit") or 5000)
        with self._conn() as c:
            if owner:
                rows = c.execute(
                    "SELECT * FROM cards WHERE archived=0 ORDER BY ts DESC LIMIT ?",
                    (scan,),
                ).fetchall()
            else:
                rows = c.execute(
                    "SELECT * FROM cards WHERE archived=0 AND scope='shared' ORDER BY ts DESC LIMIT ?",
                    (scan,),
                ).fetchall()

        loops_hint = []
        if umo:
            for _lp in self._loops_active(umo)[:5]:
                loops_hint.extend(_lp["keywords"])

        candidates = []
        for r in rows:
            entities = json.loads(r["entities"] or "[]")
            keywords = json.loads(r["keywords"] or "[]")
            text = (r["summary"] or "") + " " + " ".join(entities + keywords)
            grams = _bigrams(text)
            overlap = len(qgrams & grams) / max(1, len(qgrams)) if qgrams else 0
            sem = self._cos(qvec, self._unpack(r["embedding"])) if qvec else overlap
            # 预过滤：实体/关键词命中（含二元组粗匹配）或 二元组重合 或 语义足够高
            hit_tag = False
            for t in entities + keywords:
                if not t:
                    continue
                if t in query or (qgrams and (_bigrams(t) & qgrams)):
                    hit_tag = True
                    break
            if not hit_tag and overlap < 0.12 and sem < 0.35:
                continue
            s = self._score(sem, r["ts"], r["hit_count"] or 0)
            # [未聊完的事] 命中你上次没聊完的话题 → 提权（最多加一次）
            if loops_hint:
                _blob = (r["summary"] or "") + " " + " ".join(entities + keywords)
                if any(kw and kw in _blob for kw in loops_hint):
                    s += float(self._cfg_get("loop_boost") or 0.12)
            # [标签] 命中的标签越"稀有"，加分越重（常见标签如"称呼"不说明什么）
            if hit_tag:
                w_tag = float(self._cfg_get("w_tag") or 0.0)
                if w_tag > 0:
                    rare = 0
                    for t in keywords:
                        t = str(t or "").strip()
                        if len(t) >= 2 and t in query and (self._tag_df.get(t) or 999) <= 25:
                            rare += 1
                    if rare:
                        s += w_tag * min(1.0, 0.5 + 0.25 * rare)
            candidates.append((s, r))

        candidates.sort(key=lambda x: x[0], reverse=True)
        picked = candidates[:top_k]
        # 注意：这里不更新 hit_count —— 候选 ≠ 实际注入。
        # 由调用方（inject_memory，重排之后）调 _touch_cards() 才计一次"被想起"。
        return [
            {
                "id": r["id"],
                "summary": r["summary"],
                "entities": json.loads(r["entities"] or "[]"),
                "keywords": json.loads(r["keywords"] or "[]"),
                "topics": json.loads(r["topics"] or "[]"),
                "ts": r["ts"],
                "score": round(s, 3),
            }
            for s, r in picked
        ]

    # ── 实战指标（不是虚荣指标）─────────────────────────────
    _M_KEYS = ("q", "recalled", "injected", "diff_calls", "diff_added", "revived")

    def _bump(self, key: str, n: int = 1):
        try:
            m = getattr(self, "_m", None)
            if m is None:
                m = {k: 0 for k in self._M_KEYS}
                self._m = m
            m[key] = int(m.get(key, 0)) + int(n)
        except Exception:
            logger.debug(f"[episodic] 忽略异常 L833")

    def _flush_metrics(self):
        """把今天的计数写进 metrics_daily（UPSERT，重启不丢）。"""
        try:
            m = getattr(self, "_m", None)
            if not m or not any(m.values()):
                return
            day = time.strftime("%Y-%m-%d")
            with self._conn() as c:
                c.execute(
                    "CREATE TABLE IF NOT EXISTS metrics_daily ("
                    "day TEXT PRIMARY KEY, q INTEGER, recalled INTEGER, "
                    "injected INTEGER, diff_calls INTEGER, diff_added INTEGER, "
                    "revived INTEGER)"
                )
                row = c.execute("SELECT * FROM metrics_daily WHERE day=?", (day,)).fetchone()
                vals = [int(m.get(k, 0)) for k in self._M_KEYS]
                if row:
                    c.execute(
                        "UPDATE metrics_daily SET q=q+?, recalled=recalled+?, "
                        "injected=injected+?, diff_calls=diff_calls+?, "
                        "diff_added=diff_added+?, revived=revived+? WHERE day=?",
                        (*vals, day),
                    )
                else:
                    c.execute(
                        "INSERT INTO metrics_daily(day,q,recalled,injected,"
                        "diff_calls,diff_added,revived) VALUES(?,?,?,?,?,?,?)",
                        (day, *vals),
                    )
            self._m = {k: 0 for k in self._M_KEYS}
        except Exception as e:
            logger.debug(f"[episodic] 指标落库失败: {e}")

    def _touch_cards(self, card_ids: list):
        """把「真正被注入」的卡片记为一次命中（强化 hit_count + last_used）。"""
        ids = [str(x) for x in (card_ids or []) if x]
        if not ids:
            return
        now = int(time.time() * 1000)
        try:
            with self._conn() as c:
                for cid in ids:
                    # 复活判定：上一次被用是 30 天前（或从没用过且卡本身很老）
                    try:
                        prev = c.execute(
                            "SELECT last_used, hit_count, ts FROM cards WHERE id=?", (cid,)
                        ).fetchone()
                        if prev:
                            last = int(prev["last_used"] or 0) or int(prev["ts"] or 0)
                            if last and (now - last) > 30 * 86400000:
                                self._bump("revived")
                    except Exception:
                        logger.debug(f"[episodic] 忽略异常 L887")
                    c.execute(
                        "UPDATE cards SET hit_count=COALESCE(hit_count,0)+1, last_used=? WHERE id=?",
                        (now, cid),
                    )
        except Exception as e:
            logger.debug(f"[episodic] 更新命中计数失败: {e}")

    # ══════════════════════════════════════════════════════════
    # 类脑扩展：突触（card_links）+ 激活日志（recall_log）
    # ══════════════════════════════════════════════════════════

    def _kv_get(self, key: str, default: str = "") -> str:
        try:
            with self._conn() as c:
                r = c.execute("SELECT val FROM kv WHERE key=?", (key,)).fetchone()
            return str(r["val"]) if r else default
        except Exception:
            return default

    def _kv_set(self, key: str, val: str):
        try:
            with self._conn() as c:
                c.execute(
                    "INSERT INTO kv(key,val,ts) VALUES(?,?,?) "
                    "ON CONFLICT(key) DO UPDATE SET val=?, ts=?",
                    (key, str(val), int(time.time() * 1000), str(val), int(time.time() * 1000)),
                )
        except Exception as e:
            logger.debug(f"[episodic] kv 写失败: {e}")

    def _ensure_errors(self):
        """失败计数表：不刷日志，但能查。"""
        try:
            with self._conn() as c:
                c.execute(
                    "CREATE TABLE IF NOT EXISTS silent_errors ("
                    "key TEXT PRIMARY KEY, count INTEGER DEFAULT 0, "
                    "last_ts INTEGER, last_msg TEXT)"
                )
                c.execute(
                    "CREATE TABLE IF NOT EXISTS kv ("
                    "key TEXT PRIMARY KEY, val TEXT, ts INTEGER)"
                )
                c.execute(
                    "CREATE TABLE IF NOT EXISTS history_probe ("
                    "id INTEGER PRIMARY KEY AUTOINCREMENT, ts INTEGER, umo TEXT, "
                    "raw_len INTEGER, msgs INTEGER, parse_ok INTEGER, token_usage INTEGER)"
                )
        except Exception as e:
            logger.debug(f"[episodic] 建 silent_errors 失败: {e}")

    def _note_error(self, key: str, err, level: str = "warning"):
        """记一次失败：入库计数 + 同一 key 10 分钟最多喊一次。"""
        try:
            now = int(time.time() * 1000)
            if not isinstance(getattr(self, "_err_warn", None), dict):
                self._err_warn = {}
            with self._conn() as c:
                c.execute(
                    "INSERT INTO silent_errors(key,count,last_ts,last_msg) VALUES(?,1,?,?) "
                    "ON CONFLICT(key) DO UPDATE SET count=count+1, last_ts=?, last_msg=?",
                    (key, now, str(err)[:300], now, str(err)[:300]),
                )
                row = c.execute("SELECT count FROM silent_errors WHERE key=?", (key,)).fetchone()
            total = int(row["count"]) if row else 1
            if time.time() - float(self._err_warn.get(key, 0)) > 600:
                self._err_warn[key] = time.time()
                msg = f"[episodic] {key} 失败（累计 {total} 次）: {err}"
                if level == "info":
                    logger.info(msg)
                else:
                    logger.warning(msg)
        except Exception as e:
            logger.debug(f"[episodic] 记录失败失败: {e}")

    def _ensure_digest(self):
        """会话摘要表：压缩/重置前把「刚才聊了什么」落盘，之后能捞回来。"""
        try:
            with self._conn() as c:
                c.execute(
                    "CREATE TABLE IF NOT EXISTS session_digest ("
                    "id INTEGER PRIMARY KEY AUTOINCREMENT, umo TEXT, cid TEXT, "
                    "ts INTEGER, text TEXT)"
                )
                c.execute("CREATE INDEX IF NOT EXISTS idx_digest_umo ON session_digest(umo, ts)")
        except Exception as e:
            logger.debug(f"[episodic] 建 session_digest 失败: {e}")

    def _save_digest(self, umo: str, cid: str, text: str):
        try:
            with self._conn() as c:
                c.execute(
                    "INSERT INTO session_digest(umo, cid, ts, text) VALUES(?,?,?,?)",
                    (umo, str(cid or ""), int(time.time() * 1000), text),
                )
        except Exception as e:
            logger.debug(f"[episodic] 存摘要失败: {e}")

    def _recent_digest(self, umo: str, hours: int = 12) -> str:
        try:
            cutoff = int((time.time() - hours * 3600) * 1000)
            with self._conn() as c:
                r = c.execute(
                    "SELECT text FROM session_digest WHERE umo=? AND ts>=? "
                    "ORDER BY ts DESC LIMIT 1", (umo, cutoff)
                ).fetchone()
            return str(r["text"]).strip() if r else ""
        except Exception:
            return ""

    async def _make_digest(self, umo: str, cid: str, conv) -> str:
        """把当前会话压成 200 字摘要。失败就返回空，不影响主流程。"""
        try:
            raw = str(getattr(conv, "history", "") or "")
            if not raw:
                return ""
            try:
                hist = json.loads(raw)
            except Exception:
                hist = []
            if not isinstance(hist, list) or not hist:
                return ""
            lines = []
            for m in hist[-60:]:
                role = m.get("role", "")
                parts = m.get("content") or []
                txt = " ".join(
                    c.get("text", "") if isinstance(c, dict) else str(c) for c in parts
                )
                txt = re.sub(r"<system_reminder>.*?</system_reminder>", "", txt, flags=re.S).strip()
                if txt:
                    lines.append(("她：" if role == "assistant" else "") + txt[:200])
            convo = "\n".join(lines)[-6000:]
            if len(convo) < 50:
                return ""
            provider = await self.context.get_using_provider_async(umo)
            if not provider:
                return ""
            prompt = (
                "把下面这段群聊压成一段 200 字以内的摘要，供下一次对话开头回想。\n"
                "必须保留：①在聊什么事 ②谁说了什么关键的话（带名字）③还有什么没解决。\n"
                "不要评价、不要总结感受、不要写「用户/助手」，直接用名字。\n\n"
                + convo
                + "\n\n只输出摘要本身。"
            )
            resp = await provider.text_chat(prompt=prompt, session_id=f"dg-{uuid.uuid4().hex[:8]}")
            text = (getattr(resp, "completion_text", "") or "").strip()
            text = re.sub(r"\s+", " ", text)[:400]
            if len(text) < 20:
                return ""
            self._save_digest(umo, cid, text)
            logger.info(f"[episodic] 已落盘会话摘要（{len(text)} 字）")
            return text
        except Exception as e:
            self._note_error("digest_fail", e)
            return ""

    def _probe_history(self, umo: str, conv, usage: int):
        """一次性探测：AstrBot 到底给不给 QQ 会话的 history。

        每会话 30 分钟最多打一行，避免刷屏。
        """
        if not self._cfg_get("probe_history"):
            return
        try:
            if not isinstance(getattr(self, "_probe_ts", None), dict):
                self._probe_ts = {}
            now = time.time()
            if now - float(self._probe_ts.get(umo, 0)) < 1800:
                return
            self._probe_ts[umo] = now
            raw = str(getattr(conv, "history", "") or "") if conv else ""
            detail = ""
            if raw:
                try:
                    hist = json.loads(raw)
                    if isinstance(hist, list) and hist:
                        roles = [str(m.get("role") or "") for m in hist if isinstance(m, dict)]
                        detail = f"msgs={len(hist)} roles={roles[-3:]}"
                    else:
                        detail = f"parsed_type={type(hist).__name__}"
                except Exception as e:
                    detail = f"parse_fail={type(e).__name__}"
            logger.info(
                f"[episodic] history 探测｜len={len(raw)}｜{detail or '空'}｜token_usage={usage}"
            )
            try:
                _msgs = 0
                _ok = 0
                if raw:
                    try:
                        _h = json.loads(raw)
                        if isinstance(_h, list):
                            _msgs = len(_h)
                            _ok = 1
                    except Exception as e:
                        self._note_error("probe_parse_fail", e)
                with self._conn() as c:
                    c.execute(
                        "INSERT INTO history_probe(ts,umo,raw_len,msgs,parse_ok,token_usage) "
                        "VALUES(?,?,?,?,?,?)",
                        (int(time.time() * 1000), umo, len(raw), _msgs, _ok, usage),
                    )
            except Exception as e:
                self._note_error("probe_save_fail", e)
        except Exception as e:
            self._note_error("probe_fail", e)

    def _ensure_metrics(self):
        """指标表要在初始化时就存在——否则"做梦没跑过"的库永远没有这张表。"""
        try:
            with self._conn() as c:
                c.execute(
                    "CREATE TABLE IF NOT EXISTS metrics_daily ("
                    "day TEXT PRIMARY KEY, q INTEGER DEFAULT 0, recalled INTEGER DEFAULT 0, "
                    "injected INTEGER DEFAULT 0, diff_calls INTEGER DEFAULT 0, "
                    "diff_added INTEGER DEFAULT 0, revived INTEGER DEFAULT 0)"
                )
        except Exception as e:
            logger.debug(f"[episodic] 建 metrics_daily 失败: {e}")

    def _ensure_loops(self):
        """「还没聊完的事」表。"""
        try:
            with self._conn() as c:
                c.execute(
                    "CREATE TABLE IF NOT EXISTS open_loops ("
                    "id INTEGER PRIMARY KEY AUTOINCREMENT, umo TEXT, topic TEXT, "
                    "keywords TEXT, opened_at INTEGER, last_seen INTEGER, "
                    "resolved INTEGER DEFAULT 0, hits INTEGER DEFAULT 1)"
                )
                c.execute("CREATE INDEX IF NOT EXISTS idx_loops_umo ON open_loops(umo, resolved)")
        except Exception as e:
            logger.debug(f"[episodic] 建 open_loops 失败: {e}")

    def _loop_keywords(self, text: str, k: int = 3) -> list:
        """抽「这件事是关于什么」的关键词。

        优先级：
          1. 库里已有的标签/实体词（158 个受控词表）—— 最准，且能直接对上记忆；
          2. 退而求其次：去掉疑问词后，取句中最长的中文片段（≤8 字）。
        不用连续二元组：中文上会切出「次说」「个游」「被清」这种垃圾串。
        """
        text = text or ""
        # 1) 受控词表命中
        known = []
        try:
            self._ensure_tag_df()
            known = [t for t in (self._tag_df or {}) if len(t) >= 2]
        except Exception:
            known = []
        _generic = {"说的", "记得", "我的", "你的", "这个", "一个", "现在",
                    "今天", "昨天", "明天", "时候", "东西", "事情", "知道", "觉得"}
        hits = [t for t in known if t in text and t not in _generic]
        if hits:
            hits.sort(key=len, reverse=True)
            return hits[:k]

        # 2) 兜底：削掉疑问词/口头语，取最长片段
        core = text
        for w in ("为什么", "什么时候", "怎么办", "怎么", "为什么", "哪家", "哪个",
                  "到底", "来着", "是不是", "能不能", "要不要", "有没有", "你说",
                  "上次", "那个", "什么", "多少", "还不", "还记得", "记得"):
            core = core.replace(w, " ")
        segs = re.findall(r"[\u4e00-\u9fff]{2,}", core)
        if not segs:
            return []
        segs.sort(key=len, reverse=True)
        return [segs[0][:8]]

    _LOOP_Q = ("怎么", "为什么", "咋", "多少", "什么时候", "哪个", "哪家", "是不是",
               "能不能", "要不要", "有没有", "行不行", "呢", "吗")
    _LOOP_OPEN = ("不知道", "不确定", "说不准", "再说", "回头", "等我", "查一下",
                  "晚点", "待定", "看情况", "没想好", "你告诉我", "具体说说", "我没法")

    def _loops_observe(self, umo: str, user_text: str, bot_text: str):
        """每轮回复后观察：这轮是不是留下了一个没解决的疑问。"""
        try:
            if not user_text:
                return
            is_q = ("?" in user_text or "？" in user_text
                    or any(w in user_text for w in self._LOOP_Q))
            # 关键：不用"回复太短"判断——她本来就话少（实测中位数 9 字）
            still_open = (any(w in (bot_text or "") for w in self._LOOP_OPEN)
                          or (bot_text or "").rstrip().endswith(("?", "？")))
            kws = self._loop_keywords(user_text)
            if not kws:
                return
            now = int(time.time() * 1000)
            with self._conn() as c:
                act = c.execute(
                    "SELECT id, keywords FROM open_loops WHERE umo=? AND resolved=0",
                    (umo,),
                ).fetchall()
                hit = None
                for r in act:
                    old = json.loads(r["keywords"] or "[]")
                    if len(set(old) & set(kws)) >= 2:
                        hit = r["id"]
                        break
                if not is_q or not still_open:
                    # 这轮说清楚了 → 把相关 loop 标闭环
                    if hit:
                        c.execute("UPDATE open_loops SET resolved=1 WHERE id=?", (hit,))
                    return
                if hit:
                    c.execute(
                        "UPDATE open_loops SET last_seen=?, hits=COALESCE(hits,0)+1 WHERE id=?",
                        (now, hit),
                    )
                else:
                    c.execute(
                        "INSERT INTO open_loops(umo,topic,keywords,opened_at,last_seen,resolved,hits)"
                        " VALUES(?,?,?,?,?,0,1)",
                        (umo, user_text[:40], json.dumps(kws, ensure_ascii=False), now, now),
                    )
                # 过期清理：7 天没动过就当作自然消解
                c.execute(
                    "UPDATE open_loops SET resolved=1 WHERE resolved=0 AND opened_at < ?",
                    (now - 7 * 86400000,),
                )
        except Exception as e:
            logger.debug(f"[episodic] open loop 记录失败: {e}")

    def _loops_active(self, umo: str) -> list:
        try:
            with self._conn() as c:
                return [
                    {"id": r["id"], "topic": r["topic"],
                     "keywords": json.loads(r["keywords"] or "[]")}
                    for r in c.execute(
                        "SELECT id,topic,keywords FROM open_loops "
                        "WHERE umo=? AND resolved=0 ORDER BY last_seen DESC LIMIT 20",
                        (umo,),
                    ).fetchall()
                ]
        except Exception:
            return []

    def _migrate_links(self):
        """给老库补 decayed_at 列（衰减游标）。"""
        try:
            with self._conn() as c:
                cols = [r[1] for r in c.execute("PRAGMA table_info(card_links)").fetchall()]
                if "decayed_at" not in cols:
                    c.execute("ALTER TABLE card_links ADD COLUMN decayed_at INTEGER DEFAULT 0")
                    logger.info("[episodic] card_links 已补 decayed_at 列")
        except Exception as e:
            logger.debug(f"[episodic] 迁移失败: {e}")

    def _link_bump(self, a: str, b: str, relation: str = "cooccur",
                   delta: float = 0.05, initial: float | None = None):
        """建/强化一条链接（突触）。

        【铁律 1】跨 scope 不建链（在建的时候就拦住，而不是检索时过滤）。
        【铁律 2】度数超过 link_max_degree 的卡片不再接新边（防枢纽）。
        """
        a, b = str(a or ""), str(b or "")
        if not a or not b or a == b:
            return
        try:
            with self._conn() as c:
                # 取两张卡的 scope
                rows = c.execute(
                    "SELECT id, scope FROM cards WHERE id IN (?,?)", (a, b)
                ).fetchall()
                smap = {r["id"]: (r["scope"] or "private") for r in rows}
                if len(smap) < 2:
                    return
                if smap[a] != smap[b]:
                    return                      # 【铁律 1】跨 scope 不建
                maxdeg = int(self._cfg_get("link_hub_degree") or 40)   # 与扩散用同一个常量
                deg_a = c.execute(
                    "SELECT COUNT(*) FROM card_links WHERE from_card=? OR to_card=?", (a, a)
                ).fetchone()[0]
                deg_b = c.execute(
                    "SELECT COUNT(*) FROM card_links WHERE from_card=? OR to_card=?", (b, b)
                ).fetchone()[0]
                if deg_a >= maxdeg or deg_b >= maxdeg:
                    return                      # 【铁律 2】枢纽不再接边
                now = int(time.time() * 1000)
                row = c.execute(
                    "SELECT weight, hits FROM card_links WHERE from_card=? AND to_card=? AND relation=?",
                    (a, b, relation),
                ).fetchone()
                if row:
                    w = min(1.0, float(row["weight"] or 0) + delta)
                    c.execute(
                        "UPDATE card_links SET weight=?, hits=?, last_fired=? "
                        "WHERE from_card=? AND to_card=? AND relation=?",
                        (w, int(row["hits"] or 0) + 1, now, a, b, relation),
                    )
                else:
                    w0 = float(initial) if initial is not None else max(0.05, delta)
                    c.execute(
                        "INSERT INTO card_links(from_card,to_card,relation,weight,hits,created_at,last_fired) "
                        "VALUES(?,?,?,?,1,?,?)",
                        (a, b, relation, max(0.05, min(1.0, w0)), now, now),
                    )
        except Exception as e:
            self._note_error("link_fail", e)

    def _link_neighbors(self, card_id: str, limit: int = 2) -> list:
        """取一张卡的高权重邻居（过滤枢纽 + 低权重 + 跨 scope）。"""
        try:
            min_w = float(self._cfg_get("link_min_weight") or 0.4)
            hub = int(self._cfg_get("link_hub_degree") or 30)
            with self._conn() as c:
                # 连 cards 表：只取还在库里的卡（归档的不要拉进联想）
                rows = c.execute(
                    "SELECT l.to_card AS cid, l.weight FROM card_links l "
                    "JOIN cards cd ON cd.id = l.to_card AND cd.archived = 0 "
                    "WHERE l.from_card=? AND l.weight>=? "
                    "ORDER BY l.weight DESC LIMIT ?",
                    (card_id, min_w, limit * 3),
                ).fetchall()
                out = []
                for r in rows:
                    cid = r["cid"]
                    # 枢纽抑制
                    d = c.execute(
                        "SELECT COUNT(*) FROM card_links WHERE from_card=? OR to_card=?", (cid, cid)
                    ).fetchone()[0]
                    if d > hub:
                        continue
                    # 只允许 shared 邻居（非管理员永远看不到 private）
                    card = c.execute(
                        "SELECT id,summary,ts,scope FROM cards WHERE id=? AND archived=0", (cid,)
                    ).fetchone()
                    if not card or card["scope"] != "shared":
                        continue
                    out.append({"id": card["id"], "summary": card["summary"], "ts": card["ts"]})
                    if len(out) >= limit:
                        break
                return out
        except Exception:
            return []

    # ── 激活日志（异步缓冲，不拖慢响应）─────────────────────
    def _log_recall(self, umo: str, card_ids: list):
        """记录一次「哪几张卡被一起想起」——赫布学习的原料。

        写内存缓冲，攒够 20 条或 60 秒再批量落库，避免每条消息都写 DB。
        """
        if not self._cfg_get("links_enabled"):
            return
        ids = [str(x) for x in (card_ids or []) if x]
        if len(ids) < 2:
            return
        buf = getattr(self, "_recall_buf", None)
        if buf is None:
            buf = []
            self._recall_buf = buf
        buf.append({
            "ts": int(time.time() * 1000),
            "umo": umo or "",
            "ids": ids,
        })
        last = float(getattr(self, "_recall_flush_ts", 0) or 0)
        if len(buf) >= 20 or (time.time() - last) > 60:
            self._flush_recall()

    def _flush_recall(self):
        buf = getattr(self, "_recall_buf", None)
        if not buf:
            return
        try:
            with self._conn() as c:
                for it in buf:
                    c.execute(
                        "INSERT INTO recall_log(ts,umo,card_ids,follow_up) VALUES(?,?,?,0)",
                        (it["ts"], it["umo"], json.dumps(it["ids"], ensure_ascii=False)),
                    )
                # 超 10 万行才清理（个人级一年也就几万行）
                n = c.execute("SELECT COUNT(*) FROM recall_log").fetchone()[0]
                if n > 100000:
                    c.execute(
                        "DELETE FROM recall_log WHERE ts < ?",
                        (int((time.time() - 180 * 86400) * 1000),),
                    )
        except Exception as e:
            logger.debug(f"[episodic] 写激活日志失败: {e}")
        finally:
            self._recall_buf = []
            self._recall_flush_ts = time.time()

    # ── 扩散激活 ────────────────────────────────────────────
    def _diffuse(self, seeds: list) -> list:
        """从种子出发，沿链接扩散一跳，返回补充的邻居卡片。"""
        if not self._cfg_get("diffuse_enabled") or not seeds:
            return []
        limit = int(self._cfg_get("diffuse_max_neighbors") or 2)
        seen = {c["id"] for c in seeds}
        extra = []
        for s in seeds:
            for nb in self._link_neighbors(s["id"], limit=limit):
                if nb["id"] in seen:
                    continue
                seen.add(nb["id"])
                extra.append(nb)
                if len(extra) >= limit:
                    return extra
        return extra

    # ── 子图序列化（紧凑格式，省 60% 字符）──────────────────
    # ══════════════════════════════════════════════════════════
    # 做梦（夜间批处理：强化共现 / 衰减旧边 / 剪枝弱边）
    # ══════════════════════════════════════════════════════════

    def _dream_due(self) -> bool:
        """现在是不是做梦时间（默认 22:50，只在那 5 分钟内触发）。"""
        if not self._cfg_get("dream_enabled"):
            return False
        if getattr(self, "_dreaming", False):
            return False
        now = time.localtime()
        h = int(self._cfg_get("dream_hour") or 22)
        m = int(self._cfg_get("dream_minute") or 50)
        # 原写法只有上界没有下界 → 22:00~22:54 全算"到点"，提前一小时就做了梦
        if now.tm_hour == h and m <= now.tm_min <= m + 4:
            return True
        # 补跑：过了当天窗口但今天还没做过，当天内补上
        if (now.tm_hour == h and now.tm_min > m + 4) or (h < now.tm_hour <= 23):
            return True
        return False

    async def dream_links(self, umo: str = ""):
        """夜间做梦：把「白天一起被想起的卡片」变成更强的突触。

        【铁律 5】只强化 follow_up != -1 的共现（用户没换话题才算有效）。
        """
        if not self._cfg_get("dream_enabled") or getattr(self, "_dreaming", False):
            return
        self._dreaming = True
        try:
            self._flush_recall()
            cap = int(self._cfg_get("dream_max_links") or 200)
            built = 0
            # ① 从激活日志里找「一天内被一起用过」的卡片对
            try:
                with self._conn() as c:
                    rows = c.execute(
                        "SELECT card_ids FROM recall_log "
                        "WHERE ts > ? AND follow_up >= 0 ORDER BY ts DESC LIMIT 800",
                        (int((time.time() - 86400) * 1000),),
                    ).fetchall()
            except Exception:
                rows = []
            for r in rows:
                if built >= cap:
                    break
                try:
                    ids = json.loads(r["card_ids"] or "[]")
                except Exception:
                    continue
                for i in range(len(ids)):
                    for j in range(i + 1, len(ids)):
                        _w0 = float(self._cfg_get("cooccur_initial") or 0.15)
                        _dw = float(self._cfg_get("cooccur_delta") or 0.1)
                        self._link_bump(ids[i], ids[j], "cooccur", _dw, initial=_w0)
                        self._link_bump(ids[j], ids[i], "cooccur", _dw, initial=_w0 * 0.7)
                        built += 1
                        if built >= cap:
                            break
                    if built >= cap:
                        break
            logger.info(f"[episodic] 做梦：强化 {built} 条共现链接")

            # ② 衰减：90 天没被激活的边 × 0.5
            decay_days = float(self._cfg_get("time_decay_days") or 90)
            cutoff = int((time.time() - decay_days * 86400) * 1000)
            with self._conn() as c:
                # decayed_at 当游标：一条链每个衰减周期只减半一次。
                # 否则连跑 N 晚会变成 0.5^N，所有旧链接几天内归零。
                _now = int(time.time() * 1000)
                n_dec = c.execute(
                    "UPDATE card_links SET weight=weight*0.5, decayed_at=? "
                    "WHERE COALESCE(NULLIF(last_fired,0), NULLIF(created_at,0)) < ? "
                    "AND COALESCE(decayed_at,0) < ? "
                    "AND relation NOT IN ('approved','surreal')",
                    (_now, cutoff, cutoff),
                ).rowcount
            # ③ 剪枝：权重 < 0.05 直接删（人工批准的不动）
            prune = float(self._cfg_get("link_prune_weight") or 0.05)
            # 不真删：压到地板权重（低于 link_min_weight，永不参与扩散，但留档可查）
            with self._conn() as c:
                n_prune = c.execute(
                    "UPDATE card_links SET weight=? "
                    "WHERE weight < ? AND relation NOT IN ('approved','surreal')",
                    (max(0.01, prune * 0.2), prune),
                ).rowcount
            logger.info(f"[episodic] 做梦：衰减 {n_dec} 条，剪枝 {n_prune} 条")

            # ④ 瞎联想：同一个人/同一个词，出现在毫不相干的两件事里
            #    权重压到 0.03（低于扩散门槛 0.4），只用来"看"，不参与检索
            try:
                n_dream = self._dream_weird(limit=3)
                if n_dream:
                    logger.info(f"[episodic] 做梦：生出 {n_dream} 条荒诞联想（不参与检索）")
                # ⑥ 遗忘：长期未用且很少命中的卡，归档（不删）
                try:
                    n_arch = self._maybe_archive()
                    if n_arch:
                        logger.info(f"[episodic] 做梦：归档 {n_arch} 张沉睡卡片")
                except Exception as e:
                    logger.debug(f"[episodic] 归档异常: {e}")

                n_talk = await self._dream_talk(umo)
                if n_talk:
                    logger.info("[episodic] 做梦：写下一段梦话")
                try:
                    n_rw = await self._dream_rewrite(umo)
                    if n_rw:
                        logger.info(f"[episodic] 做梦：重写 {n_rw} 张卡的摘要")
                except Exception as e:
                    logger.debug(f"[episodic] 内容整理异常: {e}")
                self._flush_metrics()
            except Exception as e:
                logger.debug(f"[episodic] 荒诞联想失败: {e}")
        except Exception as e:
            logger.warning(f"[episodic] 做梦失败: {e}")
        finally:
            self._dreaming = False

    def _dream_weird(self, limit: int = 3) -> int:
        """做梦时的"瞎联想"：同一个人/同一个词，被放进了毫不相干的两件事里。

        权重固定 0.03（低于 link_min_weight），永远不参与检索、不进上下文，
        只出现在图谱上——那是"梦"，不是"记忆"。
        """
        import random as _random
        made = 0
        try:
            with self._conn() as c:
                rows = c.execute(
                    "SELECT id, entities, ts, scope FROM cards "
                    "WHERE archived=0 AND entities IS NOT NULL AND entities != '' "
                    "ORDER BY RANDOM() LIMIT 40"
                ).fetchall()
                for a in rows:
                    if made >= limit:
                        break
                    ents = [e.strip() for e in str(a["entities"]).split(",") if e.strip()]
                    if not ents:
                        continue
                    ent = _random.choice(ents)
                    if len(ent) < 2:
                        continue
                    # 找一张同实体、但时间上差很远的卡（"串错年代"）
                    b = c.execute(
                        "SELECT id, ts FROM cards "
                        "WHERE archived=0 AND id != ? AND entities LIKE ? "
                        "AND ABS(ts - ?) > 259200000 "
                        "ORDER BY RANDOM() LIMIT 1",
                        (a["id"], f"%{ent}%", a["ts"]),
                    ).fetchone()
                    if not b:
                        continue
                    c.execute(
                        "INSERT OR IGNORE INTO card_links"
                        "(from_card,to_card,relation,weight,hits,created_at,last_fired) "
                        "VALUES(?,?,?,?,1,?,?)",
                        (a["id"], b["id"], "surreal", 0.03,
                         int(time.time() * 1000), int(time.time() * 1000)),
                    )
                    made += 1
        except Exception:
            return made
        return made
    async def _dream_rewrite(self, umo: str = "") -> int:
        """夜里整理内容：把"事实多、摘要薄"的卡重写一次摘要。

        只处理 facts>=5 且摘要<25 字的卡（现在大约 20~30 张），每晚限 20 张。
        旧摘要进 summary_history，随时能查回来。
        """
        try:
            if not self._cfg_get("dream_rewrite_enabled"):
                return 0
            limit = int(self._cfg_get("dream_rewrite_max") or 20)
            provider = await self.context.get_using_provider_async(umo)
            if not provider:
                return 0
            with self._conn() as c:
                c.execute(
                    "CREATE TABLE IF NOT EXISTS summary_history "
                    "(ts INTEGER, card_id TEXT, old_summary TEXT, new_summary TEXT)"
                )
                rows = c.execute(
                    "SELECT c.id, c.summary, COUNT(f.id) AS nf FROM cards c "
                    "JOIN facts f ON f.card_id=c.id WHERE c.archived=0 "
                    "GROUP BY c.id HAVING nf >= 5 AND LENGTH(COALESCE(c.summary,'')) < 25 "
                    "ORDER BY nf DESC LIMIT ?", (limit,)
                ).fetchall()
            n = 0
            for r in rows:
                cid = r["id"]
                with self._conn() as c:
                    fs = [x["text"] for x in c.execute(
                        "SELECT text FROM facts WHERE card_id=? ORDER BY ts LIMIT 8", (cid,)
                    ).fetchall()]
                if len(fs) < 5:
                    continue
                prompt = (
                    "下面是一张记忆卡片的旧摘要和它的若干条事实。\n\n"
                    f"旧摘要：{r['summary']}\n\n事实：\n"
                    + "\n".join("- " + x for x in fs)
                    + "\n\n请输出 JSON：{\"summary\": \"...\", \"keywords\": [\"...\", ...]}\n"
                    "1. summary 不超过 60 字，必须包含至少一个具体细节（地点/数字/称呼/口味/原话）；\n"
                    "2. keywords 给 3~5 个，每个 2~6 字，是能复用到别的卡上的概念/动作/规则，"
                    "不要人名、不要数字、不要一次性短语；\n"
                    "3. 只能使用上面事实里出现过的信息，禁止推断、禁止写「可能/尚未确认」；\n"
                    "4. 只输出 JSON。"
                )
                try:
                    resp = await provider.text_chat(
                        prompt=prompt, session_id=f"rw-{uuid.uuid4().hex[:8]}"
                    )
                    raw = (getattr(resp, "completion_text", "") or "").strip()
                    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.M).strip()
                    new_sum, new_kws = "", []
                    try:
                        _m = re.search(r"\{.*\}", raw, re.S)
                        if _m:
                            _d = json.loads(_m.group(0))
                            new_sum = re.sub(r"\s+", " ", str(_d.get("summary") or ""))[:120]
                            new_kws = [str(k).strip() for k in (_d.get("keywords") or [])][:5]
                        else:
                            new_sum = re.sub(r"\s+", " ", raw)[:120]
                    except Exception:
                        new_sum = re.sub(r"\s+", " ", raw)[:120]
                    if len(new_sum) < 10 or len(new_sum) <= len(str(r["summary"] or "")) * 0.9:
                        continue
                    vec = await self._embed(new_sum)
                    with self._conn() as c:
                        c.execute(
                            "INSERT INTO summary_history(ts,card_id,old_summary,new_summary) VALUES(?,?,?,?)",
                            (int(time.time() * 1000), cid, r["summary"], new_sum),
                        )
                        _merged = None
                        if new_kws:
                            try:
                                _old = json.loads(
                                    (c.execute("SELECT keywords FROM cards WHERE id=?", (cid,))
                                     .fetchone()["keywords"]) or "[]"
                                )
                            except Exception:
                                _old = []
                            _merged = self._norm_keywords(list(_old) + new_kws, [])
                        c.execute(
                            "UPDATE cards SET summary=?, embedding=?, "
                            "keywords=COALESCE(?, keywords) WHERE id=?",
                            (new_sum, self._pack(vec) if vec else None,
                             json.dumps(_merged, ensure_ascii=False) if _merged else None, cid),
                        )
                    n += 1
                except Exception as e:
                    self._note_error("rewrite_fail", e)
                    logger.debug(f"[episodic] 重写摘要失败 {cid}: {e}")
            return n
        except Exception as e:
            logger.debug(f"[episodic] 内容整理失败: {e}")
            return 0

    async def _dream_talk(self, umo: str = "") -> int:
        """写一段梦话：把两件真实发生过、但毫不相干的事编成呓语。

        存进 dream_log，只在第二天早上主动提一次，**永不进入检索上下文**。
        """
        try:
            provider = await self.context.get_using_provider_async(umo)
            if not provider:
                return 0
            now = int(time.time() * 1000)
            with self._conn() as c:
                c.execute(
                    "CREATE TABLE IF NOT EXISTS dream_log ("
                    "id INTEGER PRIMARY KEY AUTOINCREMENT, ts INTEGER, "
                    "a TEXT, b TEXT, text TEXT, once INTEGER DEFAULT 0)"
                )
                # 同一对卡不重复梦
                rows = c.execute(
                    "SELECT id, summary, ts FROM cards WHERE archived=0 "
                    "ORDER BY RANDOM() LIMIT 12"
                ).fetchall()
            if len(rows) < 2:
                return 0
            a = rows[0]
            b = None
            for r in rows[1:]:
                if abs(int(r["ts"] or 0) - int(a["ts"] or 0)) > 7 * 86400000:
                    b = r
                    break
            if b is None:
                b = rows[1]
            with self._conn() as c:
                dup = c.execute(
                    "SELECT 1 FROM dream_log WHERE ts > ? AND "
                    "((a=? AND b=?) OR (a=? AND b=?))",
                    (now - 3 * 86400000, a["id"], b["id"], b["id"], a["id"]),
                ).fetchone()
            if dup:
                return 0

            soul = ""
            try:
                soul = (self._read_soul() or "").strip()[:200]
            except Exception:
                logger.debug(f"[episodic] 忽略异常 L1583")

            def _day(ts):
                try:
                    return time.strftime("%m-%d", time.localtime(int(ts) / 1000))
                except Exception:
                    return "??-??"

            prompt = (
                (f"你是谁（语气锚点）：\n{soul}\n\n" if soul else "")
                + "你是鲸宝的梦。以下是两件真实发生过的事：\n\n"
                + f"A（{_day(a['ts'])}）：{a['summary']}\n"
                + f"B（{_day(b['ts'])}）：{b['summary']}\n\n"
                + "把这两件事编成一段 30~50 字的梦，第一人称，像半睡半醒时的呓语。\n"
                + "允许荒谬、允许把人和物搞混、允许时间错位；\n"
                + "不要解释，不要总结，不要出现「这可能是」「也许是」之类的分析。\n"
                + "只输出梦的内容本身。"
            )
            resp = await provider.text_chat(
                prompt=prompt, session_id=f"dream-{uuid.uuid4().hex[:8]}"
            )
            text = (getattr(resp, "completion_text", "") or "").strip()
            text = re.sub(r"^```.*?\n|```$", "", text, flags=re.S).strip()
            text = re.sub(r"\s+", " ", text)[:200]
            if len(text) < 8:
                return 0

            with self._conn() as c:
                c.execute(
                    "INSERT INTO dream_log(ts,a,b,text) VALUES(?,?,?,?)",
                    (now, a["id"], b["id"], text),
                )
                # 图上那条紫线，和这段梦话是同一件事
                c.execute(
                    "INSERT OR IGNORE INTO card_links"
                    "(from_card,to_card,relation,weight,hits,created_at,last_fired) "
                    "VALUES(?,?,?,?,1,?,?)",
                    (a["id"], b["id"], "surreal", 0.03, now, now),
                )
            return 1
        except Exception as e:
            self._note_error("dreamtalk_fail", e)
            return 0
    # ── 重排（bge-reranker，本地跑，不耗 API token）──────────
    _rerank_model = None

    def _get_reranker(self):
        # [省内存] 开关关闭时完全不加载 torch / 模型（省 ~1.5GB 内存）
        try:
            if not self._cfg_get("rerank_enabled"):
                return None
        except Exception:
            logger.debug(f"[episodic] 忽略异常 L1635")
        if self._rerank_model is None:
            try:
                os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
                from sentence_transformers import CrossEncoder

                self._rerank_model = CrossEncoder("BAAI/bge-reranker-base", max_length=512)
                logger.info("[episodic] 重排模型 bge-reranker-base 已加载")
            except Exception as e:
                logger.warning(f"[episodic] 重排模型加载失败（降级为不重排）: {e}")
                self._rerank_model = False
        return self._rerank_model or None

    async def _rerank(self, query: str, cards: list, top_k: int = 3) -> list:
        """重排：用 bge-reranker 对候选卡片二次排序，只留最相关的 top_k 条。"""
        m = self._get_reranker()
        if not m or len(cards) <= 1:
            return cards[:top_k]

        # 简单 LRU：同一 (query, 卡片集合) 直接返回缓存结果
        key = (query, tuple(c["id"] for c in cards))
        cached = self._rerank_cache.get(key)
        if cached is not None:
            return cached

        try:
            pairs = [(query, c["summary"]) for c in cards]
            scores = await asyncio.wait_for(
                asyncio.to_thread(m.predict, pairs), timeout=2.0
            )
            ranked = sorted(zip(cards, scores), key=lambda x: -float(x[1]))
            kept = [c for c, s in ranked[:top_k] if float(s) > 0.01]
            out = kept or cards[:top_k]
        except asyncio.TimeoutError:
            logger.warning("[episodic] 重排超时（>2s），降级用原顺序")
            return cards[:top_k]
        except Exception as e:
            logger.warning(f"[episodic] 重排失败（降级为原顺序）: {e}")
            return cards[:top_k]

        if len(self._rerank_cache) >= 200:
            self._rerank_cache.clear()
        self._rerank_cache[key] = out
        return out

    def _facts(self, card_id: str, limit: int | None = None):
        limit = int(limit or self._cfg_get("max_facts_return") or 20)
        with self._conn() as c:
            rows = c.execute(
                "SELECT text, ts FROM facts WHERE card_id=? ORDER BY ts DESC LIMIT ?",
                (card_id, limit),
            ).fetchall()
        return [{"text": r["text"], "ts": r["ts"]} for r in rows]

    # ── 称呼（alias）：按「谁用的」记，不是按「称呼指谁」记 ──────
    def _find_aliases(self, text: str, sender_id: str = "", limit: int = 10) -> list:
        """找出消息里出现的、**这个人**用过的称呼。

        返回：[{alias, owner_id, owner_name}] —— 只返回 sender_id 自己用过的称呼。
        """
        if not text:
            return []
        sid = str(sender_id or "").strip()
        try:
            with self._conn() as c:
                if sid:
                    rows = c.execute(
                        "SELECT alias, owner_id, owner_name FROM aliases WHERE owner_id=?",
                        (sid,),
                    ).fetchall()
                else:
                    rows = c.execute(
                        "SELECT alias, owner_id, owner_name FROM aliases"
                    ).fetchall()
        except Exception:
            return []
        out = []
        for r in rows:
            a = r["alias"]
            if a and a in text:
                out.append({
                    "alias": a,
                    "owner_id": r["owner_id"],
                    "owner_name": r["owner_name"] or "",
                })
                if len(out) >= limit:
                    break
        return out

    def _learn_alias(self, alias: str, owner_id: str, owner_name: str = "") -> None:
        """记住「这个人」用「这个称呼」叫我。"""
        alias = (alias or "").strip()
        owner_id = str(owner_id or "").strip()
        if not alias or not owner_id:
            return
        with self._conn() as c:
            c.execute(
                "INSERT OR REPLACE INTO aliases(alias, owner_id, owner_name, ts) VALUES(?,?,?,?)",
                (alias, owner_id, owner_name, int(time.time() * 1000)),
            )

    # ── 是否该回（判断流程）──────────────────────────────────
    # 模糊代词：可能指她的词
    _PRONOUNS = ["你", "你们", "她", "她们", "鱼们", "这鱼", "那条鱼", "这条鱼", "大肥鱼"]

    def _her_qq(self) -> str:
        """机器人自己的 QQ（用于判断「这个称呼是在叫她」）。

        优先级：配置 her_qq > 从事件缓存的 self_id > 空字符串。
        """
        try:
            v = str((self.config or {}).get("her_qq") or "").strip()
            if v:
                return v
        except Exception:
            logger.debug(f"[episodic] 忽略异常 L1750")
        return str(getattr(self, "_self_qq_cache", "") or "")

    def _her_names(self) -> list:
        """她自己的称呼集合（aliases 里 owner_id = 她 QQ 的那些）。"""
        her = self._her_qq()
        if not her:
            return []
        try:
            with self._conn() as c:
                rows = c.execute(
                    "SELECT alias FROM aliases WHERE owner_id=?", (her,)
                ).fetchall()
            return [r["alias"] for r in rows if r["alias"]]
        except Exception:
            return []

    def _is_her_alias(self, text: str) -> bool:
        """消息里有没有「指她」的称呼？"""
        t = text or ""
        if not t:
            return False
        her = self._her_qq()
        try:
            with self._conn() as c:
                rows = c.execute(
                    "SELECT alias FROM aliases WHERE owner_id=?", (her,)
                ).fetchall()
        except Exception:
            return False
        for r in rows:
            a = r["alias"]
            if a and a in t:
                return True
        return False

    def _has_pronoun(self, text: str) -> bool:
        """消息里有没有模糊代词？"""
        t = text or ""
        return any(p in t for p in self._PRONOUNS)

    def _judge_pronoun(self, text: str, recent_texts: list) -> float:
        """判断模糊代词是否指她。

        返回 0~1 的把握度：
          ≥0.8 → 是她
          0.4~0.8 → 可能
          <0.4 → 不是
        """
        t = text or ""
        score = 0.0
        # ① 上一句/最近几句提到过她？
        names = self._her_names()
        context = " ".join([str(x) for x in (recent_texts or [])[-3:]])
        if names and any(n in context for n in names):
            score += 0.4
        # ② 话题和她有关？（鱼/鲸/她）
        if any(k in t for k in ("鱼", "鲸", "她")):
            score += 0.2
        # ③ 她在这个对话里？（最近有人叫她）
        if self._is_her_alias(context):
            score += 0.4
        return min(1.0, score)

    # ── 自学习：识别「教称呼」的语句 ────────────────────────
    # 注意：必须足够窄。过于宽松的正则会把「你叫什么？」「他什么」误学成称呼。
    _TEACH_PATTERNS = [
        r"以后(?:都)?(?:就)?叫[你]?[「\"']?([^\s，。,\.\"'」？?！!]{1,8})",
        r"我(?:以后|就)?(?:一直)?叫你[「\"']?([^\s，。,\.\"'」？?！!]{1,8})",
        r"你的名字(?:是|叫)[「\"']?([^\s，。,\.\"'」？?！!]{1,8})",
        r"rename\s+to\s+([^\s]{1,8})",
    ]

    # 常见疑问词/代词，一律不当作称呼
    _ALIAS_STOPWORDS = {
        "什么", "什么？", "他什么", "我什么", "我什么？", "谁", "啥", "哪", "哪个",
        "什么名字", "啥名", "你", "我", "他", "她", "它", "这", "那", "这些", "那些",
        "么", "吗", "呢", "啊", "呀", "吧", "哦", "嗯", "好", "是", "不", "没",
    }

    def _detect_alias_teaching(self, text: str) -> list:
        """从消息里识别「教她新称呼」的语句，返回候选称呼列表。"""
        t = text or ""
        if not t:
            return []
        out = []
        for pat in self._TEACH_PATTERNS:
            try:
                for m in re.finditer(pat, t):
                    cand = (m.group(1) or "").strip()
                    if 1 <= len(cand) <= 8 and cand not in out:
                        out.append(cand)
            except Exception:
                continue
        return out

    def _learn_teaching(self, text: str) -> list:
        """识别并学习「教称呼」的语句，返回学到的称呼。"""
        cands = self._detect_alias_teaching(text)
        if not cands:
            return []
        her = self._her_qq()
        learned = []
        for a in cands:
            a = (a or "").strip(" 　「」\"'“”‘’")
            # 过滤：疑问词 / 代词 / 标点 / 太短 / 一眼就不像名字
            if not a or len(a) < 2:
                continue
            if a in self._ALIAS_STOPWORDS:
                continue
            if re.search(r"[？?！!。，,、；;：:…]", a):
                continue
            if re.fullmatch(r"[什么谁啥哪么吗呢啊呀吧哦嗯]+", a):
                continue
            self._learn_alias(a, her, a)
            learned.append(a)
        if learned:
            logger.info(f"[episodic] 学会新称呼: {learned}")
        return learned

    # ── 代词判断增强：LLM 辅助 ──────────────────────────────
    def _should_reply(self, text: str, is_at: bool, recent_texts: list) -> dict:
        """综合判断要不要回。

        返回 {"reply": bool, "reason": str, "confidence": float}
        """
        t = (text or "").strip()

        # ① 被 @ → 必回
        if is_at:
            return {"reply": True, "reason": "at", "confidence": 1.0}

        # ② 出现「指她」的称呼 → 必回
        if self._is_her_alias(t):
            return {"reply": True, "reason": "alias", "confidence": 1.0}

        # ③ 出现模糊代词 → 判断
        if self._has_pronoun(t):
            p = self._judge_pronoun(t, recent_texts)
            if p >= 0.8:
                return {"reply": True, "reason": "pronoun_sure", "confidence": p}
            if p >= 0.4:
                return {"reply": False, "reason": "pronoun_maybe", "confidence": p}
            return {"reply": False, "reason": "pronoun_no", "confidence": p}

        # ④ 都没有 → 不回
        return {"reply": False, "reason": "none", "confidence": 0.0}

    # ── 会话状态 ────────────────────────────────────────────
    def _st(self, umo: str) -> dict:
        st = self._sessions.get(umo)
        if st is None:
            st = {"last_ts": 0, "pending": [], "soul_injected": False, "idle_task": None}
            self._sessions[umo] = st
        return st

    # ── 提炼卡片 ────────────────────────────────────────────
    async def _extract(
        self,
        umo: str,
        turns: list,
        scope: str = "private",
        owner_id: str = "",
        owner_name: str = "",
    ):
        if not turns:
            return
        provider = await self.context.get_using_provider_async(umo)
        if not provider:
            return
        def _fmt_turn(t):
            if t.get("role") == "user":
                return f"- {t.get('name') or '某人'}（QQ {t.get('qq') or '?'}）: {t['text']}"
            return f"- 你（机器人）: {t['text']}"

        # [修复] 旧实现取 convo[:3000]，长会话会把「最近发生的事」截掉。
        # 现在从最新一条往前装，确保最近对话优先进入提炼窗口。
        def _recent_convo(turns, budget=3000):
            selected = []
            used = 0
            for t in reversed(turns):
                line = _fmt_turn(t)
                if len(line) > budget:
                    line = line[-budget:]
                add = len(line) + (1 if selected else 0)
                if selected and used + add > budget:
                    break
                selected.append(line)
                used += add
            selected.reverse()
            return "\n".join(selected), len(selected)

        convo, used_turns = _recent_convo(turns, 3000)
        logger.info(
            f"[episodic] 提炼窗口：最近 {used_turns}/{len(turns)} 条，{len(convo)} 字"
        )

        # 已有标签词表（取最近 300 张卡里最高频的 60 个），让模型优先复用
        _vocab = ""
        try:
            with self._conn() as c:
                _rows = c.execute(
                    "SELECT keywords FROM cards WHERE archived=0 ORDER BY ts DESC LIMIT 300"
                ).fetchall()
            _cnt = {}
            for _r in _rows:
                try:
                    _arr = json.loads(_r["keywords"] or "[]")
                except Exception:
                    _arr = []
                if not isinstance(_arr, list):
                    continue
                for _k in _arr:
                    _s = str(_k).strip()
                    if _s:
                        _cnt[_s] = _cnt.get(_s, 0) + 1
            _vocab = "、".join(k for k, _ in sorted(_cnt.items(), key=lambda x: -x[1])[:60])
        except Exception:
            _vocab = ""

        prompt = (
            "请从以下对话中提取有价值的长期记忆，输出 JSON。\n"
            "每条卡片用 type 区分：fact=客观事实, preference=偏好, rule=行为规则, emotion=情绪状态。\n"
            "没有值得记的就返回 {\"cards\":[]}。\n\n"
            f"【对话】\n{convo}\n\n"
            '{"cards":[{"summary":"≤80字","type":"fact","confidence":0.9,'
            '"entities":["昵称（QQ xxx）"],"keywords":["..."],"facts":["..."]}]}\n'
            "硬性要求：\n"
            "1. entities 抄对话里的「昵称（QQ xxx）」，不要编、不要合并；\n"
            "2. 同名不同 QQ 是不同的人，必须分开记；\n"
            "3. 禁止用「用户/管理员/你们/大家」当实体；\n"
            "4. 只记事实/偏好/规则/情绪，不记寒暄；\n"
            "5. confidence 0~1，越确定越高；\n"
            "6. 涉及「关系约定 / 底线 / 重要决策」的卡片，必须标 important=true；\n"
            "7. 【称呼识别】回复前先看【称呼对照】：\n"
            "   - 如果里面有这个称呼 → 说明**这个人**以前这样叫过你 → 直接正常应答，不要再问；\n"
            "   - 如果消息里出现了一个**这个人没用过的称呼**（如「鲸宝」「小明」）→ 先问「你是在叫我吗？」；\n"
            "   - 对方确认「是」之后，调 memory_alias 记住「这个人用这个称呼叫我」。\n"
            "8. 同一个人可以有好几个称呼，不同的人也可以用同一个称呼——都按「谁用的」分开记。\n"
            "9. 【summary 必须具体】写清「谁 + 做了什么/说了什么 + 一个可辨识细节」，\n"
            "   细节可以是时间、地点、数字、称呼、口味、金额、或一句原话片段。\n"
            "   禁止写成「X 喜欢 Y」「X 提到 Z」这种目录式条目——那种三个月后翻出来毫无味道。\n"
            "   反例：东喜欢吃面。\n"
            "   正例：东中午在楼下那家吃面，嫌汤太咸，说下次换一家。\n"
            "10. 【关键词要能复用】keywords 是给整套记忆当标签用的，不是描述这一张卡：\n"
            "    优先从下面「已有标签」里选；确实没有合适的才新建，且新词必须能套用到别的卡上。\n"
            "    规则：2~4 个；每个不超过 6 个字；不要写 QQ 号、纯数字、人名（人名归 entities）；\n"
            "    不要写「每天最多加6」「AI记忆芯片」这种一次性短语。\n"
            "11. 【字段边界】三个字段各管一件事，别串味：\n"
            "    entities = 具体的人名/群名/专有名词（东、郁郁小笼包、某个软件名）；\n"
            "    keywords = 抽象概念、动作、规则（称呼、边界、约定、记忆系统）；\n"
            "    一次性细节（每天最多加6、那个咸汤、第三次）只写进 summary/facts，不要当标签。\n"
            "12. 【topics 已废弃】不要再输出 topics，所有话题标签一律写进 keywords。\n"
            "13. 【禁止推断】summary 只写对话里明确出现过的内容：\n"
            "    不要写「尚未确认」「可能是」「应该是」「也许」这类推测，也不要替谁下结论。\n"
            "    拿不准的事，就照原话写「X 说……」；实在没有信息就不写这条卡。\n"
            + (f"    已有标签：{_vocab}\n" if _vocab else "")
            + "只输出 JSON。"
        )
        try:
            resp = await provider.text_chat(prompt=prompt, session_id=f"extract-{uuid.uuid4().hex[:8]}")
            text = (getattr(resp, "completion_text", "") or "").strip()
            text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
            # 容错：只截取第一个 { 到最后一个 } 之间，忽略前后解释文字
            m = re.search(r"\{.*\}", text, re.S)
            if not m:
                # 模型判断"这几轮没什么可记"，是正常结果，不是故障
                logger.info("[episodic] 模型判定无需记录（无 JSON）")
                return
            data = json.loads(m.group(0))
            for card in data.get("cards", [])[:2]:
                await self._upsert_card(
                    summary=str(card.get("summary", ""))[:500],
                    entities=self._sanitize_entities(card.get("entities") or [], owner_id),
                    keywords=card.get("keywords") or [],
                    topics=[],   # topics 已废弃，统一并入 keywords
                    facts=card.get("facts") or [],
                    scope=scope,
                    owner_id=owner_id,
                    owner_name=owner_name,
                    card_type=self._classify_type(
                        str(card.get("summary") or ""),
                        str(card.get("type") or ""),
                    ) if isinstance(card, dict) else "fact",
                    confidence=float(card.get("confidence") or 0.8) if isinstance(card, dict) else 0.8,
                    important=bool(card.get("important")) if isinstance(card, dict) else False,
                )
            logger.info(f"[episodic] 提炼 {len(data.get('cards', []))} 张卡片")
            await asyncio.to_thread(self._maybe_archive)
        except Exception as e:
            self._note_error("extract_fail", e)

    # ── 注入 ────────────────────────────────────────────────
    def _soul_block(self, recent_cards: list, include_soul: bool = True, umo: str = "") -> str:
        parts = []
        if include_soul:
            soul = self._read_soul().strip()
            if soul:
                parts.append("【灵魂 / 核心记忆（必须遵守）】\n" + soul)
        # [刚才聊到哪了] 换会话后的接续线索
        if umo:
            _dg = self._recent_digest(umo, hours=12)
            if _dg:
                parts.append("【刚才聊到哪了（前一段对话的摘录）】\n" + _dg)
        if recent_cards:
            lines = []
            for r in recent_cards:
                ts = r["ts"]
                try:
                    day = time.strftime("%m-%d", time.localtime(ts / 1000))
                except Exception:
                    day = "??-??"
                lines.append(f"- ({day}) {r['summary']}")
            parts.append("【上次聊到（最近记得的事）】\n" + "\n".join(lines))
        return "\n\n".join(parts)

    def _recent_cards(self, n: int = 5, owner: bool = False) -> list:
        with self._conn() as c:
            if owner:
                rows = c.execute(
                    "SELECT id,summary,ts FROM cards WHERE archived=0 ORDER BY ts DESC LIMIT ?",
                    (int(n),),
                ).fetchall()
            else:
                rows = c.execute(
                    "SELECT id,summary,ts FROM cards WHERE archived=0 AND scope='shared' ORDER BY ts DESC LIMIT ?",
                    (int(n),),
                ).fetchall()
        return [{"id": r["id"], "summary": r["summary"], "ts": r["ts"]} for r in rows]

    async def _maybe_reset_on_topic(self, evt, umo: str, st: dict, now: float, gap: float):
        """按话题边界重置上下文。

        三个条件同时满足才重置（否则只是在烧缓存钱）：
          1. 上下文足够大（reset_min_tokens，默认 12000）
          2. 处于话题边界（沉默超过 session_gap，默认 30 分钟）
          3. 距上次重置够久（reset_min_interval_min，默认 60 分钟）
        另设硬兜底：上下文超过 reset_max_tokens（默认 48000）时无条件重置。
        """
        if str(self._cfg_get("reset_mode") or "topic").lower() != "topic":
            return
        if getattr(self, "_dreaming", False):
            return
        cm = self.context.conversation_manager
        cid = await cm.get_curr_conversation_id(umo)
        if not cid:
            return
        conv = await cm.get_conversation(umo, cid)
        usage = int(getattr(conv, "token_usage", 0) or 0) if conv else 0
        self._probe_history(umo, conv, usage)
        if usage <= 0:
            return

        lo = int(self._cfg_get("reset_min_tokens") or 12000)
        hi = int(self._cfg_get("reset_max_tokens") or 48000)
        cool = float(self._cfg_get("reset_min_interval_min") or 60) * 60
        # 接近框架压缩阈值 → 提前把摘要存好（压缩会丢掉原文）
        dth = int(self._cfg_get("digest_threshold") or 40000)
        if self._cfg_get("digest_enabled") and usage >= dth:
            try:
                if not self._recent_digest(umo, hours=2):
                    await self._make_digest(umo, cid, conv)
            except Exception as e:
                self._note_error("digest_pre_fail", e)

        if usage < lo:
            return

        last = float(getattr(self, "_last_reset", {}).get(umo, 0.0))
        last_ts = float(st.get("last_ts") or 0)
        new_topic = bool(last_ts) and (now - last_ts) > gap

        if usage < hi:
            if not new_topic:
                return
            if (now - last) < cool:
                return

        # ── 执行重置 ──────────────────────────────────────
        leftovers = st.get("pending", [])[:]
        if leftovers and self._worth_extracting(leftovers):
            try:
                await self._extract(
                    umo, leftovers, self._session_scope(evt),
                    str(getattr(evt, "get_sender_id", lambda: "")() or ""),
                    str(getattr(evt, "get_sender_name", lambda: "")() or ""),
                )
                logger.info("[episodic] 话题重置前兜底提炼完成")
            except Exception as e:
                logger.warning(f"[episodic] 话题重置前提炼失败: {e}")

        # [落盘] 换会话前先把「刚才聊了什么」存下来，之后能捞回来
        if self._cfg_get("digest_enabled"):
            try:
                await self._make_digest(umo, cid, conv)
            except Exception as e:
                self._note_error("digest_reset_fail", e)

        old_persona = getattr(conv, "persona_id", None) if conv else None
        await cm.new_conversation(umo, persona_id=old_persona)
        st["soul_injected"] = False
        st["last_ts"] = 0
        st["conv_id"] = None
        st["pending"] = []
        if not isinstance(getattr(self, "_last_reset", None), dict):
            self._last_reset = {}
        self._last_reset[umo] = now
        logger.info(
            f"[episodic] 话题边界重置：上下文 {usage} token，"
            f"{'硬上限' if usage >= hi else '新话题开始'}，已换新会话"
        )

    @filter.on_llm_request(priority=100)
    async def inject_memory(self, event: AstrMessageEvent, req: ProviderRequest):
        try:
            umo = event.unified_msg_origin
            st = self._st(umo)
            now = time.time()
            gap = float(self._cfg_get("session_gap_minutes") or 30) * 60
            owner = self._is_owner(event)

            # [诊断] 请求前缀指纹：同一会话里如果每次都在变，缓存就没法命中
            try:
                _ctx = getattr(req, "contexts", None) or []
                _first = str(_ctx[0])[:200] if _ctx else ""
                _sys = str(getattr(req, "system_prompt", "") or "")
                _sig = hashlib.md5(
                    (_sys + "|" + str(len(_ctx)) + "|" + _first).encode("utf-8", "ignore")
                ).hexdigest()[:8]
                logger.info(
                    f"[episodic] 前缀指纹 {_sig}｜ctx={len(_ctx)}｜sys={len(_sys)}｜head={_first[:40]!r}"
                )
            except Exception as e:
                logger.debug(f"[episodic] 指纹计算失败: {e}")

            # [话题边界重置] 在新话题开始时换一段上下文，而不是按 token 硬砍
            try:
                await self._maybe_reset_on_topic(event, umo, st, now, gap)
            except Exception as e:
                logger.debug(f"[episodic] 话题重置判断失败: {e}")

            # 缓存「机器人自己的 QQ」，供称呼判断使用（比硬编码可靠）
            try:
                sid = str(getattr(event, "get_self_id", lambda: "")() or "").strip()
                if sid:
                    self._self_qq_cache = sid
            except Exception:
                logger.debug(f"[episodic] 忽略异常 L2161")

            # /reset 或新对话检测：conversation_id 变了就重注入灵魂
            try:
                conv_id = await self.context.conversation_manager.get_curr_conversation_id(umo)
            except Exception:
                conv_id = None
            if conv_id is not None:
                if st.get("conv_id") not in (None, conv_id):
                    st["soul_injected"] = False
                    st["last_ts"] = 0
                    st["pending"] = []
                st["conv_id"] = conv_id

            # 新会话（超时或 /reset）→ 注入灵魂
            if now - st["last_ts"] > gap or not st["soul_injected"]:
                recent = self._recent_cards(
                    int(self._cfg_get("soul_recent_cards") or 5),
                    owner=owner,
                )
                block = self._soul_block(recent, include_soul=owner)
                if block:
                    # [规范] 不污染 system_prompt，改用临时用户内容（不影响 prompt 缓存）
                    req.extra_user_content_parts.append(
                        TextPart(text="\n\n" + block + "\n\n").mark_as_temp()
                    )
                st["soul_injected"] = True
                st["pending"] = []

            # 按需召回
            query = (event.message_str or "").strip()
            if query:
                # [自学习] 识别「教称呼」的语句
                try:
                    self._learn_teaching(query)
                except Exception as e:
                    logger.debug(f"[episodic] 称呼学习失败: {e}")

                # [判断] 只做记录，不做拦截
                # 注意：绝不能在 on_llm_request 里 stop_event()，
                # 那会打断 AstrBot 的管线（导致「主动回复失败 GeneratorExit」）。
                # 「该不该回」由 AstrBot 自己的唤醒规则决定。
                try:
                    is_at = bool(getattr(event, "is_at_or_wake_command", False))
                    if not is_at:
                        for seg in (getattr(event, "message_obj", None) and [event.message_obj.message] or [[]])[0] or []:
                            if getattr(seg, "type", "") == "At":
                                is_at = True
                                break
                    recent_texts = list(st.get("recent_texts", []))[-5:]
                    decision = self._should_reply(query, is_at, recent_texts)
                    logger.debug(
                        f"[episodic] 判断: reply={decision['reply']} "
                        f"reason={decision['reason']} conf={decision['confidence']:.2f}"
                    )
                except Exception as e:
                    logger.debug(f"[episodic] 判断失败: {e}")

                # [称呼] 只注入「这个人」用过的称呼
                try:
                    sender_id = str(getattr(event, "get_sender_id", lambda: "")() or "")
                    sender_name = str(getattr(event, "get_sender_name", lambda: "")() or "")
                    aliases_found = self._find_aliases(query, sender_id)
                    if aliases_found:
                        alias_lines = [
                            f"- 「{a['alias']}」（这个人以前这样叫过你）"
                            for a in aliases_found
                        ]
                        req.extra_user_content_parts.append(
                            TextPart(
                                text="\n\n【称呼对照】\n"
                                + "\n".join(alias_lines)
                                + "\n\n"
                            ).mark_as_temp()
                        )
                        try:
                            _open = self._loops_active(umo)[:2]
                            if _open:
                                req.extra_user_content_parts.append(
                                    TextPart(
                                        text="\n\n【还没聊完的事】（上次没结论，可以顺势问一句）\n"
                                        + "\n".join(f"- {x['topic']}" for x in _open)
                                        + "\n\n"
                                    ).mark_as_temp()
                                )
                        except Exception:
                            logger.debug(f"[episodic] 忽略异常 L2247")
                except Exception as e:
                    logger.debug(f"[episodic] 称呼注入失败: {e}")

                self._bump("q")
                recalled = await self._recall(query, top_k=10, owner=owner, umo=umo)
                if recalled:
                    self._bump("recalled", len(recalled))
                    # [重排] 向量 Top-10 → bge-reranker 二次排序 → Top-3
                    recalled = await self._rerank(query, recalled, top_k=3)
                    # [强化] 只有真正进入注入的卡片才算「被想起一次」
                    self._bump("injected", len(recalled))
                    self._touch_cards([r["id"] for r in recalled])
                    # [类脑] 扩散激活：沿链接补上高权重邻居（预算不变，只换内容）
                    try:
                        self._bump("diff_calls")
                        extra = self._diffuse(recalled)
                        if extra:
                            self._bump("diff_added", len(extra))
                            recalled = recalled + extra
                            logger.debug(f"[episodic] 扩散激活补充 {len(extra)} 张邻居")
                    except Exception as e:
                        logger.debug(f"[episodic] 扩散失败: {e}")
                    # [类脑] 记录「这次哪几张卡被一起想起」——赫布学习的原料
                    try:
                        self._log_recall(umo, [r["id"] for r in recalled])
                    except Exception as e:
                        logger.debug(f"[episodic] 记录激活失败: {e}")
                    # [注入预算] 硬上限 2000 字符，超了按得分丢尾部
                    budget = 2000
                    used = 0
                    lines = []
                    for _idx, r in enumerate(recalled):
                        ts = r["ts"]
                        try:
                            day = time.strftime("%m-%d", time.localtime(ts / 1000))
                        except Exception:
                            day = "??-??"
                        line = f"- [{r['id']}] ({day}) {r['summary']}"
                        if used + len(line) > budget:
                            continue
                        lines.append(line)
                        used += len(line)
                        # [原话] 最相关的两张卡带一句当时的原话，别只剩目录
                        if _idx < 2:
                            try:
                                _fs = self._facts(r["id"])
                                if _fs:
                                    _q = str(_fs[0]["text"] or "").strip()
                                    if _q:
                                        _q = _q[:80]
                                        dline = f"   原话：「{_q}」"
                                        if used + len(dline) <= budget + 260:
                                            lines.append(dline)
                                            used += len(dline)
                            except Exception:
                                logger.debug(f"[episodic] 忽略异常 L2303")
                    if lines:
                        # [规范] 召回结果作为临时用户内容注入，system_prompt 保持不变
                        req.extra_user_content_parts.append(
                            TextPart(
                                text="\n\n【长期记忆档案】（背景参考；若与当前对话冲突，以当前对话为准）\n"
                                + "\n".join(lines)
                                + "\n\n"
                            ).mark_as_temp()
                        )

            # [梦话] 昨晚的梦，只在今早第一轮主动提一次（不当记忆用）
            try:
                with self._conn() as c:
                    drow = c.execute(
                        "SELECT id, text, ts FROM dream_log ORDER BY ts DESC LIMIT 1"
                    ).fetchone()
                if drow and int(drow["ts"] or 0) > int(time.time() * 1000) - 12 * 3600 * 1000:
                    shared = st.setdefault("dream_shared", [])
                    if drow["id"] not in shared:
                        shared.append(drow["id"])
                        try:
                            with self._conn() as c:
                                c.execute("UPDATE dream_log SET once=1 WHERE id=?", (drow["id"],))
                        except Exception as e:
                            self._note_error("dream_once_fail", e)
                        req.extra_user_content_parts.append(
                            TextPart(
                                text="\n\n【昨晚的梦】（这是梦话，不是事实；不要当成记忆引用）\n"
                                + str(drow["text"])
                                + "\n"
                            ).mark_as_temp()
                        )
            except Exception as e:
                logger.debug(f"[episodic] 梦话注入跳过: {e}")

            st["last_ts"] = now
        except Exception as e:
            logger.error(f"[episodic] 注入失败: {e}")

    @filter.on_llm_response()
    async def collect_turn(self, event: AstrMessageEvent, response: LLMResponse):
        try:
            umo = event.unified_msg_origin
            st = self._st(umo)
            user_text = (event.message_str or "").strip()

            # [做梦] 到点（默认 22:50）跑一次，每天最多一次
            try:
                if self._dream_due():
                    today = time.strftime("%Y%m%d")
                    if self._kv_get("dream_last_day") != today:
                        self._kv_set("dream_last_day", today)
                        dt = asyncio.create_task(self.dream_links(umo))
                        self._tasks.add(dt)
                        dt.add_done_callback(self._tasks.discard)
                        logger.info("[episodic] 到点，开始做梦")
            except Exception as e:
                logger.debug(f"[episodic] 做梦调度失败: {e}")
            bot_text = (getattr(response, "completion_text", "") or "").strip()
            if user_text:
                st["pending"].append({
                    "role": "user",
                    "text": user_text[:500],
                    "name": str(getattr(event, "get_sender_name", lambda: "")() or ""),
                    "qq": str(getattr(event, "get_sender_id", lambda: "")() or ""),
                })
            if bot_text:
                st["pending"].append({"role": "assistant", "text": bot_text[:500]})
            # [未聊完的事] 观察这一轮有没有留下悬而未决的问题
            try:
                if user_text:
                    self._loops_observe(umo, user_text, bot_text)
            except Exception as e:
                logger.debug(f"[episodic] loop 观察失败: {e}")

            # 维护「最近原文」窗口（不随 pending 清空），供代词判断使用
            if user_text:
                rt = st.setdefault("recent_texts", [])
                rt.append(user_text[:200])
                if len(rt) > 8:
                    del rt[:-8]

            every_n = int(self._cfg_get("extract_every_n") or 4)
            # [触发层] 显式指令 / 攒够 N 轮（兜底）
            explicit = any(
                k in (event.message_str or "")
                for k in ("记住", "记一下", "以后都", "以后按", "别忘了", "你得知道")
            )
            closed = self._topic_closed(st["pending"])

            # 记录身份，供「会话结束」触发时使用
            st["last_owner_id"] = str(getattr(event, "get_sender_id", lambda: "")() or "")
            st["last_owner_name"] = str(getattr(event, "get_sender_name", lambda: "")() or "")
            st["last_scope"] = self._session_scope(event)

            # [触发层] 5 分钟无新消息 → 会话结束提炼（每条新消息都重置计时）
            old = st.get("idle_task")
            if old:
                old.cancel()
            idle = asyncio.create_task(self._idle_extract(umo, 300))
            st["idle_task"] = idle
            self._tasks.add(idle)
            idle.add_done_callback(self._tasks.discard)

            if self._cfg_get("extract_enabled") and (explicit or closed or len(st["pending"]) >= every_n * 2):
                turns = st["pending"][:]
                st["pending"] = []
                if not self._worth_extracting(turns):
                    logger.debug("[episodic] 过滤层拦截：纯闲聊 / 无信息量，不消耗提炼 API")
                else:
                    task = asyncio.create_task(
                        self._extract(
                            umo,
                            turns,
                            self._session_scope(event),
                            str(getattr(event, "get_sender_id", lambda: "")() or ""),
                            str(getattr(event, "get_sender_name", lambda: "")() or ""),
                        )
                    )
                    self._tasks.add(task)
                    task.add_done_callback(self._tasks.discard)

            # [新增] 上下文 token 超阈值 → 自动重置（记忆卡片保留，转生重新注入）
            try:
                # 0 = 关闭插件自己的重置，把上下文交给框架的压缩策略
                limit = int(self._cfg_get("context_token_limit") or 0)
                if limit > 0:
                    cm = self.context.conversation_manager
                    cid = await cm.get_curr_conversation_id(umo)
                    if cid:
                        conv = await cm.get_conversation(umo, cid)
                        usage = int(getattr(conv, "token_usage", 0) or 0) if conv else 0
                        if usage >= limit:
                            # [互斥] 做梦进行中 → 本次转生推迟，避免状态打架
                            if getattr(self, "_dreaming", False):
                                logger.info("[episodic] 做梦进行中，本次转生推迟到下一轮")
                                return
                            # [兜底] 转生前，把 pending 里还没提炼的再提炼一次（避免丢记忆）
                            leftovers = st["pending"][:]
                            if leftovers and self._worth_extracting(leftovers):
                                try:
                                    await self._extract(
                                        umo,
                                        leftovers,
                                        self._session_scope(event),
                                        str(getattr(event, "get_sender_id", lambda: "")() or ""),
                                        str(getattr(event, "get_sender_name", lambda: "")() or ""),
                                    )
                                    logger.info("[episodic] 转生前兜底提炼完成")
                                except Exception as e:
                                    logger.warning(f"[episodic] 转生前兜底提炼失败: {e}")
                            # 尽量保留原会话的人格绑定
                            old_persona = (
                                getattr(conv, "persona_id", None) if conv else None
                            )
                            await cm.new_conversation(umo, persona_id=old_persona)
                            st["soul_injected"] = False
                            st["last_ts"] = 0
                            st["conv_id"] = None
                            st["pending"] = []
                            logger.info(
                                f"[episodic] 上下文 {usage} token 超过 {limit}，已自动重置并准备转生"
                            )
            except Exception as e:
                logger.warning(f"[episodic] token 阈值检查失败: {e}")
        except Exception as e:
            logger.error(f"[episodic] 收集失败: {e}")

    # ── 工具 ────────────────────────────────────────────────
    @llm_tool(name="memory_alias")
    async def memory_alias(self, event: AstrMessageEvent, alias: str = "") -> str:
        """记住「当前这个人」用「这个称呼」叫我。

        只在对方确认「是在叫你」之后调用。

        Args:
            alias(string): 对方用的称呼，如「鲸宝」「小明」
        """
        alias = (alias or "").strip()
        if not alias:
            return "称呼不能为空。"
        sid = str(event.get_sender_id() or "")
        sname = str(getattr(event, "get_sender_name", lambda: "")() or "")
        if not sid:
            return "无法确定当前发言者。"
        self._learn_alias(alias, sid, sname)
        return f"已记住：{sname or sid} 会用「{alias}」叫你"

    @llm_tool(name="memory_note")
    async def memory_note(
        self,
        event: AstrMessageEvent,
        summary: str,
        entities: str = "",
        keywords: str = "",
        topics: str = "",
        facts: str = "",
        important: bool = False,
        scope: str = "private",
    ) -> str:
        """把一件事记成记忆卡片（或追加到已有卡片）。

        Args:
            summary(string): 一句话摘要，≤80字，保留情绪和最新进展
            entities(string): 实体，逗号分隔，**必须写具体的人**：昵称/QQ号/组织名，如「东/1705007522,父亲,老张」；禁止用「用户」「管理员」「你们」这类泛指
            keywords(string): 关键词，逗号分隔，如「裁员,失业,赔偿金」
            topics(string): 话题，逗号分隔，如「家庭,工作」
            facts(string): 具体细节，逗号分隔，如「赔偿金没谈拢,经济压力大」
            important(bool): 是否重要记忆（永不压缩）
            scope(string): private=只给管理员看；shared=群里/朋友也能看到
        """
        def _split(s):
            return [x.strip() for x in str(s or "").split(",") if x.strip()]

        # [隐私] 非管理员只能写 shared，不能创建 private 卡片
        if not self._is_owner(event):
            scope = "shared"

        # 尝试找同一话题的卡片原地更新（summary 相似 + 实体有交集 + 只能改自己的）
        target = None
        hit = _bigrams(summary)
        new_ents = set(_split(entities))
        with self._conn() as c:
            rows = c.execute(
                "SELECT id,summary,entities,owner_id FROM cards WHERE archived=0 ORDER BY ts DESC LIMIT 500"
            ).fetchall()
        best = 0.0
        for r in rows:
            # 所有权：只能改自己的卡片（管理员例外，但不能改管理员的）
            if not self._can_modify(event, r["owner_id"]):
                continue
            r_ents = set(json.loads(r["entities"] or "[]"))
            if new_ents and r_ents and not (new_ents & r_ents):
                continue
            s = len(hit & _bigrams(r["summary"])) / max(1, len(hit))
            if s > 0.65 and s > best:
                best, target = s, r["id"]

        sender = str(getattr(event, "get_sender_id", lambda: "")() or "").strip()
        sender_name = str(getattr(event, "get_sender_name", lambda: "")() or "").strip()

        cid = await self._upsert_card(
            summary=summary,
            entities=self._sanitize_entities(_split(entities), sender),
            keywords=_split(keywords),
            topics=_split(topics),
            facts=_split(facts),
            card_id=target,
            important=important,
            scope=("shared" if str(scope).strip() == "shared" else "private"),
            owner_id=sender,
            owner_name=sender_name,
        )
        return f"记住了（卡片 {cid}，scope={scope}）"

    @llm_tool(name="memory_recall")
    async def memory_recall(self, event: AstrMessageEvent, query: str, limit: int = 6) -> str:
        """检索过去的记忆卡片。

        Args:
            query(string): 搜索词，比如「父亲工作」「那个赔偿金」
            limit(number): 最多几条，默认 6，最大 20
        """
        try:
            n = max(1, min(20, int(limit)))
        except Exception:
            n = 6
        items = await self._recall(
            query,
            n,
            owner=self._is_owner(event),
            umo=str(getattr(event, "unified_msg_origin", "") or ""),
        )
        if not items:
            return "（没找到相关记忆）"
        lines = []
        for r in items:
            day = time.strftime("%m-%d", time.localtime(r["ts"] / 1000))
            lines.append(f"- [{r['id']}] ({day}) {r['summary']}")
        return "\n".join(lines)

    @llm_tool(name="memory_detail")
    async def memory_detail(self, event: AstrMessageEvent, card_id: str) -> str:
        """展开某张记忆卡片的全部细节。

        Args:
            card_id(string): 卡片 id，来自 memory_recall 的结果
        """
        with self._conn() as c:
            row = c.execute(
                "SELECT * FROM cards WHERE id=? AND archived=0", (card_id,)
            ).fetchone()
        if not row:
            return f"（没有卡片 {card_id}）"
        # [隐私] 非管理员不能看私密卡片
        if not self._is_owner(event) and str(row["scope"] or "private") != "shared":
            return "⚠️ 这条记忆是私密的，只有管理员能看。"
        facts = self._facts(card_id)
        lines = [
            f"摘要：{row['summary']}",
            f"归属：{row['owner_name'] or '未知'}（{row['owner_id'] or '?'}）",
            f"实体：{row['entities']}",
            f"关键词：{row['keywords']}",
            f"话题：{row['topics']}",
        ]
        if facts:
            lines.append("细节：")
            for f in facts:
                day = time.strftime("%m-%d", time.localtime(f["ts"] / 1000))
                lines.append(f"  - ({day}) {f['text']}")
        else:
            lines.append("细节：（暂无）")
        return "\n".join(lines)

    @llm_tool(name="memory_forget")
    async def memory_forget(self, event: AstrMessageEvent, card_id: str) -> str:
        """删除一张记忆卡片（记错了才用）。

        Args:
            card_id(string): 卡片 id
        """
        cid = str(card_id or "").strip()
        with self._conn() as c:
            row = c.execute(
                "SELECT summary, owner_id, archived FROM cards WHERE id=?", (cid,)
            ).fetchone()

        # ① 找不到：别只说"没有卡片"，给出可能的原因和候选
        if not row:
            cands = []
            try:
                with self._conn() as c:
                    cands = c.execute(
                        "SELECT id, summary, archived FROM cards "
                        "WHERE archived=0 AND (id LIKE ? OR summary LIKE ?) "
                        "ORDER BY ts DESC LIMIT 3",
                        (f"%{cid}%", f"%{cid}%"),
                    ).fetchall()
            except Exception:
                logger.debug(f"[episodic] 忽略异常 L2631")
            msg = [f"❌ 没有找到 id 为「{cid}」的卡片，**什么都没删**。"]
            if cands:
                msg.append("你可能是想删这几条之一？把完整 id 给我：")
                for r in cands:
                    msg.append(f"  - {r['id']}｜{str(r['summary'])[:40]}")
            else:
                msg.append("建议先让我用 memory_recall 搜一下关键词，确认 id 再删。")
            return "\n".join(msg)

        # ② 已经归档过
        if row["archived"]:
            return f"ℹ️ 这张卡之前已经删过了（id={cid}）：{str(row['summary'])[:40]}"

        # ③ 所有权：只能删自己的卡片（管理员例外，但不能删管理员的）
        if not self._can_modify(event, row["owner_id"]):
            return f"⚠️ 这张卡不属于你，没删。id={cid}｜{str(row['summary'])[:40]}"

        # ④ 软删除：归档而不是物理删除（细节和链接都留着，能恢复）
        moved = 0
        try:
            with self._conn() as c:
                moved = c.execute(
                    "SELECT COUNT(*) FROM facts WHERE card_id=?", (cid,)
                ).fetchone()[0]
                c.execute("UPDATE cards SET archived=1 WHERE id=?", (cid,))
                # 悬空边不删，只压权（万一要恢复，连接还在）
                c.execute(
                    "UPDATE card_links SET weight=weight*0.1 "
                    "WHERE (from_card=? OR to_card=?) AND relation IS NOT 'approved'",
                    (cid, cid),
                )
        except Exception as e:
            return f"❌ 删除失败：{e}（卡片没有被改动）"

        # ⑤ 回读确认，把结果说清楚
        try:
            with self._conn() as c:
                chk = c.execute("SELECT archived FROM cards WHERE id=?", (cid,)).fetchone()
            ok = bool(chk and chk["archived"])
        except Exception:
            ok = False
        if not ok:
            return f"❌ 删除没有生效（id={cid}），卡片仍在。要不要再试一次？"
        return (f"✅ 已删除（归档）：「{str(row['summary'])[:40]}」\n"
                f"   id={cid}，同时带走了 {moved} 条细节；连接没有删，只是降权了。\n"
                f"   想恢复的话跟我说一声，我能把它捞回来。")

    @llm_tool(name="memory_soul")
    async def memory_soul(self, event: AstrMessageEvent, content: str = "") -> str:
        """读取或重写灵魂记忆（核心记忆：她是谁/你是谁/底线/大事记）。

        Args:
            content(string): 新的灵魂记忆全文；留空则读取
        """
        # [隐私] 灵魂记忆只有管理员能读写
        if not self._is_owner(event):
            return "⚠️ 灵魂记忆只有管理员能读写。"
        if content.strip():
            self._write_soul(content)
            return "灵魂记忆已重写（≤3KB）"
        return self._read_soul() or "（灵魂记忆为空）"
