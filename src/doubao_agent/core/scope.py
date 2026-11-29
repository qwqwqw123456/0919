"""授权范围（Scope）：把「每个动作要不要批」换成「这次任务允许作用在谁身上」。

设计口径（与 docs/AUTONOMY-BOUNDARY.md 一致）：
- 人只在开工时签一次范围：目标集合 + 工具范围 + 档位 + 时限；
- 范围内执行期全自动，不看风险等级（付费闸仍凌驾其上，见 permissions.is_paid_tool）；
- 越界只 deny 本次调用并给替代路径，整个任务继续跑——阻断粒度为「一步」，不是「一整单」。

三个档位：
- loopback：只认回环与私网（127/8、::1、10/8、172.16/12、192.168/16），本机靶场/技能树实证用；
- authorized：只认显式清单（域名/IP/CIDR，支持 *.example.com 通配）；
- open：公网任意，但只允许被动侦察，主动发包在权限层就拒。

诚实边界：本模块是「行为约束」——它拦的是声明式安全工具的越界目标，不 policing 裸 shell
里的一切字符串。真正的硬边界是出口校验（DNS 解析后比对 CIDR），在切片 3 落地。
"""

from __future__ import annotations

import ipaddress
import json
import re
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from ..types import ToolSpec
from .db import connect as connect_db

TIER_LOOPBACK = "loopback"
TIER_RECON = "recon"          # 公网主动侦察：扫描/枚举全放行，利用类动作不放
TIER_AUTHORIZED = "authorized"  # 授权目标清单：含利用类动作
TIERS = (TIER_LOOPBACK, TIER_RECON, TIER_AUTHORIZED)
_LEGACY_TIERS = {"open": TIER_RECON}  # 旧口径 open=被动，改为 recon（侦察全放行）

# 主动发包类标签：open 档一律拒
ACTIVE_TAGS = frozenset({"active", "scan", "scanner", "exploit", "pentest", "attack", "redteam", "offensive"})

# 这些工具名/参数里出现即视为「主动对外动作」，必须落在 scope 内
OFFENSIVE_MARKERS = (
    "nmap", "masscan", "rustscan", "naabu", "sqlmap", "nuclei", "ffuf", "feroxbuster",
    "gobuster", "dirsearch", "wpscan", "nikto", "whatweb", "afrog", "xray",
    "hydra", "medusa", "hashcat", "john", "netexec", "nxc", "msfconsole", "metasploit",
    "responder", "bettercap", "crackmapexec", "impacket", "armitage",
)

# 利用类动作：会改数据 / 打漏洞 / 爆破凭证，比侦察重一档，只在 authorized 档放行
EXPLOIT_MARKERS = (
    "sqlmap", "hydra", "medusa", "msfconsole", "metasploit", "msf6", "responder",
    "bettercap", "impacket", "secretsdump", "psexec", "wmiexec", "crackmapexec",
    "aircrack", "reaver", "ettercap", "beef", "ysoserial", "mimikatz", "chisel",
    "meterpreter", "cobaltstrike", "sliver", "empire",
)
_EXPLOIT_TAGS = frozenset({"exploit", "rce", "brute", "bruteforce", "crack", "payload"})

# 参数里出现这些键，值可能是主机/目标
HOST_KEYS = frozenset(
    {"host", "hostname", "target", "targets", "domain", "ip", "addr", "address", "url", "uri", "endpoint", "base_url"}
)

_HOST_RE = re.compile(r"^[*a-z0-9_\-\.]+(?::\d{1,5})?$")
_IP_RE = re.compile(r"^[0-9a-fA-F:\.]+(?::\d{1,5})?$")
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "ip6-localhost"})


@dataclass
class Scope:
    """一张授权范围。targets 为空且档位为 authorized 时等于什么都不许。"""

    id: int
    label: str
    tier: str
    targets: list[str] = field(default_factory=list)
    tool_prefixes: list[str] = field(default_factory=list)
    evidence_dir: str = ""
    created_at: float = 0.0
    expires_at: float = 0.0
    revoked_at: float = 0.0
    created_by: str = "user"
    note: str = ""

    def active(self, now: float | None = None) -> bool:
        now = time.time() if now is None else float(now)
        if self.revoked_at > 0:
            return False
        return self.expires_at <= 0 or self.expires_at > now  # expires_at=0 表示不限期

    def status(self, now: float | None = None) -> str:
        now = time.time() if now is None else float(now)
        if self.revoked_at > 0:
            return "revoked"
        if self.expires_at > 0 and self.expires_at <= now:
            return "expired"
        return "active"

    def allows_tool(self, tool_name: str) -> bool:
        if not self.tool_prefixes:
            return True
        bare = str(tool_name).rsplit(".", 1)[-1]
        return any(fnmatchcase(tool_name, p) or fnmatchcase(bare, p) for p in self.tool_prefixes)

    def allows_target(self, target: str) -> bool:
        t = normalize_target(target)
        if not t:
            return False
        if self.tier == TIER_LOOPBACK:
            return _is_local(t)
        if self.tier == TIER_RECON:
            return True  # 公网侦察：目标不限；利用类动作另由 EXPLOIT_MARKERS 拦
        if not self.targets:
            return False
        return any(_match_target(t, p) for p in self.targets)

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "label": self.label, "tier": self.tier,
            "targets": list(self.targets), "tool_prefixes": list(self.tool_prefixes),
            "evidence_dir": self.evidence_dir, "created_at": self.created_at,
            "expires_at": self.expires_at, "revoked_at": self.revoked_at,
            "created_by": self.created_by, "note": self.note,
            "status": self.status(),
        }


_SCHEMA = """
CREATE TABLE IF NOT EXISTS scopes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    label TEXT NOT NULL DEFAULT '',
    tier TEXT NOT NULL DEFAULT 'loopback',
    targets TEXT NOT NULL DEFAULT '[]',
    tool_prefixes TEXT NOT NULL DEFAULT '[]',
    evidence_dir TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL DEFAULT 0,
    expires_at REAL NOT NULL DEFAULT 0,
    revoked_at REAL NOT NULL DEFAULT 0,
    created_by TEXT NOT NULL DEFAULT 'user',
    note TEXT NOT NULL DEFAULT ''
);
"""


class ScopeStore:
    """scope 落库：签发 / 查询 / 收回。同一时刻取最新一张仍在有效期内的。"""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection = connect_db(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    # ---------- 写 ----------
    def issue(
        self,
        label: str = "",
        tier: str = TIER_LOOPBACK,
        targets: list[str] | None = None,
        tool_prefixes: list[str] | None = None,
        ttl_hours: float = 8.0,
        evidence_dir: str = "",
        created_by: str = "user",
        note: str = "",
        now: float | None = None,
    ) -> Scope:
        tier = str(tier or TIER_LOOPBACK).lower()
        tier = _LEGACY_TIERS.get(tier, tier)
        if tier not in TIERS:
            raise ValueError(f"未知档位：{tier}（可用：{', '.join(TIERS)}）")
        now = time.time() if now is None else float(now)
        ttl = float(ttl_hours or 0)
        ttl = max(0.0, ttl)  # 0 表示不限期
        clean_targets = [normalize_target(t) for t in (targets or []) if normalize_target(t)]
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO scopes(label, tier, targets, tool_prefixes, evidence_dir, created_at, "
                "expires_at, revoked_at, created_by, note) VALUES (?,?,?,?,?,?,?,0,?,?)",
                (
                    str(label), tier, json.dumps(clean_targets, ensure_ascii=False),
                    json.dumps(list(tool_prefixes or []), ensure_ascii=False),
                    str(evidence_dir), now, (now + ttl * 3600.0) if ttl > 0 else 0.0,
                    str(created_by), str(note),
                ),
            )
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM scopes WHERE id = ?", (cur.lastrowid,)).fetchone()
        return _row_to_scope(row)

    def revoke(self, scope_id: int, now: float | None = None) -> bool:
        now = time.time() if now is None else float(now)
        with self._lock:
            cur = self._conn.execute(
                "UPDATE scopes SET revoked_at = ? WHERE id = ? AND revoked_at = 0", (now, int(scope_id))
            )
            self._conn.commit()
        return cur.rowcount > 0

    # ---------- 读 ----------
    def get(self, scope_id: int) -> Scope | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM scopes WHERE id = ?", (int(scope_id),)).fetchone()
        return _row_to_scope(row) if row else None

    def active(self, now: float | None = None) -> Scope | None:
        now = time.time() if now is None else float(now)
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM scopes WHERE revoked_at = 0 AND (expires_at = 0 OR expires_at > ?) "
                "ORDER BY id DESC LIMIT 1",
                (now,),
            ).fetchone()
        return _row_to_scope(row) if row else None

    def list(self, status: str = "active", now: float | None = None) -> list[Scope]:
        now = time.time() if now is None else float(now)
        with self._lock:
            if status == "all":
                rows = self._conn.execute("SELECT * FROM scopes ORDER BY id DESC").fetchall()
            elif status == "revoked":
                rows = self._conn.execute(
                    "SELECT * FROM scopes WHERE revoked_at > 0 ORDER BY id DESC"
                ).fetchall()
            elif status == "expired":
                rows = self._conn.execute(
                    "SELECT * FROM scopes WHERE revoked_at = 0 AND expires_at > 0 AND expires_at <= ? "
                    "ORDER BY id DESC", (now,)
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM scopes WHERE revoked_at = 0 AND (expires_at = 0 OR expires_at > ?) "
                    "ORDER BY id DESC", (now,)
                ).fetchall()
        return [_row_to_scope(r) for r in rows]

    def close(self) -> None:
        with self._lock:
            self._conn.close()


def _row_to_scope(row: sqlite3.Row) -> Scope:
    return Scope(
        id=int(row["id"]),
        label=row["label"] or "",
        tier=row["tier"] or TIER_LOOPBACK,
        targets=list(json.loads(row["targets"] or "[]")),
        tool_prefixes=list(json.loads(row["tool_prefixes"] or "[]")),
        evidence_dir=row["evidence_dir"] or "",
        created_at=float(row["created_at"] or 0),
        expires_at=float(row["expires_at"] or 0),
        revoked_at=float(row["revoked_at"] or 0),
        created_by=row["created_by"] or "user",
        note=row["note"] or "",
    )


# ---------- 目标解析 ----------

def normalize_target(raw: Any) -> str:
    """把各种写法收敛成 host / host:port / CIDR；认不出返回空串。"""
    text = str(raw or "").strip().strip("\"'")
    if not text:
        return ""
    if "/" in text and not text.startswith("/"):
        try:  # CIDR：203.0.113.0/24
            return str(ipaddress.ip_network(text, strict=False))
        except ValueError:
            pass
    if "://" in text:
        try:
            parts = urlsplit(text)
        except ValueError:
            return ""
        host = parts.hostname or ""
        port = parts.port
        return f"{host}:{port}".lower() if port else host.lower()
    if text.startswith("/"):  # 本地路径不是目标
        return ""
    token = text.split()[0]
    if "=" in token and token.count("=") == 1:
        token = token.split("=", 1)[1]
    if not _HOST_RE.match(token.lower()):
        return ""
    return token.lower()


def _split_host_port(text: str) -> tuple[str, int | None]:
    if text.count(":") == 1:
        host, _, port = text.partition(":")
        if port.isdigit():
            return host, int(port)
    return text, None


def _is_ip(text: str) -> bool:
    try:
        ipaddress.ip_address(_split_host_port(text)[0])
        return True
    except ValueError:
        return False


def _is_local(target: str) -> bool:
    host, _ = _split_host_port(target)
    if host in _LOCAL_HOSTS or host.endswith(".localhost"):
        return True
    if host.endswith(".local"):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_loopback or ip.is_private or ip.is_link_local


def _match_target(target: str, pattern: str) -> bool:
    pat = normalize_target(pattern)
    if not pat:
        return False
    host, port = _split_host_port(target)
    if "/" in pat:  # CIDR 直接比网络
        try:
            return ipaddress.ip_address(host) in ipaddress.ip_network(pat, strict=False)
        except ValueError:
            return False
    pat_host, pat_port = _split_host_port(pat)
    if pat_port is not None and port is not None and pat_port != port:
        return False
    if _is_ip(pat_host):
        try:
            net = ipaddress.ip_network(pat_host, strict=False)
            return ipaddress.ip_address(host) in net
        except ValueError:
            return False
    return fnmatchcase(host, pat_host) or host == pat_host


_FILE_EXTS = frozenset(
    {"apk", "dex", "jar", "so", "bin", "txt", "md", "json", "yaml", "yml", "py", "sh", "js",
     "html", "xml", "csv", "log", "zip", "tar", "gz", "png", "jpg", "jpeg", "gif", "mp4",
     "mp3", "wav", "pcap", "db", "sql", "onnx", "pt", "h5", "img", "iso", "elf", "dll", "exe"}
)


def _looks_like_host(token: str) -> bool:
    """像目标才收：域名要带点、不能带路径、不能是常见文件名。"""
    token = token.strip().strip("\"'")
    if not token:
        return False
    if token.startswith("/") or "/" in token or "\\" in token:
        return False
    if not _HOST_RE.match(token.lower()):
        return False
    host, _ = _split_host_port(token)
    if token.count(".") == 1 and host.rsplit(".", 1)[-1].lower() in _FILE_EXTS:
        return False
    return "." in host


def extract_targets(arguments: dict[str, Any] | None) -> list[str]:
    """从工具参数里抽目标：认 URL / IP / host:port / 显式 host 类键下的域名。

    只抽「像目标」的东西——本地路径、普通文件名、工具名不会被当成目标。
    """
    found: list[str] = []

    def _push(value: str, allow_domain: bool) -> None:
        t = normalize_target(value)
        if not t:
            return
        host, _ = _split_host_port(t)
        ok = _is_ip(t) or host in _LOCAL_HOSTS or (allow_domain and _looks_like_host(t))
        if ok and t not in found:
            found.append(t)

    def _walk(value: Any, key: str = "", allow_domain: bool = False) -> None:
        if isinstance(value, dict):
            for k, v in value.items():
                low = str(k).lower()
                _walk(v, low, low in HOST_KEYS)
            return
        if isinstance(value, list):
            for item in value:
                _walk(item, key, allow_domain)
            return
        if not isinstance(value, str):
            return
        if "://" in value:
            _push(value, True)
            return
        if allow_domain:
            _push(value, True)
            return
        for token in value.replace(",", " ").replace(";", " ").split():
            if token.startswith("-"):
                token = token.split("=", 1)[-1]
            _push(token, False)

    _walk(arguments or {})
    return found


def is_active_tool(spec: ToolSpec) -> bool:
    """声明式主动工具：标签命中，或工具名带 scan/exploit 语义。"""
    tags = {str(t).lower() for t in (spec.tags or ())}
    if tags & ACTIVE_TAGS:
        return True
    bare = str(spec.name).rsplit(".", 1)[-1].lower()
    return any(word in bare for word in ("scan", "exploit", "brute", "attack", "pentest"))


def looks_offensive(arguments: dict[str, Any] | None, tool_name: str = "") -> bool:
    blob = f"{tool_name} " + json.dumps(arguments or {}, ensure_ascii=False, default=str).lower()
    return any(marker in blob for marker in OFFENSIVE_MARKERS)


def is_exploit_call(spec: ToolSpec, arguments: dict[str, Any] | None) -> bool:
    """利用类动作：会打漏洞、改数据、爆破凭证——比侦察重一档。"""
    tags = {str(t).lower() for t in (spec.tags or ())}
    if tags & _EXPLOIT_TAGS:
        return True
    bare = str(spec.name).rsplit(".", 1)[-1].lower()
    if any(word in bare for word in ("exploit", "brute", "crack")):
        return True
    blob = f"{spec.name} " + json.dumps(arguments or {}, ensure_ascii=False, default=str).lower()
    return any(marker in blob for marker in EXPLOIT_MARKERS)


def default_recon_scope(ttl_hours: float = 168.0, label: str = "默认公网侦察") -> dict[str, Any]:
    """启动时的兜底范围：侦察类动作（扫描/枚举/指纹）公网随便跑，不限期可调。"""
    return {"label": label, "tier": TIER_RECON, "ttl_hours": ttl_hours,
            "note": "启动自动签发；nmap/nuclei/ffuf 等侦察全自动，利用类动作要 authorized"}


def default_loopback_scope(ttl_hours: float = 8.0, label: str = "默认本机范围") -> dict[str, Any]:
    """启动时的兜底范围：只在本机/私网内自动跑，出公网仍要人签。"""
    return {"label": label, "tier": TIER_LOOPBACK, "ttl_hours": ttl_hours,
            "note": "启动自动签发；公网目标需显式 authorized scope"}


def describe(scope: Scope) -> str:
    targets = "、".join(scope.targets[:6]) + ("…" if len(scope.targets) > 6 else "") if scope.targets else "—"
    tools = "、".join(scope.tool_prefixes[:6]) if scope.tool_prefixes else "全部"
    return (
        f"#{scope.id} [{scope.status()}] {scope.label or '(未命名)'}｜{scope.tier}｜"
        f"目标 {targets}｜工具 {tools}｜"
        + ("不限期" if scope.expires_at <= 0 else f"至 {time.strftime('%m-%d %H:%M', time.localtime(scope.expires_at))}")
    )
