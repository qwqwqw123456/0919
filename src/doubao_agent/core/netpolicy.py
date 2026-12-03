"""网络通信 / 模型等待 的策略层（Policy）。

把「等多久、重试几次、退避多长、轮询多密、连池多大」从各处的写死常量收进一份配置，
Agent 可以自己改这份配置来提速：`Policy.set()` 改完即生效（provider 每次调用读快照），
写回 agent.yaml 的 `policy:` 段，重启后依然生效。

生效边界（写在代码里也写给用的人）：
- 即时生效：超时、重试次数、退避、抖动、轮询间隔、重试状态码。
- 需重建连接：keepalive / 连接池大小 / http2（httpx 在客户端构造时固化）。

优先级：内置默认 < 预设 preset < agent.yaml `policy:` 段 < 环境变量
`AGENT_POLICY_<族>_<字段>`（例：AGENT_POLICY_MODEL_RETRIES=3）。
"""

from __future__ import annotations

import os
import random
import threading
import time
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Callable


@dataclass
class NetPolicy:
    """一次网络请求怎么等、失败怎么重来。"""

    connect_timeout: float = 3.0      # 建连超时（秒）
    read_timeout: float = 30.0        # 两次收包之间的超时
    write_timeout: float = 15.0       # 发送超时
    pool_timeout: float = 3.0         # 等连接池空闲槽的超时
    retries: int = 1                  # 同一次请求内允许的重试次数（不含首次）
    backoff_base: float = 0.15        # 退避基数：第 n 次重试等 base * 2^(n-1)
    backoff_max: float = 2.0          # 单次退避上限（秒）
    jitter: float = 0.25              # 退避抖动比例（0=不抖，避免同时重试撞车）
    retry_status: tuple[int, ...] = (429, 500, 502, 503, 504)
    retry_on_timeout: bool = False    # 超时是否重试：默认否（端点卡死时重试只会把等待×N）
    keepalive: int = 20               # 连接保活池大小（需重建连接才生效）
    max_connections: int = 50         # 总连接上限（需重建连接才生效）
    http2: bool = False               # 需重建连接才生效


@dataclass
class ModelPolicy:
    """一次模型调用怎么等、超了怎么重来、异步任务怎么轮询。"""

    timeout: float = 120.0            # 整体超时（秒）
    first_byte: float = 20.0          # 首字节/首个响应头超时
    retries: int = 1                  # 模型级重试次数（不含首次）
    backoff_base: float = 0.2
    backoff_max: float = 1.5
    jitter: float = 0.25
    poll_interval: float = 1.0        # 等异步结果/远端任务的轮询起点（秒）
    poll_max: float = 30.0            # 轮询间隔上限（指数放大到顶）
    poll_timeout: float = 600.0       # 等一个异步结果的总时限，0=不限


DEFAULT = {"net": NetPolicy(), "model": ModelPolicy()}

# 预设：只给「改哪几档」，其余沿用默认。
PRESETS: dict[str, dict[str, dict[str, Any]]] = {
    # 追延迟：短超时 + 快重试 + 密轮询；代价是弱网下更容易失败
    "turbo": {
        "net": {"connect_timeout": 1.5, "read_timeout": 15.0, "retries": 2,
                "backoff_base": 0.08, "backoff_max": 0.6, "jitter": 0.4,
                "keepalive": 40},
        "model": {"timeout": 45.0, "first_byte": 8.0, "retries": 2,
                  "backoff_base": 0.1, "backoff_max": 0.8, "jitter": 0.4,
                  "poll_interval": 0.4, "poll_max": 5.0},
    },
    # 默认：够用，不太激进
    "balanced": {},
    # 追成功率：长超时 + 多重试 + 慢退避 + 稀疏轮询；代价是慢
    "careful": {
        "net": {"connect_timeout": 6.0, "read_timeout": 90.0, "retries": 3,
                "backoff_base": 0.6, "backoff_max": 8.0, "jitter": 0.2},
        "model": {"timeout": 300.0, "first_byte": 60.0, "retries": 3,
                  "backoff_base": 1.0, "backoff_max": 10.0,
                  "poll_interval": 2.0, "poll_max": 30.0},
    },
}

ENV_PREFIX = "AGENT_POLICY_"

# 硬边界：Agent 可以自己调策略，但没有边界就是自己踩自己的刹车。
# 越界直接报错，不静默夹取——夹取会让"我以为改成了 5"和实际值不一致，事故时查不出来。
BOUNDS: dict[str, tuple[float, float]] = {
    "net.connect_timeout": (0.2, 30.0),
    "net.read_timeout": (1.0, 300.0),
    "net.write_timeout": (1.0, 120.0),
    "net.pool_timeout": (0.2, 60.0),
    "net.retries": (0, 5),
    "net.backoff_base": (0.0, 10.0),
    "net.backoff_max": (0.0, 60.0),
    "net.jitter": (0.0, 1.0),
    "net.keepalive": (1, 200),
    "net.max_connections": (1, 500),
    # model.timeout 下限 5s：允许 0 等于允许"无限等"，一次卡死就整单挂住
    "model.timeout": (5.0, 900.0),
    "model.first_byte": (1.0, 180.0),
    "model.retries": (0, 5),
    "model.backoff_base": (0.0, 10.0),
    "model.backoff_max": (0.0, 60.0),
    "model.jitter": (0.0, 1.0),
    "model.poll_interval": (0.05, 30.0),
    "model.poll_max": (0.2, 300.0),
    "model.poll_timeout": (0.0, 1800.0),
}


class PolicyError(ValueError):
    """配置非法：宁可报错，不静默纠正成别的值。"""


def _coerce(default: Any, raw: Any) -> Any:
    if isinstance(default, bool):
        if isinstance(raw, str):
            return raw.strip().lower() in ("1", "true", "yes", "on")
        return bool(raw)
    if isinstance(default, int) and not isinstance(default, bool):
        value = int(raw)
        return value
    if isinstance(default, float):
        return float(raw)
    if isinstance(default, tuple):
        if isinstance(raw, (list, tuple)):
            return tuple(int(x) for x in raw)
        return tuple(int(x) for x in str(raw).replace(";", ",").split(",") if str(x).strip())
    return str(raw)


class Policy:
    """一份可热改的策略表；线程安全，读的是不可变快照。"""

    def __init__(
        self,
        config_path: str | os.PathLike[str] | None = None,
        environ: dict[str, str] | None = None,
        clock: Callable[[], float] = time.monotonic,
        rng: random.Random | None = None,
    ) -> None:
        self.path = Path(config_path).expanduser() if config_path else None
        self._environ = dict(os.environ if environ is None else environ)
        self._clock = clock
        self._rng = rng or random.Random()
        self._lock = threading.RLock()
        self._sources: dict[str, str] = {}
        self._mtime = -1.0
        self._version = 0
        self._net, self._model = replace(DEFAULT["net"]), replace(DEFAULT["model"])
        self._preset = ""
        self._latencies: dict[str, list[float]] = {"net": [], "model": []}
        self._firsts: dict[str, list[float]] = {"net": [], "model": []}
        self._fails: dict[str, int] = {"net": 0, "model": 0}
        self._last_tune: dict[str, Any] | None = None
        for key, val in asdict(self._net).items():
            self._sources[f"net.{key}"] = "default"
        for key, val in asdict(self._model).items():
            self._sources[f"model.{key}"] = "default"
        self.reload(force=True)

    # ---------- 读 ----------
    def reload(self, force: bool = False) -> bool:
        """agent.yaml 变了就重读（按 mtime）；返回是否真的重载过。"""
        if self.path is None:
            return False
        try:
            mtime = self.path.stat().st_mtime
        except OSError:
            return False
        with self._lock:
            if not force and mtime == self._mtime:
                return False
            self._mtime = mtime
            self._net, self._model = replace(DEFAULT["net"]), replace(DEFAULT["model"])
            self._sources = {f"net.{k}": "default" for k in asdict(self._net)}
            self._sources.update({f"model.{k}": "default" for k in asdict(self._model)})
            self._preset = ""
            try:
                import yaml

                data = yaml.safe_load(self.path.read_text(encoding="utf-8")) or {}
            except Exception:  # noqa: BLE001 - 配置坏了不该让进程起不来
                self._version += 1
                return False
            block = dict((data.get("policy") or {}) if isinstance(data, dict) else {})
            preset = str(block.get("preset") or "").strip()
            if preset and preset not in PRESETS:
                raise PolicyError(f"未知 preset：{preset}（可用：{sorted(PRESETS)}）")
            if preset:
                self._apply_preset_dict(PRESETS[preset], source=f"preset:{preset}")
                self._preset = preset
            for fam in ("net", "model"):
                sub = block.get(fam) or {}
                if isinstance(sub, dict):
                    for k, v in sub.items():
                        self._assign(fam, k, v, source="agent.yaml")
            self._apply_env()
            self._version += 1
            return True

    def _apply_preset_dict(self, payload: dict[str, dict[str, Any]], source: str) -> None:
        for fam, sub in payload.items():
            for k, v in sub.items():
                self._assign(fam, k, v, source=source)

    def _assign(self, fam: str, key: str, raw: Any, source: str) -> None:
        target = self._net if fam == "net" else self._model
        spec = {f.name: f for f in fields(target)}
        if key not in spec:
            raise PolicyError(f"未知策略项：{fam}.{key}")
        default = getattr(replace(DEFAULT[fam]), key)
        try:
            value = _coerce(default, raw)
        except (TypeError, ValueError) as exc:
            raise PolicyError(f"{fam}.{key} 的值不合法：{raw!r}") from exc
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if value < 0:
                raise PolicyError(f"{fam}.{key} 不能为负：{value}")
            bounds = BOUNDS.get(f"{fam}.{key}")
            if bounds and not (bounds[0] <= value <= bounds[1]):
                raise PolicyError(
                    f"{fam}.{key}={value} 越界，允许范围 {bounds[0]}~{bounds[1]}"
                )
        setattr(target, key, value)
        self._sources[f"{fam}.{key}"] = source

    def _apply_env(self) -> None:
        for env_key, raw in self._environ.items():
            if not env_key.startswith(ENV_PREFIX):
                continue
            rest = env_key[len(ENV_PREFIX):].lower()
            if "_" not in rest:
                continue
            fam, key = rest.split("_", 1)
            if fam not in ("net", "model"):
                continue
            self._assign(fam, key, raw, source=f"env:{env_key}")

    def snapshot(self) -> dict[str, Any]:
        """每次调用取一份快照：改配置不影响正在跑的那次请求。"""
        self.reload()
        with self._lock:
            return {
                "net": replace(self._net),
                "model": replace(self._model),
                "preset": self._preset,
                "version": self._version,
            }

    @property
    def net(self) -> NetPolicy:
        self.reload()
        with self._lock:
            return replace(self._net)

    @property
    def model(self) -> ModelPolicy:
        self.reload()
        with self._lock:
            return replace(self._model)

    @property
    def version(self) -> int:
        return self._version

    def explain(self) -> list[dict[str, Any]]:
        """每个字段当前值 + 它是从哪来的（default / preset / agent.yaml / env）。"""
        snap = self.snapshot()
        rows = []
        for fam in ("net", "model"):
            for k, v in asdict(snap[fam]).items():
                rows.append({"key": f"{fam}.{k}", "value": v,
                             "source": self._sources.get(f"{fam}.{k}", "?")})
        return rows

    # ---------- 写 ----------
    def set(self, key: str, raw: Any, persist: bool = True) -> dict[str, Any]:
        """改一项：形如 `model.retries`。persist=True 时写回 agent.yaml。"""
        if "." not in key:
            raise PolicyError("键要写成 族.字段，例如 model.retries")
        fam, name = key.split(".", 1)
        if fam not in ("net", "model"):
            raise PolicyError(f"未知策略族：{fam}")
        with self._lock:
            self._assign(fam, name, raw, source="set()")
            self._version += 1
            if persist and self.path is not None:
                self._persist()
            return {"key": key, "value": getattr(self._net if fam == "net" else self._model, name),
                    "version": self._version}

    def set_many(self, items: dict[str, Any], persist: bool = True) -> dict[str, Any]:
        for k, v in items.items():
            self.set(k, v, persist=False)
        if persist and self.path is not None:
            self._persist()
        return {"changed": list(items), "version": self._version}

    def preset(self, name: str, persist: bool = True) -> dict[str, Any]:
        if name not in PRESETS:
            raise PolicyError(f"未知 preset：{name}（可用：{sorted(PRESETS)}）")
        with self._lock:
            self._net, self._model = replace(DEFAULT["net"]), replace(DEFAULT["model"])
            self._sources = {f"net.{k}": "default" for k in asdict(self._net)}
            self._sources.update({f"model.{k}": "default" for k in asdict(self._model)})
            self._apply_preset_dict(PRESETS[name], source=f"preset:{name}")
            self._preset = name
            self._apply_env()
            self._version += 1
            if persist and self.path is not None:
                self._persist()
        return {"preset": name, "version": self._version}

    def _persist(self) -> None:
        """只改 policy 段，其余配置原样写回。"""
        if self.path is None:
            return
        import yaml

        data = {}
        try:
            data = yaml.safe_load(self.path.read_text(encoding="utf-8")) or {}
        except OSError:
            data = {}
        if not isinstance(data, dict):
            data = {}
        block: dict[str, Any] = {"preset": self._preset} if self._preset else {}
        for fam, obj in (("net", self._net), ("model", self._model)):
            sub = {}
            for f in fields(obj):
                key = f.name
                if self._sources.get(f"{fam}.{key}", "default") in ("default", f"preset:{self._preset}"):
                    continue
                sub[key] = getattr(obj, key)
            if sub:
                block[fam] = sub
        data["policy"] = block
        self.path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
        try:
            self._mtime = self.path.stat().st_mtime
        except OSError:
            self._mtime = -1.0

    def note_tune(self, reason: str, diff: dict[str, Any]) -> None:
        """记一笔「谁在什么时候改了什么、为什么」：报告里要能看到这次改动的来由。"""
        with self._lock:
            self._last_tune = {"at": time.strftime("%Y-%m-%d %H:%M:%S"), "reason": reason, "diff": diff}

    def last_tune(self) -> dict[str, Any] | None:
        with self._lock:
            return dict(self._last_tune) if self._last_tune else None

    def check_consistency(self) -> list[str]:
        """整体自查：单项都合法，组合起来会不会自相矛盾。返回问题列表，空=通过。"""
        with self._lock:
            issues = []
            if self._model.first_byte > self._model.timeout:
                issues.append(
                    f"model.first_byte={self._model.first_byte} 大于 model.timeout={self._model.timeout}"
                )
            for fam, obj in (("net", self._net), ("model", self._model)):
                if obj.backoff_max and obj.backoff_base and obj.backoff_max < obj.backoff_base:
                    issues.append(f"{fam}.backoff_max={obj.backoff_max} 小于 backoff_base={obj.backoff_base}")
            if self._model.poll_max < self._model.poll_interval:
                issues.append(
                    f"model.poll_max={self._model.poll_max} 小于 poll_interval={self._model.poll_interval}"
                )
            return issues

    # ---------- 观测与建议 ----------
    def record(self, fam: str, latency: float, ok: bool = True, first: float | None = None) -> None:
        """记一次真实耗时。first 是首包耗时：判 first_byte 只能用这个，不能用总时长。"""
        with self._lock:
            bucket = self._latencies.setdefault(fam, [])
            bucket.append(max(0.0, float(latency)))
            del bucket[:-200]
            if first is not None:
                fb = self._firsts.setdefault(fam, [])
                fb.append(max(0.0, float(first)))
                del fb[:-200]
            if not ok:
                self._fails[fam] = self._fails.get(fam, 0) + 1

    @staticmethod
    def _pct(sorted_vals: list[float], q: float) -> float:
        """百分位取整要在 [0, n-1] 内，否则 n=2 时 p90 会取到最小值（比 p50 还小）。"""
        if not sorted_vals:
            return 0.0
        idx = int(round(q * (len(sorted_vals) - 1)))
        return sorted_vals[max(0, min(len(sorted_vals) - 1, idx))]

    def stats(self) -> dict[str, Any]:
        with self._lock:
            out = {}
            for fam, vals in self._latencies.items():
                firsts = sorted(self._firsts.get(fam, []))
                if not vals:
                    out[fam] = {"n": 0, "p50": None, "p90": None, "fails": self._fails.get(fam, 0),
                                "first_n": len(firsts),
                                "first_p50": round(self._pct(firsts, 0.5), 3) if firsts else None,
                                "first_p90": round(self._pct(firsts, 0.9), 3) if firsts else None}
                    continue
                s = sorted(vals)
                out[fam] = {"n": len(s), "p50": round(self._pct(s, 0.5), 3),
                            "p90": round(self._pct(s, 0.9), 3),
                            "max": round(s[-1], 3), "fails": self._fails.get(fam, 0),
                            "first_n": len(firsts),
                            "first_p50": round(self._pct(firsts, 0.5), 3) if firsts else None,
                            "first_p90": round(self._pct(firsts, 0.9), 3) if firsts else None}
            return out

    def suggest(self) -> list[dict[str, Any]]:
        """按实测延迟给出「改哪几项能提速/更稳」的建议；只建议，不自动改。"""
        st = self.stats()
        tips = []
        m = st.get("model", {})
        # 首字节阈值只能用首包样本推：总时长 p50 常常是"生成完"的时间，拿它压 first_byte 必误杀
        fp = m.get("first_p90")
        if fp:
            cur = self.model.first_byte
            if cur > max(3.0, fp * 2):
                tips.append({"key": "model.first_byte", "to": round(max(3.0, fp * 1.6), 1),
                             "why": f"首包 p90 {fp}s，阈值 {cur}s 过于保守"})
            elif cur < fp * 1.2:
                tips.append({"key": "model.first_byte", "to": round(fp * 1.5, 1),
                             "why": f"首包 p90 {fp}s，阈值 {cur}s 贴着实测，异常时会误杀"})
        if m.get("p90") and self.model.timeout > max(10.0, m["p90"] * 6):
            tips.append({"key": "model.timeout", "to": round(max(10.0, m["p90"] * 4), 1),
                         "why": f"整体 p90 {m['p90']}s，超时 {self.model.timeout}s 可收紧"})
        n = st.get("net", {})
        if n.get("fails") and self.net.backoff_base > 0.5:
            tips.append({"key": "net.backoff_base", "to": 0.2, "why": "失败多且退避过长，先降 base 再观察"})
        if n.get("fails", 0) >= 2 and self.net.retries < 2:
            tips.append({"key": "net.retries", "to": 2, "why": "已有 ≥2 次失败，单次请求重试 1→2 更稳"})
        return tips

    def sleep_backoff(self, fam: str, attempt: int) -> float:
        """第 attempt 次（1 起）重试前应睡多久：指数 + 上限 + 抖动。"""
        spec = self.net if fam == "net" else self.model
        raw = min(spec.backoff_max, spec.backoff_base * (2 ** max(0, attempt - 1)))
        if spec.jitter > 0:
            raw *= 1.0 + self._rng.uniform(-spec.jitter, spec.jitter)
        return max(0.0, raw)

    def httpx_timeout(self, fam: str = "net") -> Any:
        """给 httpx 用的超时对象（不引入 httpx 依赖时可当 dict 用）。"""
        spec = self.net if fam == "net" else self.model
        try:
            import httpx
        except ImportError:  # pragma: no cover
            return {"connect": spec.connect_timeout}
        if fam == "model":
            return httpx.Timeout(self.model.timeout, connect=self.net.connect_timeout,
                                 read=self.model.first_byte, write=self.net.write_timeout,
                                 pool=self.net.pool_timeout)
        return httpx.Timeout(spec.read_timeout, connect=spec.connect_timeout,
                             read=spec.read_timeout, write=spec.write_timeout,
                             pool=spec.pool_timeout)


def load(config_path: str | os.PathLike[str] | None = None, environ: dict[str, str] | None = None) -> Policy:
    return Policy(config_path, environ)
