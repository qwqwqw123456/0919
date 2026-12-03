"""工具参数校验：接口要窄，就把 schema 当真用。

此前 `ToolSpec.input_schema` 只是给模型看的说明书，执行时不校验，于是
「字段名写错 / 缺必填 / 类型不对 / 多塞字段」全靠各源自己 if 判断，
错法各不相同，有的静默按默认值跑偏。这里统一在 registry 入口校验一次。

只支持 JSON Schema 里真正用得到的子集（type / required / enum / properties /
items / additionalProperties），不引第三方依赖，也不用 Pydantic 反射：
校验器自己越简单，出错的姿势越少。
"""

from __future__ import annotations

from typing import Any

_TYPES: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "object": (dict,),
    "array": (list, tuple),
    "null": (type(None),),
}


def _type_name(value: Any) -> str:
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, (list, tuple)):
        return "array"
    if isinstance(value, dict):
        return "object"
    if value is None:
        return "null"
    return type(value).__name__


def _check_value(path: str, schema: dict[str, Any], value: Any) -> list[str]:
    issues: list[str] = []
    expected = schema.get("type")
    if expected:
        allowed = expected if isinstance(expected, list) else [expected]
        ok = False
        for name in allowed:
            py = _TYPES.get(name)
            if py is None:
                ok = True          # 未知类型声明：不擅自拦
                break
            # bool 是 int 的子类，别让 True 冒充 1
            if name in ("integer", "number") and isinstance(value, bool):
                continue
            if isinstance(value, py):
                ok = True
                break
        if not ok:
            issues.append(f"{path} 应为 {expected}，实际是 {_type_name(value)}")

    if "enum" in schema and value not in (schema["enum"] or []):
        issues.append(f"{path} 只能是 {schema['enum']} 之一，实际 {value!r}")

    if isinstance(value, str):
        if schema.get("minLength") and len(value) < int(schema["minLength"]):
            issues.append(f"{path} 长度不足 {schema['minLength']}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            issues.append(f"{path} 不能小于 {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            issues.append(f"{path} 不能大于 {schema['maximum']}")

    if isinstance(value, dict):
        props = schema.get("properties") or {}
        required = schema.get("required") or []
        for key in required:
            if key not in value:
                issues.append(f"缺少必填字段 {path}.{key}")
        for key, item in value.items():
            sub = props.get(key)
            if sub is None:
                # 没声明 properties 的 schema 视为「作者没打算做窄接口」，放行；
                # 一旦声明了字段，就只接受这些字段。
                if not props or schema.get("additionalProperties", False):
                    continue
                issues.append(
                    f"{path}.{key} 不在允许字段内（可用：{sorted(props) or '无'}）"
                )
                continue
            issues.extend(_check_value(f"{path}.{key}", sub, item))

    if isinstance(value, (list, tuple)):
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for index, item in enumerate(value):
                issues.extend(_check_value(f"{path}[{index}]", item_schema, item))
    return issues


def check(schema: dict[str, Any] | None, arguments: dict[str, Any] | None) -> list[str]:
    """返回违规项；空列表表示通过。schema 缺 type 时不拦（老工具保持原样）。"""
    if not schema or not isinstance(schema, dict):
        return []
    if not schema.get("type"):
        return []
    data = arguments if arguments is not None else {}
    return _check_value("参数", schema, data)


def flatten(issues: list[str], limit: int = 8) -> str:
    shown = issues[:limit]
    tail = "" if len(issues) <= limit else f"（另有 {len(issues) - limit} 项未列）"
    return "\n".join(f"- {item}" for item in shown) + tail
