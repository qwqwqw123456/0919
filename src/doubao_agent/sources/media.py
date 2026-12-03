from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from ..types import Risk, SourceKind, ToolCall, ToolResult, ToolSpec


def _mask_from(img: Any, boxes: list[tuple[float, float, float, float]], threshold: int) -> Any:
    """按归一化框圈定区域，把区域内的深色/彩色文字笔触抠成掩膜。

    海报正文一般是深色字压在浅底上：区域限定 + 亮度阈值 + 形态学闭运算，
    比全局阈值稳得多（人物、衣服不会被误判）。
    """
    import cv2
    import numpy as np

    height, width = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ink = cv2.bitwise_or(
        cv2.inRange(hsv, np.array([96, 100, 40]), np.array([130, 255, 195])),
        cv2.inRange(gray, 0, threshold),
    )
    roi = np.zeros_like(ink)
    for x0, y0, x1, y1 in boxes:
        roi[int(y0 * height) : int(y1 * height), int(x0 * width) : int(x1 * width)] = 255
    mask = cv2.bitwise_and(ink, roi)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=4)
    mask = cv2.dilate(mask, kernel, iterations=2)
    # 小块噪点（纹理、边缘）不进掩膜，只补面积够的笔画
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    kept = np.zeros_like(mask)
    for index in range(1, count):
        if stats[index, cv2.CC_STAT_AREA] >= 25:
            kept[labels == index] = 255
    return kept


class MediaSource:
    """图片文字擦除：把海报正文/角标去掉，保留人物与背景质感。"""

    name = "media"
    kind = SourceKind.BUILTIN

    def __init__(self, workspace: str | Path) -> None:
        self.workspace = Path(workspace)

    def _resolve(self, raw: Any) -> Path:
        path = Path(str(raw)).expanduser()
        if not path.is_absolute():
            path = self.workspace / path
        return path

    async def list_tools(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                name="remove_text",
                description=(
                    "去掉图片里的文字（海报正文大字、角标文案），用邻近像素修补，保留人物和背景。"
                    "默认自动识别底部正文与右上角角标；也可以给 regions 精确圈定。"
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "图片路径（相对工作区或绝对路径）"},
                        "out": {"type": "string", "description": "输出路径，默认原文件名加 _notext"},
                        "regions": {
                            "type": "array",
                            "description": "要擦除的归一化框 [[x0,y0,x1,y1], ...]，坐标 0-1；不传则自动识别",
                            "items": {"type": "array", "items": {"type": "number"}},
                        },
                        "threshold": {
                            "type": "number",
                            "description": "把亮度低于该值的像素当成文字，默认 110",
                        },
                        "radius": {"type": "number", "description": "修补半径，默认 9"},
                    },
                    "required": ["path"],
                },
                kind=SourceKind.BUILTIN,
                risk=Risk.REVERSIBLE,
                source=self.name,
                idempotent=False,
            )
        ]

    async def call_tool(self, call: ToolCall) -> ToolResult:
        started = time.perf_counter()
        if call.name != "remove_text":
            return ToolResult(call_id=call.call_id, ok=False, error=f"unknown media tool: {call.name}")
        args = call.arguments or {}
        source = self._resolve(args.get("path") or "")
        if not source.is_file():
            return ToolResult(call_id=call.call_id, ok=False, error=f"图片不存在：{source}")
        try:
            import cv2
        except ImportError:
            return ToolResult(
                call_id=call.call_id,
                ok=False,
                error="缺少 opencv-python-headless 与 pillow，无法做图像修补",
            )

        img = cv2.imread(str(source))
        if img is None:
            return ToolResult(call_id=call.call_id, ok=False, error=f"读不了这张图（格式不支持？）：{source}")
        height, width = img.shape[:2]
        boxes = [
            tuple(float(value) for value in box)  # type: ignore[arg-type]
            for box in (args.get("regions") or [])
            if len(box) == 4
        ]
        if not boxes:
            # 默认两块：底部正文大字 + 右上角品牌文案（头像不动）
            boxes = [(0.0, 0.57, 1.0, 1.0), (0.74, 0.0, 1.0, 0.105)]
        mask = _mask_from(img, boxes, int(args.get("threshold") or 110))
        painted = int((mask > 0).sum())
        if painted == 0:
            return ToolResult(
                call_id=call.call_id,
                ok=False,
                error="区域内没找到文字笔触：确认图片方向，或用 regions 指定要擦的范围。",
                elapsed_ms=int((time.perf_counter() - started) * 1000),
            )

        cleaned = cv2.inpaint(img, mask, float(args.get("radius") or 8), cv2.INPAINT_TELEA)
        out = self._resolve(args.get("out") or source.with_name(f"{source.stem}_notext{source.suffix}"))
        out.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(out), cleaned):
            return ToolResult(call_id=call.call_id, ok=False, error=f"写不进输出文件：{out}")
        return ToolResult(
            call_id=call.call_id,
            ok=True,
            content=f"{out} {width}x{height} 擦除 {painted} 像素",
            elapsed_ms=int((time.perf_counter() - started) * 1000),
        )

    async def health(self) -> tuple[bool, str]:
        try:
            import cv2  # noqa: F401
        except ImportError:
            return False, "opencv 未安装"
        return True, "image text removal ready"
