from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from doubao_agent.sources.media import MediaSource
from doubao_agent.types import ToolCall


cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")


def _poster(path: Path) -> None:
    """造一张“海报”：底部深蓝文字 + 中部黑色方块（不该被擦）。"""
    img = np.full((400, 600, 3), 248, dtype=np.uint8)
    cv2.putText(img, "TEXT", (60, 320), cv2.FONT_HERSHEY_SIMPLEX, 3.0, (140, 70, 20), 8)
    cv2.rectangle(img, (240, 120), (340, 200), (20, 20, 20), -1)
    cv2.imwrite(str(path), img)


def test_remove_text_clears_ink_keeps_subject(tmp_path: Path) -> None:
    source = tmp_path / "poster.png"
    _poster(source)
    media = MediaSource(tmp_path)

    result = asyncio.run(
        media.call_tool(ToolCall(name="remove_text", arguments={"path": str(source)}, call_id="c1"))
    )

    assert result.ok, result.error
    out = Path(result.content.split()[0])
    cleaned = cv2.imread(str(out))
    assert cleaned is not None
    # 底部文字带里的深蓝笔触应基本消失
    gray = cv2.cvtColor(cleaned, cv2.COLOR_BGR2GRAY)
    band = gray[280:360, 40:560]
    assert int((band < 120).sum()) < 400
    # 中部的黑色方块仍要保留
    assert cleaned[160:200, 260:320].mean() < 40


def test_remove_text_rejects_missing_file(tmp_path: Path) -> None:
    media = MediaSource(tmp_path)
    result = asyncio.run(
        media.call_tool(ToolCall(name="remove_text", arguments={"path": "nope.png"}, call_id="c2"))
    )
    assert not result.ok
    assert "不存在" in (result.error or "")
