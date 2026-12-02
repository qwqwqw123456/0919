# 工具与技能总账

> 自动生成于 2026-12-03 00:15，HEAD `a96eb0a`；由 `scripts/inventory.py` 现场测量。
> 手工维护的总账一定会过期，这个文件请重新生成，不要改数字。

## 一、工具

在线 **52** 个，按来源/类型分组；风险分布 L0 29、L1 21、L2 1、L3 1

| 来源 | 类型 | 数量 | 工具 |
| --- | --- | --- | --- |
| `host` | mcp | 11 | `host.browser_get_info`、`host.browser_gui_execute_action`、`host.browser_gui_screenshot`、`host.sandbox_convert_to_markdown`、`host.sandbox_execute_bash`、`host.sandbox_execute_code`、`host.sandbox_file_operations`、`host.sandbox_get_context`、`host.sandbox_get_packages`、`host.sandbox_load_skill`、`host.sandbox_str_replace_editor` |
| `native` | browser | 9 | `browser.back`、`browser.click`、`browser.extract`、`browser.open`、`browser.screenshot`、`browser.snapshot`、`browser.tabs`、`browser.type`、`browser.upload` |
| `native` | desktop | 8 | `desktop.click`、`desktop.focus`、`desktop.hotkey`、`desktop.move`、`desktop.screen_size`、`desktop.screenshot`、`desktop.type_text`、`desktop.windows` |
| `skill` | skill | 6 | `skill.output-density`、`skill.pre-write-check`、`skill.read`、`skill.run-stats`、`skill.task-triage`、`skill.text-stats` |
| `system` | builtin | 4 | `system.net_check`、`system.overview`、`system.snapshot`、`system.status` |
| `toolbox` | builtin | 4 | `toolbox.list`、`toolbox.probe`、`toolbox.run`、`toolbox.scan` |
| `a2a` | builtin | 3 | `a2a.cancel`、`a2a.discover`、`a2a.send` |
| `voice` | builtin | 3 | `voice.call`、`voice.say`、`voice.transcribe` |
| `knowledge` | knowledge | 2 | `knowledge.add`、`knowledge.search` |
| `script` | builtin | 2 | `script.run_python`、`script.run_shell` |

## 二、技能

技能目录 **170** 个；其中带可执行入口（.py/.sh/.js/.ts）的 **47** 个，
其余为知识型，靠 `skill.read` 按需读正文，不进工具列表。

带入口的技能：

```
ai-comic-storyboard
android-native-build-debug
binary-reverse-engineering
cinema-dna-storyboard
color-toolkit-turn
continuity-lock
doubao-academic-researcher
doubao-book-writer
doubao-creative-design
doubao-market-hotspot
doubao-private-company
doubao-reference-audit
doubao-ui-design
doubao-video-extract
doubao-visualization
doudian-ai-video-creation
douyin-fast-grab
douyin-video-grab
evidence-based-construction-docs
fight-choreography
html
huashu-data-pro
image-asset-builder
ingestion-pipeline-architect
lark-doc
map-create
multi-agent-orchestrator
output-density
pdf
pdf-processing
post-production-dub
ppt
pre-write-check
pro-shotlist-builder
project-bootstrap
reverse-toolkit
run-stats
sheet
skill-creator-for-work
sn-da-image-caption
spec-flow
task-triage
text-stats
volcengine-alert-containment
volcengine-alert-operations
word
word-document-processing
```

## 三、怎么重算

```bash
.venv/bin/python scripts/inventory.py   # 重写本文件
.venv/bin/python scripts/state.py       # 重写 docs/STATE.md
```
