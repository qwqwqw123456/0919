# 安全工具箱清单

> 由 `scripts/toolbox_doc.py` 从 `toolbox.yaml` 生成。登记 80 项，入口在 PATH 的 78 项。
> 状态口径：`ok` = 可执行；`source_only` = 只有源码，要自己编译；`unavailable` = 本机不可用（已在 Linux 云主机上去掉了 Windows GUI/EDR 那批）。

**调用方式**：`toolbox.list(category=…)` 查能力 → `toolbox.probe(name=…)` 确认能起 → `toolbox.run(name=…, args=[…])` 执行。
L2 类（nuclei/ffuf/sqlmap/nmap/nxc/hydra/wafw00f/httpx2/gallery-dl/yt-dlp）走 `toolbox.scan`，且目标必须先在授权白名单里。

## Native（14 项，可用 14）

| 名称 | 用途 | 入口 | 风险 | 状态 |
| --- | --- | --- | --- | --- |
| Ghidra | Ghidra 无头反编译（12.2 + JDK25） | `ghidra-headless` | L0 | 可用 |
| ROPgadget | ROP gadget 搜索 | `ROPgadget` | L0 | 可用 |
| UPX | 压缩壳打包/解包 | `upx` | L1 | 可用 |
| YARA | 规则匹配扫描 | `yara` | L0 | 可用 |
| angr | 符号执行/约束求解 | `angr` | L1 | 可用 |
| capa | 能力识别（恶意行为映射 ATT&CK） | `capa` | L0 | 可用 |
| checksec | ELF/PE 保护机制检查（NX/Canary/RELRO） | `checksec` | L0 | 可用 |
| flare-floss | 提取混淆字符串 | `floss` | L0 | 可用 |
| ghidra-mcp | Ghidra 的 MCP 桥 | `bridge_mcp_ghidra` | L1 | 可用 |
| headless-ida | IDA 无头批处理分析 | `analyzeHeadless` | L0 | 可用 |
| pwntools | 漏洞利用开发框架 | `pwn` | L1 | 可用 |
| radare2 | 反汇编/调试/二进制修补 | `r2` | L1 | 可用 |
| rizin | 反汇编与动态调试（x64dbg 替代） | `rizin` | L1 | 可用 |
| rz-bin | 二进制信息/符号/字符串/导入表 | `rz-bin` | L0 | 可用 |

## Web（12 项，可用 12）

| 名称 | 用途 | 入口 | 风险 | 状态 |
| --- | --- | --- | --- | --- |
| CipherBridge | mitmproxy 加解密桥（自建入口） | `cipherbridge` | L1 | 可用 |
| Scrapling | 抗反爬的网页抓取 | `scrapling` | L0 | 可用 |
| ffuf | 目录/参数爆破（字典在 /home/user/wordlists/dirs-common.txt） | `ffuf` | L2 | 可用 |
| httpx2 | HTTP 批量探测：状态/标题/指纹/技术栈 | `httpx2` | L2 | 可用 |
| impacket | Windows 协议套件（凭据/远程执行审计） | `secretsdump.py` | L2 | 可用 |
| ip-checker | 多端口 TCP 探活（自建） | `ip-checker` | L0 | 可用 |
| mitmproxy | HTTPS 抓包与改包 | `mitmdump` | L1 | 可用 |
| netexec | SMB/WinRM/SSH 批量认证检查 | `nxc` | L2 | 可用 |
| nuclei | 模板化漏洞扫描 | `nuclei` | L2 | 可用 |
| sqlmap | SQL 注入检测 | `sqlmap` | L2 | 可用 |
| wafw00f | WAF 指纹识别（有授权才打目标） | `wafw00f` | L2 | 可用 |
| wxapkg-unpacker | 微信小程序包解包 | `wxapkg-unpacker` | L1 | 可用 |

## Android（11 项，可用 9）

| 名称 | 用途 | 入口 | 风险 | 状态 |
| --- | --- | --- | --- | --- |
| APKiD | 识别加壳/加固/编译器指纹 | `apkid` | L0 | 可用 |
| MobSF | 移动 App 静态+动态分析平台 | `mobsf` | L0 | 可用 |
| Quark Engine | 恶意行为评分（APK 风险画像） | `quark` | L0 | 可用 |
| androguard | Python APK/DEX 分析库与 CLI | `androguard` | L0 | 可用 |
| apktool | APK 解包/重打包、smali 反编译 | `apktool` | L1 | 可用 |
| fernflower | Java 反编译器（Vineflower） | `fernflower` | L0 | 可用 |
| garlic | APK 组件/权限快速静态扫描 | `garlic` | L0 | 可用 |
| jadx | DEX→Java 反编译（含 GUI） | `jadx` | L0 | 可用 |
| objection | Frida 驱动的 App 运行时探测 | `objection` | L1 | 可用 |
| rustFrida | Rust 版 Frida gadget（需 cargo + NDK） | — | L1 | source_only |
| unidbg | Android so 模拟执行（Maven 工程，需自行编译） | — | L1 | source_only |

## Windows（8 项，可用 8）

| 名称 | 用途 | 入口 | 风险 | 状态 |
| --- | --- | --- | --- | --- |
| bloodhound-ce-python | AD 关系图数据采集（需域内凭据） | `bloodhound-ce-python` | L1 | 可用 |
| certihound | AD 证书模板与 PKI 风险分析 | `certihound` | L1 | 可用 |
| dploot | Windows 凭据批量收集（DPAPI/LSA/证书） | `dploot` | L1 | 可用 |
| ldapdomaindump | LDAP 域信息导出（用户/组/策略） | `ldapdomaindump` | L0 | 可用 |
| lsassy | 远程 LSASS 凭据读取（需有效凭据） | `lsassy` | L1 | 可用 |
| minikerberos | Kerberos 票据工具集（getTGT/kerberoast/ccache） | `minikerberos-kerberoast` | L0 | 可用 |
| msldap | LDAP 客户端：AS-REP/Kerberoast/域信息 | `msldap` | L0 | 可用 |
| pypykatz | 离线解析 LSASS/minidump 取凭据 | `pypykatz` | L0 | 可用 |

## 通用（8 项，可用 8）

| 名称 | 用途 | 入口 | 风险 | 状态 |
| --- | --- | --- | --- | --- |
| CFR | Java 字节码反编译 | `cfr` | L0 | 可用 |
| Wireshark | 命令行抓包/协议解析 | `tshark` | L1 | 可用 |
| dex2jar | DEX→JAR | `d2j-dex2jar` | L1 | 可用 |
| gh | GitHub CLI：仓库/PR/Issue/Actions | `gh` | L1 | 可用 |
| httpie | 人读友好的 HTTP 客户端（http/https 命令） | `httpie` | L0 | 可用 |
| nmap | 端口/服务/脚本扫描 | `nmap` | L2 | 可用 |
| rg | ripgrep 快速全文检索 | `rg` | L0 | 可用 |
| sqlite-utils | SQLite 读写/查询/导入导出 | `sqlite-utils` | L1 | 可用 |

## 文档（6 项，可用 6）

| 名称 | 用途 | 入口 | 风险 | 状态 |
| --- | --- | --- | --- | --- |
| libreoffice | Office 无头转换与打印（soffice） | `libreoffice` | L1 | 可用 |
| pandoc | 文档格式互转（md/docx/html/tex） | `pandoc` | L0 | 可用 |
| pymupdf | PDF 解析、文本/图片抽取、页面渲染 | `pymupdf` | L0 | 可用 |
| pytesseract | 图片 OCR（tesseract 封装） | `pytesseract` | L0 | 可用 |
| weasyprint | HTML/CSS → PDF（排版还原好） | `weasyprint` | L1 | 可用 |
| xhtml2pdf | 轻量 HTML → PDF | `xhtml2pdf` | L1 | 可用 |

## 代码（4 项，可用 4）

| 名称 | 用途 | 入口 | 风险 | 状态 |
| --- | --- | --- | --- | --- |
| joern | CPG 代码属性图查询 | `joern` | L1 | 可用 |
| joern-parse | 代码属性图（CPG）构建，供污点分析 | `joern-parse` | L1 | 可用 |
| libsast | 多语言规则化静态扫描（含 secrets 检测） | `libsast` | L0 | 可用 |
| semgrep | 多语言静态规则扫描 | `semgrep` | L0 | 可用 |

## 恶意样本（4 项，可用 4）

| 名称 | 用途 | 入口 | 风险 | 状态 |
| --- | --- | --- | --- | --- |
| Volatility3 | 内存镜像取证 | `vol` | L0 | 可用 |
| mraptor | Office 宏病毒启发式检测 | `mraptor` | L0 | 可用 |
| oletools | Office 宏/漏洞提取分析 | `olevba` | L0 | 可用 |
| pe-inspector | PE 结构/熵/可疑导入初筛（自建） | `pe-inspector` | L0 | 可用 |

## 协议（3 项，可用 3）

| 名称 | 用途 | 入口 | 风险 | 状态 |
| --- | --- | --- | --- | --- |
| hydra | 在线口令猜测（必须授权目标 + 字典） | `hydra` | L2 | 可用 |
| scapy | 报文构造/嗅探（Python 交互，需 -c 传脚本） | `scapy` | L1 | 可用 |
| websocat | WebSocket 收发与管道 | `websocat` | L1 | 可用 |

## 抓取（3 项，可用 3）

| 名称 | 用途 | 入口 | 风险 | 状态 |
| --- | --- | --- | --- | --- |
| gallery-dl | 图站批量下载（需授权/自有地址） | `gallery-dl` | L2 | 可用 |
| trafilatura | 网页正文抽取（去广告/导航） | `trafilatura` | L0 | 可用 |
| yt-dlp | 视频站点下载（需合规授权） | `yt-dlp` | L2 | 可用 |

## 固件（2 项，可用 2）

| 名称 | 用途 | 入口 | 风险 | 状态 |
| --- | --- | --- | --- | --- |
| binwalk | 固件/镜像熵与签名切割 | `binwalk` | L1 | 可用 |
| unblob | 多层嵌套格式安全解包 | `unblob` | L1 | 可用 |

## 替代（2 项，可用 2）

| 名称 | 用途 | 入口 | 风险 | 状态 |
| --- | --- | --- | --- | --- |
| mem-scan | 进程内存异常映射扫描（替代 pe-sieve/hollows-hunter） | `mem-scan` | L0 | 可用 |
| packer-detect | 查壳识别（替代 detect-it-easy） | `packer-detect` | L0 | 可用 |

## AI（1 项，可用 1）

| 名称 | 用途 | 入口 | 风险 | 状态 |
| --- | --- | --- | --- | --- |
| garak | LLM 安全扫描 | `garak` | L1 | 可用 |

## Runtime（1 项，可用 1）

| 名称 | 用途 | 入口 | 风险 | 状态 |
| --- | --- | --- | --- | --- |
| frida | 动态插桩：attach/hook/内存读写 | `frida` | L1 | 可用 |

## 媒体（1 项，可用 1）

| 名称 | 用途 | 入口 | 风险 | 状态 |
| --- | --- | --- | --- | --- |
| ffmpeg | 音视频转码/抽帧/截图/压制 | `ffmpeg` | L1 | 可用 |

## 配套数据

- 字典：`/home/user/wordlists/`（`dirs-common.txt` 203 条、`usernames.txt` 73 条、`passwords-top.txt` 70 条），由 `scripts/make_wordlists.sh` 生成。
- nuclei 模板：`/home/user/nuclei-templates/`，12,667 个模板（稀疏克隆官方库，含 cves/http/vulnerabilities/exposures/misconfiguration/technologies）。
- 证据目录：`workspace/.agent/browser-evidence/`（浏览器兜底动作的截图）。
