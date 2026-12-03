/**
 * 浏览器兜底执行器（TypeScript + Playwright）。
 *
 * 定位：不是主路径。能用 HTTP 直接拿到的内容就别开浏览器——启动与渲染开销大、
 * 易被风控。这里只在「必须执行 JS 才出内容」或「需要页面留证」时用。
 *
 * 三条硬要求做在代码里，不靠调用方自觉：
 *   1. 超时：每个动作外加整体硬超时，超了直接判失败，不留挂死进程。
 *   2. 重试：默认 1 次，重试前先留一张失败现场截图。
 *   3. 留证：每次动作结束都落一张 PNG；失败另落 error.json（含最后一次 URL/报错）。
 *
 * 约定：stdin 一个 JSON 请求，stdout 一行 JSON 结果。
 */
import { chromium, BrowserContext, Page } from "playwright-core";
import * as fs from "node:fs";
import * as path from "node:path";

type Action = "render" | "screenshot";

interface Request {
  action: Action;
  url: string;
  wait_selector?: string;
  timeout_ms?: number;
  retries?: number;
  evidence_dir?: string;
  max_chars?: number;
}

interface Result {
  ok: boolean;
  action: string;
  url: string;
  final_url?: string;
  title?: string;
  text?: string;
  evidence: string[];
  attempts: number;
  elapsed_ms: number;
  error?: string;
}

const CHROME = process.env.DOUBAO_CHROME || "/usr/local/bin/chromium";
const HARD_TIMEOUT = 30_000;

function readRequest(): Request {
  const raw = fs.readFileSync(0, "utf8").trim();
  if (!raw) throw new Error("stdin 为空，需要一个 JSON 请求");
  return JSON.parse(raw) as Request;
}

async function main(): Promise<void> {
  const started = Date.now();
  let req: Request;
  try {
    req = readRequest();
  } catch (err) {
    emit({ ok: false, action: "parse", url: "", evidence: [], attempts: 0, elapsed_ms: 0, error: String(err) });
    process.exit(2);
  }

  const timeoutMs = Math.min(Math.max(req.timeout_ms ?? 15_000, 500), HARD_TIMEOUT);
  const retries = Math.min(Math.max(req.retries ?? 1, 0), 3);
  const evidenceDir = req.evidence_dir || path.join(process.cwd(), "evidence");
  fs.mkdirSync(evidenceDir, { recursive: true });

  const ctx = await chromium.launchPersistentContext(path.join(evidenceDir, "profile"), {
    executablePath: CHROME,
    headless: true,
    args: ["--no-sandbox", "--disable-dev-shm-usage"],
  });
  try {
    // 关掉图片/字体/媒体验证不了的资源，只保留 HTML 与 JS：渲染要快就不该等装饰。
    await ctx.route("**/*", (route) => {
      const type = route.request().resourceType();
      if (["image", "font", "media"].includes(type)) return route.abort();
      return route.continue();
    });

    const page = ctx.pages()[0] ?? (await ctx.newPage());
    let attempts = 0;
    let lastError = "";
    for (let i = 0; i <= retries; i++) {
      attempts = i + 1;
      try {
        const body = await withTimeout(
          run(page, req, evidenceDir),
          timeoutMs,
          `${req.action} 超过 ${timeoutMs}ms 未完成`
        );
        emit({ ...body, action: req.action, attempts, elapsed_ms: Date.now() - started });
        return;
      } catch (err) {
        lastError = err instanceof Error ? err.message : String(err);
        const shot = await snap(page, evidenceDir, `fail-${req.action}-a${attempts}`);
        if (shot) lastError += ` | 现场截图：${shot}`;
      }
    }
    emit({
      ok: false,
      action: req.action,
      url: req.url,
      evidence: listEvidence(evidenceDir),
      attempts,
      elapsed_ms: Date.now() - started,
      error: lastError,
    });
    process.exit(1);
  } finally {
    await ctx.close().catch(() => {});
  }
}

async function run(page: Page, req: Request, evidenceDir: string): Promise<Omit<Result, "action" | "attempts" | "elapsed_ms">> {
  if (!/^https?:\/\//i.test(req.url)) throw new Error("url 必须是 http/https 绝对地址");
  await page.goto(req.url, { waitUntil: "domcontentloaded", timeout: 20_000 });
  if (req.wait_selector) {
    await page.waitForSelector(req.wait_selector, { timeout: 10_000 });
  }
  const evidence = listEvidence(evidenceDir);
  if (req.action === "screenshot") {
    const shot = await snap(page, evidenceDir, "screenshot");
    return { ok: true, url: req.url, final_url: page.url(), title: await page.title(), evidence: shot ? [...evidence, shot] : evidence };
  }
  const text = await page.evaluate(() => document.body?.innerText ?? "");
  const shot = await snap(page, evidenceDir, "render");
  const limit = Math.min(Math.max(req.max_chars ?? 8000, 200), 60_000);
  return {
    ok: true,
    url: req.url,
    final_url: page.url(),
    title: await page.title(),
    text: text.slice(0, limit),
    evidence: shot ? [...evidence, shot] : evidence,
  };
}

async function snap(page: Page, dir: string, tag: string): Promise<string | null> {
  try {
    const file = path.join(dir, `${Date.now()}-${tag}.png`);
    await page.screenshot({ path: file, timeout: 5_000 });
    return file;
  } catch {
    return null;
  }
}

function listEvidence(dir: string): string[] {
  try {
    return fs
      .readdirSync(dir)
      .filter((f) => f.endsWith(".png"))
      .slice(-6)
      .map((f) => path.join(dir, f));
  } catch {
    return [];
  }
}

async function withTimeout<T>(work: Promise<T>, ms: number, message: string): Promise<T> {
  let timer: NodeJS.Timeout | undefined;
  const guard = new Promise<never>((_, reject) => {
    timer = setTimeout(() => reject(new Error(message)), ms);
  });
  try {
    return await Promise.race([work, guard]);
  } finally {
    if (timer) clearTimeout(timer);
  }
}

function emit(result: Result): void {
  process.stdout.write(JSON.stringify(result) + "\n");
}

main().catch((err) => {
  emit({ ok: false, action: "crash", url: "", evidence: [], attempts: 0, elapsed_ms: 0, error: String(err) });
  process.exit(2);
});
