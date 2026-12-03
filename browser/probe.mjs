import { chromium } from 'playwright-core';
const b = await chromium.launch({ executablePath: '/usr/local/bin/chromium', headless: true, args: ['--no-sandbox', '--disable-dev-shm-usage'] });
const p = await b.newPage();
await p.goto('data:text/html,<h1 id=t>hello</h1>', { timeout: 10000 });
console.log(JSON.stringify({ ok: true, title: await p.title(), text: await p.textContent('#t') }));
await b.close();
