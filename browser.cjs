const { chromium } = require("playwright"),
  http = require("http"),
  fs = require("fs"),
  path = require("path"),
  assert = require("node:assert/strict");
const root = path.resolve("docs");
const server = http.createServer((req, res) => {
  const file = path.resolve(
    root,
    "." + req.url.split("?")[0].replace(/\/$/, "/index.html"),
  );
  if (
    !file.startsWith(root + path.sep) ||
    !fs.existsSync(file) ||
    !fs.statSync(file).isFile()
  ) {
    res.writeHead(404);
    res.end();
    return;
  }
  res.setHeader(
    "Content-Type",
    {
      ".js": "text/javascript",
      ".mjs": "text/javascript",
      ".wasm": "application/wasm",
      ".html": "text/html",
      ".png": "image/png",
      ".css": "text/css",
      ".json": "application/json",
    }[path.extname(file)] || "application/octet-stream",
  );
  fs.createReadStream(file).pipe(res);
});
(async () => {
  let browser;
  try {
    const live = process.argv.includes("live");
    if (!live) await new Promise((r) => server.listen(0, "127.0.0.1", r));
    const url = live
      ? "https://sydrayyanasif.github.io/llm-evaluation-lab/"
      : "http://127.0.0.1:" + server.address().port + "/";
    browser = await chromium.launch({
      channel: process.env.BROWSER_CHANNEL,
      headless: true,
    });
    const p = await browser.newPage({ viewport: { width: 1240, height: 820 } }),
      errors = [];
    p.on("pageerror", (e) => errors.push(e.message));
    const download = async (id) => {
      const [d] = await Promise.all([p.waitForEvent("download"), p.click(id)]);
      assert(fs.statSync(await d.path()).size > 50);
      if (id === "#export") {
        const content = fs.readFileSync(await d.path(), "utf8").split("\n");
        assert(content[0].includes("question_id,context_id"));
        assert.match(content[1], /^\d+,[0-9a-f]{20},[0-9a-f]{20},/);
      }
    };
    async function widths() {
      for (let width of [390, 320, 800, 1240]) {
        await p.setViewportSize({ width, height: 820 });
        const actual = await p.evaluate(
          () => document.documentElement.scrollWidth,
        );
        assert(actual <= width + 1, "overflow " + actual + " vs " + width);
      }
    }
    assert((await p.goto(url, { timeout: 60000 })).ok());
    await p.waitForSelector("#matrix b", { timeout: 60000 });
    assert((await p.innerText("#cards")).includes("0.989"));
    await p.locator("#cards button").nth(1).click();
    await p.selectOption("#length", "2");
    await p.fill("#t", "0.35");
    await p.selectOption("#type", "all");
    await p.click("#next");
    assert((await p.innerText("#page")).startsWith("11"));
    await download("#export");
    await widths();
    assert.equal(await p.innerText("#error"), "");
    await p.locator('a[href="benchmark.html"]').first().click();
    await p.waitForSelector("#chart b");
    const initial = await p.innerText("#chart");
    await p.selectOption("#metric", "1");
    assert.notEqual(initial, await p.innerText("#chart"));
    await widths();
    await download('a[href="benchmark.csv"]');
    await download('a[href="grouped.csv"]');
    assert.deepEqual(errors, []);
    console.log("PASS llm-evaluation-lab", url);
  } finally {
    if (browser) await browser.close();
    server.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
