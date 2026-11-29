#!/usr/bin/env node
// Independent Verifier Phase 3 Live Playwright Multi-Book & Interactive Audit (strictly read-only on production data).
const fs = require('node:fs')
const Path = require('node:path')
const assert = require('node:assert/strict')
const { execFileSync } = require('node:child_process')

const PLAYWRIGHT_CANDIDATES = [
  '/Users/apple/.npm/_npx/31e32ef8478fbf80/node_modules/playwright',
  '/Users/apple/.npm/_npx/86170c4cd1c5da32/node_modules/playwright'
]
const CHROME_CANDIDATES = [
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  '/Users/apple/Library/Caches/ms-playwright/chromium_headless_shell-1228/chrome-headless-shell-mac-arm64/chrome-headless-shell'
]

const { chromium } = (() => {
  for (const c of PLAYWRIGHT_CANDIDATES) if (fs.existsSync(c)) return require(c)
  return require('playwright')
})()
const executablePath = (() => {
  for (const c of CHROME_CANDIDATES) if (fs.existsSync(c)) return c
  throw new Error('No Chrome executable found')
})()

const ORIGIN = 'http://127.0.0.1:58956/audiobookshelf'
const USERNAME = 'abs-ui-editor'
const PASSWORD = 'ABS-Local-20261007!'
const ROOT = '/Users/apple/Documents/abk/worktrees/v2-recon-20261124'
const OUT_JSON = Path.join(ROOT, 'verification/phase3_live_ui_verifier.json')

;(async () => {
  const readback = JSON.parse(fs.readFileSync(Path.join(ROOT, 'deploy/live-readback.json'), 'utf8'))
  const books = readback.books.map((b) => ({ id: b.id || b.bookId || b.itemId || b.libraryItemId, title: b.title }))
  for (const b of books) assert.ok(b.id, `Missing id in ${JSON.stringify(Object.keys(b))}`)

  const browser = await chromium.launch({
    headless: true,
    executablePath,
    args: ['--autoplay-policy=no-user-gesture-required', '--mute-audio']
  })

  const pageErrors = []
  const consoleErrors = []
  const mutatingRequests = []

  try {
    const ctx = await browser.newContext({
      viewport: { width: 1440, height: 1000 },
      deviceScaleFactor: 2,
      locale: 'zh-CN'
    })
    await ctx.addInitScript(() => {
      try {
        localStorage.setItem('lang', 'zh-cn')
      } catch {}
    })
    const page = await ctx.newPage()
    page.on('pageerror', (e) => pageErrors.push(e.message))
    page.on('console', (m) => {
      if (m.type() === 'error') consoleErrors.push(m.text())
    })
    page.on('request', (req) => {
      const m = req.method()
      const u = req.url()
      if ((m === 'PUT' || m === 'POST' || m === 'DELETE') && u.includes('/boundary-') && !u.endsWith('/preview')) {
        mutatingRequests.push(`${m} ${u}`)
      }
    })

    // Login
    await page.goto(`${ORIGIN}/login`, { waitUntil: 'networkidle' })
    await page.locator('input[name="username"]').fill(USERNAME)
    await page.locator('input[name="password"]').fill(PASSWORD)
    await page.locator('form button[type="submit"]').click()
    await page.waitForFunction(
      () => Boolean(window.$nuxt?.$store?.state?.user?.accessToken && !window.location.pathname.endsWith('/login')),
      null,
      { timeout: 15000 }
    )

    const bookSummaries = []
    let detailsModalResult = null
    let diffPreviewResult = null

    for (let i = 0; i < books.length; i++) {
      const b = books[i]
      await page.goto(`${ORIGIN}/item/${b.id}`, { waitUntil: 'networkidle' })
      await page.evaluate(() => {
        if (window.$nuxt?.$languageCodes?.current !== 'zh-cn') {
          window.$nuxt?.$setLanguageCode?.('zh-cn')
        }
      })

      const quickBtn = page.locator('#item-page-wrapper button', { hasText: '片头片尾' }).first()
      await quickBtn.waitFor({ state: 'visible', timeout: 15000 })
      await quickBtn.click()

      await page.locator('section.boundary-review').waitFor({ state: 'visible', timeout: 15000 })
      await page.locator('li.bv2-chapter-row').first().waitFor({ state: 'visible', timeout: 15000 })
      await page.waitForTimeout(300)

      const snap = await page.evaluate(() => {
        const rows = Array.from(document.querySelectorAll('li.bv2-chapter-row'))
        const allText = rows.map((r) => r.innerText).join('\n')
        const sourceTags = Array.from(new Set(Array.from(document.querySelectorAll('.bv2-source-tag')).map((t) => t.innerText.trim())))
        const nonePillsCount = document.querySelectorAll('.bv2-pill-none').length
        const subTabs = Array.from(document.querySelectorAll('.bv2-subtabs .bv2-subtab')).map((el) => el.innerText.trim())
        const rulesWrap = document.querySelector('.album-rules')?.parentElement
        return {
          visibleRows: rows.length,
          subTabs,
          rulesHiddenOnOpen: rulesWrap ? getComputedStyle(rulesWrap).display === 'none' : true,
          sourceTags,
          nonePillsCount,
          hasRawTemplateHash: /tmpl-(int|out)-[0-9a-f]{4,}/i.test(allText),
          hasDuplicateConfirmedLabels: /已确认有[\s\S]{0,40}已确认有/.test(allText)
        }
      })

      assert.equal(snap.rulesHiddenOnOpen, true, `Rules wall must be hidden on open for ${b.title}`)
      assert.equal(snap.hasRawTemplateHash, false, `Raw template hash leaked in ${b.title}`)
      assert.equal(snap.hasDuplicateConfirmedLabels, false, `Duplicate status labels leaked in ${b.title}`)

      // On the first book, also test the "详情" modal and the "识别规则 -> 预览变化" diff-first view (both 100% read-only!)
      if (i === 0) {
        await page.locator('li.bv2-chapter-row').first().locator('button', { hasText: '详情' }).click()
        const assistDlg = page.locator('.bv2-assist-dialog')
        await assistDlg.waitFor({ state: 'visible', timeout: 10000 })
        await page.waitForFunction(
          () => !document.querySelector('.bv2-assist-dialog')?.innerText?.includes('正在加载'),
          null,
          { timeout: 10000 }
        )
        detailsModalResult = await page.evaluate(() => {
          const dlg = document.querySelector('.bv2-assist-dialog')
          return {
            opened: Boolean(dlg),
            hasTranscriptOrEvidence: (dlg?.innerText || '').length > 40
          }
        })
        await assistDlg.locator('button', { hasText: '关闭' }).click()
        await assistDlg.waitFor({ state: 'hidden', timeout: 5000 })

        // Switch to 识别规则 and click 预览变化 (read-only POST /boundary-rules/preview)
        await page.locator('.bv2-subtabs .bv2-subtab', { hasText: '识别规则' }).click()
        await page.locator('.album-rules').waitFor({ state: 'visible', timeout: 10000 })
        await page.locator('.album-rules button', { hasText: '预览变化' }).click()
        await page.locator('.ar2-preview-box').waitFor({ state: 'visible', timeout: 15000 })
        diffPreviewResult = await page.evaluate(() => {
          const box = document.querySelector('.ar2-preview-box')
          const onlyChangedCheckbox = box?.querySelector('input[type="checkbox"]')
          const text = box?.innerText?.replace(/\s+/g, ' ')?.trim() || ''
          return {
            summaryText: text.slice(0, 180),
            diffFirstVerified: onlyChangedCheckbox ? Boolean(onlyChangedCheckbox.checked) : text.includes('预览结果与当前生效区间一致')
          }
        })
        assert.equal(diffPreviewResult.diffFirstVerified, true, `Expected diff-first preview behavior: ${JSON.stringify(diffPreviewResult)}`)
      }

      bookSummaries.push({
        id: b.id,
        title: b.title,
        ...snap
      })
    }

    await ctx.close()

    // Check read-only git clean status on baseline worktrees & sources
    const v1ServerDirty = execFileSync('git', ['status', '-uno', '--porcelain'], {
      cwd: '/Users/apple/Documents/abk/worktrees/recognition-final-20261012/server',
      encoding: 'utf8'
    }).trim()
    const v1AppDirty = execFileSync('git', ['status', '-uno', '--porcelain'], {
      cwd: '/Users/apple/Documents/abk/worktrees/recognition-final-20261012/app',
      encoding: 'utf8'
    }).trim()

    // Check delivery doc exact hashes & paths
    const docText = fs.readFileSync('/Users/apple/Documents/abk/docs/Audiobookshelf/recognition-v2-20261124.md', 'utf8')
    const docChecks = {
      hasServerSha: docText.includes('c68d8ff6405d73d678acba026041328ce6a516e3'),
      hasAppSha: docText.includes('846a71dbe0355d2521930729a39c8a5057e06c76'),
      hasApkSha256: docText.includes('aa4a6381fcfe178df3c969368ce93439452ce806c948fecb726a8d620b26b14b'),
      hasApkSize: docText.includes('18,322,340'),
      hasPersistentCertSha256: docText.includes('6bdf20457a76f00d970086290a2d866e9e632339d72ed7da1ae9940893db8bab'),
      hasAll4Screenshots:
        docText.includes('deploy/ui-v2-chapters.png') &&
        docText.includes('deploy/ui-v2-inline-edit.png') &&
        docText.includes('deploy/ui-v2-rules.png') &&
        docText.includes('deploy/ui-v2-mobile-375.png')
    }
    assert.ok(Object.values(docChecks).every(Boolean), `Delivery doc mismatch: ${JSON.stringify(docChecks)}`)
    assert.equal(pageErrors.length, 0, `Unexpected pageErrors: ${JSON.stringify(pageErrors)}`)
    assert.equal(consoleErrors.length, 0, `Unexpected consoleErrors: ${JSON.stringify(consoleErrors)}`)
    assert.equal(mutatingRequests.length, 0, `Unexpected mutating requests: ${JSON.stringify(mutatingRequests)}`)
    assert.equal(v1ServerDirty, '')
    assert.equal(v1AppDirty, '')

    const out = {
      verifiedAt: new Date().toISOString(),
      booksAuditedCount: bookSummaries.length,
      pageErrors,
      consoleErrors,
      mutatingRequests,
      detailsModalResult,
      diffPreviewResult,
      docChecks,
      v1BaselineUntouched: v1ServerDirty === '' && v1AppDirty === '',
      books: bookSummaries
    }
    fs.writeFileSync(OUT_JSON, JSON.stringify(out, null, 2) + '\n')
    console.log('VERIFIER MULTI-BOOK LIVE UI AUDIT PASSED 100%!')
    console.log(JSON.stringify(out, null, 2))
  } finally {
    await browser.close()
  }
})().catch((err) => {
  console.error(err)
  process.exitCode = 1
})
