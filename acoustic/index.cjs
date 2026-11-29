/**
 * Node.js CommonJS bridge for the L1 Multi-Cluster Acoustic Template & BGM Envelope Engine.
 * Allows JS/CJS callers to load precomputed `l1-6books.json` or invoke `cli.py` synchronously/asynchronously.
 */
const { execFileSync, execFile } = require('node:child_process')
const fs = require('node:fs')
const path = require('node:path')

const ACOUSTIC_DIR = __dirname
const CLI_PATH = path.join(ACOUSTIC_DIR, 'cli.py')
const L1_6BOOKS_PATH = path.join(ACOUSTIC_DIR, 'l1-6books.json')
const DEFAULT_PYTHON = '/Users/apple/Documents/abk/worktrees/v2-recon-20261124/env/funasr-venv/bin/python'

function resolvePython(pythonBin) {
  if (pythonBin && fs.existsSync(pythonBin)) return pythonBin
  if (process.env.PYTHON_BIN && fs.existsSync(process.env.PYTHON_BIN)) return process.env.PYTHON_BIN
  if (fs.existsSync(DEFAULT_PYTHON)) return DEFAULT_PYTHON
  return 'python3'
}

function loadPrecomputed6Books(filePath = L1_6BOOKS_PATH) {
  return JSON.parse(fs.readFileSync(filePath, 'utf8'))
}

function expandBgmEnvelope(request, { pythonBin } = {}) {
  const py = resolvePython(pythonBin)
  const out = execFileSync(py, [CLI_PATH, 'expand-envelope', '--input', '-'], {
    input: JSON.stringify(request),
    encoding: 'utf8',
    maxBuffer: 16 * 1024 * 1024,
  })
  return JSON.parse(out)
}

function runBook(bookId, { bookSourcesPath, pythonBin } = {}) {
  const py = resolvePython(pythonBin)
  const args = [CLI_PATH, 'run-book', '--book-id', String(bookId)]
  if (bookSourcesPath) args.push('--book-sources', bookSourcesPath)
  const out = execFileSync(py, args, {
    encoding: 'utf8',
    maxBuffer: 64 * 1024 * 1024,
  })
  return JSON.parse(out)
}

function run6BooksAsync({ bookSourcesPath, holdoutPath, outputPath, pythonBin } = {}) {
  return new Promise((resolve, reject) => {
    const py = resolvePython(pythonBin)
    const args = [CLI_PATH, 'run-6books']
    if (bookSourcesPath) args.push('--book-sources', bookSourcesPath)
    if (holdoutPath) args.push('--holdout', holdoutPath)
    if (outputPath) args.push('--output', outputPath)
    execFile(py, args, { maxBuffer: 64 * 1024 * 1024 }, (err, stdout, stderr) => {
      if (err) return reject(new Error(stderr || err.message))
      try {
        resolve(JSON.parse(stdout))
      } catch (parseErr) {
        reject(parseErr)
      }
    })
  })
}

module.exports = {
  ACOUSTIC_DIR,
  CLI_PATH,
  L1_6BOOKS_PATH,
  loadPrecomputed6Books,
  expandBgmEnvelope,
  runBook,
  run6BooksAsync,
}
