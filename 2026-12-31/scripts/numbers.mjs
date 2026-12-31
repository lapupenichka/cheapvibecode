// Scores the number lists of logs/numbers.jsonl with the unmodified code of lm.ikale.io.
// Usage: node numbers.mjs PATH_TO_MODELTRACE        writes materials/numbers.json
// Source: https://github.com/xqy2006/ModelTrace
import { existsSync, readFileSync, writeFileSync } from 'node:fs'
import { registerHooks } from 'node:module'
import { join } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

// The sources import "./file" without an extension.
registerHooks({
  resolve(specifier, context, next) {
    if (/^\.\.?\//.test(specifier) && !/\.[a-z]+$/i.test(specifier) && context.parentURL) {
      const url = new URL(specifier + '.ts', context.parentURL)
      if (existsSync(fileURLToPath(url))) return next(url.href, context)
    }
    return next(specifier, context)
  },
})

const repo = process.argv[2]
const root = new URL('..', import.meta.url)
const load = name => import(pathToFileURL(join(repo, 'shared', name)).href)
const { analyzeSharedOutputs } = await load('shared-detector.ts')
const { decodeDetector } = await load('detector-codec.ts')
const { parseNumbers } = await load('fingerprint-core.js')
const detector = decodeDetector(readFileSync(join(repo, 'data/shared_detector.bin')))
const bank = JSON.parse(readFileSync(join(repo, 'data/unified_bank.json'), 'utf8'))

const records = readFileSync(new URL('logs/numbers.jsonl', root), 'utf8')
  .split('\n').filter(Boolean).map(line => JSON.parse(line))
  .sort((a, b) => a.sent_utc < b.sent_utc ? -1 : a.sent_utc > b.sent_utc ? 1 : 0)
const groups = new Map()
for (const record of records) {
  const key = [record.model, record.side, record.kind].join('|')
  groups.set(key, [...(groups.get(key) ?? []), record])
}

const result = []
for (const [key, replies] of [...groups].sort()) {
  const [model, side, kind] = key.split('|')
  const outputs = replies.map(r => ({ text: r.text.split('***')[0], expected_count: r.asked }))
  const triples = []
  for (let k = 0; k + 3 <= outputs.length; k += 3) {
    const { prediction, probability } = analyzeSharedOutputs(outputs.slice(k, k + 3), bank, detector)
    triples.push({ model: prediction.replace('claude-', ''), probability: probability ?? 0 })
  }
  const lists = outputs.map(output => parseNumbers(output.text)).filter(list => list.length >= 200)
  const repeated = lists.map(list => 1 - new Set(list).size / list.length)
  result.push({ model, side, kind, replies: replies.length, triples, repeated })
}
writeFileSync(new URL('materials/numbers.json', root), JSON.stringify(result, null, 1) + '\n')
for (const { model, side, kind, triples } of result) {
  const seen = triples.map(t => `${t.model} ${(100 * t.probability).toFixed(0)}%`).join(', ')
  console.log(`${model}  ${side}  ${kind}  ${seen}`)
}
