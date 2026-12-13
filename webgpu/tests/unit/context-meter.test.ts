// Context bar wording — must read the same as core/context_meter.py
// (tests/test_context_meter.py). Run: npm run test:unit
import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  formatTokens, contextSummary, contextLevel, measureContext, fillWidth,
} from '../../src/chat/context-meter';

test('tokens are named in K = 1024', () => {
  assert.equal(formatTokens(850), '850');
  assert.equal(formatTokens(1023), '1023');
  assert.equal(formatTokens(65536), '64K');
  assert.equal(formatTokens(12595), '12.3K');
  assert.equal(formatTokens(102400), '100K');
  assert.equal(formatTokens(102912), '100K');      // 100.5 rounds half to even, as Python
  assert.equal(formatTokens(1048576), '1.0M');
});

test('summary matches the desktop wording', () => {
  assert.equal(contextSummary(12595, 65536), 'Context 12.3K / 64K (19%) - 51.7K left');
  assert.equal(contextSummary(60000, 65536, true), 'Context ~58.6K / 64K (92%) - 5.4K left');
  assert.equal(contextSummary(900, 0), 'Context 900 tokens (window unknown)');
  assert.equal(contextSummary(70000, 65536), 'Context 68.4K / 64K (100%) - 0 left');
});

test('levels: warn from 60%, full from 85%', () => {
  assert.equal(contextLevel(null), 'ok');
  assert.equal(contextLevel(0.59), 'ok');
  assert.equal(contextLevel(0.6), 'warn');
  assert.equal(contextLevel(0.85), 'full');
});

test('the bar is never drawn empty while something is in it', () => {
  assert.equal(fillWidth(measureContext(0, 65536)), '0');
  assert.equal(fillWidth(measureContext(1, 65536)), 'max(2px, 0.00%)');
  assert.equal(fillWidth(measureContext(900, 0)), '0');
  assert.equal(fillWidth(measureContext(32768, 65536)), 'max(2px, 50.00%)');
});
