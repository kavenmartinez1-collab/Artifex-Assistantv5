/**
 * How much of the context window the chat has used — the context bar under
 * the messages.
 *
 * Port of core/context_meter.py (same wording, thresholds and rounding), so
 * the webgpu app, the phone app (api/static/app.html), the CLI and the
 * desktop GUI all read the same:
 *
 *   Context 12.3K / 64K (19%) - 51.7K left
 *
 * "Used" is the last request's prompt plus its reply: the whole windowed
 * conversation is sent again every turn, so the newest request is the
 * conversation's size. Summing per-turn prompts would count history again.
 */

/** Yellow from 60%, red from 85% (the GUI's HudMeter thresholds). */
export const WARN_AT = 0.60;
export const FULL_AT = 0.85;

export type ContextLevel = 'ok' | 'warn' | 'full';

export interface ContextMeasure {
  used: number;
  /** 0 = unknown */
  window: number;
  left: number;
  /** used / window capped at 1; null when the window is unknown */
  frac: number | null;
}

/** Python's round(): half to even (12.5 -> 12), so labels match exactly. */
export function pyRound(x: number): number {
  const f = Math.floor(x);
  const d = x - f;
  return d > 0.5 ? f + 1 : d < 0.5 ? f : (f % 2 === 0 ? f : f + 1);
}

export function measureContext(used: number, window: number): ContextMeasure {
  const u = Math.max(Math.trunc(Number(used) || 0), 0);
  const w = Math.max(Math.trunc(Number(window) || 0), 0);
  if (w <= 0) return { used: u, window: 0, left: 0, frac: null };
  return { used: u, window: w, left: Math.max(w - u, 0), frac: Math.min(u / w, 1) };
}

/** 850, 12.3K, 64K, 1.0M. K = 1024 (65536 = 64K), so used + left = window. */
export function formatTokens(n: number): string {
  n = Math.trunc(Number(n) || 0);
  if (n < 1024) return String(n);
  if (n < 1024 * 1024) {
    const tenths = pyRound(n * 10 / 1024);   // n / 1024 is exact in binary
    const whole = pyRound(n / 1024);
    return n / 1024 < 100 && tenths / 10 !== whole
      ? `${(tenths / 10).toFixed(1)}K`
      : `${whole}K`;
  }
  return `${(pyRound(n * 10 / (1024 * 1024)) / 10).toFixed(1)}M`;
}

export function contextLevel(frac: number | null): ContextLevel {
  if (frac === null) return 'ok';
  return frac >= FULL_AT ? 'full' : frac >= WARN_AT ? 'warn' : 'ok';
}

/** 'Context 12.3K / 64K (19%) - 51.7K left'; '~' marks an estimate. */
export function contextSummary(used: number, window: number, estimated = false): string {
  const m = measureContext(used, window);
  const approx = estimated ? '~' : '';
  if (m.frac === null) return `Context ${approx}${formatTokens(m.used)} tokens (window unknown)`;
  return `Context ${approx}${formatTokens(m.used)} / ${formatTokens(m.window)} `
    + `(${pyRound(m.frac * 100)}%) - ${formatTokens(m.left)} left`;
}

/** Fill width for the bar as a CSS value: never empty while something is in
 *  it, nothing when the window is unknown. */
export function fillWidth(m: ContextMeasure): string {
  if (m.frac === null || m.used <= 0) return '0';
  return `max(2px, ${(m.frac * 100).toFixed(2)}%)`;
}
