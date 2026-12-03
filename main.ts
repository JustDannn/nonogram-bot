// Nonogram solver for make.fun's "Build the best nonogram solver" bounty.
//
// Per puzzle: exact line solving (a forward/backward DP over each line's block placements) propagated to a fixed
// point, then probing (try each value of a cell, propagate, keep what a contradiction or both branches agree on),
// then a CDCL SAT search over an order encoding of the clues for whatever is left. Every budget is counted in work
// units, never in clock time, so two runs on the same input write the same bytes.
import { spawnSync } from 'node:child_process';
import { chmodSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

// Run the solver in a child Node with a capped heap: V8's default lets garbage pile up to several hundred MB, close
// to the sandbox's 512 MB, while the live data stays under about 110 MB. If the child cannot be started, solve here;
// if it dies, the placeholders it wrote first are still well-formed answers.
if (process.env.NONO_CHILD !== '1') {
  const r = spawnSync(
    process.execPath,
    [...process.execArgv, '--max-old-space-size=160', '--max-semi-space-size=8', fileURLToPath(import.meta.url)],
    { stdio: 'inherit', env: { ...process.env, NONO_CHILD: '1' } },
  );
  if (!r.error) process.exit(0);
}

const UNK = 0;
const FIL = 1;
const EMP = 2;

type Puzzle = { w: number; h: number; rows: number[][]; cols: number[][] };

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n').map((s) => s.trim());
  const [w, h] = lines[0]!.split(/\s+/).map(Number) as [number, number];
  const clue = (s: string | undefined): number[] =>
    (s ?? '0').split(/\s+/).map(Number).filter((x) => x > 0);
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let r = 0; r < h; r++) rows.push(clue(lines[1 + r]));
  for (let c = 0; c < w; c++) cols.push(clue(lines[1 + h + c]));
  return { w, h, rows, cols };
}

class Aborted extends Error {}

class Solver {
  w: number;
  h: number;
  nLines: number;
  lineCells: Int32Array[];
  clues: Int32Array[];
  grid: Int8Array;
  unknown: number;
  trail: Int32Array;
  trailLen = 0;
  queue: Int32Array;
  inQ: Uint8Array;
  qHead = 0;
  qLen = 0;
  work = 0;
  limit = Infinity;
  // DP scratch
  s: Int8Array;
  pe: Int32Array;
  F: Uint8Array;
  B: Uint8Array;
  diff: Int32Array;
  ce: Uint8Array;
  solution: Int8Array | null = null;

  constructor(p: Puzzle) {
    this.w = p.w;
    this.h = p.h;
    const { w, h } = p;
    this.nLines = w + h;
    this.lineCells = [];
    this.clues = [];
    for (let r = 0; r < h; r++) {
      const cells = new Int32Array(w);
      for (let c = 0; c < w; c++) cells[c] = r * w + c;
      this.lineCells.push(cells);
      this.clues.push(Int32Array.from(p.rows[r]!));
    }
    for (let c = 0; c < w; c++) {
      const cells = new Int32Array(h);
      for (let r = 0; r < h; r++) cells[r] = r * w + c;
      this.lineCells.push(cells);
      this.clues.push(Int32Array.from(p.cols[c]!));
    }
    this.grid = new Int8Array(w * h);
    this.unknown = w * h;
    this.trail = new Int32Array(w * h);
    this.queue = new Int32Array(this.nLines);
    this.inQ = new Uint8Array(this.nLines);
    const n = Math.max(w, h);
    let k = 0;
    for (const cl of this.clues) k = Math.max(k, cl.length);
    this.s = new Int8Array(n);
    this.pe = new Int32Array(n + 1);
    this.F = new Uint8Array((k + 1) * (n + 1));
    this.B = new Uint8Array((k + 1) * (n + 1));
    this.diff = new Int32Array(n + 1);
    this.ce = new Uint8Array(n);
  }

  enqueue(l: number): void {
    if (this.inQ[l]) return;
    this.inQ[l] = 1;
    let t = this.qHead + this.qLen;
    if (t >= this.nLines) t -= this.nLines;
    this.queue[t] = l;
    this.qLen++;
  }

  clearQueue(): void {
    while (this.qLen > 0) {
      this.inQ[this.queue[this.qHead]!] = 0;
      this.qHead++;
      if (this.qHead >= this.nLines) this.qHead = 0;
      this.qLen--;
    }
  }

  set(cell: number, v: number): void {
    this.grid[cell] = v;
    this.trail[this.trailLen++] = cell;
    this.unknown--;
    const r = (cell / this.w) | 0;
    const c = this.h + (cell - r * this.w);
    this.enqueue(r);
    this.enqueue(c);
  }

  undo(mark: number): void {
    const { grid, trail } = this;
    while (this.trailLen > mark) {
      grid[trail[--this.trailLen]!] = UNK;
      this.unknown++;
    }
  }

  // Exact line solve: false on contradiction, else fixes every cell the clue and the line's known cells force.
  solveLine(l: number): boolean {
    const cells = this.lineCells[l]!;
    const clue = this.clues[l]!;
    const n = cells.length;
    const k = clue.length;
    const { grid, s, pe, F, B, diff, ce } = this;
    const N = n + 1;
    this.work += N * (k + 1);
    if (this.work > this.limit) throw new Aborted();
    pe[0] = 0;
    for (let p = 0; p < n; p++) {
      const v = grid[cells[p]!]!;
      s[p] = v;
      pe[p + 1] = pe[p]! + (v === EMP ? 1 : 0);
    }
    // F[j*N+i]: blocks 0..j-1 fit in cells [0, i)
    F[0] = 1;
    for (let i = 1; i <= n; i++) F[i] = F[i - 1]! && s[i - 1] !== FIL ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const L = clue[j - 1]!;
      const row = j * N;
      const prev = (j - 1) * N;
      for (let i = 0; i <= n; i++) {
        let v = i > 0 && F[row + i - 1] && s[i - 1] !== FIL ? 1 : 0;
        if (!v && i >= L && pe[i] === pe[i - L]) {
          const st = i - L;
          if (j === 1) v = F[st]!;
          else if (st >= 1 && s[st - 1] !== FIL && F[prev + st - 1]) v = 1;
        }
        F[row + i] = v;
      }
    }
    if (!F[k * N + n]) return false;
    // B[j*N+i]: blocks j..k-1 fit in cells [i, n)
    const kr = k * N;
    B[kr + n] = 1;
    for (let i = n - 1; i >= 0; i--) B[kr + i] = B[kr + i + 1] && s[i] !== FIL ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const L = clue[j]!;
      const row = j * N;
      const next = (j + 1) * N;
      for (let i = n; i >= 0; i--) {
        let v = i < n && B[row + i + 1] && s[i] !== FIL ? 1 : 0;
        if (!v && i + L <= n && pe[i + L] === pe[i]) {
          const e = i + L;
          if (j === k - 1) v = B[kr + e]!;
          else if (e < n && s[e] !== FIL && B[next + e + 1]) v = 1;
        }
        B[row + i] = v;
      }
    }
    // which cells can be empty
    for (let p = 0; p < n; p++) {
      let v = 0;
      if (s[p] !== FIL) {
        for (let j = 0; j <= k; j++) {
          if (F[j * N + p] && B[j * N + p + 1]) {
            v = 1;
            break;
          }
        }
      }
      ce[p] = v;
    }
    // which cells can be filled: mark every valid placement of every block
    diff.fill(0, 0, N);
    for (let j = 0; j < k; j++) {
      const L = clue[j]!;
      const cur = j * N; // F row j: blocks 0..j-1 fit left of this block
      const next = (j + 1) * N; // B row j+1: blocks j+1..k-1 fit right of it
      for (let st = 0; st + L <= n; st++) {
        const e = st + L;
        if (pe[e] !== pe[st]) continue;
        if (j === 0) {
          if (!F[st]) continue;
        } else if (!(st >= 1 && s[st - 1] !== FIL && F[cur + st - 1])) continue;
        if (j === k - 1) {
          if (!B[kr + e]) continue;
        } else if (!(e < n && s[e] !== FIL && B[next + e + 1])) continue;
        diff[st]!++;
        diff[e]!--;
      }
    }
    let acc = 0;
    for (let p = 0; p < n; p++) {
      acc += diff[p]!;
      if (s[p] !== UNK) continue;
      const cf = acc > 0;
      const cE = ce[p] === 1;
      if (!cf && !cE) return false;
      if (!cf) this.set(cells[p]!, EMP);
      else if (!cE) this.set(cells[p]!, FIL);
    }
    return true;
  }

  propagate(): boolean {
    while (this.qLen > 0) {
      const l = this.queue[this.qHead]!;
      this.qHead++;
      if (this.qHead >= this.nLines) this.qHead = 0;
      this.qLen--;
      this.inQ[l] = 0;
      if (!this.solveLine(l)) {
        this.clearQueue();
        return false;
      }
    }
    return true;
  }

  // Set cell to v and propagate. Returns -1 on contradiction, else the number of cells fixed. Leaves the
  // assignment in place (the caller undoes to its mark).
  assume(cell: number, v: number): number {
    const mark = this.trailLen;
    this.set(cell, v);
    if (!this.propagate()) return -1;
    return this.trailLen - mark;
  }

  // Probe the given cells. Fixes any cell whose one value contradicts, and any cell both values of a probe agree
  // on. Returns false on contradiction, true otherwise.
  mark2: Int32Array | null = null;
  stampId = 0; // persists across probe calls, so a stale stamp is always below the current one

  probe(cands: number[]): boolean {
    const { grid } = this;
    if (!this.mark2) this.mark2 = new Int32Array(grid.length);
    const stamp = this.mark2;
    for (const cell of cands) {
      if (grid[cell] !== UNK) continue;
      const mark = this.trailLen;
      const a = this.assume(cell, FIL);
      if (a >= 0 && this.unknown === 0) {
        this.solution = grid.slice();
        return true;
      }
      // remember the fill branch's assignments
      this.stampId += 2;
      if (this.stampId > 0x3ffffff0) {
        stamp.fill(0);
        this.stampId = 2;
      }
      const stampId = this.stampId;
      if (a >= 0) {
        for (let t = mark; t < this.trailLen; t++) {
          const c = this.trail[t]!;
          stamp[c] = stampId + (grid[c] === FIL ? 0 : 1);
        }
      }
      // collect cells to fix after undoing (agreements)
      this.undo(mark);
      if (a < 0) {
        if (this.assume(cell, EMP) < 0) return false;
        if (this.unknown === 0) {
          this.solution = grid.slice();
          return true;
        }
        continue;
      }
      const b = this.assume(cell, EMP);
      if (b >= 0 && this.unknown === 0) {
        this.solution = grid.slice();
        return true;
      }
      if (b < 0) {
        this.undo(mark);
        if (this.assume(cell, FIL) < 0) return false;
        if (this.unknown === 0) {
          this.solution = grid.slice();
          return true;
        }
        continue;
      }
      const agree: number[] = [];
      for (let t = mark + 1; t < this.trailLen; t++) {
        const c = this.trail[t]!;
        const st = stamp[c]!;
        if (st >= stampId && st - stampId === (grid[c] === FIL ? 0 : 1)) agree.push(c, grid[c]!);
      }
      this.undo(mark);
      if (agree.length > 0) {
        for (let i = 0; i < agree.length; i += 2) {
          if (grid[agree[i]!] === UNK) this.set(agree[i]!, agree[i + 1]!);
        }
        if (!this.propagate()) return false;
        if (this.unknown === 0) {
          this.solution = grid.slice();
          return true;
        }
      }
    }
    return true;
  }

  allUnknown(): number[] {
    const out: number[] = [];
    const { grid } = this;
    for (let c = 0; c < grid.length; c++) if (grid[c] === UNK) out.push(c);
    return out;
  }

  // Line solving then full probing to a fixed point, at the root. Returns 'solved', 'stuck', 'contradiction' or
  // 'aborted' (the work limit ran out; the grid keeps what was proved so far).
  rootSolve(limit: number, probing = true): string {
    this.limit = limit;
    for (let l = 0; l < this.nLines; l++) this.enqueue(l);
    try {
      if (!this.propagate()) return 'contradiction';
      for (;;) {
        if (!probing) return this.unknown === 0 ? 'solved' : 'stuck';
        if (this.unknown === 0) {
          this.solution = this.grid.slice();
          return 'solved';
        }
        const before = this.unknown;
        if (!this.probe(this.allUnknown())) return 'contradiction';
        if (this.solution) return 'solved';
        if (this.unknown === before) return 'stuck';
      }
    } catch (e) {
      if (e instanceof Aborted) {
        // a probe may have been cut off mid-way: drop its trial assignments
        this.clearQueue();
        return 'aborted';
      }
      throw e;
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------
// CDCL SAT solver (two watched literals, VSIDS, first-UIP learning with minimisation, Luby restarts, LBD-based
// clause deletion). Literal of variable v: 2v (true) or 2v+1 (false). Work is counted in watch visits and literal
// reads, so the search is cut off at the same point on every run.

class Sat {
  nVars = 0;
  arena = new Int32Array(1 << 20);
  arenaLen = 0;
  // per literal watch lists of (clause ref, blocker); a binary clause's ref is stored as ~ref
  wData: Int32Array[] = [];
  wLen = new Int32Array(0);
  val = new Int8Array(0); // per literal: 1 true, -1 false, 0 unassigned
  level = new Int32Array(0);
  reason = new Int32Array(0);
  trail = new Int32Array(0);
  trailLen = 0;
  qhead = 0;
  trailLim: number[] = [];
  activity = new Float64Array(0);
  varInc = 1;
  heap = new Int32Array(0);
  heapLen = 0;
  heapIdx = new Int32Array(0);
  phase = new Uint8Array(0); // 1: last value true
  seen = new Uint8Array(0);
  learnts: number[] = [];
  ok = true;
  work = 0;
  conflicts = 0;
  unitBuf: number[] = [];

  newVars(n: number): void {
    this.nVars = n;
    const L = 2 * n;
    this.wLen = new Int32Array(L);
    for (let i = 0; i < L; i++) this.wData.push(new Int32Array(4));
    this.val = new Int8Array(L);
    this.level = new Int32Array(n);
    this.reason = new Int32Array(n).fill(-1);
    this.trail = new Int32Array(n);
    this.activity = new Float64Array(n);
    this.heap = new Int32Array(n);
    this.heapIdx = new Int32Array(n).fill(-1);
    this.phase = new Uint8Array(n);
    this.seen = new Uint8Array(n);
    for (let v = 0; v < n; v++) this.heapInsert(v);
  }

  // ---- heap ordered by activity (max first), ties by lower variable index
  less(a: number, b: number): boolean {
    const x = this.activity[a]!;
    const y = this.activity[b]!;
    return x > y || (x === y && a < b);
  }
  heapUp(i: number): void {
    const { heap, heapIdx } = this;
    const v = heap[i]!;
    while (i > 0) {
      const p = (i - 1) >> 1;
      const u = heap[p]!;
      if (!this.less(v, u)) break;
      heap[i] = u;
      heapIdx[u] = i;
      i = p;
    }
    heap[i] = v;
    heapIdx[v] = i;
  }
  heapDown(i: number): void {
    const { heap, heapIdx } = this;
    const v = heap[i]!;
    const n = this.heapLen;
    for (;;) {
      let c = 2 * i + 1;
      if (c >= n) break;
      if (c + 1 < n && this.less(heap[c + 1]!, heap[c]!)) c++;
      const u = heap[c]!;
      if (!this.less(u, v)) break;
      heap[i] = u;
      heapIdx[u] = i;
      i = c;
    }
    heap[i] = v;
    heapIdx[v] = i;
  }
  heapInsert(v: number): void {
    if (this.heapIdx[v]! >= 0) return;
    this.heap[this.heapLen] = v;
    this.heapIdx[v] = this.heapLen;
    this.heapLen++;
    this.heapUp(this.heapLen - 1);
  }
  heapPop(): number {
    const { heap, heapIdx } = this;
    const v = heap[0]!;
    heapIdx[v] = -1;
    this.heapLen--;
    if (this.heapLen > 0) {
      const last = heap[this.heapLen]!;
      heap[0] = last;
      heapIdx[last] = 0;
      this.heapDown(0);
    }
    return v;
  }
  bump(v: number): void {
    const a = (this.activity[v]! += this.varInc);
    if (a > 1e100) {
      for (let i = 0; i < this.nVars; i++) this.activity[i]! *= 1e-100;
      this.varInc *= 1e-100;
    }
    const i = this.heapIdx[v]!;
    if (i >= 0) this.heapUp(i);
  }

  // ---- clauses
  watch(lit: number, cref: number, blocker: number): void {
    let d = this.wData[lit]!;
    const n = this.wLen[lit]!;
    if (n + 2 > d.length) {
      const nd = new Int32Array(d.length * 2);
      nd.set(d);
      this.wData[lit] = d = nd;
    }
    d[n] = cref;
    d[n + 1] = blocker;
    this.wLen[lit] = n + 2;
  }

  allocClause(lits: ArrayLike<number>, n: number, learnt: boolean, lbd: number): number {
    const need = this.arenaLen + n + 2;
    if (need > this.arena.length) {
      let size = this.arena.length * 2;
      while (size < need) size *= 2;
      const na = new Int32Array(size);
      na.set(this.arena.subarray(0, this.arenaLen));
      this.arena = na;
    }
    const c = this.arenaLen;
    this.arena[c] = n;
    this.arena[c + 1] = (lbd << 2) | (learnt ? 1 : 0);
    for (let i = 0; i < n; i++) this.arena[c + 2 + i] = lits[i]!;
    this.arenaLen = need;
    return c;
  }

  attach(c: number): void {
    const a = this.arena;
    const n = a[c]!;
    const l0 = a[c + 2]!;
    const l1 = a[c + 3]!;
    if (n === 2) {
      this.watch(l0, ~c, l1);
      this.watch(l1, ~c, l0);
    } else {
      this.watch(l0, c, l1);
      this.watch(l1, c, l0);
    }
  }

  assign(lit: number, from: number): void {
    const v = lit >> 1;
    this.val[lit] = 1;
    this.val[lit ^ 1] = -1;
    this.level[v] = this.trailLim.length;
    this.reason[v] = from;
    this.trail[this.trailLen++] = lit;
  }

  // Add an original clause at level 0 (before search). Simplifies against level-0 assignments.
  addClause(lits: number[]): void {
    if (!this.ok) return;
    const out = this.unitBuf;
    out.length = 0;
    for (const l of lits) {
      const v = this.val[l]!;
      if (v === 1) return;
      if (v === -1) continue;
      if (out.includes(l)) continue;
      if (out.includes(l ^ 1)) return;
      out.push(l);
    }
    if (out.length === 0) {
      this.ok = false;
      return;
    }
    if (out.length === 1) {
      this.assign(out[0]!, -1);
      if (this.propagate() >= 0) this.ok = false;
      return;
    }
    this.attach(this.allocClause(out, out.length, false, 0));
  }

  // Returns a conflicting clause ref, or -1.
  propagate(): number {
    const val = this.val;
    let a = this.arena;
    while (this.qhead < this.trailLen) {
      const p = this.trail[this.qhead++]!;
      const fl = p ^ 1; // the literal that just became false
      const ws = this.wData[fl]!;
      const n = this.wLen[fl]!;
      let i = 0;
      let j = 0;
      this.work += 1 + (n >> 1);
      while (i < n) {
        const cr = ws[i]!;
        const blk = ws[i + 1]!;
        i += 2;
        if (val[blk] === 1) {
          ws[j++] = cr;
          ws[j++] = blk;
          continue;
        }
        if (cr < 0) {
          ws[j++] = cr;
          ws[j++] = blk;
          if (val[blk] === -1) {
            while (i < n) ws[j++] = ws[i++]!;
            this.wLen[fl] = j;
            this.qhead = this.trailLen;
            return ~cr;
          }
          this.assign(blk, ~cr);
          continue;
        }
        const c = cr;
        a = this.arena;
        if (a[c + 2] === fl) {
          a[c + 2] = a[c + 3]!;
          a[c + 3] = fl;
        }
        const first = a[c + 2]!;
        if (first !== blk && val[first] === 1) {
          ws[j++] = cr;
          ws[j++] = first;
          continue;
        }
        const size = a[c]!;
        let found = false;
        for (let k = 4; k < size + 2; k++) {
          const lk = a[c + k]!;
          if (val[lk] !== -1) {
            a[c + 3] = lk;
            a[c + k] = fl;
            this.watch(lk, cr, first);
            found = true;
            this.work += k - 3;
            break;
          }
        }
        if (found) continue;
        this.work += size;
        ws[j++] = cr;
        ws[j++] = first;
        if (val[first] === -1) {
          while (i < n) ws[j++] = ws[i++]!;
          this.wLen[fl] = j;
          this.qhead = this.trailLen;
          return c;
        }
        this.assign(first, c);
      }
      this.wLen[fl] = j;
    }
    return -1;
  }

  cancelUntil(lvl: number): void {
    if (this.trailLim.length <= lvl) return;
    const lim = this.trailLim[lvl]!;
    for (let i = this.trailLen - 1; i >= lim; i--) {
      const lit = this.trail[i]!;
      const v = lit >> 1;
      this.val[lit] = 0;
      this.val[lit ^ 1] = 0;
      this.reason[v] = -1;
      this.phase[v] = (lit & 1) === 0 ? 1 : 0;
      this.heapInsert(v);
    }
    this.trailLen = lim;
    this.qhead = lim;
    this.trailLim.length = lvl;
  }

  learnt: number[] = [];
  toClear: number[] = [];
  lvlSeen = new Int32Array(0);
  lvlStamp = 0;

  // First-UIP analysis; leaves the learnt clause in this.learnt (asserting literal first) and returns its
  // backjump level.
  analyze(confl: number): number {
    const { seen, level, reason, trail } = this;
    const learnt = this.learnt;
    learnt.length = 0;
    learnt.push(-1);
    const cur = this.trailLim.length;
    let pathC = 0;
    let p = -1;
    let idx = this.trailLen - 1;
    let c = confl;
    const toClear = this.toClear;
    toClear.length = 0;
    for (;;) {
      const a = this.arena;
      const n = a[c]!;
      this.work += n;
      for (let k = 0; k < n; k++) {
        const q = a[c + 2 + k]!;
        const v = q >> 1;
        if (p >= 0 && v === p >> 1) continue;
        if (seen[v] || level[v] === 0) continue;
        seen[v] = 1;
        toClear.push(v);
        this.bump(v);
        if (level[v]! >= cur) pathC++;
        else learnt.push(q);
      }
      while (!seen[trail[idx]! >> 1]) idx--;
      p = trail[idx]!;
      idx--;
      seen[p >> 1] = 0; // only the learnt clause's own variables stay marked, which minimisation relies on
      c = reason[p >> 1]!;
      pathC--;
      if (pathC === 0) break;
    }
    learnt[0] = p ^ 1;
    // local minimisation: drop a literal whose reason's other literals are all in the clause (or at level 0)
    let j = 1;
    for (let i = 1; i < learnt.length; i++) {
      const q = learnt[i]!;
      const r = reason[q >> 1]!;
      let keep = true;
      if (r >= 0) {
        keep = false;
        const a = this.arena;
        const n = a[r]!;
        for (let k = 0; k < n; k++) {
          const u = a[r + 2 + k]! >> 1;
          if (u === q >> 1) continue;
          if (!seen[u] && level[u]! > 0) {
            keep = true;
            break;
          }
        }
      }
      if (keep) learnt[j++] = q;
    }
    learnt.length = j;
    for (const v of toClear) seen[v] = 0;
    // backjump level: the highest level among the rest, moved to position 1
    let bt = 0;
    if (learnt.length > 1) {
      let mi = 1;
      for (let i = 2; i < learnt.length; i++) if (level[learnt[i]! >> 1]! > level[learnt[mi]! >> 1]!) mi = i;
      const t = learnt[1]!;
      learnt[1] = learnt[mi]!;
      learnt[mi] = t;
      bt = level[learnt[1]! >> 1]!;
    }
    return bt;
  }

  lbdOf(lits: number[]): number {
    if (this.lvlSeen.length < this.trailLim.length + 1) this.lvlSeen = new Int32Array(this.trailLim.length * 2 + 2);
    this.lvlStamp++;
    let n = 0;
    for (const l of lits) {
      const lv = this.level[l >> 1]!;
      if (this.lvlSeen[lv] !== this.lvlStamp) {
        this.lvlSeen[lv] = this.lvlStamp;
        n++;
      }
    }
    return n;
  }

  locked(c: number): boolean {
    const l0 = this.arena[c + 2]!;
    return this.val[l0] === 1 && this.reason[l0 >> 1] === c;
  }

  reduceDB(): void {
    const a = this.arena;
    const ls = this.learnts.filter((c) => !(a[c + 1]! & 2));
    ls.sort((x, y) => (a[y + 1]! >> 2) - (a[x + 1]! >> 2) || a[y]! - a[x]! || x - y); // worst first
    let removed = 0;
    const target = ls.length >> 1;
    for (const c of ls) {
      if (removed >= target) break;
      if (a[c + 1]! >> 2 <= 2 || this.locked(c)) continue;
      a[c + 1]! |= 2; // deleted
      removed++;
    }
    this.learnts = ls.filter((c) => !(a[c + 1]! & 2));
    // drop the deleted clauses' watches
    for (let lit = 0; lit < 2 * this.nVars; lit++) {
      const ws = this.wData[lit]!;
      const n = this.wLen[lit]!;
      let j = 0;
      for (let i = 0; i < n; i += 2) {
        const cr = ws[i]!;
        const c = cr < 0 ? ~cr : cr;
        if (a[c + 1]! & 2) continue;
        ws[j++] = cr;
        ws[j++] = ws[i + 1]!;
      }
      this.wLen[lit] = j;
      this.work += n >> 1;
    }
    this.compact();
  }

  // Move the live clauses to a fresh arena and rewrite every reference to them (watches, reasons, learnts).
  compact(): void {
    const old = this.arena;
    let live = 0;
    for (let c = 0; c < this.arenaLen; c += old[c]! + 2) if (!(old[c + 1]! & 2)) live += old[c]! + 2;
    let size = 1 << 16;
    while (size < live * 1.5) size *= 2;
    const na = new Int32Array(size);
    let d = 0;
    for (let c = 0; c < this.arenaLen; ) {
      const n = old[c]!;
      if (old[c + 1]! & 2) {
        old[c + 1] = -1;
      } else {
        na.set(old.subarray(c, c + n + 2), d);
        old[c + 1] = d; // forwarding address
        d += n + 2;
      }
      c += n + 2;
    }
    for (let lit = 0; lit < 2 * this.nVars; lit++) {
      const ws = this.wData[lit]!;
      const n = this.wLen[lit]!;
      for (let i = 0; i < n; i += 2) {
        const cr = ws[i]!;
        ws[i] = cr < 0 ? ~old[~cr + 1]! : old[cr + 1]!;
      }
    }
    for (let i = 0; i < this.trailLen; i++) {
      const v = this.trail[i]! >> 1;
      const r = this.reason[v]!;
      if (r >= 0) this.reason[v] = old[r + 1]!;
    }
    this.learnts = this.learnts.map((c) => old[c + 1]!);
    this.arena = na;
    this.arenaLen = d;
    this.work += this.arenaLen;
  }

  // 1: satisfiable (val holds the model), 0: unsatisfiable, -1: work limit reached.
  solve(limit: number): number {
    if (!this.ok) return 0;
    if (this.propagate() >= 0) return 0;
    let restartIdx = 0;
    let nextReduce = 4000;
    for (;;) {
      const budget = luby(restartIdx++) * RESTART_UNIT;
      let confl = 0;
      for (;;) {
        if (this.work > limit) {
          this.cancelUntil(0);
          return -1;
        }
        const c = this.propagate();
        if (c >= 0) {
          this.conflicts++;
          confl++;
          if (this.trailLim.length === 0) return 0;
          const bt = this.analyze(c);
          this.cancelUntil(bt);
          const learnt = this.learnt;
          if (learnt.length === 1) {
            this.assign(learnt[0]!, -1);
          } else {
            const lbd = this.lbdOf(learnt);
            const cr = this.allocClause(learnt, learnt.length, true, lbd);
            this.attach(cr);
            this.learnts.push(cr);
            this.assign(learnt[0]!, cr);
          }
          this.varInc /= 0.95;
          continue;
        }
        if (confl >= budget) {
          this.cancelUntil(0);
          break;
        }
        if (this.conflicts >= nextReduce) {
          nextReduce = this.conflicts + 4000 + 300 * (this.learnts.length >> 10);
          this.reduceDB();
        }
        // decide
        let v = -1;
        while (this.heapLen > 0) {
          const u = this.heapPop();
          if (this.val[2 * u] === 0) {
            v = u;
            break;
          }
        }
        if (v < 0) return 1;
        this.trailLim.push(this.trailLen);
        this.assign(2 * v + (this.phase[v] ? 0 : 1), -1);
      }
    }
  }

  value(v: number): boolean {
    return this.val[2 * v] === 1;
  }
}

const RESTART_UNIT = 128;

function luby(i: number): number {
  // the Luby sequence 1 1 2 1 1 2 4 ..., 0-indexed
  let size = 1;
  let seq = 0;
  while (size < i + 1) {
    seq++;
    size = 2 * size + 1;
  }
  let x = i;
  while (size - 1 !== x) {
    size = (size - 1) >> 1;
    seq--;
    x = x % size;
  }
  return 2 ** seq;
}

// Encode a nonogram, with the cells the line solver already fixed, as CNF and solve it with Sat. Cell variables
// come first (variable r*w+c), then each line's auxiliary variables: y(j,p) "block j starts at or before p" (the
// order encoding, so block order is binary clauses) and z(j,i) "block j covers cell i".
function satSolve(p: Puzzle, known: Int8Array, limit: number): { grid: Int8Array | null; work: number } {
  const { w, h } = p;
  const cbuf: number[] = []; // every clause's literals, each clause ended by -1
  let nv = w * h;
  const T = -1; // constant true marker
  const F = -2; // constant false marker
  const pos = (v: number) => 2 * v;
  const negL = (l: number) => (l === T ? F : l === F ? T : l ^ 1);
  const add = (lits: number[]) => {
    for (const l of lits) if (l === T) return;
    for (const l of lits) if (l !== F) cbuf.push(l);
    cbuf.push(-1);
  };
  const line = (cells: number[], blocks: number[]) => {
    const n = cells.length;
    const k = blocks.length;
    if (k === 0) {
      for (const c of cells) add([pos(c) ^ 1]);
      return;
    }
    const lo: number[] = [];
    const hi: number[] = [];
    let s = 0;
    for (let j = 0; j < k; j++) {
      lo.push(s);
      s += blocks[j]! + 1;
    }
    let e = n + 1;
    for (let j = k - 1; j >= 0; j--) {
      e -= blocks[j]! + 1;
      hi.unshift(e);
    }
    const base: number[] = [];
    for (let j = 0; j < k; j++) {
      base.push(nv);
      nv += hi[j]! - lo[j]!;
      for (let q = lo[j]!; q + 1 < hi[j]!; q++) add([pos(base[j]! + q - lo[j]!) ^ 1, pos(base[j]! + q + 1 - lo[j]!)]);
    }
    const y = (j: number, q: number): number => {
      if (q < lo[j]!) return F;
      if (q >= hi[j]!) return T;
      return pos(base[j]! + q - lo[j]!);
    };
    for (let j = 0; j + 1 < k; j++) {
      const L = blocks[j]!;
      for (let q = lo[j + 1]!; q < hi[j + 1]!; q++) add([negL(y(j + 1, q)), y(j, q - L - 1)]);
    }
    for (let i = 0; i < n; i++) {
      const c = pos(cells[i]!);
      const zs: number[] = [];
      let forced = false;
      for (let j = 0; j < k; j++) {
        const L = blocks[j]!;
        const A = y(j, i);
        const B = y(j, i - L);
        if (A === F || B === T) continue;
        if (A === T && B === F) {
          forced = true;
          break;
        }
        const z = pos(nv++);
        zs.push(z);
        add([z ^ 1, A]);
        add([z ^ 1, negL(B)]);
        add([negL(A), B, z]);
        add([z ^ 1, c]);
      }
      if (forced) add([c]);
      else add([c ^ 1, ...zs]);
    }
  };
  for (let r = 0; r < h; r++) {
    const cells: number[] = [];
    for (let c = 0; c < w; c++) cells.push(r * w + c);
    line(cells, p.rows[r]!);
  }
  for (let c = 0; c < w; c++) {
    const cells: number[] = [];
    for (let r = 0; r < h; r++) cells.push(r * w + c);
    line(cells, p.cols[c]!);
  }
  for (let i = 0; i < w * h; i++) {
    if (known[i] === FIL) add([pos(i)]);
    else if (known[i] === EMP) add([pos(i) ^ 1]);
  }
  const sat = new Sat();
  sat.newVars(nv);
  // the cells lead the first decisions (a head start in activity); VSIDS takes over from the first conflicts
  for (let i = 0; i < w * h; i++) sat.activity[i] = 1;
  for (let i = 0; i < w * h; i++) sat.phase[i] = 1; // cells start filled: it found more solutions in testing
  sat.heapLen = 0;
  sat.heapIdx.fill(-1);
  for (let v = 0; v < nv; v++) sat.heapInsert(v);
  const cl: number[] = [];
  for (const l of cbuf) {
    if (l >= 0) cl.push(l);
    else {
      sat.addClause(cl);
      cl.length = 0;
    }
  }
  const r = sat.solve(limit);
  if (r !== 1) return { grid: null, work: sat.work };
  const g = new Int8Array(w * h);
  for (let i = 0; i < w * h; i++) g[i] = sat.value(i) ? FIL : EMP;
  return { grid: g, work: sat.work };
}

function checkGrid(p: Puzzle, g: Int8Array): boolean {
  const runs = (get: (i: number) => number, n: number): number[] => {
    const out: number[] = [];
    let run = 0;
    for (let i = 0; i < n; i++) {
      if (get(i) === FIL) run++;
      else if (run > 0) {
        out.push(run);
        run = 0;
      }
    }
    if (run > 0) out.push(run);
    return out;
  };
  const same = (a: number[], b: number[]) => a.length === b.length && a.every((x, i) => x === b[i]);
  for (let r = 0; r < p.h; r++) if (!same(runs((i) => g[r * p.w + i]!, p.w), p.rows[r]!)) return false;
  for (let c = 0; c < p.w; c++) if (!same(runs((i) => g[i * p.w + c]!, p.h), p.cols[c]!)) return false;
  return true;
}

function gridText(p: Puzzle, g: Int8Array): string {
  let out = '';
  for (let r = 0; r < p.h; r++) {
    let line = '';
    for (let c = 0; c < p.w; c++) line += g[r * p.w + c] === FIL ? '#' : '.';
    out += line + '\n';
  }
  return out;
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const VERBOSE = process.env.NONO_VERBOSE === '1';
// Work for the whole set, in line-solver units (DP cells visited, about 55M a second on one laptop core), and the
// SAT solver's units (watch visits and literal reads) per line-solver unit, measured on the practice set.
const TOTAL = Number(process.env.NONO_TOTAL ?? 1e9);
const SAT_RATE = 1.2;
// Above this many cells, probing at the root costs seconds and fixes next to nothing: go straight to SAT.
const PROBE_MAX_CELLS = 3000;

type Job = { id: string; p: Puzzle };

function writeAnswer(job: Job, g: Int8Array): void {
  const dir = join(O, job.id);
  mkdirSync(dir, { recursive: true });
  chmodSync(dir, 0o755);
  const file = join(dir, 'solution.txt');
  writeFileSync(file, gridText(job.p, g));
  chmodSync(file, 0o644);
}

// Solve one puzzle within `limit` work and write its answer; returns the work used.
function attempt(job: Job, limit: number): number {
  const { p } = job;
  const solver = new Solver(p);
  const st = solver.rootSolve(limit, p.w * p.h <= PROBE_MAX_CELLS);
  let used = Math.min(solver.work, limit);
  let g: Int8Array | null = st === 'solved' ? solver.solution : null;
  let satWork = 0;
  if (st === 'stuck' && used < limit) {
    const r = satSolve(p, solver.grid, (limit - used) * SAT_RATE);
    satWork = r.work;
    used += Math.min(r.work / SAT_RATE, limit - used);
    g = r.grid;
  }
  const out = g ?? solver.grid;
  const valid = checkGrid(p, out);
  if (VERBOSE) {
    console.error(`${job.id} ${p.w}x${p.h} limit=${limit.toExponential(2)} root=${st} valid=${valid} work=${solver.work} satWork=${satWork}`);
  }
  writeAnswer(job, valid ? out : new Int8Array(p.w * p.h).fill(EMP));
  return used;
}

const ONLY = process.env.NONO_ONLY;
const jobs: Job[] = [];
for (const id of readdirSync(I).sort()) {
  if (ONLY && !ONLY.split(',').includes(id)) continue;
  const job = { id, p: parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')) };
  jobs.push(job);
  writeAnswer(job, new Int8Array(job.p.w * job.p.h).fill(EMP)); // a well-formed placeholder until solved
}
// Smallest first, each taking an equal share of what is left: the small ones use little of theirs, so the big ones,
// last, split nearly the whole budget.
const order = jobs.slice().sort((a, b) => a.p.w * a.p.h - b.p.w * b.p.h || (a.id < b.id ? -1 : 1));
let pool = TOTAL;
for (let i = 0; i < order.length; i++) pool -= attempt(order[i]!, pool / (order.length - i));
