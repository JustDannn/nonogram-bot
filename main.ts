// Nonogram solver for make.fun's "Build the best nonogram solver" bounty.
//
// Per puzzle: exact line solving (a forward/backward DP over each line's block placements) propagated to a fixed
// point, probing (try each value of a cell, propagate, keep what a contradiction or both branches agree on), and a
// depth-first search that branches on the cell whose probes fix the most cells. Every budget is counted in work
// units (DP cells visited), never in clock time, so two runs on the same input write the same bytes.
import { chmodSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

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
  // per-line known counts, for the branching heuristic
  known: Int32Array;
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
    this.known = new Int32Array(this.nLines);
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
    this.known[r]!++;
    this.known[c]!++;
    this.enqueue(r);
    this.enqueue(c);
  }

  undo(mark: number): void {
    const { grid, trail, known, w, h } = this;
    while (this.trailLen > mark) {
      const cell = trail[--this.trailLen]!;
      grid[cell] = UNK;
      this.unknown++;
      const r = (cell / w) | 0;
      known[r]!--;
      known[h + (cell - r * w)]!--;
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
  // on. Returns false on contradiction, true otherwise; sets bestCell/bestVal to the most informative branch.
  bestCell = -1;
  bestVal = FIL;
  mark2: Int32Array | null = null;
  stampId = 0; // persists across probe calls, so a stale stamp is always below the current one

  probe(cands: number[]): boolean {
    const { grid } = this;
    if (!this.mark2) this.mark2 = new Int32Array(grid.length);
    const stamp = this.mark2;
    this.bestCell = -1;
    let bestScore = -1;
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
        continue;
      }
      const score = Math.min(a, b) * 64 + Math.max(a, b);
      if (score > bestScore) {
        bestScore = score;
        this.bestCell = cell;
        this.bestVal = a <= b ? FIL : EMP; // try the branch that fixes fewer cells first? see below
      }
    }
    return true;
  }

  // Candidate cells for probing: unknown cells ranked by how known their row and column are.
  candidates(max: number): number[] {
    const { grid, w, h, known, lineCells } = this;
    const scored: number[] = [];
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNK) continue;
      const r = (cell / w) | 0;
      const c = cell - r * w;
      const sc = known[r]! / w + known[h + c]! / h;
      scored.push(cell);
      scoreBuf[cell] = sc;
    }
    void lineCells;
    scored.sort((x, y) => scoreBuf[y]! - scoreBuf[x]! || x - y);
    return scored.length > max ? scored.slice(0, max) : scored;
  }

  probeCount = 24;
  fullProbeMax = 400;
  nodes = 0;

  allUnknown(): number[] {
    const out: number[] = [];
    const { grid } = this;
    for (let c = 0; c < grid.length; c++) if (grid[c] === UNK) out.push(c);
    return out;
  }

  dfs(depth: number): boolean {
    this.nodes++;
    for (;;) {
      if (this.unknown === 0) {
        this.solution = this.grid.slice();
        return true;
      }
      const before = this.unknown;
      const full = depth === 0 || this.unknown <= this.fullProbeMax;
      if (!this.probe(full ? this.allUnknown() : this.candidates(this.probeCount))) return false;
      if (this.solution) return true;
      if (this.unknown === before && this.bestCell >= 0) break;
      if (this.bestCell < 0 && this.unknown === before) break;
    }
    let cell = this.bestCell;
    let first = this.bestVal;
    if (cell < 0) {
      // every candidate got fixed; fall back to the first unknown cell
      cell = this.grid.indexOf(UNK);
      first = FIL;
    }
    const mark = this.trailLen;
    if (this.assume(cell, first) >= 0) {
      if (this.dfs(depth + 1)) return true;
    }
    this.undo(mark);
    if (this.assume(cell, first === FIL ? EMP : FIL) < 0) return false;
    return this.dfs(depth + 1);
  }

  solve(limit: number): boolean {
    this.limit = limit;
    for (let l = 0; l < this.nLines; l++) this.enqueue(l);
    try {
      if (!this.propagate()) return false;
      return this.dfs(0);
    } catch (e) {
      if (e instanceof Aborted) return false;
      throw e;
    }
  }
}

let scoreBuf = new Float64Array(0);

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
// Work units (DP cells visited) for the whole set; about 55M units a second on a laptop core.
const TOTAL = Number(process.env.NONO_TOTAL ?? 7e8);
const ONLY = process.env.NONO_ONLY;

type Job = { id: string; p: Puzzle; solved: boolean };

function writeAnswer(job: Job, g: Int8Array): void {
  const dir = join(O, job.id);
  mkdirSync(dir, { recursive: true });
  chmodSync(dir, 0o755);
  const file = join(dir, 'solution.txt');
  writeFileSync(file, gridText(job.p, g));
  chmodSync(file, 0o644);
}

function attempt(job: Job, limit: number): number {
  scoreBuf = new Float64Array(job.p.w * job.p.h);
  const solver = new Solver(job.p);
  if (process.env.NONO_PC) solver.probeCount = Number(process.env.NONO_PC);
  if (process.env.NONO_FPM) solver.fullProbeMax = Number(process.env.NONO_FPM);
  const ok = solver.solve(limit);
  const g = ok && solver.solution ? solver.solution : solver.grid;
  const valid = checkGrid(job.p, g);
  if (VERBOSE) {
    const { w, h } = job.p;
    console.error(`${job.id} ${w}x${h} limit=${limit.toExponential(2)} valid=${valid} work=${solver.work} nodes=${solver.nodes} unk=${solver.unknown}`);
  }
  if (valid) {
    job.solved = true;
    writeAnswer(job, g);
  } else if (!job.solved) {
    writeAnswer(job, g); // a partial grid: still a well-formed answer
  }
  return Math.min(solver.work, limit);
}

const jobs: Job[] = [];
for (const id of readdirSync(I).sort()) {
  if (ONLY && !ONLY.split(',').includes(id)) continue;
  const job = { id, p: parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')), solved: false };
  jobs.push(job);
  writeAnswer(job, new Int8Array(job.p.w * job.p.h)); // placeholder until solved
}
// Smallest first: they are cheap and sure, the big ones get what is left.
const order = jobs.slice().sort((a, b) => a.p.w * a.p.h - b.p.w * b.p.h || (a.id < b.id ? -1 : 1));
let pool = TOTAL;
// Pass 1: a modest share each.
for (const job of order) {
  const share = job.p.w * job.p.h < 3000 ? TOTAL * 0.17 : TOTAL * 0.06;
  pool -= attempt(job, Math.min(share, pool));
}
// Pass 2: what is left, split among the unsolved.
let left = order.filter((j) => !j.solved);
for (let i = 0; i < left.length; i++) {
  const share = pool / (left.length - i);
  if (share < 1e6) break;
  pool -= attempt(left[i]!, share);
}
