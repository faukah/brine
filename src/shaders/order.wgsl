// Puts the slots in the order of the cells their particles are in, for the next step to take them in. Particles
// in one cell read and write the same part of the field, and so do those in the cells around it: taken one
// after the other they find it at hand, where taken in the order of their slots each would fetch it from afar.
//
// It is a counting sort. Every particle that signed in to a cell this step got a seat there, the cells are
// counted up into where each one's particles start, and each slot then goes to its cell's start plus its seat.
// Cells are counted tile by tile, so that neighbours in both directions end up close in the order.
@group(0) @binding(0) var<storage, read> ps: array<P>;
@group(0) @binding(1) var<storage, read> occ: array<u32>;         // particles signed in to each cell
@group(0) @binding(2) var<storage, read_write> start: array<u32>; // where each cell's particles start in the order
@group(0) @binding(3) var<storage, read_write> sums: array<u32>;  // per tile, then per block of tiles
@group(0) @binding(4) var<storage, read_write> order: array<u32>;
@group(0) @binding(5) var<storage, read_write> tail: atomic<u32>; // dead slots placed so far

const TG: u32 = G / TILE;                       // tiles per side
const TILES: u32 = TG * TG;
const BLOCKS: u32 = (TILES + BLOCK - 1u) / BLOCK;

// Cell j of tile t, row by row.
fn tileCell(t: u32, j: u32) -> u32 {
  return ((t / TG) * TILE + j / TILE) * G + (t % TG) * TILE + j % TILE;
}

// How many particles each tile holds.
@compute @workgroup_size(64)
fn tiles(@builtin(global_invocation_id) gid: vec3u) {
  let t = gid.x;
  if (t >= TILES) { return; }
  var n = 0u;
  for (var j = 0u; j < TILE * TILE; j++) { n += occ[tileCell(t, j)]; }
  sums[t] = n;
}

// How many each block of tiles holds.
@compute @workgroup_size(64)
fn blocks(@builtin(global_invocation_id) gid: vec3u) {
  let b = gid.x;
  if (b >= BLOCKS) { return; }
  var n = 0u;
  for (var t = b * BLOCK; t < min((b + 1u) * BLOCK, TILES); t++) { n += sums[t]; }
  sums[TILES + b] = n;
}

// Where each block starts: the one pass that runs alone, over few enough blocks for that.
@compute @workgroup_size(1)
fn scanBlocks() {
  var at = 0u;
  for (var b = 0u; b < BLOCKS; b++) {
    let n = sums[TILES + b];
    sums[TILES + b] = at;
    at += n;
  }
}

// Where each tile starts within its block.
@compute @workgroup_size(64)
fn scanTiles(@builtin(global_invocation_id) gid: vec3u) {
  let b = gid.x;
  if (b >= BLOCKS) { return; }
  var at = sums[TILES + b];
  for (var t = b * BLOCK; t < min((b + 1u) * BLOCK, TILES); t++) {
    let n = sums[t];
    sums[t] = at;
    at += n;
  }
}

// Where each cell starts within its tile.
@compute @workgroup_size(64)
fn scanCells(@builtin(global_invocation_id) gid: vec3u) {
  let t = gid.x;
  if (t >= TILES) { return; }
  var at = sums[t];
  for (var j = 0u; j < TILE * TILE; j++) {
    let c = tileCell(t, j);
    start[c] = at;
    at += occ[c];
  }
}

// Each slot to its place. The dead have no cell and fill the order from its end.
@compute @workgroup_size(64)
fn place(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= N) { return; }
  let flags = ps[i].flags;
  if ((flags & 1u) == 0u) {
    order[N - 1u - atomicAdd(&tail, 1u)] = i;
    return;
  }
  let c = wrapCell(vec2i(floor(ps[i].pos)));
  order[start[u32(c.y) * G + u32(c.x)] + (flags >> SEAT)] = i;
}
