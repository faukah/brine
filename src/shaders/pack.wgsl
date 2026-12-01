// Packs the world up for a window elsewhere: what it needs to draw every particle and the ground, and no more.
// Comes after tint.wgsl.
//
// A particle becomes two words. Each holds one coordinate in its low 20 bits, in 256ths of a cell. The colour, as
// 5 bits of red, 6 of green and 5 of blue, has its low 12 bits above the x and its high 4 above the y. The top
// bit of the second word says that somebody is there.
struct Look { gain: f32, motion: u32, p0: u32, p1: u32 }
@group(0) @binding(0) var<uniform> look: Look;
@group(0) @binding(1) var<storage, read> ps: array<P>;
@group(0) @binding(2) var<storage, read> gn: array<Gn>;
@group(0) @binding(3) var fld: texture_2d_array<f32>;
@group(0) @binding(4) var<storage, read_write> recs: array<vec2u>;
@group(0) @binding(5) var<storage, read_write> grd: array<u32>;

@compute @workgroup_size(64)
fn balls(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= N) { return; }
  let p = ps[i];
  if ((p.flags & 1u) == 0u) { recs[i] = vec2u(0u); return; }
  let at = min(vec2u(max(p.pos, vec2f(0.0)) * 256.0), vec2u(G * 256u - 1u));
  let c = vec3u(clamp(tint(p, i, look.motion != 0u), vec3f(0.0), vec3f(1.0)) * vec3f(31.0, 63.0, 31.0) + 0.5);
  let rgb = (c.r << 11u) | (c.g << 5u) | c.b;
  recs[i] = vec2u(at.x | ((rgb & 0xFFFu) << 20u), at.y | ((rgb >> 12u) << 20u) | 0x80000000u);
}

// The glow of each cell as the window would draw it, a byte each of red, green and blue from the low end.
@compute @workgroup_size(8, 8)
fn cells(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= G || gid.y >= G) { return; }
  let c = vec3u(clamp(glow(vec2i(gid.xy), look.gain), vec3f(0.0), vec3f(1.0)) * 255.0 + 0.5);
  grd[gid.y * G + gid.x] = c.r | (c.g << 8u) | (c.b << 16u);
}
