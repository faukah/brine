// Drawing a world that is stepped elsewhere, from what pack.wgsl made of it there: the glow of every cell as a
// picture, and two words per particle. Comes after look.wgsl.
@group(0) @binding(1) var grd: texture_2d<f32>;
@group(1) @binding(0) var<storage, read> recs: array<vec2u>;

fn ground(c: vec2i) -> vec3f { return textureLoad(grd, c, 0).rgb; }

@vertex
fn ptVS(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VO {
  let r = recs[ii];
  let at = vec2f(r & vec2u(0xFFFFFu)) / 256.0;
  let rgb = (r.x >> 20u) | (((r.y >> 20u) & 0xFu) << 12u);
  let col = vec3f(vec3u(rgb >> 11u, (rgb >> 5u) & 63u, rgb & 31u)) / vec3f(31.0, 63.0, 31.0);
  return ball(at, col, vi);
}
