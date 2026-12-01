// Drawing the world this process steps, straight from the field, the particles and their genomes. Comes after
// tint.wgsl and look.wgsl.
@group(0) @binding(1) var fld: texture_2d_array<f32>;
@group(1) @binding(0) var<storage, read> ps: array<P>;
@group(1) @binding(1) var<storage, read> gn: array<Gn>;

fn ground(c: vec2i) -> vec3f { return glow(c, v.fieldGain); }

@vertex
fn ptVS(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VO {
  let p = ps[ii];
  if ((p.flags & 1u) == 0u) { return nothing(); }
  return ball(p.pos, tint(p, ii, v.motion > 0.5), vi);
}
