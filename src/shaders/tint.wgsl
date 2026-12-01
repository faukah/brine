// The colours of things, for whoever draws them: the window, and the pass that packs the world up for a window
// elsewhere. Whoever includes this binds the field as `fld` and the genomes as `gn`.
fn hsv(h: f32, s: f32, val: f32) -> vec3f {
  let k = vec3f(1.0, 2.0 / 3.0, 1.0 / 3.0);
  let p = abs(fract(vec3f(h) + k) * 6.0 - 3.0);
  return val * mix(vec3f(1.0), clamp(p - 1.0, vec3f(0.0), vec3f(1.0)), s);
}

// What the field in cell c glows with: every channel but presence, each in a hue of its own.
fn glow(c: vec2i, gain: f32) -> vec3f {
  var col = vec3f(0.0);
  for (var l = 0u; l < L; l++) {
    let f = textureLoad(fld, c, l, 0);
    for (var m = 0u; m < 4u; m++) {
      let k = l * 4u + m;
      if (k < F - 1u) { col += hsv(f32(k) / f32(F) + 0.03, 0.85, 1.0) * f[m]; }
    }
  }
  return (vec3f(1.0) - exp(-col * gain)) * 0.5;
}

// The colour of particle p in slot i. One colour each: which signals it calls on, since those decide the company
// it keeps, so a body of them reads as one thing. Its line of descent only tints it.
fn tint(p: P, i: u32, motion: bool) -> vec3f {
  // Or coloured by movement: which way it goes as the hue and how fast as the brightness, so that a body on
  // its way shows as one colour and whatever rests goes dark.
  if (motion) {
    return hsv(atan2(p.vel.y, p.vel.x) / 6.2831853 + 0.5, 1.0, clamp(length(p.vel) / 0.3, 0.06, 1.0));
  }
  let val = 0.65 + 0.35 * clamp(p.energy * 2.0, 0.0, 1.0);
  var call = vec2f(0.0);
  var loud = 1e-3;
  for (var q = 0u; q < SIG; q++) {
    let vol = gn[i].s[q >> 2u][q & 3u];
    let a = f32(q) * 6.2831853 / f32(SIG);
    call += vol * vec2f(cos(a), sin(a));
    loud += vol;
  }
  let col = hsv(atan2(call.y, call.x) / 6.2831853 + 0.5 + 0.05 * (p.hue - 0.5), clamp(0.35 + length(call) / loud, 0.35, 1.0), val);
  // a bite that lands shows: the biter flashes white for the step
  if ((p.flags & 4u) != 0u) { return mix(col, vec3f(1.0), 0.6); }
  return col;
}
