//! Writing frames to disk.

use std::{fs::File, io::BufWriter, path::Path};

use misstep::{Result, ResultExt as _};

/// Writes tightly packed RGBA8 pixels as a PNG.
pub fn write_png(path: &Path, size: [u32; 2], rgba: &[u8]) -> Result<()> {
  let file = File::create(path)
    .with_context(|| format!("creating {}", path.display()))?;
  let mut encoder = png::Encoder::new(BufWriter::new(file), size[0], size[1]);
  encoder.set_color(png::ColorType::Rgba);
  encoder.set_depth(png::BitDepth::Eight);
  encoder
    .write_header()
    .and_then(|mut writer| writer.write_image_data(rgba))
    .with_context(|| format!("writing {}", path.display()))?;
  println!("wrote {}", path.display());
  Ok(())
}
