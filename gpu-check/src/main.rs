//! Decodes BC1 to BC7 blocks on every GPU wgpu finds, and holds each value
//! the GPU gives to pnblock's decoders.
//!
//! - **BC1 to BC5:** every endpoint pair of every channel width, with every
//!   code, decoded under each [`Profile`]. The report says which profiles
//!   give the GPU's values exactly, and how near the others come.
//! - **BC7:** random blocks of every mode, and of the reserved one, whose
//!   alpha is all the profiles differ on, likewise.
//! - **BC6H:** random blocks of every mode, held to the decoder's exact
//!   values, which every profile shares.
//!
//! A compute shader reads each texel with `textureLoad` into 32-bit floats.
//! The GPU's floats are compared as 8-bit levels where pnblock gives RGBA8
//! (BC1 to BC3 and BC7), and bit for bit where it gives floats (BC4 and BC5
//! to `R32f` and `Rg32f`, BC6H to `Rgba32f`).
//!
//! The exit status is 0 where, on every adapter checked, one profile gives
//! every value the GPU gives, 1 where on some adapter no one profile does,
//! and 2 where the tool could not do what was asked.
//!
//! See README.md beside this file for how to run it and what to send back.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use pnblock::{Decoder, Format, PixelFormat, PixelsMut, Profile};

const USAGE: &str = "\
usage: pnblock-gpu-check [FILTER] [--dump FOLDER]

  FILTER         check only the adapters whose description holds this text
                 (any case), such as a vendor's name or a backend: vulkan,
                 dx12, metal, gl
  --dump FOLDER  also write each format's blocks and the GPU's floats there,
                 a folder for each adapter

The exit status is 0 where, on every adapter checked, one profile gives
every value the GPU gives, 1 where on some adapter no one profile does,
and 2 where the tool could not do what was asked: the arguments are
wrong, a folder could not be made, or no adapter was checked.
";

/// The commit the tool was built from, as `git describe --always --dirty`
/// gave it then (build.rs).
const COMMIT: &str = env!("GPU_CHECK_COMMIT");

/// Blocks a row of the textures the GPU decodes.
const ACROSS: usize = 256;

/// Blocks a texture at most: 1,024 texels square, 16 MiB of floats read
/// back.
const CHUNK: usize = 65_536;

/// Random blocks of BC6H and of BC7, each.
const RANDOM: usize = 131_072;

const SHADER: &str = r"
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<vec4<f32>>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(tex);
    if (id.x >= size.x || id.y >= size.y) {
        return;
    }
    out[id.y * size.x + id.x] = textureLoad(tex, id.xy, 0);
}
";

const PROFILES: [(&str, Profile); 5] = [
    ("Exact", Profile::Exact),
    ("Intel", Profile::Intel),
    ("Amd", Profile::Amd),
    ("Nvidia", Profile::Nvidia),
    ("Apple", Profile::Apple),
];

/// How a format's values are compared.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// The GPU's float times 255 against pnblock's 8-bit level.
    Unorm8,
    /// The GPU's float against pnblock's, bit for bit (any NaN equal to any).
    Float,
}

/// A set of blocks of one format, and how to hold the GPU to pnblock on it.
struct Case {
    name: &'static str,
    gpu: wgpu::TextureFormat,
    format: Format,
    pixels: PixelFormat,
    kind: Kind,
    /// The channels compared: all four but for BC4 and BC5.
    channels: usize,
    /// Whether the profiles can differ on it: all but BC6H.
    profiled: bool,
    blocks: Vec<u8>,
    /// pnblock's values under each profile in `PROFILES` (only `Exact` when
    /// not `profiled`): 8-bit levels or float bits, block by block, texel
    /// by texel in rows, channel by channel.
    ours: Vec<Vec<u32>>,
}

impl Case {
    fn new(
        name: &'static str,
        gpu: wgpu::TextureFormat,
        format: Format,
        pixels: PixelFormat,
        profiled: bool,
        blocks: Vec<u8>,
    ) -> Self {
        let kind = if pixels == PixelFormat::Rgba8 {
            Kind::Unorm8
        } else {
            Kind::Float
        };
        let mut case = Self {
            name,
            gpu,
            format,
            pixels,
            kind,
            channels: pixels.channels() as usize,
            profiled,
            blocks,
            ours: Vec::new(),
        };
        let profiles = if profiled {
            &PROFILES[..]
        } else {
            &PROFILES[..1]
        };
        case.ours = profiles.iter().map(|&(_, p)| case.decode(p)).collect();
        case
    }

    fn count(&self) -> usize {
        self.blocks.len() / self.format.block_bytes()
    }

    /// The blocks decoded by pnblock under `profile`, as `ours` holds them.
    fn decode(&self, profile: Profile) -> Vec<u32> {
        let size = self.format.block_bytes();
        let n = self.count();
        let rows = n.div_ceil(ACROSS);
        let mut blocks = self.blocks.clone();
        blocks.resize(rows * ACROSS * size, 0);
        let (width, height) = (ACROSS * 4, rows * 4);
        let pixel = self.pixels.bytes_per_pixel();
        let mut bytes = vec![0u8; width * height * pixel];
        let out = PixelsMut::new(
            &mut bytes,
            width as u32,
            height as u32,
            width * pixel,
            self.pixels,
        );
        Decoder::new()
            .with_profile(profile)
            .decode(self.format, &blocks, out)
            .expect("a pair pnblock decodes");
        let mut values = Vec::with_capacity(n * 16 * self.channels);
        for k in 0..n {
            for t in 0..16 {
                let x = (k % ACROSS) * 4 + t % 4;
                let y = (k / ACROSS) * 4 + t / 4;
                let at = (y * width + x) * pixel;
                for c in 0..self.channels {
                    values.push(match self.kind {
                        Kind::Unorm8 => u32::from(bytes[at + c]),
                        Kind::Float => {
                            let b = &bytes[at + 4 * c..at + 4 * c + 4];
                            u32::from_le_bytes(b.try_into().expect("four bytes"))
                        }
                    });
                }
            }
        }
        values
    }
}

// ------------------------------------------------------------------ blocks

fn pack565(r: u16, g: u16, b: u16) -> u16 {
    r << 11 | g << 5 | b
}

/// A colour block with the endpoints `c0` and `c1`, whose rows of texels
/// take codes 0, 1, 2 and 3.
fn color(c0: u16, c1: u16) -> [u8; 8] {
    let [a, b] = c0.to_le_bytes();
    let [c, d] = c1.to_le_bytes();
    [a, b, c, d, 0xE4, 0xE4, 0xE4, 0xE4]
}

/// Every pair of values of each channel width, in both orders, with every
/// code: the other channels held at 0 or their top, or at 1 to tell the
/// pair apart when its values are equal.
fn color_blocks() -> Vec<[u8; 8]> {
    let mut out = Vec::new();
    for a in 0..32 {
        for b in 0..32 {
            out.push(color(pack565(a, 63, 31), pack565(b, 0, 0)));
            out.push(color(pack565(a, 0, 0), pack565(b, 63, 31)));
            out.push(color(pack565(1, 0, a), pack565(0, 0, b)));
            out.push(color(pack565(0, 0, a), pack565(1, 0, b)));
        }
    }
    for a in 0..64 {
        for b in 0..64 {
            out.push(color(pack565(1, a, 0), pack565(0, b, 0)));
            out.push(color(pack565(0, a, 0), pack565(1, b, 0)));
        }
    }
    out
}

/// A channel block with the endpoints `e0` and `e1` whose texels take the
/// eight codes in turn, twice.
fn channel(e0: u8, e1: u8) -> [u8; 8] {
    let mut bits = 0u64;
    for t in 0..16u64 {
        bits |= (t % 8) << (3 * t);
    }
    let b = bits.to_le_bytes();
    [e0, e1, b[0], b[1], b[2], b[3], b[4], b[5]]
}

/// Every pair of endpoints, with every code; for two channels the second
/// takes the pair the other way round.
fn channel_blocks(two: bool) -> Vec<u8> {
    let mut blocks = Vec::new();
    for e0 in 0..=255u8 {
        for e1 in 0..=255u8 {
            blocks.extend_from_slice(&channel(e0, e1));
            if two {
                blocks.extend_from_slice(&channel(e1, e0));
            }
        }
    }
    blocks
}

/// `count` blocks of `size` random bytes, the same on every run.
fn random_blocks(count: usize, size: usize, mut state: u64) -> Vec<u8> {
    (0..count * size)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 24) as u8
        })
        .collect()
}

fn cases() -> Vec<Case> {
    use pnblock::{Format as P, PixelFormat as Px};
    use wgpu::TextureFormat as F;
    let colors = color_blocks();
    let bc1: Vec<u8> = colors.iter().flatten().copied().collect();
    // Every alpha nibble, over every colour.
    let mut bc2 = Vec::new();
    for c in &colors {
        bc2.extend_from_slice(&[0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE]);
        bc2.extend_from_slice(c);
    }
    // Every alpha pair and code over one colour block, then every colour
    // over opaque alpha.
    let mut bc3 = Vec::new();
    let fixed = color(pack565(0, 0, 0), pack565(31, 63, 31));
    for e0 in 0..=255u8 {
        for e1 in 0..=255u8 {
            bc3.extend_from_slice(&channel(e0, e1));
            bc3.extend_from_slice(&fixed);
        }
    }
    for c in &colors {
        bc3.extend_from_slice(&[255, 255, 0, 0, 0, 0, 0, 0]);
        bc3.extend_from_slice(c);
    }
    vec![
        Case::new("BC1", F::Bc1RgbaUnorm, P::Bc1Rgba, Px::Rgba8, true, bc1),
        Case::new("BC2", F::Bc2RgbaUnorm, P::Bc2, Px::Rgba8, true, bc2),
        Case::new("BC3", F::Bc3RgbaUnorm, P::Bc3, Px::Rgba8, true, bc3),
        Case::new(
            "BC4 UNORM",
            F::Bc4RUnorm,
            P::Bc4Unorm,
            Px::R32f,
            true,
            channel_blocks(false),
        ),
        Case::new(
            "BC4 SNORM",
            F::Bc4RSnorm,
            P::Bc4Snorm,
            Px::R32f,
            true,
            channel_blocks(false),
        ),
        Case::new(
            "BC5 UNORM",
            F::Bc5RgUnorm,
            P::Bc5Unorm,
            Px::Rg32f,
            true,
            channel_blocks(true),
        ),
        Case::new(
            "BC5 SNORM",
            F::Bc5RgSnorm,
            P::Bc5Snorm,
            Px::Rg32f,
            true,
            channel_blocks(true),
        ),
        Case::new(
            "BC6H UFLOAT",
            F::Bc6hRgbUfloat,
            P::Bc6hUfloat,
            Px::Rgba32f,
            false,
            random_blocks(RANDOM, 16, 0x9E37_79B9_7F4A_7C15),
        ),
        Case::new(
            "BC6H SFLOAT",
            F::Bc6hRgbFloat,
            P::Bc6hSfloat,
            Px::Rgba32f,
            false,
            random_blocks(RANDOM, 16, 0xD1B5_4A32_D192_ED03),
        ),
        Case::new(
            "BC7",
            F::Bc7RgbaUnorm,
            P::Bc7,
            Px::Rgba8,
            true,
            random_blocks(RANDOM, 16, 0x8CB9_2BA7_2F3D_8DD7),
        ),
    ]
}

// --------------------------------------------------------------------- GPU

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
}

impl Gpu {
    /// A device on `adapter`, or why there is none.
    fn new(adapter: &wgpu::Adapter) -> Result<Self, String> {
        if !adapter
            .features()
            .contains(wgpu::Features::TEXTURE_COMPRESSION_BC)
        {
            return Err("no BC textures".into());
        }
        let downlevel = adapter.get_downlevel_capabilities();
        if !downlevel
            .flags
            .contains(wgpu::DownlevelFlags::COMPUTE_SHADERS)
        {
            return Err("no compute shaders".into());
        }
        let limits = adapter.limits();
        let bytes = (CHUNK * 16 * 16) as u64;
        if limits.max_storage_buffer_binding_size < bytes
            || limits.max_buffer_size < bytes
            || (limits.max_texture_dimension_2d as usize) < ACROSS * 4
        {
            return Err("buffers or textures too small".into());
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: None,
            required_features: wgpu::Features::TEXTURE_COMPRESSION_BC,
            required_limits: limits,
            ..Default::default()
        }))
        .map_err(|e| e.to_string())?;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        Ok(Self {
            device,
            queue,
            pipeline,
        })
    }

    /// The case's blocks as the GPU decodes them: four floats a texel, block
    /// by block, texel by texel in rows.
    fn decode(&self, case: &Case) -> Vec<f32> {
        let size = case.format.block_bytes();
        let mut values = Vec::with_capacity(case.count() * 64);
        for chunk in case.blocks.chunks(CHUNK * size) {
            let n = chunk.len() / size;
            let texels = self.decode_chunk(case.gpu, size, chunk);
            let width = ACROSS * 4;
            for k in 0..n {
                for t in 0..16 {
                    let x = (k % ACROSS) * 4 + t % 4;
                    let y = (k / ACROSS) * 4 + t / 4;
                    values.extend_from_slice(&texels[y * width + x]);
                }
            }
        }
        values
    }

    /// At most `CHUNK` blocks, laid `ACROSS` to a row, decoded to a texel
    /// array in rows.
    fn decode_chunk(
        &self,
        format: wgpu::TextureFormat,
        size: usize,
        blocks: &[u8],
    ) -> Vec<[f32; 4]> {
        let n = blocks.len() / size;
        let rows = n.div_ceil(ACROSS);
        let mut data = blocks.to_vec();
        data.resize(rows * ACROSS * size, 0);
        let (width, height) = (ACROSS * 4, rows * 4);
        let extent = wgpu::Extent3d {
            width: width as u32,
            height: height as u32,
            depth_or_array_layers: 1,
        };
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some((ACROSS * size) as u32),
                rows_per_image: Some(rows as u32),
            },
            extent,
        );
        let bytes = (width * height * 16) as u64;
        let out = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: out.as_entire_binding(),
                },
            ],
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &group, &[]);
            // A chunk of an odd number of rows of blocks is four texels
            // short of a workgroup; the shader skips what lies outside.
            pass.dispatch_workgroups(width.div_ceil(8) as u32, height.div_ceil(8) as u32, 1);
        };
        encoder.copy_buffer_to_buffer(&out, 0, &staging, 0, bytes);
        self.queue.submit([encoder.finish()]);
        let slice = staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, |r| r.expect("the read-back maps"));
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .expect("the GPU finishes");
        let mapped = slice.get_mapped_range().expect("the read-back is mapped");
        mapped
            .as_chunks::<16>()
            .0
            .iter()
            .map(|c| {
                let f = |i: usize| {
                    f32::from_le_bytes([c[4 * i], c[4 * i + 1], c[4 * i + 2], c[4 * i + 3]])
                };
                [f(0), f(1), f(2), f(3)]
            })
            .collect()
    }
}

// ----------------------------------------------------------------- compare

/// How one profile's values stand against the GPU's on one case.
struct Tally {
    differ: usize,
    /// Of those, the floats that differ only in the sign of zero.
    zeros: usize,
    /// The largest difference: in 8-bit levels, or as a float.
    worst: f64,
    example: Option<String>,
}

fn compare(case: &Case, theirs: &[f32], ours: &[u32]) -> Tally {
    let size = case.format.block_bytes();
    let mut tally = Tally {
        differ: 0,
        zeros: 0,
        worst: 0.0,
        example: None,
    };
    for k in 0..case.count() {
        for t in 0..16 {
            for c in 0..case.channels {
                let gpu = theirs[(k * 16 + t) * 4 + c];
                let mine = ours[(k * 16 + t) * case.channels + c];
                let zero = case.kind == Kind::Float && gpu == 0.0 && f32::from_bits(mine) == 0.0;
                let (same, distance, shown) = match case.kind {
                    Kind::Unorm8 => {
                        let level = f64::from(gpu) * 255.0;
                        let distance = (level - f64::from(mine)).abs();
                        (distance < 0.001, distance, format!("{mine}"))
                    }
                    Kind::Float => {
                        let mine = f32::from_bits(mine);
                        let same =
                            gpu.to_bits() == mine.to_bits() || (gpu.is_nan() && mine.is_nan());
                        let distance = if same {
                            0.0
                        } else if gpu.is_finite() && mine.is_finite() {
                            f64::from(gpu) - f64::from(mine)
                        } else {
                            f64::INFINITY
                        };
                        (
                            same,
                            distance.abs(),
                            format!("{mine:e} ({:#010x})", mine.to_bits()),
                        )
                    }
                };
                if same {
                    continue;
                }
                tally.differ += 1;
                tally.zeros += usize::from(zero);
                tally.worst = tally.worst.max(distance);
                if tally.example.is_none() {
                    let block = &case.blocks[k * size..(k + 1) * size];
                    tally.example = Some(format!(
                        "block {block:02x?}, texel {t}, channel {c}: GPU {gpu:e} ({:#010x}), pnblock {shown}",
                        gpu.to_bits()
                    ));
                }
            }
        }
    }
    tally
}

/// Values the GPU gave off the 8-bit grid, which no profile can match.
fn off_grid(case: &Case, theirs: &[f32]) -> usize {
    if case.kind != Kind::Unorm8 {
        return 0;
    }
    (0..case.count() * 16)
        .flat_map(|i| theirs[i * 4..i * 4 + case.channels].iter())
        .filter(|&&f| {
            let level = f64::from(f) * 255.0;
            (level - level.round()).abs() >= 0.001
        })
        .count()
}

/// How many values differ, and by how much.
fn describe(case: &Case, tally: &Tally) -> String {
    let worst = match case.kind {
        Kind::Unorm8 => format!("{:.3} levels", tally.worst),
        Kind::Float => format!("{:e}", tally.worst),
    };
    match tally.zeros {
        0 => format!("{} differ (worst {worst})", tally.differ),
        z if z == tally.differ => format!("{z} differ, only in the sign of zero"),
        z => format!(
            "{} differ ({z} only in the sign of zero; worst {worst})",
            tally.differ
        ),
    }
}

/// The report on one adapter, and whether one profile gives every value
/// it gives.
fn check(gpu: &Gpu, cases: &[Case], dump: Option<&Path>) -> (String, bool) {
    let mut report = String::new();
    let mut matched: Vec<Vec<&str>> = Vec::new();
    // The formats every profile decodes alike whose values differ.
    let mut unequal: Vec<&str> = Vec::new();
    for case in cases {
        let theirs = gpu.decode(case);
        if let Some(folder) = dump {
            let slug = slug(case.name);
            let floats: Vec<u8> = theirs.iter().flat_map(|f| f.to_le_bytes()).collect();
            let written = std::fs::write(folder.join(format!("{slug}.blocks")), &case.blocks)
                .and_then(|()| std::fs::write(folder.join(format!("{slug}.f32")), floats));
            if let Err(e) = written {
                let _ = writeln!(report, "  (could not write {slug}'s dump: {e})");
            }
        }
        let values = case.count() * 16 * case.channels;
        let profiles = if case.profiled {
            &PROFILES[..]
        } else {
            &PROFILES[..1]
        };
        let tallies: Vec<Tally> = case
            .ours
            .iter()
            .map(|ours| compare(case, &theirs, ours))
            .collect();
        let equal: Vec<&str> = profiles
            .iter()
            .zip(&tallies)
            .filter(|(_, t)| t.differ == 0)
            .map(|(&(name, _), _)| name)
            .collect();
        let _ = write!(report, "  {:12} {values:>9} values: ", case.name);
        if !case.profiled {
            if equal.is_empty() {
                unequal.push(case.name);
                let t = &tallies[0];
                let _ = writeln!(report, "{}", describe(case, t));
                if let Some(example) = &t.example {
                    let _ = writeln!(report, "      e.g. {example}");
                }
            } else {
                let _ = writeln!(report, "equal (every profile decodes it alike)");
            }
            continue;
        }
        if equal.is_empty() {
            let _ = write!(report, "no profile equal");
        } else {
            let _ = write!(report, "equal to {}", equal.join(", "));
        }
        for (&(name, _), t) in profiles.iter().zip(&tallies) {
            if t.differ > 0 {
                let _ = write!(report, "; {name} {}", describe(case, t));
            }
        }
        let _ = writeln!(report);
        let grid = off_grid(case, &theirs);
        if grid > 0 {
            let _ = writeln!(report, "      {grid} values lie off the 8-bit grid");
        }
        if equal.is_empty() {
            let (name, t) = profiles
                .iter()
                .map(|&(name, _)| name)
                .zip(&tallies)
                .min_by_key(|(_, t)| t.differ)
                .expect("five profiles");
            if let Some(example) = &t.example {
                let _ = writeln!(report, "      nearest {name}, e.g. {example}");
            }
        }
        matched.push(equal);
    }
    let all: Vec<&str> = PROFILES
        .iter()
        .map(|&(name, _)| name)
        .filter(|name| matched.iter().all(|m| m.contains(name)))
        .collect();
    let profiled = if all.is_empty() {
        "No profile gives every BC1 to BC5 and BC7 value this GPU gives".to_owned()
    } else {
        format!(
            "Every BC1 to BC5 and BC7 value equals profile {}",
            all.join(", ")
        )
    };
    let unprofiled = if unequal.is_empty() {
        "every BC6H value equals pnblock's".to_owned()
    } else {
        format!("{} differ from pnblock", unequal.join(", "))
    };
    let _ = writeln!(report, "  {profiled}; {unprofiled}.");
    (report, !all.is_empty() && unequal.is_empty())
}

fn slug(text: &str) -> String {
    let mut out = String::new();
    for c in text.chars() {
        if c.is_ascii_alphanumeric() {
            out.push(c.to_ascii_lowercase());
        } else if !out.ends_with('-') {
            out.push('-');
        }
    }
    out.trim_matches('-').to_owned()
}

fn main() {
    let mut filter: Option<String> = None;
    let mut dump: Option<PathBuf> = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print!("{USAGE}");
                return;
            }
            "--dump" => {
                let Some(folder) = args.next() else {
                    eprint!("--dump needs a folder\n{USAGE}");
                    std::process::exit(2);
                };
                dump = Some(PathBuf::from(folder));
            }
            _ if filter.is_none() && !arg.starts_with('-') => filter = Some(arg.to_lowercase()),
            _ => {
                eprint!("{USAGE}");
                std::process::exit(2);
            }
        }
    }

    println!(
        "pnblock-gpu-check at {COMMIT}, on {} {}",
        std::env::consts::OS,
        std::env::consts::ARCH,
    );
    let cases = cases();
    let backends = wgpu::Backends::all();
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapters = pollster::block_on(instance.enumerate_adapters(backends));
    let (mut checked, mut differ) = (0, 0);
    for adapter in adapters {
        let info = adapter.get_info();
        let label = format!(
            "{} | {:?} | {:?} | vendor {:#06x}, device {:#06x} | driver {} {}",
            info.name,
            info.backend,
            info.device_type,
            info.vendor,
            info.device,
            info.driver,
            info.driver_info
        );
        if let Some(filter) = &filter
            && !label.to_lowercase().contains(filter)
        {
            continue;
        }
        let gpu = match Gpu::new(&adapter) {
            Ok(gpu) => gpu,
            Err(why) => {
                println!("\n== {label}\n  skipped: {why}");
                continue;
            }
        };
        let folder = dump
            .as_ref()
            .map(|d| d.join(slug(&format!("{} {:?}", info.name, info.backend))));
        if let Some(folder) = &folder
            && let Err(e) = std::fs::create_dir_all(folder)
        {
            eprintln!("could not make {}: {e}", folder.display());
            std::process::exit(2);
        }
        let (report, equal) = check(&gpu, &cases, folder.as_deref());
        println!("\n== {label}\n{report}");
        checked += 1;
        differ += usize::from(!equal);
    }
    if checked == 0 {
        println!("\nNo adapter was checked.");
        std::process::exit(2);
    }
    if differ > 0 {
        println!("On {differ} of {checked} adapters, no one profile gives every value.");
        std::process::exit(1);
    }
}
