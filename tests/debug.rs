//! What the crate's types print with `{:?}`: short enough to read, and
//! naming what they hold, however large the image.

#[cfg(feature = "unstable-rdo")]
use pnblock::bc7::Rdo;
use pnblock::bc7::{Choice, Encoder, Scratch, Settings};
use pnblock::{Effort, Level, Metric, PixelFormat, Pixels, PixelsMut};

/// The most characters any of these prints: a few hundred, where the
/// bytes of an image of 256 by 256 would run to hundreds of thousands.
const SHORT: usize = 400;

#[test]
fn pixels_print_their_size_and_not_their_bytes() {
    let data = vec![7u8; 256 * 256 * 4];
    let images = [
        (
            Pixels::rgba8(&data, 256, 256, 1024),
            "Pixels { width: 256, height: 256, stride: 1024, format: Rgba8, flipped: false, len: 262144 }",
        ),
        (
            Pixels::bgra8(&data, 256, 256, 1024),
            "Pixels { width: 256, height: 256, stride: 1024, format: Bgra8, flipped: false, len: 262144 }",
        ),
        (
            Pixels::rgb8(&data[..256 * 256 * 3], 256, 256, 768),
            "Pixels { width: 256, height: 256, stride: 768, format: Rgb8, flipped: false, len: 196608 }",
        ),
    ];
    for (pixels, expected) in images {
        let printed = format!("{pixels:?}");
        assert_eq!(printed, expected);
        assert!(printed.len() <= SHORT);
    }
}

#[test]
fn a_buffer_to_decode_into_prints_its_size_and_not_its_bytes() {
    let mut data = vec![7u8; 256 * 256 * 16];
    let pixels = PixelsMut::new(&mut data, 256, 256, 4096, PixelFormat::Rgba32f);
    let printed = format!("{pixels:?}");
    assert_eq!(
        printed,
        "PixelsMut { width: 256, height: 256, stride: 4096, format: Rgba32f, flipped: false, len: 1048576 }"
    );
    let pixels = PixelsMut::new(&mut data[..256 * 256], 256, 256, 256, PixelFormat::R8);
    let printed = format!("{pixels:?}");
    assert_eq!(
        printed,
        "PixelsMut { width: 256, height: 256, stride: 256, format: R8, flipped: false, len: 65536 }"
    );
}

#[test]
fn an_encoder_prints_its_settings_and_its_level() {
    let efforts = [
        Effort::Fastest,
        Effort::Faster,
        Effort::Fast,
        Effort::Default,
        Effort::Reference,
    ];
    for effort in efforts {
        // Every setting set, for the longest each effort prints.
        let all = Settings::new(effort)
            .with_metric(Metric::Weights([u16::MAX; 4]))
            .with_threshold(u8::MAX)
            .with_escalation(Effort::Reference)
            .with_clear_color_ignored(true)
            .with_alpha_counts(true)
            .with_exact_extremes(true);
        #[cfg(feature = "unstable-rdo")]
        let all = all.with_rdo(Rdo::NormalMap);
        for settings in [Settings::new(effort), all] {
            let mut encoders = vec![Encoder::new(settings)];
            encoders.extend(Level::available().filter_map(|level| Encoder::at(settings, level)));
            for encoder in encoders {
                let printed = format!("{encoder:?}");
                let expected = format!(
                    "Encoder {{ settings: {:?}, level: {:?}, .. }}",
                    encoder.settings(),
                    encoder.level()
                );
                assert_eq!(printed, expected);
                let length = printed.len();
                assert!(length <= SHORT, "{length} characters: {printed}");
            }
        }
    }
}

#[test]
fn a_report_prints_its_counts_by_name() {
    // Two clear pixels, one in between, and 13 opaque.
    let mut data = [255u8; 4 * 4 * 4];
    data[3] = 0;
    data[7] = 0;
    data[11] = 128;
    let settings = Settings::new(Effort::Fastest)
        .with_threshold(255)
        .with_alpha_counts(true);
    let mut block = [0u8; 16];
    let report = Encoder::new(settings)
        .encode(Pixels::rgba8(&data, 4, 4, 16), &mut block)
        .expect("a block");
    let alpha = report.alpha().expect("counted");
    assert_eq!(
        format!("{alpha:?}"),
        "AlphaCounts { clear: 2, opaque: 13, partial: 1 }"
    );
    let printed = format!("{report:?}");
    assert!(
        printed.contains(
            ", over: Some(0), alpha: Some(AlphaCounts { clear: 2, opaque: 13, partial: 1 }) }"
        ),
        "{printed}"
    );
    assert!(printed.len() <= SHORT, "{printed}");
}

#[test]
fn a_job_prints_its_encoder_its_pixels_and_the_lengths_it_holds() {
    const NEW: Scratch = Scratch::new();
    let mut scratch = Box::new(NEW);
    let data = vec![7u8; 256 * 256 * 4];
    let pixels = Pixels::rgba8(&data, 256, 256, 1024);
    let settings = Settings::new(Effort::Fast);
    #[cfg(feature = "unstable-rdo")]
    let settings = settings.with_rdo(Rdo::Standard);
    let encoder = Encoder::new(settings);
    let mut blocks = vec![0u8; 64 * 64 * 16];
    let job = encoder.job(pixels, &mut blocks);
    let printed = format!("{job:?}");
    let expected = format!(
        "Job {{ encoder: {encoder:?}, pixels: {pixels:?}, blocks_len: 65536, scratch: false, \
         below_len: None, choices_len: None }}"
    );
    assert_eq!(printed, expected);
    let row = [0u8; 64 * 16];
    let told = vec![Choice::all().next().expect("a choice"); 64 * 64];
    let job = encoder
        .job(pixels, &mut blocks)
        .scratch(&mut scratch)
        .below(&row)
        .choices(&told);
    let printed = format!("{job:?}");
    let expected = format!(
        "Job {{ encoder: {encoder:?}, pixels: {pixels:?}, blocks_len: 65536, scratch: true, \
         below_len: Some(1024), choices_len: Some(4096) }}"
    );
    assert_eq!(printed, expected);
    // An encoder and pixels, each short, and a few lengths.
    let length = printed.len();
    assert!(length <= 2 * SHORT, "{length} characters: {printed}");
}
