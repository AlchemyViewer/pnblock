//! A diagnostic for PNBLK-185, on a branch of its own and never merged: the
//! peak stack of each encode `lean_encodes_fit_a_main_threads_stack` makes,
//! per level and job, by the padding-frame method. A stack overflow aborts the process,
//! so each trial is this test binary run again on `child`.
//!
//! `measure` (ignored) runs the trials: per level and job, the most
//! padding frames the job finishes below on a fixed thread, against the
//! most a call that does nothing finishes below; the difference, in
//! frames, times a frame's bytes is the job's own peak. It also finds how
//! much a thread of 512 KB and 1 MB leaves usable here.
//!
//! Environment: PROBE_JOBS (comma-separated job indices, all by default),
//! PROBE_LEVELS (indices into `every_level`, all by default).

use std::format;
use std::hint::black_box;
use std::process::{Command, Stdio};
use std::string::{String, ToString};
use std::vec;
use std::vec::Vec;
use std::{eprintln, println};

use crate::bc7::encode::weigh::Weigh;
use crate::bc7::encode::{Effort, Encoder, Settings};
use crate::pixels::Pixels;

const PAD: usize = 1024;
const FIXED: usize = 4 << 20;
const JOBS: [&str; 7] = [
    "Fastest", "Faster", "Fast", "Default", "escalate", "visible", "none",
];

#[inline(never)]
fn pad_then(frames: usize, f: &mut dyn FnMut()) {
    let mut buf = [0u8; PAD];
    black_box(&mut buf);
    if frames == 0 {
        f();
    } else {
        pad_then(frames - 1, f);
    }
    black_box(&buf);
}

fn image() -> (Vec<u8>, usize, usize) {
    let (width, height) = (70, 37);
    let mut state = 5u64;
    let rgba: Vec<u8> = (0..4 * width * height)
        .map(|at| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let alpha = at % 4 == 3 && at / (4 * width) < height / 2;
            if alpha { 255 } else { (state >> 56) as u8 }
        })
        .collect();
    (rgba, width, height)
}

fn run(level: fearless_simd::Level, job: usize, rgba: &[u8], width: usize, height: usize) {
    let pixels = Pixels::rgba8(rgba, width as u32, height as u32, 4 * width);
    let mut blocks = vec![0u8; 16 * width.div_ceil(4) * height.div_ceil(4)];
    let settings = match job {
        0 => Settings::new(Effort::Fastest),
        1 => Settings::new(Effort::Faster),
        2 => Settings::new(Effort::Fast),
        3 => Settings::new(Effort::Default),
        4 => Settings::new(Effort::Fastest)
            .with_threshold(0)
            .with_escalation(Effort::Default),
        5 => {
            let (chunks, _) = blocks.as_chunks_mut::<16>();
            black_box(
                crate::bc7::encode::analytic::predict::encode_listed_visible(
                    level,
                    &pixels,
                    chunks,
                    width.div_ceil(4),
                    &Weigh::of(crate::Metric::Uniform, Effort::Default),
                    crate::bc7::encode::visible::Visible::Root,
                    false,
                ),
            );
            return;
        }
        _ => {
            black_box(&mut blocks);
            return;
        }
    };
    let encoder = Encoder {
        level: Some(level),
        ..Encoder::new(settings)
    };
    black_box(
        encoder
            .encode(pixels, &mut blocks)
            .expect("sizes that agree"),
    );
}

fn var(name: &str) -> Option<usize> {
    std::env::var(name).ok().and_then(|v| v.parse().ok())
}

#[test]
#[ignore = "a probe, run by measure"]
fn child() {
    let level_at = var("PROBE_LEVEL").expect("PROBE_LEVEL");
    let job = var("PROBE_JOB").expect("PROBE_JOB");
    let frames = var("PROBE_FRAMES").expect("PROBE_FRAMES");
    let stack = var("PROBE_STACK").expect("PROBE_STACK");
    let level = crate::decode::every_level()
        .nth(level_at)
        .expect("a level");
    let (rgba, width, height) = image();
    std::thread::Builder::new()
        .stack_size(stack)
        .spawn(move || {
            pad_then(frames, &mut || run(level, job, &rgba, width, height));
        })
        .expect("a thread")
        .join()
        .expect("the job ran");
}

struct Parent {
    exe: std::path::PathBuf,
    trials: usize,
}

impl Parent {
    fn fits(&mut self, level: usize, job: usize, stack: usize, frames: usize) -> bool {
        let out = Command::new(&self.exe)
            .args([
                "--exact",
                "bc7::encode::stack_probe::child",
                "--ignored",
                "--test-threads",
                "1",
                "-q",
            ])
            .env("PROBE_LEVEL", level.to_string())
            .env("PROBE_JOB", job.to_string())
            .env("PROBE_FRAMES", frames.to_string())
            .env("PROBE_STACK", stack.to_string())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .output()
            .expect("a child");
        self.trials += 1;
        if out.status.success() {
            return true;
        }
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(
            err.contains("overflowed its stack"),
            "the job failed otherwise: level {level} job {job} frames {frames}: {err}"
        );
        false
    }

    /// The most padding frames `job` finishes below on a thread of `stack`.
    fn most_frames(&mut self, level: usize, job: usize, stack: usize) -> usize {
        let (mut lo, mut hi) = (0, stack / PAD + 1);
        assert!(self.fits(level, job, stack, lo), "no padding fits");
        while hi - lo > 1 {
            let mid = usize::midpoint(lo, hi);
            if self.fits(level, job, stack, mid) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo
    }
}

fn frame_bytes() -> usize {
    let at = |frames: usize| {
        let mut bottom = 0usize;
        pad_then(frames, &mut || {
            let local = 0u8;
            bottom = core::ptr::from_ref(black_box(&local)) as usize;
        });
        bottom
    };
    (at(0) - at(100)) / 100
}

#[test]
#[ignore = "a probe"]
fn measure() {
    let names: Vec<String> = crate::decode::every_level()
        .map(|l| format!("{l:?}"))
        .collect();
    let list = |name: &str, len: usize| -> Vec<usize> {
        match std::env::var(name) {
            Ok(v) if !v.is_empty() => v.split(',').map(|s| s.parse().expect("an index")).collect(),
            _ => (0..len).collect(),
        }
    };
    let levels = list("PROBE_LEVELS", names.len());
    let jobs = list("PROBE_JOBS", JOBS.len() - 1);
    let mut parent = Parent {
        exe: std::env::current_exe().expect("the test binary"),
        trials: 0,
    };
    let frame = frame_bytes();
    println!(
        "frame {frame} B, debug_assertions {}, levels {names:?}",
        cfg!(debug_assertions)
    );
    // How much a thread of 512 KB and 1 MB leaves for the job: the most
    // frames a call that does nothing finishes below.
    let none = JOBS.len() - 1;
    let base = parent.most_frames(0, none, FIXED);
    let half = parent.most_frames(0, none, 512 << 10);
    let whole = parent.most_frames(0, none, 1 << 20);
    println!(
        "usable: 512 KB thread {} KB, 1 MB thread {} KB (frames {half}, {whole}, of {base} at {} KB)",
        half * frame / 1024,
        whole * frame / 1024,
        FIXED >> 10
    );
    for &level in &levels {
        for &job in &jobs {
            let frames = parent.most_frames(level, job, FIXED);
            let own = (base - frames) * frame;
            let usable = if names[level].contains("Fallback") {
                whole
            } else {
                half
            } * frame;
            let line = format!(
                "row {} {} own {} KB margin {} KB",
                names[level],
                JOBS[job],
                own / 1024,
                (usable as isize - own as isize) / 1024
            );
            println!("{line}");
            eprintln!("{line}");
        }
    }
    println!("{} trials", parent.trials);
}
