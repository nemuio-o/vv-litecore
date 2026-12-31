//! Discord などの読み上げ Bot 向け 低 TTFA ストリーミング音声合成サンプル（P7 + P8 + P9 既定）。
//!
//! - 24kHz / 16-bit signed LE / mono PCM をチャンク単位で逐次出力（`--pcm-stdout`）または WAV 保存（`--out`）。
//! - `--stdin` を使うとモデルを 1 回だけロードした常駐プロセスとして動作し、
//!   1 行入力ごとに最速 TTFA（`len20` で約 37〜42 ms）で WAV を順次生成できます。
//!
//! ビルド例（Windows / Linux / macOS 共通）:
//!   cargo build -p voicevox_core --features load-onnxruntime --release --example bot_stream

use std::{
    collections::{HashMap, VecDeque},
    fs::File,
    io::{self, BufRead as _, BufWriter, Write as _},
    path::PathBuf,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Instant,
};

use anyhow::Context as _;
use camino::Utf8PathBuf;
use clap::Parser;
use serde::Deserialize;
use typed_floats::{NonNaNFinite, PositiveFinite};
use voicevox_core::{
    AccelerationMode, AudioQuery, StyleId,
    blocking::{Onnxruntime, OpenJtalk, Synthesizer, VoiceModelFile},
};

#[derive(Parser, Debug)]
#[command(about = "VOICEVOX CORE 低 TTFA ストリーミング合成（Discord 読み上げ Bot 向け）")]
struct Args {
    /// 合成するテキスト（--stdin 指定時は不要）
    #[arg(long)]
    text: Option<String>,

    /// 出力 WAV ファイルパス（--pcm-stdout / --stdin と排他）
    #[arg(long)]
    out: Option<PathBuf>,

    /// 24kHz / 16-bit LE / mono 生 PCM をチャンク到着ごとに stdout へ即時書き出し
    #[arg(long, default_value_t = false)]
    pcm_stdout: bool,

    /// 常駐モード: stdin から 1 行ずつ受け取り、指定フォルダへ 0001.wav, 0002.wav ... を生成
    #[arg(long)]
    stdin_dir: Option<PathBuf>,

    /// 常駐ストリーミングモード: stdin 1 行 = 1 発話、stdout へ長さプレフィックス付き PCM
    #[arg(long, default_value_t = false)]
    serve_stdio: bool,

    /// 常駐並列多重ストリーミングモード: 複数発話を同時並列合成し、[id][len][PCM] で返す（直列 --serve-stdio は不変）
    #[arg(long, default_value_t = false)]
    serve_mux: bool,

    /// 並列ワーカー数（--serve-mux / --stdin-dir 用; 0 = VV_WORKERS または自動）
    #[arg(long, default_value_t = 0)]
    workers: usize,

    /// --serve-mux の GPU ワーカー数（0 = VV_GPU_WORKERS または GPU 利用可能時に 1、上限 4）
    #[arg(long, default_value_t = 0)]
    gpu_workers: usize,

    /// --serve-mux のキュー上限件数（バックプレッシャー制御; 未指定時は VV_MAX_QUEUE または 64）
    #[arg(long, default_value_t = 0)]
    max_queue: usize,

    /// --serve-mux の短文優先（SJF）スケジューリングを無効化（FIFO 順）
    #[arg(long, default_value_t = false)]
    no_sjf: bool,

    /// スタイル ID（既定: 3 = ずんだもん ノーマル）
    #[arg(long, default_value_t = 3)]
    style_id: u32,

    /// ONNX Runtime 共有ライブラリパス（未指定時は VV_ORT_LIB または OS 既定パスから自動検出）
    #[arg(long)]
    onnxruntime: Option<PathBuf>,

    /// Open JTalk 辞書ディレクトリ（未指定時は VV_DICT_DIR または dl/open_jtalk_dic_v3 -> v2 -> 1.11）
    #[arg(long)]
    dict_dir: Option<Utf8PathBuf>,

    /// VVM モデルファイルパス（複数回指定可; 未指定時は VV_VVM_PATH（カンマ区切り可）または dl/.../0.vvm）
    #[arg(long)]
    vvm: Vec<PathBuf>,

    /// 推論デバイス（auto / cpu / gpu / dual; 未指定時は VV_DEVICE または cpu）
    #[arg(long)]
    device: Option<String>,

    /// GPU デバイス ID（未指定時は VV_GPU_DEVICE_ID または 0）
    #[arg(long)]
    gpu_device_id: Option<i32>,

    /// GPU バックエンド（auto / cuda / dml; 未指定時は VV_GPU_BACKEND または auto）
    #[arg(long)]
    gpu_backend: Option<String>,

    /// 環境最適化プロファイル（auto / low-ram / balanced / max-speed / hybrid / gpu / dual; 未指定時は VV_PROFILE）
    #[arg(long)]
    profile: Option<String>,

    /// 利用可能な推論デバイス（CPU / CUDA / DirectML）を JSON 出力して終了
    #[arg(long, default_value_t = false)]
    list_devices: bool,

    /// 出力サンプリングレート（未指定時は VV_SAMPLE_RATE または 24000; 48000 で高品質 2x FIR アップサンプリング）
    #[arg(long)]
    sample_rate: Option<u32>,

    /// CPU スレッド数（0 = VV_THREADS または論理コア数から自動最適化）
    #[arg(long, default_value_t = 0)]
    threads: u16,
}

#[derive(Debug, Default, Deserialize)]
struct ServeRequest {
    #[serde(default)]
    id: Option<u32>,
    text: String,
    #[serde(default)]
    style_id: Option<u32>,
    #[serde(default)]
    speed: Option<f32>,
    #[serde(default)]
    pitch: Option<f32>,
    #[serde(default)]
    intonation: Option<f32>,
    #[serde(default)]
    volume: Option<f32>,
    #[serde(default)]
    device: Option<String>,
    #[serde(default)]
    priority: i32,
}

#[derive(Debug, Deserialize)]
struct CancelRequest {
    cancel: u32,
}

#[derive(Debug)]
struct Cancelled;

impl std::fmt::Display for Cancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("cancelled")
    }
}

impl std::error::Error for Cancelled {}

struct MuxJob {
    id: u32,
    text: String,
    style_id: StyleId,
    prosody: Option<ProsodyOverride>,
    device_affinity: Option<String>,
    priority: i32,
}

struct MuxQueue {
    items: VecDeque<MuxJob>,
    closed: bool,
}

fn partition_worker_threads(total_threads: u16, cpu_workers: usize) -> u16 {
    (total_threads as usize / cpu_workers.max(1)).max(1) as u16
}

fn resolve_requested_workers(cli: usize, mux: bool, want_dual: bool) -> usize {
    let raw = if cli > 0 {
        cli
    } else if let Ok(v) = std::env::var("VV_WORKERS")
        && let Ok(n) = v.trim().parse::<usize>()
        && n > 0
    {
        n
    } else if mux || want_dual {
        2
    } else {
        1
    };
    raw.clamp(1, 8)
}

fn resolve_gpu_workers(cli: usize, total_workers: usize, primary_is_gpu: bool) -> usize {
    if !primary_is_gpu {
        return 0;
    }
    let raw = if cli > 0 {
        cli
    } else if let Ok(v) = std::env::var("VV_GPU_WORKERS")
        && let Ok(n) = v.trim().parse::<usize>()
        && n > 0
    {
        n
    } else {
        1
    };
    raw.clamp(1, 4).min(total_workers.max(1))
}

fn resolve_max_queue(cli: usize) -> usize {
    let raw = if cli > 0 {
        cli
    } else if let Ok(v) = std::env::var("VV_MAX_QUEUE")
        && let Ok(n) = v.trim().parse::<usize>()
        && n > 0
    {
        n
    } else {
        64
    };
    raw.max(1)
}

fn job_eligible_for_worker(
    job: &MuxJob,
    is_gpu_worker: bool,
    has_gpu_worker: bool,
    has_cpu_worker: bool,
) -> bool {
    match job
        .device_affinity
        .as_deref()
        .map(|s| s.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("gpu") => !has_gpu_worker || is_gpu_worker,
        Some("cpu") => !has_cpu_worker || !is_gpu_worker,
        _ => true,
    }
}

fn select_next_job(
    items: &mut VecDeque<MuxJob>,
    is_gpu_worker: bool,
    has_gpu_worker: bool,
    has_cpu_worker: bool,
    sjf: bool,
) -> Option<MuxJob> {
    let mut best_idx: Option<usize> = None;
    let mut best_prio: i32 = i32::MIN;
    let mut best_len: usize = usize::MAX;
    for (idx, job) in items.iter().enumerate() {
        if !job_eligible_for_worker(job, is_gpu_worker, has_gpu_worker, has_cpu_worker) {
            continue;
        }
        let len = if sjf { job.text.chars().count() } else { 0 };
        let better = best_idx.is_none()
            || job.priority > best_prio
            || (job.priority == best_prio && sjf && len < best_len);
        if better {
            best_idx = Some(idx);
            best_prio = job.priority;
            best_len = len;
        }
    }
    best_idx.and_then(|idx| items.remove(idx))
}

fn parse_cancel_line(line: &str) -> Option<u32> {
    let trimmed = line.trim();
    if !trimmed.starts_with('{') {
        return None;
    }
    serde_json::from_str::<CancelRequest>(trimmed)
        .ok()
        .map(|r| r.cancel)
}

fn remove_queued_job_by_id(items: &mut VecDeque<MuxJob>, cancel_id: u32) -> usize {
    let before = items.len();
    items.retain(|j| j.id != cancel_id);
    before - items.len()
}

fn parse_serve_line(line: &str, auto_id: u32, default_style_id: StyleId) -> Option<MuxJob> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.starts_with('{')
        && let Ok(req) = serde_json::from_str::<ServeRequest>(trimmed)
    {
        if req.text.trim().is_empty() {
            return None;
        }
        return Some(MuxJob {
            id: req.id.unwrap_or(auto_id),
            text: req.text,
            style_id: req.style_id.map(StyleId::new).unwrap_or(default_style_id),
            prosody: Some(ProsodyOverride {
                speed: req.speed,
                pitch: req.pitch,
                intonation: req.intonation,
                volume: req.volume,
            }),
            device_affinity: req.device,
            priority: req.priority,
        });
    }
    Some(MuxJob {
        id: auto_id,
        text: trimmed.to_string(),
        style_id: default_style_id,
        prosody: None,
        device_affinity: None,
        priority: 0,
    })
}

fn write_mux_frame_buffered(
    out: &Mutex<io::Stdout>,
    frame_buf: &mut Vec<u8>,
    id: u32,
    bytes: &[u8],
) -> anyhow::Result<()> {
    let len = u32::try_from(bytes.len())
        .map_err(|_| anyhow::anyhow!("PCM チャンクが大きすぎます: {}", bytes.len()))?;
    frame_buf.clear();
    frame_buf.reserve(8 + bytes.len());
    frame_buf.extend_from_slice(&id.to_le_bytes());
    frame_buf.extend_from_slice(&len.to_le_bytes());
    frame_buf.extend_from_slice(bytes);
    let stdout = out
        .lock()
        .map_err(|_| anyhow::anyhow!("stdout mutex poisoned"))?;
    let mut handle = stdout.lock();
    handle.write_all(frame_buf)?;
    handle.flush()?;
    Ok(())
}

struct ProsodyOverride {
    speed: Option<f32>,
    pitch: Option<f32>,
    intonation: Option<f32>,
    volume: Option<f32>,
}

fn apply_prosody(query: &mut AudioQuery, prosody: Option<&ProsodyOverride>) {
    let Some(p) = prosody else {
        return;
    };
    if let Some(v) = p.speed
        && let Ok(x) = PositiveFinite::<f32>::try_from(v)
    {
        query.speed_scale = x;
    }
    if let Some(v) = p.pitch
        && let Ok(x) = NonNaNFinite::<f32>::try_from(v)
    {
        query.pitch_scale = x;
    }
    if let Some(v) = p.intonation
        && let Ok(x) = NonNaNFinite::<f32>::try_from(v)
    {
        query.intonation_scale = x;
    }
    if let Some(v) = p.volume
        && let Ok(x) = PositiveFinite::<f32>::try_from(v)
    {
        query.volume_scale = x;
    }
}

/// 15-tap Blackman-windowed half-band FIR 2x upsampler (24 kHz -> 48 kHz).
/// チャンク境界を越えて履歴を保持するため、ストリーミング再生でもクリックが発生しない。
struct Upsampler2x {
    hist: [f32; 8],
}

impl Upsampler2x {
    const H0: f32 = 0.597_082_28;
    const H1: f32 = -0.117_649_55;
    const H2: f32 = 0.021_896_82;
    const H3: f32 = -0.001_329_55;

    fn new() -> Self {
        Self { hist: [0.0; 8] }
    }

    fn process_i16le(&mut self, pcm_in: &[u8], out: &mut Vec<u8>) {
        let n_in = pcm_in.len() / 2;
        if n_in == 0 {
            return;
        }
        out.clear();
        out.reserve(n_in * 4);
        for i in 0..n_in {
            let s = i16::from_le_bytes([pcm_in[i * 2], pcm_in[i * 2 + 1]]) as f32;
            self.hist.rotate_left(1);
            self.hist[7] = s;
            // 偶サンプル: 遅延 4 サンプル（hist[3]）に整列
            let even = self.hist[3].round().clamp(-32768.0, 32767.0) as i16;
            // 奇サンプル: 対称 8 タップ補間（sum*2 = 1.0）
            let odd_f = Self::H0 * (self.hist[3] + self.hist[4])
                + Self::H1 * (self.hist[2] + self.hist[5])
                + Self::H2 * (self.hist[1] + self.hist[6])
                + Self::H3 * (self.hist[0] + self.hist[7]);
            let odd = odd_f.round().clamp(-32768.0, 32767.0) as i16;
            out.extend_from_slice(&even.to_le_bytes());
            out.extend_from_slice(&odd.to_le_bytes());
        }
    }

    /// 発話末尾で履歴に残った 4 サンプル（0.16 ms）をゼロパディング入力で出力し、
    /// 24 kHz 入力に対して厳密に 2 倍のサンプル長にする。
    fn flush(&mut self, out: &mut Vec<u8>) {
        let zeros = [0u8; 8];
        self.process_i16le(&zeros, out);
    }
}

/// 長文で先頭発話を速めるための簡易 1 文目分割（P7 相当）。
/// 全体が 30 文字以上で句点（。！？!?・改行）があり、後ろにも本文が続く場合のみ分割する。
/// 30 文字未満の短文は 1 回でまとめて推論した方が TTFA / Total ともに速い。
fn split_first_sentence(text: &str) -> Vec<&str> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    if trimmed.chars().count() < 30 {
        return vec![trimmed];
    }
    const TERMINATORS: &[char] = &['。', '！', '？', '!', '?', '\n'];
    let mut byte_idx = None;
    for (i, ch) in trimmed.char_indices() {
        if TERMINATORS.contains(&ch) {
            let end = i + ch.len_utf8();
            if !trimmed[end..].trim().is_empty() {
                byte_idx = Some(end);
                break;
            }
        }
    }
    match byte_idx {
        Some(end) => vec![trimmed[..end].trim(), trimmed[end..].trim()],
        None => vec![trimmed],
    }
}

/// ストリーミング合成を実行し、各 PCM チャンク（24kHz or 48kHz / 16-bit LE / mono）を `on_pcm` へ渡す。
/// `synth_secondary`（CPU エンジン）が指定された 2 文構成のテキストでは、
/// 1 文目を `synth`（GPU）で即座にストリーミングしつつ、2 文目を CPU で同時並列にレンダリングする。
fn synthesize_streaming<F>(
    synth: &Synthesizer<OpenJtalk>,
    synth_secondary: Option<&Synthesizer<OpenJtalk>>,
    text: &str,
    style_id: StyleId,
    sample_rate: u32,
    prosody: Option<&ProsodyOverride>,
    allow_nested_prefetch: bool,
    cancel: Option<&AtomicBool>,
    mut on_pcm: F,
) -> anyhow::Result<(f64, f64, usize)>
where
    F: FnMut(&[u8]) -> anyhow::Result<()>,
{
    let is_cancelled = || cancel.is_some_and(|c| c.load(Ordering::Relaxed));
    if is_cancelled() {
        return Err(Cancelled.into());
    }
    let t0 = Instant::now();
    let mut first_chunk_ms: Option<f64> = None;
    let mut total_pcm_bytes = 0usize;
    let mut upsampler = if sample_rate == 48000 {
        Some(Upsampler2x::new())
    } else {
        None
    };
    let mut up_buf = Vec::new();

    let mut emit_pcm = |pcm: &[u8]| -> anyhow::Result<()> {
        if pcm.is_empty() {
            return Ok(());
        }
        if first_chunk_ms.is_none() {
            first_chunk_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
        }
        if let Some(up) = upsampler.as_mut() {
            up.process_i16le(pcm, &mut up_buf);
            on_pcm(&up_buf)?;
            total_pcm_bytes += up_buf.len();
        } else {
            on_pcm(pcm)?;
            total_pcm_bytes += pcm.len();
        }
        Ok(())
    };

    let parts = split_first_sentence(text);
    let part_count = parts.len();
    if part_count == 2 {
        // まず 1 文目のクエリを競合なしで先に作成し（TTFA クリティカルパス保護）、
        // 1 文目の波形合成・配信と並行して 2 文目のクエリを先読みする。
        let (p0, p1) = (parts[0], parts[1]);
        let mut q0 = synth.create_audio_query(p0, style_id)?;
        apply_prosody(&mut q0, prosody);
        if p0.chars().count() >= 20
            || q0.accent_phrases.iter().any(|ap| ap.pause_mora.is_some())
        {
            if let Ok(post) = PositiveFinite::<f32>::try_from(0.35) {
                q0.post_phoneme_length = post;
            }
        }
        if let Some(cpu_synth) = synth_secondary {
            // Dual CPU+GPU モード: 1 文目を GPU で即座に配信しつつ、2 文目を CPU で並列レンダリングする。
            let mut res0: anyhow::Result<()> = Ok(());
            let mut p1_res: Option<anyhow::Result<Vec<u8>>> = None;
            std::thread::scope(|scope| {
                let h1 = scope.spawn(|| -> anyhow::Result<Vec<u8>> {
                    let mut q1 = cpu_synth.create_audio_query(p1, style_id)?;
                    apply_prosody(&mut q1, prosody);
                    let stream = cpu_synth.unit_streaming_synthesis(&q1, style_id).perform()?;
                    let mut buf = Vec::new();
                    let mut is_first_of_part = true;
                    for chunk in stream {
                        let bytes = chunk?;
                        let pcm = if is_first_of_part && bytes.len() >= 44 && &bytes[..4] == b"RIFF"
                        {
                            &bytes[44..]
                        } else {
                            &bytes[..]
                        };
                        is_first_of_part = false;
                        buf.extend_from_slice(pcm);
                    }
                    Ok(buf)
                });
                res0 = (|| {
                    let stream = synth.unit_streaming_synthesis(&q0, style_id).perform()?;
                    let mut is_first_of_part = true;
                    for chunk in stream {
                        if is_cancelled() {
                            return Err(Cancelled.into());
                        }
                        let bytes = chunk?;
                        let pcm = if is_first_of_part && bytes.len() >= 44 && &bytes[..4] == b"RIFF"
                        {
                            &bytes[44..]
                        } else {
                            &bytes[..]
                        };
                        is_first_of_part = false;
                        emit_pcm(pcm)?;
                    }
                    Ok(())
                })();
                p1_res = Some(h1.join().expect("dual CPU worker panicked"));
            });
            res0?;
            if is_cancelled() {
                return Err(Cancelled.into());
            }
            let p1_pcm = p1_res.unwrap()?;
            emit_pcm(&p1_pcm)?;
        } else if allow_nested_prefetch {
            let mut res0: anyhow::Result<()> = Ok(());
            let mut q1_res = None;
            std::thread::scope(|scope| {
                let h1 = scope.spawn(|| synth.create_audio_query(p1, style_id));
                res0 = (|| {
                    let stream = synth.unit_streaming_synthesis(&q0, style_id).perform()?;
                    let mut is_first_of_part = true;
                    for chunk in stream {
                        if is_cancelled() {
                            return Err(Cancelled.into());
                        }
                        let bytes = chunk?;
                        let pcm = if is_first_of_part && bytes.len() >= 44 && &bytes[..4] == b"RIFF"
                        {
                            &bytes[44..]
                        } else {
                            &bytes[..]
                        };
                        is_first_of_part = false;
                        emit_pcm(pcm)?;
                    }
                    Ok(())
                })();
                q1_res = Some(h1.join().expect("prefetch thread panicked"));
            });
            res0?;
            if is_cancelled() {
                return Err(Cancelled.into());
            }
            let mut q1 = q1_res.unwrap()?;
            apply_prosody(&mut q1, prosody);
            let stream = synth.unit_streaming_synthesis(&q1, style_id).perform()?;
            let mut is_first_of_part = true;
            for chunk in stream {
                if is_cancelled() {
                    return Err(Cancelled.into());
                }
                let bytes = chunk?;
                let pcm = if is_first_of_part && bytes.len() >= 44 && &bytes[..4] == b"RIFF" {
                    &bytes[44..]
                } else {
                    &bytes[..]
                };
                is_first_of_part = false;
                emit_pcm(pcm)?;
            }
        } else {
            // マルチワーカー CPU プール内では入れ子先読みスレッドを作らず、コア競合を避ける。
            let stream = synth.unit_streaming_synthesis(&q0, style_id).perform()?;
            let mut is_first_of_part = true;
            for chunk in stream {
                if is_cancelled() {
                    return Err(Cancelled.into());
                }
                let bytes = chunk?;
                let pcm = if is_first_of_part && bytes.len() >= 44 && &bytes[..4] == b"RIFF" {
                    &bytes[44..]
                } else {
                    &bytes[..]
                };
                is_first_of_part = false;
                emit_pcm(pcm)?;
            }
            if is_cancelled() {
                return Err(Cancelled.into());
            }
            let mut q1 = synth.create_audio_query(p1, style_id)?;
            apply_prosody(&mut q1, prosody);
            let stream = synth.unit_streaming_synthesis(&q1, style_id).perform()?;
            let mut is_first_of_part = true;
            for chunk in stream {
                if is_cancelled() {
                    return Err(Cancelled.into());
                }
                let bytes = chunk?;
                let pcm = if is_first_of_part && bytes.len() >= 44 && &bytes[..4] == b"RIFF" {
                    &bytes[44..]
                } else {
                    &bytes[..]
                };
                is_first_of_part = false;
                emit_pcm(pcm)?;
            }
        }
    } else {
        for (part_idx, part) in parts.into_iter().enumerate() {
            if part.is_empty() {
                continue;
            }
            if is_cancelled() {
                return Err(Cancelled.into());
            }
            // P9（既定 mild: 無句読点長文の自然な間・イントネーション・音量補正）が自動適用される
            let mut query = synth.create_audio_query(part, style_id)?;
            apply_prosody(&mut query, prosody);
            if part_idx + 1 < part_count
                && (part.chars().count() >= 20
                    || query.accent_phrases.iter().any(|ap| ap.pause_mora.is_some()))
            {
                if let Ok(post) = PositiveFinite::<f32>::try_from(0.35) {
                    query.post_phoneme_length = post;
                }
            }
            // P8（先頭オンセット最適化・局所化）+ P6（8ms クロスフェード）が自動適用される
            let stream = synth.unit_streaming_synthesis(&query, style_id).perform()?;
            let mut is_first_of_part = true;
            for chunk in stream {
                if is_cancelled() {
                    return Err(Cancelled.into());
                }
                let bytes = chunk?;
                let pcm = if is_first_of_part && bytes.len() >= 44 && &bytes[..4] == b"RIFF" {
                    &bytes[44..]
                } else {
                    &bytes[..]
                };
                is_first_of_part = false;
                emit_pcm(pcm)?;
            }
        }
    }

    if let Some(up) = upsampler.as_mut() {
        up.flush(&mut up_buf);
        if !up_buf.is_empty() {
            on_pcm(&up_buf)?;
            total_pcm_bytes += up_buf.len();
        }
    }

    let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok((first_chunk_ms.unwrap_or(total_ms), total_ms, total_pcm_bytes))
}

fn write_wav(path: &PathBuf, pcm: &[u8], sample_rate: u32) -> anyhow::Result<()> {
    let mut f = BufWriter::new(File::create(path)?);
    let data_len = pcm.len() as u32;
    let riff_len = 36u32.saturating_add(data_len);
    f.write_all(b"RIFF")?;
    f.write_all(&riff_len.to_le_bytes())?;
    f.write_all(b"WAVE")?;
    f.write_all(b"fmt ")?;
    f.write_all(&16u32.to_le_bytes())?; // PCM fmt chunk size
    f.write_all(&1u16.to_le_bytes())?; // PCM format
    f.write_all(&1u16.to_le_bytes())?; // mono
    f.write_all(&sample_rate.to_le_bytes())?; // 24 or 48 kHz
    f.write_all(&(sample_rate * 2).to_le_bytes())?; // byte rate
    f.write_all(&2u16.to_le_bytes())?; // block align
    f.write_all(&16u16.to_le_bytes())?; // 16-bit
    f.write_all(b"data")?;
    f.write_all(&data_len.to_le_bytes())?;
    f.write_all(pcm)?;
    f.flush()?;
    Ok(())
}

fn write_pcm_frame(out: &mut impl std::io::Write, bytes: &[u8]) -> anyhow::Result<()> {
    let len = u32::try_from(bytes.len())
        .map_err(|_| anyhow::anyhow!("PCM チャンクが大きすぎます: {}", bytes.len()))?;
    out.write_all(&len.to_le_bytes())?;
    out.write_all(bytes)?;
    out.flush()?;
    Ok(())
}

fn resolve_ort_path(cli: Option<PathBuf>) -> PathBuf {
    if let Some(p) = cli {
        return p;
    }
    if let Ok(v) = std::env::var("VV_ORT_LIB")
        && !v.trim().is_empty()
    {
        return PathBuf::from(v.trim());
    }
    let lib_dir = PathBuf::from("dl")
        .join("product")
        .join("voicevox_core")
        .join("onnxruntime")
        .join("lib");
    let candidates = [
        lib_dir.join(Onnxruntime::LIB_RECOMMENDED_VERSIONED_FILENAME),
        lib_dir.join(Onnxruntime::LIB_RECOMMENDED_UNVERSIONED_FILENAME),
    ];
    for c in candidates {
        if c.exists() {
            return c;
        }
    }
    PathBuf::from(Onnxruntime::LIB_RECOMMENDED_VERSIONED_FILENAME)
}

fn resolve_vvm_paths(cli: Vec<PathBuf>) -> Vec<PathBuf> {
    if !cli.is_empty() {
        return cli;
    }
    if let Ok(v) = std::env::var("VV_VVM_PATH") {
        let paths: Vec<PathBuf> = v
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .collect();
        if !paths.is_empty() {
            return paths;
        }
    }
    vec![
        PathBuf::from("dl")
            .join("product")
            .join("voicevox_core")
            .join("models")
            .join("vvms")
            .join("0.vvm"),
    ]
}

fn resolve_dict_dir(cli: Option<Utf8PathBuf>) -> Utf8PathBuf {
    if let Some(p) = cli {
        return p;
    }
    if let Ok(v) = std::env::var("VV_DICT_DIR")
        && !v.trim().is_empty()
    {
        return Utf8PathBuf::from(v.trim());
    }
    let dl = Utf8PathBuf::from("dl");
    for name in [
        "open_jtalk_dic_v3",
        "open_jtalk_dic_v2",
        "open_jtalk_dic_utf_8-1.11",
    ] {
        let p = dl.join(name);
        if p.exists() {
            return p;
        }
    }
    dl.join("open_jtalk_dic_utf_8-1.11")
}

/// 初回セットアップ（tools/autotune.py）で生成された `vv-ttfa.env` を自動読み込みする。
/// 既存の環境変数（シェル指定）が優先されるため、明示指定を上書きしない。
fn load_profile_env() {
    let candidates: Vec<PathBuf> = if let Some(p) = std::env::var_os("VV_PROFILE_ENV") {
        vec![PathBuf::from(p)]
    } else {
        let mut v = vec![PathBuf::from("vv-ttfa.env")];
        if let Ok(exe) = std::env::current_exe()
            && let Some(dir) = exe.parent()
        {
            v.push(dir.join("vv-ttfa.env"));
        }
        v
    };
    let Some(path) = candidates.into_iter().find(|p| p.is_file()) else {
        return;
    };
    let Ok(content) = std::fs::read_to_string(&path) else {
        return;
    };
    let mut loaded = 0usize;
    for raw in content.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let key = k.trim();
        if key.is_empty() {
            continue;
        }
        let val = v.trim().trim_matches('"').trim_matches('\'');
        if std::env::var_os(key).is_none() {
            // SAFETY: Called at the very beginning of main() before spawning any threads.
            unsafe {
                std::env::set_var(key, val);
            }
            loaded += 1;
        }
    }
    if loaded > 0 {
        eprintln!("[bot_stream] loaded profile {} ({loaded} vars)", path.display());
    }
}

#[cfg(target_os = "linux")]
fn detect_cgroup_cpu_quota() -> Option<usize> {
    // cgroup v2: /sys/fs/cgroup/cpu.max -> "<quota> <period>" or "max <period>"
    if let Ok(content) = std::fs::read_to_string("/sys/fs/cgroup/cpu.max") {
        let mut parts = content.split_whitespace();
        if let (Some(q_str), Some(p_str)) = (parts.next(), parts.next())
            && q_str != "max"
            && let (Ok(quota), Ok(period)) = (q_str.parse::<u64>(), p_str.parse::<u64>())
            && quota > 0
            && period > 0
        {
            return Some(((quota + period - 1) / period).max(1) as usize);
        }
    }
    // cgroup v1: cpu.cfs_quota_us / cpu.cfs_period_us
    if let (Ok(q_raw), Ok(p_raw)) = (
        std::fs::read_to_string("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"),
        std::fs::read_to_string("/sys/fs/cgroup/cpu/cpu.cfs_period_us"),
    ) && let (Ok(quota), Ok(period)) = (q_raw.trim().parse::<i64>(), p_raw.trim().parse::<i64>())
        && quota > 0
        && period > 0
    {
        return Some((((quota as u64) + (period as u64) - 1) / (period as u64)).max(1) as usize);
    }
    None
}

#[cfg(not(target_os = "linux"))]
fn detect_cgroup_cpu_quota() -> Option<usize> {
    None
}

fn resolve_threads(cli: u16, max_auto_threads: usize) -> u16 {
    if cli > 0 {
        return cli;
    }
    if let Ok(v) = std::env::var("VV_THREADS")
        && let Ok(n) = v.trim().parse::<u16>()
        && n > 0
    {
        return n;
    }
    let host_cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let effective_cores = match detect_cgroup_cpu_quota() {
        Some(quota) => host_cores.min(quota),
        None => host_cores,
    };
    (effective_cores * 3 / 4).clamp(1, max_auto_threads.max(1)) as u16
}

fn resolve_acceleration_mode(raw: &str) -> anyhow::Result<(AccelerationMode, bool)> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok((AccelerationMode::Auto, false)),
        "cpu" => Ok((AccelerationMode::Cpu, false)),
        "gpu" => Ok((AccelerationMode::Gpu, false)),
        "dual" => Ok((AccelerationMode::Auto, true)),
        other => anyhow::bail!(
            "--device / VV_DEVICE は auto / cpu / gpu / dual のみ対応しています: {other}"
        ),
    }
}

/// SAFETY: Caller must invoke this at the start of main() before spawning threads.
unsafe fn set_env_if_unset(key: &str, val: &str) {
    if std::env::var_os(key).is_none() {
        unsafe {
            std::env::set_var(key, val);
        }
    }
}

fn resolve_sample_rate(cli: Option<u32>) -> anyhow::Result<u32> {
    let sr = cli
        .or_else(|| {
            std::env::var("VV_SAMPLE_RATE")
                .ok()
                .and_then(|v| v.trim().parse::<u32>().ok())
        })
        .unwrap_or(24000);
    match sr {
        24000 | 48000 => Ok(sr),
        other => anyhow::bail!("--sample-rate は 24000 または 48000 のみ対応しています: {other}"),
    }
}

fn main() -> anyhow::Result<()> {
    load_profile_env();
    let args = Args::parse();

    let ort_path = resolve_ort_path(args.onnxruntime);

    // CLI options explicitly override env vars and vv-ttfa.env.
    if let Some(id) = args.gpu_device_id {
        // SAFETY: Called before spawning any threads.
        unsafe {
            std::env::set_var("VV_GPU_DEVICE_ID", id.to_string());
        }
    }
    if let Some(ref backend) = args.gpu_backend {
        // SAFETY: Called before spawning any threads.
        unsafe {
            std::env::set_var("VV_GPU_BACKEND", backend.trim());
        }
    }

    if args.list_devices {
        let ort = Onnxruntime::load_once()
            .filename(&ort_path)
            .perform()
            .with_context(|| format!("ONNX Runtime のロード失敗: {:?}", ort_path))?;
        let d = ort.supported_devices()?;
        println!(
            "{{\"cpu\":{},\"cuda\":{},\"dml\":{}}}",
            d.cpu, d.cuda, d.dml
        );
        return Ok(());
    }

    let profile_name = args
        .profile
        .clone()
        .or_else(|| std::env::var("VV_PROFILE").ok().filter(|v| !v.trim().is_empty()))
        .unwrap_or_else(|| "auto".to_string())
        .trim()
        .to_ascii_lowercase();

    let explicit_device = args.device.is_some()
        || std::env::var("VV_DEVICE")
            .ok()
            .is_some_and(|v| !v.trim().is_empty());

    let mut max_auto_threads = 12usize;
    let mut profile_default_device = "cpu";
    // SAFETY: Called before spawning any threads.
    unsafe {
        match profile_name.as_str() {
            "low-ram" => {
                set_env_if_unset("VV_TTFA_NO_CPU_ARENA", "1");
                max_auto_threads = 4;
            }
            "max-speed" => {
                set_env_if_unset("VV_TTFA_FORCE_STOP", "0");
            }
            "hybrid" => {
                set_env_if_unset("VV_GPU_GFI", "0");
                profile_default_device = "auto";
            }
            "gpu" => {
                set_env_if_unset("VV_GPU_GFI", "1");
                profile_default_device = "auto";
            }
            "dual" => {
                set_env_if_unset("VV_GPU_GFI", "0");
                profile_default_device = "dual";
            }
            "balanced" | "auto" => {}
            other => {
                anyhow::bail!(
                    "--profile / VV_PROFILE は auto / low-ram / balanced / max-speed / hybrid / gpu / dual のみ対応しています: {other}"
                );
            }
        }
    }

    let device_str = if explicit_device {
        args.device
            .clone()
            .or_else(|| std::env::var("VV_DEVICE").ok())
            .unwrap_or_else(|| "cpu".to_string())
    } else {
        profile_default_device.to_string()
    };
    let (accel_mode, want_dual) = resolve_acceleration_mode(&device_str)?;
    let want_dual = want_dual || profile_name == "dual";

    let dict_dir = resolve_dict_dir(args.dict_dir);
    let vvm_paths = resolve_vvm_paths(args.vvm);
    let threads = resolve_threads(args.threads, max_auto_threads);
    let requested_workers = resolve_requested_workers(args.workers, args.serve_mux, want_dual);
    let use_pool = args.serve_mux || (args.stdin_dir.is_some() && requested_workers > 1);
    let primary_threads = if use_pool && matches!(accel_mode, AccelerationMode::Cpu) {
        partition_worker_threads(threads, requested_workers)
    } else {
        threads
    };

    let t_load = Instant::now();
    let ort = Onnxruntime::load_once()
        .filename(&ort_path)
        .perform()
        .with_context(|| format!("ONNX Runtime のロード失敗: {:?}", ort_path))?;
    let ojt = OpenJtalk::new(&dict_dir)
        .with_context(|| format!("Open JTalk 辞書のロード失敗: {:?}", dict_dir))?;
    let synth = Synthesizer::builder(ort)
        .text_analyzer(ojt.clone())
        .acceleration_mode(accel_mode)
        .cpu_num_threads(primary_threads)
        .build()?;
    let primary_is_gpu = synth.is_gpu_mode();

    let mut extra_gpu_workers: Vec<(String, Synthesizer<OpenJtalk>)> = Vec::new();
    let mut extra_cpu_workers: Vec<(String, Synthesizer<OpenJtalk>)> = Vec::new();
    let gpu_worker_total = if use_pool {
        resolve_gpu_workers(args.gpu_workers, requested_workers, primary_is_gpu)
    } else if primary_is_gpu {
        1
    } else {
        0
    };
    let extra_gpu_count = gpu_worker_total.saturating_sub(1);
    let extra_cpu_count = if use_pool {
        requested_workers.saturating_sub(gpu_worker_total.max(1))
    } else if want_dual && primary_is_gpu {
        1
    } else {
        0
    };
    if want_dual && !primary_is_gpu && !use_pool {
        eprintln!("[bot_stream] dual mode requested but GPU unavailable; running CPU-only.");
    }
    if extra_gpu_count > 0 {
        for i in 0..extra_gpu_count {
            let label = format!("GPU-{}", i + 1);
            let s = Synthesizer::builder(ort)
                .text_analyzer(ojt.clone())
                .acceleration_mode(AccelerationMode::Gpu)
                .cpu_num_threads(1)
                .build()?;
            extra_gpu_workers.push((label, s));
        }
    }
    if extra_cpu_count > 0 {
        let cpu_worker_total = if primary_is_gpu {
            extra_cpu_count
        } else {
            extra_cpu_count + 1
        };
        let cpu_threads = if use_pool {
            partition_worker_threads(threads, cpu_worker_total)
        } else {
            threads
        };
        for i in 0..extra_cpu_count {
            let label = format!("CPU-{}", i + 1);
            let s = Synthesizer::builder(ort)
                .text_analyzer(ojt.clone())
                .acceleration_mode(AccelerationMode::Cpu)
                .cpu_num_threads(cpu_threads)
                .build()?;
            extra_cpu_workers.push((label, s));
        }
    }
    drop(ojt);

    for vvm_path in &vvm_paths {
        let model = VoiceModelFile::open(vvm_path)
            .with_context(|| format!("VVM の読み込み失敗: {:?}", vvm_path))?;
        synth.load_voice_model(&model).perform()?;
        for (_, w) in &extra_gpu_workers {
            w.load_voice_model(&model).perform()?;
        }
        for (_, w) in &extra_cpu_workers {
            w.load_voice_model(&model).perform()?;
        }
        drop(model);
    }
    let synth_cpu = if !use_pool && want_dual && primary_is_gpu {
        extra_cpu_workers.pop().map(|(_, s)| s)
    } else {
        None
    };

    let default_style_id = StyleId::new(args.style_id);
    let total_workers = if use_pool {
        1 + extra_gpu_workers.len() + extra_cpu_workers.len()
    } else {
        1
    };
    let mode_label = if use_pool {
        if primary_is_gpu && !extra_cpu_workers.is_empty() {
            "MUX(GPU+CPU)"
        } else if primary_is_gpu {
            "MUX(GPU)"
        } else {
            "MUX(CPU)"
        }
    } else if synth_cpu.is_some() {
        "DUAL(GPU+CPU)"
    } else if primary_is_gpu {
        "GPU"
    } else {
        "CPU"
    };
    let max_queue = resolve_max_queue(args.max_queue);
    eprintln!(
        "[bot_stream] ready in {:.0} ms (mode={}, profile={}, workers={} [gpu={}, cpu={}], style_id={}, threads={}, vvms={}, dict={})",
        t_load.elapsed().as_secs_f64() * 1000.0,
        mode_label,
        profile_name,
        total_workers,
        gpu_worker_total,
        total_workers.saturating_sub(gpu_worker_total),
        args.style_id,
        threads,
        vvm_paths.len(),
        dict_dir
    );

    let sample_rate = resolve_sample_rate(args.sample_rate)?;
    let samples_per_ms = sample_rate as f64 / 1000.0;

    if args.serve_mux {
        let sjf = !args.no_sjf;
        let primary_label = if primary_is_gpu { "GPU-0" } else { "CPU-0" };
        let mut workers: Vec<(&str, bool, &Synthesizer<OpenJtalk>)> =
            Vec::with_capacity(1 + extra_gpu_workers.len() + extra_cpu_workers.len());
        workers.push((primary_label, primary_is_gpu, &synth));
        for (label, s) in &extra_gpu_workers {
            workers.push((label.as_str(), true, s));
        }
        for (label, s) in &extra_cpu_workers {
            workers.push((label.as_str(), false, s));
        }
        let has_gpu_worker = workers.iter().any(|(_, is_gpu, _)| *is_gpu);
        let has_cpu_worker = workers.iter().any(|(_, is_gpu, _)| !*is_gpu);

        let t_warm = Instant::now();
        std::thread::scope(|scope| {
            let handles: Vec<_> = workers
                .iter()
                .map(|&(label, is_gpu, ws)| {
                    scope.spawn(move || {
                        if let Err(err) = synthesize_streaming(
                            ws,
                            None,
                            "こんにちは、準備完了です。",
                            default_style_id,
                            sample_rate,
                            None,
                            is_gpu,
                            None,
                            |_| Ok(()),
                        ) {
                            eprintln!("[bot_stream] mux warmup [{label}] failed: {err:#}");
                        }
                    })
                })
                .collect();
            for h in handles {
                let _ = h.join();
            }
        });
        eprintln!(
            "[bot_stream] mux ready ({} workers, sjf={}, max_queue={}, warmup={:.0} ms)",
            workers.len(),
            sjf,
            max_queue,
            t_warm.elapsed().as_secs_f64() * 1000.0
        );

        let queue_state = (
            Mutex::new(MuxQueue {
                items: VecDeque::new(),
                closed: false,
            }),
            Condvar::new(),
            Condvar::new(),
        );
        let active_cancels: Mutex<HashMap<u32, Arc<AtomicBool>>> = Mutex::new(HashMap::new());
        let out_lock = Mutex::new(io::stdout());
        let (q_lock, q_cvar, space_cvar) = &queue_state;
        let cancels_ref = &active_cancels;
        let out_ref = &out_lock;

        std::thread::scope(|scope| {
            let reader_handle = scope.spawn(move || {
                let stdin = io::stdin();
                let mut auto_id = 1u32;
                let mut cancel_buf = Vec::with_capacity(8);
                for line in stdin.lock().lines() {
                    let Ok(line) = line else {
                        break;
                    };
                    let trimmed = line.trim();
                    // Handle cancel BEFORE backpressure wait so cancel never blocks on a full queue.
                    if let Some(cancel_id) = parse_cancel_line(trimmed) {
                        let removed = {
                            let mut q = q_lock.lock().expect("mux queue poisoned");
                            let n = remove_queued_job_by_id(&mut q.items, cancel_id);
                            if n > 0 {
                                space_cvar.notify_all();
                            }
                            n
                        };
                        if removed > 0 {
                            let _ = write_mux_frame_buffered(out_ref, &mut cancel_buf, cancel_id, &[]);
                            eprintln!("[bot_stream] mux id={cancel_id} cancelled in queue ({removed})");
                        }
                        if let Some(flag) = cancels_ref
                            .lock()
                            .expect("cancels mutex poisoned")
                            .get(&cancel_id)
                        {
                            flag.store(true, Ordering::Relaxed);
                            eprintln!("[bot_stream] mux id={cancel_id} cancel signaled (in-flight)");
                        }
                        continue;
                    }
                    let Some(job) = parse_serve_line(trimmed, auto_id, default_style_id) else {
                        continue;
                    };
                    auto_id = auto_id.wrapping_add(1).max(1);
                    let mut q = q_lock.lock().expect("mux queue poisoned");
                    while q.items.len() >= max_queue && !q.closed {
                        q = space_cvar.wait(q).expect("mux queue poisoned");
                    }
                    q.items.push_back(job);
                    q_cvar.notify_one();
                }
                let mut q = q_lock.lock().expect("mux queue poisoned");
                q.closed = true;
                q_cvar.notify_all();
                space_cvar.notify_all();
            });

            let worker_handles: Vec<_> = workers
                .into_iter()
                .map(|(label, is_gpu, ws)| {
                    scope.spawn(move || {
                        let mut frame_buf = Vec::with_capacity(16 * 1024);
                        loop {
                            let job = {
                                let mut q = q_lock.lock().expect("mux queue poisoned");
                                loop {
                                    if let Some(j) = select_next_job(
                                        &mut q.items,
                                        is_gpu,
                                        has_gpu_worker,
                                        has_cpu_worker,
                                        sjf,
                                    ) {
                                        space_cvar.notify_one();
                                        break Some(j);
                                    }
                                    if q.closed && q.items.is_empty() {
                                        break None;
                                    }
                                    q = q_cvar.wait(q).expect("mux queue poisoned");
                                }
                            };
                            let Some(job) = job else {
                                break;
                            };
                            let cancel_flag = Arc::new(AtomicBool::new(false));
                            cancels_ref
                                .lock()
                                .expect("cancels mutex poisoned")
                                .insert(job.id, cancel_flag.clone());
                            let result = synthesize_streaming(
                                ws,
                                None,
                                &job.text,
                                job.style_id,
                                sample_rate,
                                job.prosody.as_ref(),
                                is_gpu,
                                Some(&cancel_flag),
                                |chunk| {
                                    write_mux_frame_buffered(out_ref, &mut frame_buf, job.id, chunk)
                                },
                            );
                            cancels_ref
                                .lock()
                                .expect("cancels mutex poisoned")
                                .remove(&job.id);
                            if let Err(err) =
                                write_mux_frame_buffered(out_ref, &mut frame_buf, job.id, &[])
                            {
                                eprintln!(
                                    "[bot_stream] mux id={} [{label}] eof write error: {err:#}",
                                    job.id
                                );
                            }
                            match result {
                                Ok((ttfa, total, nbytes)) => {
                                    let audio_ms = (nbytes / 2) as f64 / samples_per_ms;
                                    eprintln!(
                                        "[bot_stream] mux id={} [{label}] TTFA={:.1} ms | total={:.1} ms | audio={:.0} ms",
                                        job.id, ttfa, total, audio_ms
                                    );
                                }
                                Err(err) if err.is::<Cancelled>() => {
                                    eprintln!("[bot_stream] mux id={} [{label}] cancelled", job.id);
                                }
                                Err(err) => {
                                    eprintln!(
                                        "[bot_stream] mux id={} [{label}] error: {err:#}",
                                        job.id
                                    );
                                }
                            }
                        }
                    })
                })
                .collect();

            let _ = reader_handle.join();
            for h in worker_handles {
                let _ = h.join();
            }
        });
        return Ok(());
    }

    if args.serve_stdio {
        let t_warm = Instant::now();
        match synthesize_streaming(
            &synth,
            synth_cpu.as_ref(),
            "こんにちは、準備完了です。",
            default_style_id,
            sample_rate,
            None,
            true,
            None,
            |_| Ok(()),
        ) {
            Ok((ttfa, total, _)) => eprintln!(
                "[bot_stream] warmup TTFA={:.1} ms total={:.1} ms wall={:.0} ms",
                ttfa,
                total,
                t_warm.elapsed().as_secs_f64() * 1000.0
            ),
            Err(err) => eprintln!("[bot_stream] warmup failed: {err:#}"),
        }
        eprintln!("[bot_stream] serve ready");
        let stdin = io::stdin();
        let stdout = io::stdout();
        let mut out = stdout.lock();
        for (idx, line) in stdin.lock().lines().enumerate() {
            let line = line?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let (text_owned, style_id, prosody_opt, req_device);
            if trimmed.starts_with('{')
                && let Ok(req) = serde_json::from_str::<ServeRequest>(trimmed)
            {
                if req.text.trim().is_empty() {
                    continue;
                }
                text_owned = req.text;
                style_id = req.style_id.map(StyleId::new).unwrap_or(default_style_id);
                prosody_opt = Some(ProsodyOverride {
                    speed: req.speed,
                    pitch: req.pitch,
                    intonation: req.intonation,
                    volume: req.volume,
                });
                req_device = req.device;
            } else {
                text_owned = trimmed.to_string();
                style_id = default_style_id;
                prosody_opt = None;
                req_device = None;
            }
            let (primary, secondary) = match req_device
                .as_deref()
                .map(|s| s.trim().to_ascii_lowercase())
                .as_deref()
            {
                Some("cpu") => match synth_cpu.as_ref() {
                    Some(cpu_s) => (cpu_s, None),
                    None => (&synth, None),
                },
                Some("gpu") => (&synth, None),
                _ => (&synth, synth_cpu.as_ref()),
            };
            let result = synthesize_streaming(
                primary,
                secondary,
                &text_owned,
                style_id,
                sample_rate,
                prosody_opt.as_ref(),
                true,
                None,
                |chunk| write_pcm_frame(&mut out, chunk),
            );
            out.write_all(&0u32.to_le_bytes())?;
            out.flush()?;
            match result {
                Ok((ttfa, total, nbytes)) => {
                    let audio_ms = (nbytes / 2) as f64 / samples_per_ms;
                    eprintln!(
                        "[bot_stream] serve #{:04} TTFA={:.1} ms | total={:.1} ms | audio={:.0} ms",
                        idx + 1,
                        ttfa,
                        total,
                        audio_ms
                    );
                }
                Err(err) => {
                    eprintln!("[bot_stream] serve #{:04} error: {err:#}", idx + 1);
                }
            }
        }
        return Ok(());
    }

    if let Some(dir) = args.stdin_dir {
        std::fs::create_dir_all(&dir)?;
        let stdin = io::stdin();
        if !extra_gpu_workers.is_empty() || !extra_cpu_workers.is_empty() || synth_cpu.is_some() {
            let lines: Vec<String> = stdin
                .lock()
                .lines()
                .collect::<io::Result<Vec<_>>>()?
                .into_iter()
                .map(|l| l.trim().to_string())
                .filter(|l| !l.is_empty())
                .collect();
            let next_idx = AtomicUsize::new(0);
            let primary_label = if primary_is_gpu { "GPU-0" } else { "CPU-0" };
            let mut workers: Vec<(&str, bool, &Synthesizer<OpenJtalk>)> = Vec::new();
            workers.push((primary_label, primary_is_gpu, &synth));
            for (label, s) in &extra_gpu_workers {
                workers.push((label.as_str(), true, s));
            }
            if let Some(cpu_s) = synth_cpu.as_ref() {
                workers.push(("CPU", false, cpu_s));
            }
            for (label, s) in &extra_cpu_workers {
                workers.push((label.as_str(), false, s));
            }
            let mut results: Vec<anyhow::Result<()>> = Vec::new();
            std::thread::scope(|scope| {
                let handles: Vec<_> = workers
                    .into_iter()
                    .map(|(label, is_gpu, worker_synth)| {
                        let lines_ref = &lines;
                        let next_ref = &next_idx;
                        let dir_ref = &dir;
                        scope.spawn(move || -> anyhow::Result<()> {
                            loop {
                                let i = next_ref.fetch_add(1, Ordering::Relaxed);
                                if i >= lines_ref.len() {
                                    break;
                                }
                                let mut pcm = Vec::new();
                                let (ttfa, total, nbytes) = synthesize_streaming(
                                    worker_synth,
                                    None,
                                    &lines_ref[i],
                                    default_style_id,
                                    sample_rate,
                                    None,
                                    is_gpu,
                                    None,
                                    |c| {
                                        pcm.extend_from_slice(c);
                                        Ok(())
                                    },
                                )?;
                                let out = dir_ref.join(format!("{:04}.wav", i + 1));
                                write_wav(&out, &pcm, sample_rate)?;
                                let audio_ms = (nbytes / 2) as f64 / samples_per_ms;
                                eprintln!(
                                    "[bot_stream] #{:04} [{}] TTFA={:.1} ms | total={:.1} ms | audio={:.0} ms | -> {}",
                                    i + 1,
                                    label,
                                    ttfa,
                                    total,
                                    audio_ms,
                                    out.display()
                                );
                            }
                            Ok(())
                        })
                    })
                    .collect();
                for h in handles {
                    results.push(
                        h.join()
                            .map_err(|_| anyhow::anyhow!("batch worker thread panicked"))
                            .and_then(|r| r),
                    );
                }
            });
            for r in results {
                r?;
            }
        } else {
            for (idx, line) in stdin.lock().lines().enumerate() {
                let line = line?;
                let text = line.trim();
                if text.is_empty() {
                    continue;
                }
                let mut pcm = Vec::new();
                let (ttfa, total, nbytes) = synthesize_streaming(
                    &synth,
                    None,
                    text,
                    default_style_id,
                    sample_rate,
                    None,
                    true,
                    None,
                    |c| {
                        pcm.extend_from_slice(c);
                        Ok(())
                    },
                )?;
                let out = dir.join(format!("{:04}.wav", idx + 1));
                write_wav(&out, &pcm, sample_rate)?;
                let audio_ms = (nbytes / 2) as f64 / samples_per_ms;
                eprintln!(
                    "[bot_stream] #{:04} TTFA={:.1} ms | total={:.1} ms | audio={:.0} ms | -> {}",
                    idx + 1,
                    ttfa,
                    total,
                    audio_ms,
                    out.display()
                );
            }
        }
        return Ok(());
    }

    let text = args
        .text
        .as_deref()
        .context("--text または --stdin-dir を指定してください")?;

    if args.pcm_stdout {
        let stdout = io::stdout();
        let mut handle = stdout.lock();
        let (ttfa, total, nbytes) = synthesize_streaming(
            &synth,
            synth_cpu.as_ref(),
            text,
            default_style_id,
            sample_rate,
            None,
            true,
            None,
            |c| {
                handle.write_all(c)?;
                handle.flush()?;
                Ok(())
            },
        )?;
        let audio_ms = (nbytes / 2) as f64 / samples_per_ms;
        eprintln!(
            "[bot_stream] PCM streamed: TTFA={:.1} ms | total={:.1} ms | audio={:.0} ms ({} bytes)",
            ttfa, total, audio_ms, nbytes
        );
    } else {
        let out = args.out.unwrap_or_else(|| PathBuf::from("out.wav"));
        let mut pcm = Vec::new();
        let (ttfa, total, nbytes) = synthesize_streaming(
            &synth,
            synth_cpu.as_ref(),
            text,
            default_style_id,
            sample_rate,
            None,
            true,
            None,
            |c| {
                pcm.extend_from_slice(c);
                Ok(())
            },
        )?;
        write_wav(&out, &pcm, sample_rate)?;
        let audio_ms = (nbytes / 2) as f64 / samples_per_ms;
        eprintln!(
            "[bot_stream] saved {} | TTFA={:.1} ms | total={:.1} ms | audio={:.0} ms",
            out.display(),
            ttfa,
            total,
            audio_ms
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thread_partitioning_avoids_oversubscription() {
        assert_eq!(partition_worker_threads(12, 1), 12);
        assert_eq!(partition_worker_threads(12, 2), 6);
        assert_eq!(partition_worker_threads(12, 4), 3);
        assert_eq!(partition_worker_threads(2, 8), 1);
    }

    #[test]
    fn parse_serve_line_supports_json_and_plain_text() {
        let default_style = StyleId::new(3);
        let j = parse_serve_line(
            r#"{"id":42,"text":"こんにちは","style_id":8,"speed":1.2,"device":"gpu"}"#,
            1,
            default_style,
        )
        .unwrap();
        assert_eq!(j.id, 42);
        assert_eq!(j.text, "こんにちは");
        assert_eq!(j.style_id, StyleId::new(8));
        assert_eq!(j.device_affinity.as_deref(), Some("gpu"));
        assert_eq!(j.prosody.unwrap().speed, Some(1.2));

        let p = parse_serve_line("テストです。", 7, default_style).unwrap();
        assert_eq!(p.id, 7);
        assert_eq!(p.text, "テストです。");
        assert_eq!(p.style_id, default_style);
        assert!(p.prosody.is_none());

        assert!(parse_serve_line("   ", 1, default_style).is_none());
        assert!(parse_serve_line(r#"{"text":"  "}"#, 1, default_style).is_none());
    }

    #[test]
    fn sjf_and_device_affinity_selection_works() {
        let style = StyleId::new(3);
        let make = |id: u32, text: &str, dev: Option<&str>, priority: i32| MuxJob {
            id,
            text: text.to_string(),
            style_id: style,
            prosody: None,
            device_affinity: dev.map(str::to_string),
            priority,
        };

        let mut q = VecDeque::from([
            make(1, "これはとても長い読み上げ文章のテストです。", None, 0),
            make(2, "はい", Some("gpu"), 0),
            make(3, "了解です", Some("cpu"), 0),
        ]);

        // CPU worker skips GPU-pinned id=2, picks CPU-pinned id=3 over longer auto id=1 (SJF).
        let j = select_next_job(&mut q, false, true, true, true).unwrap();
        assert_eq!(j.id, 3);

        // GPU worker picks GPU-pinned id=2 (SJF).
        let j = select_next_job(&mut q, true, true, true, true).unwrap();
        assert_eq!(j.id, 2);

        // Remaining id=1 runs on either.
        let j = select_next_job(&mut q, false, true, true, false).unwrap();
        assert_eq!(j.id, 1);

        // When no GPU worker exists, "gpu"-pinned job must still be picked by CPU worker (no deadlock).
        let mut q_fallback = VecDeque::from([make(9, "fallback", Some("gpu"), 0)]);
        assert_eq!(
            select_next_job(&mut q_fallback, false, false, true, true)
                .unwrap()
                .id,
            9
        );

        // Higher priority beats shorter text; equal priority falls back to SJF.
        let mut q_prio = VecDeque::from([
            make(10, "短", None, 0),
            make(11, "これは緊急メッセージで少し長めです", None, 10),
            make(12, "緊急", None, 10),
        ]);
        assert_eq!(
            select_next_job(&mut q_prio, false, false, true, true)
                .unwrap()
                .id,
            12
        );
        assert_eq!(
            select_next_job(&mut q_prio, false, false, true, true)
                .unwrap()
                .id,
            11
        );
        assert_eq!(
            select_next_job(&mut q_prio, false, false, true, true)
                .unwrap()
                .id,
            10
        );
    }

    #[test]
    fn cancel_parsing_and_queue_removal_work() {
        assert_eq!(parse_cancel_line(r#"{"cancel": 7}"#), Some(7));
        assert_eq!(parse_cancel_line(r#"{"id":7,"text":"hi"}"#), None);
        assert_eq!(parse_cancel_line("plain text"), None);

        let style = StyleId::new(3);
        let mut q = VecDeque::from([
            MuxJob {
                id: 1,
                text: "a".to_string(),
                style_id: style,
                prosody: None,
                device_affinity: None,
                priority: 0,
            },
            MuxJob {
                id: 7,
                text: "b".to_string(),
                style_id: style,
                prosody: None,
                device_affinity: None,
                priority: 0,
            },
            MuxJob {
                id: 2,
                text: "c".to_string(),
                style_id: style,
                prosody: None,
                device_affinity: None,
                priority: 0,
            },
        ]);
        assert_eq!(remove_queued_job_by_id(&mut q, 7), 1);
        assert_eq!(q.len(), 2);
        assert!(q.iter().all(|j| j.id != 7));
    }

    #[test]
    fn gpu_worker_resolution_respects_caps() {
        assert_eq!(resolve_gpu_workers(0, 4, false), 0);
        assert_eq!(resolve_gpu_workers(0, 4, true), 1);
        assert_eq!(resolve_gpu_workers(2, 4, true), 2);
        assert_eq!(resolve_gpu_workers(9, 6, true), 4);
        assert_eq!(resolve_gpu_workers(3, 2, true), 2);
    }
}
