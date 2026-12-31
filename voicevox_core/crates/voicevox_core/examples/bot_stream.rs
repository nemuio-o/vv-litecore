//! Discord などの読み上げ Bot 向け 低 TTFA ストリーミング音声合成サンプル（P7 + P8 + P9 既定）。
//!
//! - 24kHz / 16-bit signed LE / mono PCM をチャンク単位で逐次出力（`--pcm-stdout`）または WAV 保存（`--out`）。
//! - `--stdin` を使うとモデルを 1 回だけロードした常駐プロセスとして動作し、
//!   1 行入力ごとに最速 TTFA（`len20` で約 37〜42 ms）で WAV を順次生成できます。
//!
//! ビルド例（Windows / Linux / macOS 共通）:
//!   cargo build -p voicevox_core --features load-onnxruntime --release --example bot_stream

use std::{
    fs::File,
    io::{self, BufRead as _, BufWriter, Write as _},
    path::PathBuf,
    time::Instant,
};

use anyhow::Context as _;
use camino::Utf8PathBuf;
use clap::Parser;
use voicevox_core::{
    AccelerationMode, StyleId,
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

    /// スタイル ID（既定: 3 = ずんだもん ノーマル）
    #[arg(long, default_value_t = 3)]
    style_id: u32,

    /// ONNX Runtime 共有ライブラリパス（未指定時は VV_ORT_LIB または OS 既定パスから自動検出）
    #[arg(long)]
    onnxruntime: Option<PathBuf>,

    /// Open JTalk 辞書ディレクトリ（未指定時は VV_DICT_DIR または dl/open_jtalk_dic_v3 -> v2 -> 1.11）
    #[arg(long)]
    dict_dir: Option<Utf8PathBuf>,

    /// VVM モデルファイルパス（未指定時は VV_VVM_PATH または dl/product/voicevox_core/models/vvms/0.vvm）
    #[arg(long)]
    vvm: Option<PathBuf>,

    /// 出力サンプリングレート（未指定時は VV_SAMPLE_RATE または 24000; 48000 で高品質 2x FIR アップサンプリング）
    #[arg(long)]
    sample_rate: Option<u32>,

    /// CPU スレッド数（0 = VV_THREADS または論理コア数から自動最適化）
    #[arg(long, default_value_t = 0)]
    threads: u16,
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
fn synthesize_streaming<F>(
    synth: &Synthesizer<OpenJtalk>,
    text: &str,
    style_id: StyleId,
    sample_rate: u32,
    mut on_pcm: F,
) -> anyhow::Result<(f64, f64, usize)>
where
    F: FnMut(&[u8]) -> anyhow::Result<()>,
{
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
        if p0.chars().count() >= 20
            || q0.accent_phrases.iter().any(|ap| ap.pause_mora.is_some())
        {
            if let Ok(post) = typed_floats::PositiveFinite::<f32>::try_from(0.35) {
                q0.post_phoneme_length = post;
            }
        }
        let mut res0: anyhow::Result<()> = Ok(());
        let mut q1_res = None;
        std::thread::scope(|scope| {
            let h1 = scope.spawn(|| synth.create_audio_query(p1, style_id));
            res0 = (|| {
                let stream = synth.unit_streaming_synthesis(&q0, style_id).perform()?;
                let mut is_first_of_part = true;
                for chunk in stream {
                    let bytes = chunk?;
                    let pcm = if is_first_of_part && bytes.len() >= 44 && &bytes[..4] == b"RIFF" {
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
        let q1 = q1_res.unwrap()?;
        let stream = synth.unit_streaming_synthesis(&q1, style_id).perform()?;
        let mut is_first_of_part = true;
        for chunk in stream {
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
        for (part_idx, part) in parts.into_iter().enumerate() {
            if part.is_empty() {
                continue;
            }
            // P9（既定 mild: 無句読点長文の自然な間・イントネーション・音量補正）が自動適用される
            let mut query = synth.create_audio_query(part, style_id)?;
            if part_idx + 1 < part_count
                && (part.chars().count() >= 20
                    || query.accent_phrases.iter().any(|ap| ap.pause_mora.is_some()))
            {
                if let Ok(post) = typed_floats::PositiveFinite::<f32>::try_from(0.35) {
                    query.post_phoneme_length = post;
                }
            }
            // P8（先頭オンセット最適化・局所化）+ P6（8ms クロスフェード）が自動適用される
            let stream = synth.unit_streaming_synthesis(&query, style_id).perform()?;
            let mut is_first_of_part = true;
            for chunk in stream {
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

fn resolve_vvm_path(cli: Option<PathBuf>) -> PathBuf {
    if let Some(p) = cli {
        return p;
    }
    if let Ok(v) = std::env::var("VV_VVM_PATH")
        && !v.trim().is_empty()
    {
        return PathBuf::from(v.trim());
    }
    PathBuf::from("dl")
        .join("product")
        .join("voicevox_core")
        .join("models")
        .join("vvms")
        .join("0.vvm")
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

fn resolve_threads(cli: u16) -> u16 {
    if cli > 0 {
        return cli;
    }
    if let Ok(v) = std::env::var("VV_THREADS")
        && let Ok(n) = v.trim().parse::<u16>()
        && n > 0
    {
        return n;
    }
    std::thread::available_parallelism()
        .map(|n| (n.get() * 3 / 4).clamp(1, 12) as u16)
        .unwrap_or(4)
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
    let dict_dir = resolve_dict_dir(args.dict_dir);
    let vvm_path = resolve_vvm_path(args.vvm);
    let threads = resolve_threads(args.threads);

    let t_load = Instant::now();
    let ort = Onnxruntime::load_once()
        .filename(&ort_path)
        .perform()
        .with_context(|| format!("ONNX Runtime のロード失敗: {:?}", ort_path))?;
    let ojt = OpenJtalk::new(&dict_dir)
        .with_context(|| format!("Open JTalk 辞書のロード失敗: {:?}", dict_dir))?;
    let synth = Synthesizer::builder(ort)
        .text_analyzer(ojt)
        .acceleration_mode(AccelerationMode::Cpu)
        .cpu_num_threads(threads)
        .build()?;
    let model = VoiceModelFile::open(&vvm_path)
        .with_context(|| format!("VVM の読み込み失敗: {:?}", vvm_path))?;
    synth.load_voice_model(&model).perform()?;
    drop(model);
    let style_id = StyleId::new(args.style_id);
    eprintln!(
        "[bot_stream] ready in {:.0} ms (style_id={}, threads={}, dict={})",
        t_load.elapsed().as_secs_f64() * 1000.0,
        args.style_id,
        threads,
        dict_dir
    );

    let sample_rate = resolve_sample_rate(args.sample_rate)?;
    let samples_per_ms = sample_rate as f64 / 1000.0;

    if args.serve_stdio {
        let t_warm = Instant::now();
        match synthesize_streaming(
            &synth,
            "こんにちは、準備完了です。",
            style_id,
            sample_rate,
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
            let text = line.trim();
            if text.is_empty() {
                continue;
            }
            let result = synthesize_streaming(&synth, text, style_id, sample_rate, |chunk| {
                write_pcm_frame(&mut out, chunk)
            });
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
        for (idx, line) in stdin.lock().lines().enumerate() {
            let line = line?;
            let text = line.trim();
            if text.is_empty() {
                continue;
            }
            let mut pcm = Vec::new();
            let (ttfa, total, nbytes) =
                synthesize_streaming(&synth, text, style_id, sample_rate, |c| {
                    pcm.extend_from_slice(c);
                    Ok(())
                })?;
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
        return Ok(());
    }

    let text = args
        .text
        .as_deref()
        .context("--text または --stdin-dir を指定してください")?;

    if args.pcm_stdout {
        let stdout = io::stdout();
        let mut handle = stdout.lock();
        let (ttfa, total, nbytes) =
            synthesize_streaming(&synth, text, style_id, sample_rate, |c| {
                handle.write_all(c)?;
                handle.flush()?;
                Ok(())
            })?;
        let audio_ms = (nbytes / 2) as f64 / samples_per_ms;
        eprintln!(
            "[bot_stream] PCM streamed: TTFA={:.1} ms | total={:.1} ms | audio={:.0} ms ({} bytes)",
            ttfa, total, audio_ms, nbytes
        );
    } else {
        let out = args.out.unwrap_or_else(|| PathBuf::from("out.wav"));
        let mut pcm = Vec::new();
        let (ttfa, total, nbytes) =
            synthesize_streaming(&synth, text, style_id, sample_rate, |c| {
                pcm.extend_from_slice(c);
                Ok(())
            })?;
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
