use std::{fs, path::Path, time::Instant};

use open_jtalk::mecab_dict_index;
use voicevox_core::{
    StyleId,
    blocking::{Onnxruntime, OpenJtalk, Synthesizer, TextAnalyzer as _, VoiceModelFile},
};

fn reading_str(ojt: &OpenJtalk, text: &str) -> String {
    match ojt.analyze(text) {
        Ok(phrases) => phrases
            .iter()
            .map(|p| {
                let moras: String = p.moras.iter().map(|m| m.text.as_str()).collect();
                format!("{moras}[a={}]", p.accent)
            })
            .collect::<Vec<_>>()
            .join("/"),
        Err(e) => format!("ERR({e})"),
    }
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: dic_v2_tool build <stage_dir> <out_dir> | verify <old_dic> <new_dic> [ort_dll] [vvm]");
        std::process::exit(1);
    }

    match args[1].as_str() {
        "build" => {
            let stage_dir = &args[2];
            let out_dir = &args[3];
            fs::create_dir_all(out_dir)?;
            println!("Compiling Open JTalk system dictionary: {stage_dir} -> {out_dir}");
            mecab_dict_index(&[
                "mecab-dict-index",
                "-d",
                stage_dir,
                "-o",
                out_dir,
                "-f",
                "UTF-8",
                "-t",
                "UTF-8",
            ]);
            for name in ["left-id.def", "right-id.def", "pos-id.def", "rewrite.def", "COPYING"] {
                let src = Path::new(stage_dir).join(name);
                let dst = Path::new(out_dir).join(name);
                if src.exists() {
                    fs::copy(&src, &dst)?;
                }
            }
            println!("Done compiling dictionary to {out_dir}");
        }
        "verify" => {
            let old_dic = &args[2];
            let new_dic = &args[3];
            let ojt_old = OpenJtalk::new(old_dic)?;
            let ojt_new = OpenJtalk::new(new_dic)?;

            let sentences = [
                "こんにちは、ヒホです。",
                "DiscordでVOICEVOXのBotを動かしています。",
                "GitHubからRustとPythonのコードを取得しました。",
                "ClaudeとGeminiとChatGPTとDeepSeekを比較します。",
                "遅延は37.5msで、メモリは3.5GB、音声は48kHzです。",
                "2026/01/05の09時05分に2、3日かかる作業を開始します。",
                "VOICEVOX v0.17.1のTTFAを計測します。",
                "<@123456> 見て https://example.com/test すごすぎwww",
                "了解(´・ω・｀) マジか！！！",
                "〒123-4567の090-1234-5678に連絡してください。",
                "ずんだもんと四国めたんと春日部つむぎの音声です。",
                "VTuberのホロライブとにじさんじの配信を見ています。",
                "ValorantとApexとMinecraftで60fps出ています。",
                "NVIDIAのRTXとAMDのRyzenでVRAMを確認しました。",
                "OpenJTalkのMeCabとNJDの辞書を更新しました。",
                "プロンプトのレイテンシとスループットを最適化します。",
                "Wi-FiとBluetoothとUSBの接続を確認してください。",
                "ONNXで量子化したモデルのベンチマークを実行します。",
                "今日はとても良い天気ですね。散歩に行きましょう。",
                "明日の予定は午前中に会議があり、午後から開発を進めます。",
                "AntigravityとCursorとCodexとOllamaでAIエージェントを動かします。",
                "CloudflareとDenoとTailscaleで低遅延なMCPサーバーを構築しました。",
                "Switch2でポケポケやゼンゼロと鳴潮とスト6を配信します。",
                "OBSとFFmpegとVRChatの設定を軽量化・高速化しました。",
                "PostgreSQLとSQLiteとSupabaseとFirebaseを比較しています。",
                "ThreadsやBlueskyで初見さん向けの切り抜きがバズりました。",
            ];

            println!("=== Reading Comparison (old_dic vs new_dic, both with M2 active) ===");
            for (i, s) in sentences.iter().enumerate() {
                let r_old = reading_str(&ojt_old, s);
                let r_new = reading_str(&ojt_new, s);
                let mark = if r_old != r_new { "CHANGED" } else { "SAME   " };
                println!("[{:02}] {mark} | {s}", i + 1);
                if r_old != r_new {
                    println!("     OLD: {r_old}");
                    println!("     NEW: {r_new}");
                }
            }

            // Benchmark analyze() latency (50 iterations x 20 sentences = 1000 calls)
            for s in &sentences {
                let _ = ojt_old.analyze(s)?;
                let _ = ojt_new.analyze(s)?;
            }
            let iters = 50usize;
            let t0 = Instant::now();
            for _ in 0..iters {
                for s in &sentences {
                    let _ = ojt_old.analyze(s)?;
                }
            }
            let old_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters * sentences.len()) as f64;

            let t1 = Instant::now();
            for _ in 0..iters {
                for s in &sentences {
                    let _ = ojt_new.analyze(s)?;
                }
            }
            let new_ms = t1.elapsed().as_secs_f64() * 1000.0 / (iters * sentences.len()) as f64;
            println!(
                "\n=== Open JTalk analyze() Latency (1000 calls) ===\nOLD_DIC: {old_ms:.4} ms/sent\nNEW_DIC: {new_ms:.4} ms/sent\nDELTA  : {:+.4} ms/sent",
                new_ms - old_ms
            );

            // Optional end-to-end TTFA check on len20 if ort_dll & vvm provided
            if args.len() >= 6 {
                let ort_dll = &args[4];
                let vvm_path = &args[5];
                let ort = Onnxruntime::load_once().filename(ort_dll).perform()?;
                let synth = Synthesizer::builder(ort)
                    .text_analyzer(ojt_new)
                    .cpu_num_threads(16)
                    .build()?;
                let vvm = VoiceModelFile::open(vvm_path)?;
                synth.load_voice_model(&vvm).perform()?;
                let style = StyleId::new(3);
                let len20 = "今日はとても良い天気ですね。散歩に行こう。";
                // Warmup
                for _ in 0..2 {
                    let q = synth.create_audio_query(len20, style)?;
                    let stream = synth.unit_streaming_synthesis(&q, style).perform()?;
                    for chunk in stream {
                        let _ = chunk?;
                    }
                }
                let mut ttfas = Vec::new();
                for _ in 0..5 {
                    let ts = Instant::now();
                    let q = synth.create_audio_query(len20, style)?;
                    let mut stream = synth.unit_streaming_synthesis(&q, style).perform()?;
                    let first = stream.next().transpose()?;
                    let ttfa = ts.elapsed().as_secs_f64() * 1000.0;
                    assert!(first.is_some(), "empty stream");
                    for chunk in stream {
                        let _ = chunk?;
                    }
                    ttfas.push(ttfa);
                }
                ttfas.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let med = ttfas[ttfas.len() / 2];
                println!(
                    "\n=== End-to-End len20 TTFA (new_dic + M1 + M2, 16T, style_id=3) ===\nruns_ms: {:?}\nmedian : {med:.2} ms",
                    ttfas.iter().map(|v| format!("{v:.2}")).collect::<Vec<_>>()
                );
            }
        }
        other => anyhow::bail!("Unknown command: {other}"),
    }
    Ok(())
}
