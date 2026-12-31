pub mod raii;

pub use crate::{
    audio_feature::{AudioFeatureOutOfBoundsError, AudioFeatureSliceExt},
    convert::ToJsonValue,
    core::adjust::MARGIN,
    core::metas::merge as merge_metas,
    dim::AUDIO_FEATURE_BINS,
    engine::audio_length::AudioSegmentation,
    engine::talk::{
        DEFAULT_ENABLE_INTERROGATIVE_UPSPEAK,
        user_dict::{DEFAULT_WORD_TYPE, InvalidWordError},
    },
    engine::validate::Validate,
    frame::WAVE_SAMPLES_PER_FRAME,
    synthesizer::{
        BlockingTextAnalyzerExt, DEFAULT_CPU_NUM_THREADS, DEFAULT_HEAVY_INFERENCE_CANCELLABLE,
        NonblockingTextAnalyzerExt, blocking::PerformInference,
    },
};

/// TTFA実験用: `AudioQuery`から`generate_full_intermediate`/`decode`に渡す入力を作る。
///
/// 戻り値は`(f0, 音素one-hotを平坦化したもの, 音素の種類数)`。
pub fn experimental_decoder_feature(
    audio_query: &crate::AudioQuery,
    enable_interrogative_upspeak: bool,
) -> crate::Result<(Vec<f32>, Vec<f32>, usize)> {
    let audio_query = audio_query.to_validated()?;
    let crate::engine::talk::DecoderFeature { f0, phoneme } =
        audio_query.decoder_feature(enable_interrogative_upspeak);
    Ok((
        f0,
        phoneme.as_flattened().to_vec(),
        crate::engine::PhonemeCode::num_phoneme(),
    ))
}

/// TTFA P2実験用: 方式Bの単位境界（フレーム位置）と総フレーム数を返す。
pub fn experimental_unit_bounds(
    audio_query: &crate::AudioQuery,
    enable_interrogative_upspeak: bool,
) -> crate::Result<(Vec<usize>, usize)> {
    let audio_query = audio_query.to_validated()?;
    let f0_len = audio_query
        .decoder_feature(enable_interrogative_upspeak)
        .f0
        .len();
    let ends = audio_query.accent_phrase_end_frames(enable_interrogative_upspeak);
    let cuts = crate::engine::utterance_plan::unit_cuts(
        &audio_query.accent_phrase_mora_counts(),
        crate::engine::utterance_plan::DEFAULT_FIRST_UNIT_MORAS,
        crate::engine::utterance_plan::DEFAULT_UNIT_MORAS,
    );
    let bounds = crate::engine::utterance_plan::unit_bounds(&cuts, &ends, f0_len);
    Ok((bounds, f0_len))
}

/// TTFA P5実験用: 音声特徴量の先頭にある無音（`MorablePau`）フレーム数を返す。
pub fn experimental_leading_silence_frames(
    audio_query: &crate::AudioQuery,
    enable_interrogative_upspeak: bool,
) -> crate::Result<usize> {
    let audio_query = audio_query.to_validated()?;
    let crate::engine::talk::DecoderFeature { phoneme, .. } =
        audio_query.decoder_feature(enable_interrogative_upspeak);
    let silence = usize::from(crate::engine::PhonemeCode::MorablePau);
    Ok(phoneme
        .iter()
        .take_while(|row| row[silence] > 0.5)
        .count())
}

/// TTFA P7実験用: テキストを先頭チャンク先行合成用のチャンクに分ける。
///
/// 戻り値は入力テキストのバイト範囲`(start, end)`の列で、入力全体を被覆する。
pub fn experimental_early_chunk_split(
    text: &str,
    mode: &str,
    max_chars: usize,
    max_first_chars: usize,
    split_rest: bool,
) -> anyhow::Result<Vec<(usize, usize)>> {
    let mode = crate::engine::early_chunk::SplitMode::parse(mode)
        .ok_or_else(|| anyhow::anyhow!("unknown early-chunk split mode: {mode}"))?;
    let options = crate::engine::early_chunk::SplitOptions {
        mode,
        max_chars,
        max_first_chars: (max_first_chars > 0).then_some(max_first_chars),
        split_rest,
    };
    Ok(crate::engine::early_chunk::split_chunks(text, &options)
        .into_iter()
        .map(|c| (c.start, c.end))
        .collect())
}

/// TTFA P7実験用: 環境変数`VV_TTFA_EARLY_CHUNK*`から設定を読む。
///
/// 無効なら`None`。有効なら`(mode, max_chars, max_first_chars, split_rest, lookahead_chars, context_aps)`。
pub fn experimental_early_chunk_env() -> Option<(String, usize, usize, bool, usize, usize)> {
    let options = crate::engine::early_chunk::EarlyChunkOptions::from_env();
    options.enabled.then(|| {
        (
            options.split.mode.as_str().to_owned(),
            options.split.max_chars,
            options.split.max_first_chars.unwrap_or(options.split.max_chars),
            options.split.split_rest,
            options.lookahead_chars,
            options.context_aps,
        )
    })
}

/// TTFA P9実験用: `AudioQuery` にクエリ側ポリッシュ（ポーズ挿入・イントネーション整形）を適用する。
///
/// `VV_TTFA_P9` 等の環境変数設定に従う（無効なら無変更）。ベンチ用の手組みクエリから
/// 本番の `create_audio_query` と同じ補正を掛けるために使う。
pub fn experimental_p9_polish_query(
    audio_query: &mut crate::AudioQuery,
) -> anyhow::Result<serde_json::Value> {
    let options = crate::engine::polish::PolishOptions::from_env();
    if !options.enabled {
        return Ok(serde_json::json!({"enabled": false}));
    }
    let report = crate::engine::polish::polish_query(audio_query, &options);
    Ok(serde_json::json!({
        "enabled": true,
        "preset": options.preset.as_str(),
        "inserted_pauses": report.inserted_pauses.len(),
        "contour_long_run": report.contour_long_run,
        "run_moras": report.run_moras,
        "run_aps": report.run_aps,
    }))
}

/// TTFA P9/P7実験用: 先頭チャンク境界で後続チャンクの句頭ピッチを先行チャンク末尾へ寄せる。
pub fn experimental_p9_align_chunk_pitch(
    prev_query: &crate::AudioQuery,
    next_query: &mut crate::AudioQuery,
) -> anyhow::Result<Option<f32>> {
    let options = crate::engine::polish::PolishOptions::from_env();
    Ok(crate::engine::polish::align_chunk_boundary_pitch(
        prev_query,
        next_query,
        &options,
    ))
}

pub trait PeekIfEmpty {
    fn is_empty(&self) -> bool;
}
