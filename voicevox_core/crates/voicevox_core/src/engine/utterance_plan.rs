//! 方式B（単位ごとのストリーミング合成）の区切りの計画。
//!
//! 解析・音素長・音高・特徴量は全文で 1 回だけ作り、そのまま使う。ここで決めるのは、全文の特徴量を
//! どこで単位に分けるかだけ。区切りはアクセント句の境目にしか置かず、句読点は見ない。

/// 最初の単位の大きさ（モーラ数）の既定値。
pub(crate) const DEFAULT_FIRST_UNIT_MORAS: usize = 8;
/// 2 番目以降の単位の大きさ（モーラ数）の既定値。
pub(crate) const DEFAULT_UNIT_MORAS: usize = 16;
/// 単位のスペクトログラムを作るときに前に付ける文脈のフレーム数の既定値。
pub(crate) const DEFAULT_LEFT_CONTEXT_FRAMES: usize = 94;
/// 単位のスペクトログラムを作るときに後ろに付ける文脈のフレーム数の既定値。
pub(crate) const DEFAULT_RIGHT_CONTEXT_FRAMES: usize = 94;
/// 単位境界で前後の単位のスペクトログラムを重ねて混ぜる幅（フレーム数）の既定値。
pub(crate) const DEFAULT_BLEND_FRAMES: usize = 0;
/// ボコーダ（decode）の前後に確保するマージンのフレーム数の既定値（P3 採用値）。
/// 旧既定は`crate::core::adjust::MARGIN`（14）。
pub(crate) const DEFAULT_MARGIN_FRAMES: usize = 10;
/// 初回区間の先頭（左）マージンの既定値（P3 採用値。発話冒頭の無音を利用して削る）。
pub(crate) const DEFAULT_FIRST_LEFT_MARGIN_FRAMES: usize = 0;
/// P3/P4 既定のマージン（フレーム数）。
pub(crate) const P4_MARGIN_FRAMES: usize = 10;
/// P5 既定: 先頭無音を削って有音オンセットから出力する。
pub(crate) const DEFAULT_CUT_LEADING_SILENCE: bool = true;
/// P5 既定: 最初の有音サンプルまでの無音/微小音（前頭子音の閉鎖など）も出力から削る。
pub(crate) const DEFAULT_TRIM_TO_AUDIBLE: bool = true;
/// 有音オンセット判定の |sample| 閾値（LSB, i16）。約 -44 dBFS。
pub(crate) const DEFAULT_AUDIBLE_THRESHOLD_LSB: i32 = 200;
/// P5 既定: 出力に残す先頭無音のフレーム数（0 = 完全に削除）。
pub(crate) const DEFAULT_RETAIN_LEADING_SILENCE_FRAMES: usize = 0;
/// P5 既定: 初回有音チャンク先頭のフェードイン時間（ms）。有音オンセット手前の微小音区間に置く。
pub(crate) const DEFAULT_FADE_IN_MS: f64 = 2.0;
/// P6 既定: 初回区間の右マージン（フレーム数）。8 ms オーバーラップ・クロスフェードと組み合わせて初回デコードを短縮する。
pub(crate) const P5_FIRST_RIGHT_MARGIN_FRAMES: usize = 2;
/// P5 既定: 2 番目の区間の長さ（秒）。初回再生中の余裕を確保する。
pub(crate) const P5_SECOND_SEGMENT_SECS: f64 = 0.12;
/// 旧既定（左右対称 94 フレーム・ブレンドなし）。
pub(crate) const LEGACY_CONTEXT_FRAMES: usize = 94;

/// 単位境界のブレンドの重みの形。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BlendCurve {
    Sigmoid,
    Linear,
}

impl BlendCurve {
    /// 幅`width`の窓の`k`番目（`0..width`）における新しい単位の重み（`0..=1`）。
    ///
    /// 古い単位の重みは`1 - weight`。両者の和は常に`1`になる。
    pub(crate) fn weight(self, k: usize, width: usize) -> f32 {
        if width <= 1 {
            return 0.5;
        }
        let t = (k as f32 + 0.5) / width as f32;
        match self {
            Self::Linear => t,
            Self::Sigmoid => {
                let x = (t - 0.5) * 8.0;
                1.0 / (1.0 + (-x).exp())
            }
        }
    }
}

fn env_usize(key: &str) -> Option<usize> {
    std::env::var(key).ok().and_then(|v| v.parse().ok())
}

fn env_blend_curve(key: &str) -> Option<BlendCurve> {
    match std::env::var(key).ok()?.as_str() {
        "sigmoid" | "1" => Some(BlendCurve::Sigmoid),
        "linear" | "2" => Some(BlendCurve::Linear),
        _ => None,
    }
}

/// 単位の分け方の設定。
/// P8: 初回デコードで先頭の有音オンセット前フレームをどれだけ読み飛ばすか。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OnsetSkip {
    /// 固定フレーム数。
    Fixed(usize),
    /// 音素列から推定する（破裂音の無音区間のみを保守的に飛ばす）。
    Auto,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct UnitPlanOptions {
    pub(crate) first_unit_moras: usize,
    pub(crate) unit_moras: usize,
    pub(crate) left_context_frames: usize,
    pub(crate) right_context_frames: usize,
    pub(crate) blend_frames: usize,
    pub(crate) blend_curve: BlendCurve,
    pub(crate) margin_frames: usize,
    pub(crate) first_left_margin_frames: Option<usize>,
    pub(crate) first_right_margin_frames: Option<usize>,
    /// P8: 初回デコード前の有音オンセット読み飛ばし。
    pub(crate) first_onset_skip_frames: Option<OnsetSkip>,
    /// P8: 先頭単位の `generate_full_intermediate` を局所化するときの右文脈フレーム数。
    pub(crate) first_spec_right_context_frames: Option<usize>,
    /// P8: 先頭単位の gfi 局所化で、初回区間の必要フレームに追加で確保する先読みフレーム数。
    pub(crate) first_spec_lookahead_frames: usize,
    /// P8: 2 番目の区間だけに適用するデコーダの左右マージン。
    pub(crate) second_margin_frames: Option<usize>,
    /// P8: 3 番目の区間の長さ（フレーム数）。`None`なら従来どおり `step`。
    pub(crate) third_segment_frames: Option<usize>,
    /// 初回区間の先頭で、デコードせずに PCM ゼロを出力するフレーム数。
    /// `None`なら音声特徴量の先頭無音フレーム数を自動検出する。
    pub(crate) first_skip_frames: Option<usize>,
    /// `true`なら先頭無音フレームを初回区間から分離し、独立した PCM ゼロのチャンクとして
    /// 最初に出力する（先頭音声のデコードを無音再生と重ねる）。
    pub(crate) separate_first_silence: bool,
    /// `true`なら先頭無音フレームを出力から削り、有音オンセットから始める（P5 既定）。
    pub(crate) cut_leading_silence: bool,
    /// `true`なら最初の有音サンプル（`audible_threshold_lsb` 以上）までの微小音も削る。
    pub(crate) trim_to_audible: bool,
    /// 有音オンセット判定の |sample| 閾値（LSB）。
    pub(crate) audible_threshold_lsb: i32,
    /// 先頭無音のうち出力に残すフレーム数（`cut_leading_silence`有効時のみ意味を持つ）。
    pub(crate) retain_leading_silence_frames: usize,
    /// 2 番目の区間の長さ（フレーム数）。`None`なら`first_segment_length`と同じ。
    pub(crate) second_segment_frames: Option<usize>,
    /// 初回有音チャンクの先頭に掛けるフェードインのサンプル数（24 kHz 基準）。
    pub(crate) fade_in_samples: usize,
    /// P9: オンセット・レベル補正（`VV_TTFA_P9` / `VV_TTFA_POLISH_LEVEL`）。
    pub(crate) level_polish: crate::engine::polish::LevelPolishOptions,
}

impl Default for UnitPlanOptions {
    fn default() -> Self {
        let legacy = std::env::var("VV_TTFA_UNIT_LEGACY").as_deref() == Ok("1");
        let p3 = legacy || std::env::var("VV_TTFA_P3").as_deref() == Ok("1");
        let p4 = p3 || std::env::var("VV_TTFA_P4").as_deref() == Ok("1");
        // P8 は既定で有効。`VV_TTFA_P8=0`（または `off`/`false`）で無効化できる。
        // P4/P3/UNIT_LEGACY 指定時は従来挙動を優先して P8 を切る。
        let p8_disabled = matches!(
            std::env::var("VV_TTFA_P8").ok().as_deref(),
            Some("0" | "off" | "false")
        );
        let p8 = !p4 && !p8_disabled;
        let env_off = |v: &str| matches!(v, "0" | "off" | "false");
        let env_onset_skip = || {
            match std::env::var("VV_TTFA_FIRST_ONSET_SKIP_FRAMES") {
                Ok(v) if env_off(v.trim()) => None,
                Ok(v) if v.trim().eq_ignore_ascii_case("auto") => Some(OnsetSkip::Auto),
                Ok(v) => v.trim().parse::<usize>().ok().filter(|n| *n > 0).map(OnsetSkip::Fixed),
                Err(_) if p8 => Some(OnsetSkip::Auto),
                Err(_) => None,
            }
        };
        let first_spec_right_context_frames = if p4 {
            None
        } else {
            match std::env::var("VV_TTFA_FIRST_SPEC_RIGHT_CONTEXT") {
                Ok(v) if env_off(v.trim()) => None,
                Ok(v) => v.trim().parse::<usize>().ok(),
                Err(_) if p8 => Some(24),
                Err(_) => None,
            }
        };
        let first_spec_lookahead_frames = if p4 {
            0
        } else {
            env_usize("VV_TTFA_FIRST_SPEC_LOOKAHEAD").unwrap_or(if p8 { 12 } else { 0 })
        };
        let second_margin_frames = if legacy || p4 {
            None
        } else {
            env_usize("VV_TTFA_SECOND_MARGIN").map(|m| m.min(crate::core::adjust::MARGIN))
        };
        let third_segment_frames = if legacy || p4 {
            None
        } else {
            match std::env::var("VV_TTFA_THIRD_SEGMENT_SECS")
                .ok()
                .and_then(|v| v.parse::<f64>().ok())
                .filter(|v| *v > 0.0)
            {
                Some(secs) => {
                    let n = (secs * crate::FRAME_RATE).round_ties_even() as usize;
                    (n > 0).then_some(n)
                }
                None => None,
            }
        };
        let left_context_frames = if legacy {
            LEGACY_CONTEXT_FRAMES
        } else {
            env_usize("VV_TTFA_UNIT_LEFT_CONTEXT").unwrap_or(DEFAULT_LEFT_CONTEXT_FRAMES)
        };
        let right_context_frames = if legacy {
            LEGACY_CONTEXT_FRAMES
        } else {
            env_usize("VV_TTFA_UNIT_RIGHT_CONTEXT").unwrap_or(DEFAULT_RIGHT_CONTEXT_FRAMES)
        };
        let blend_frames = if legacy {
            0
        } else {
            env_usize("VV_TTFA_UNIT_BLEND_FRAMES").unwrap_or(DEFAULT_BLEND_FRAMES)
        };
        let blend_curve =
            env_blend_curve("VV_TTFA_UNIT_BLEND_CURVE").unwrap_or(BlendCurve::Sigmoid);
        let max_margin = crate::core::adjust::MARGIN;
        let margin_frames = if legacy {
            max_margin
        } else if p4 {
            P4_MARGIN_FRAMES
        } else {
            env_usize("VV_TTFA_MARGIN")
                .unwrap_or(DEFAULT_MARGIN_FRAMES)
                .clamp(1, max_margin)
        };
        let fade_in_samples = if p4 {
            0
        } else {
            match std::env::var("VV_TTFA_FADE_IN_MS")
                .ok()
                .and_then(|v| v.parse::<f64>().ok())
            {
                Some(ms) if ms >= 0.0 => (ms * 24.0).round() as usize,
                _ => (DEFAULT_FADE_IN_MS * 24.0).round() as usize,
            }
        };
        Self {
            first_unit_moras: DEFAULT_FIRST_UNIT_MORAS,
            unit_moras: DEFAULT_UNIT_MORAS,
            left_context_frames,
            right_context_frames,
            blend_frames,
            blend_curve,
            margin_frames,
            first_left_margin_frames: if legacy {
                None
            } else if p4 {
                Some(DEFAULT_FIRST_LEFT_MARGIN_FRAMES)
            } else {
                Some(
                    env_usize("VV_TTFA_FIRST_LEFT_MARGIN")
                        .unwrap_or(DEFAULT_FIRST_LEFT_MARGIN_FRAMES)
                        .min(max_margin),
                )
            },
            first_right_margin_frames: if legacy || p4 {
                None
            } else {
                Some(
                    env_usize("VV_TTFA_FIRST_RIGHT_MARGIN")
                        .unwrap_or(P5_FIRST_RIGHT_MARGIN_FRAMES)
                        .min(max_margin),
                )
            },
            first_onset_skip_frames: env_onset_skip(),
            first_spec_right_context_frames,
            first_spec_lookahead_frames,
            second_margin_frames,
            third_segment_frames,
            first_skip_frames: if p3 {
                Some(0)
            } else {
                match std::env::var("VV_TTFA_FIRST_SKIP_FRAMES").as_deref() {
                    Ok("0") | Ok("off") => Some(0),
                    Ok("auto") | Err(_) => None,
                    Ok(v) => v.parse().ok().map(Some).unwrap_or(None),
                }
            },
            separate_first_silence: if p3 {
                false
            } else {
                match std::env::var("VV_TTFA_SEPARATE_SILENCE").as_deref() {
                    Ok("0") | Ok("off") => false,
                    _ => true,
                }
            },
            cut_leading_silence: if p4 {
                false
            } else {
                match std::env::var("VV_TTFA_CUT_LEADING_SILENCE").as_deref() {
                    Ok("0") | Ok("off") => false,
                    _ => DEFAULT_CUT_LEADING_SILENCE,
                }
            },
            trim_to_audible: if p4 {
                false
            } else {
                match std::env::var("VV_TTFA_TRIM_TO_AUDIBLE").as_deref() {
                    Ok("0") | Ok("off") => false,
                    _ => DEFAULT_TRIM_TO_AUDIBLE,
                }
            },
            audible_threshold_lsb: if p4 {
                DEFAULT_AUDIBLE_THRESHOLD_LSB
            } else {
                std::env::var("VV_TTFA_AUDIBLE_THR")
                    .ok()
                    .and_then(|v| v.parse::<i32>().ok())
                    .unwrap_or(DEFAULT_AUDIBLE_THRESHOLD_LSB)
            },
            retain_leading_silence_frames: if p4 {
                0
            } else {
                env_usize("VV_TTFA_RETAIN_LEADING_FRAMES")
                    .unwrap_or(DEFAULT_RETAIN_LEADING_SILENCE_FRAMES)
            },
            second_segment_frames: if p4 {
                None
            } else {
                let secs = std::env::var("VV_TTFA_SECOND_SEGMENT_SECS")
                    .ok()
                    .and_then(|v| v.parse::<f64>().ok())
                    .filter(|v| *v > 0.0)
                    .unwrap_or(P5_SECOND_SEGMENT_SECS);
                let n = (secs * crate::FRAME_RATE).round_ties_even() as usize;
                (n > 0).then_some(n)
            },
            fade_in_samples,
            level_polish: crate::engine::polish::PolishOptions::from_env().level,
        }
    }
}

/// どのアクセント句の後で切るかを決める。
///
/// 戻り値の各要素`k`は「先頭から`k`個のアクセント句の後で切る」ことを表す（昇順、`1..len`の範囲）。
///
/// - モーラ数を頭から数え、最初の単位は`first`以上、以降は`rest`以上たまったアクセント句の後で切る。
/// - 最後のアクセント句の後では切らない（そこは発話の終わり）。
/// - 切った結果、最後の単位が`rest / 2`モーラ未満になり、かつ区切りが 2 つ以上あるなら、最後の区切りを
///   取り消して前の単位にまとめる。
pub(crate) fn unit_cuts(mora_counts: &[usize], first: usize, rest: usize) -> Vec<usize> {
    let Some(last) = mora_counts.len().checked_sub(1) else {
        return vec![];
    };
    let mut cuts = vec![];
    let mut acc = 0;
    for (i, &n) in mora_counts[..last].iter().enumerate() {
        acc += n;
        let threshold = if cuts.is_empty() { first } else { rest };
        if acc >= threshold {
            cuts.push(i + 1);
            acc = 0;
        }
    }
    let tail: usize = mora_counts[cuts.last().copied().unwrap_or(0)..].iter().sum();
    if tail < rest / 2 && cuts.len() > 1 {
        cuts.pop();
    }
    cuts
}

/// 単位の境目のフレーム位置を返す。最初は`0`、最後は`total_frames`で、間は狭義単調増加。
///
/// `accent_phrase_end_frames[i]`は`i`番目（0始まり）のアクセント句（ポーズを含む）が終わるフレーム位置。
/// 長さが 0 になる単位は作らない。
pub(crate) fn unit_bounds(
    cuts: &[usize],
    accent_phrase_end_frames: &[usize],
    total_frames: usize,
) -> Vec<usize> {
    let mut bounds = vec![0];
    for &k in cuts {
        let frame = accent_phrase_end_frames[k - 1];
        if frame > *bounds.last().unwrap() && frame < total_frames {
            bounds.push(frame);
        }
    }
    if total_frames > 0 {
        bounds.push(total_frames);
    }
    bounds
}

#[cfg(test)]
mod tests {
    use super::{unit_bounds, unit_cuts};

    #[test]
    fn short_text_is_one_unit() {
        assert_eq!(unit_cuts(&[], 8, 16), Vec::<usize>::new());
        assert_eq!(unit_cuts(&[3], 8, 16), Vec::<usize>::new());
        assert_eq!(unit_cuts(&[3, 4], 8, 16), Vec::<usize>::new());
        // 最後のアクセント句の後では切らない
        assert_eq!(unit_cuts(&[4, 9], 8, 16), Vec::<usize>::new());
    }

    #[test]
    fn first_unit_then_larger_units() {
        // 4+4=8 で切る → 以降 16 以上で切る
        assert_eq!(unit_cuts(&[4, 4, 5, 5, 6, 5, 5, 6, 4, 8], 8, 16), [2, 5, 8]);
        // 同じ並びで最後が 4 モーラだけなら、最後の区切りを取り消して前にまとめる
        assert_eq!(unit_cuts(&[4, 4, 5, 5, 6, 5, 5, 6, 4], 8, 16), [2, 5]);
    }

    #[test]
    fn short_tail_is_merged() {
        // 最後の単位（3 モーラ）が 8 未満で、区切りが 2 つ以上 → 最後の区切りを取り消す
        assert_eq!(unit_cuts(&[8, 16, 3], 8, 16), [1]);
        // 区切りが 1 つだけなら残す（最初の単位を小さく保つため）
        assert_eq!(unit_cuts(&[8, 3], 8, 16), [1]);
        // 8 モーラちょうどならまとめない
        assert_eq!(unit_cuts(&[8, 16, 8], 8, 16), [1, 2]);
    }

    #[test]
    fn bounds_cover_all_frames_once() {
        let ends = [10, 20, 35, 50];
        assert_eq!(unit_bounds(&[1, 3], &ends, 60), [0, 10, 35, 60]);
        // 区切りなし
        assert_eq!(unit_bounds(&[], &ends, 60), [0, 60]);
        // 長さ 0 の単位は作らない
        assert_eq!(unit_bounds(&[1, 2], &[10, 10, 20], 30), [0, 10, 30]);
        assert_eq!(unit_bounds(&[], &[], 0), [0]);
    }
}
