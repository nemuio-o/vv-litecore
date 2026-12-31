//! P9: 自然さ・プロソディの仕上げ（ポーズ挿入・イントネーション整形・音量/オンセット補正）。
//!
//! - `VV_TTFA_P9=0` で完全に無効化でき、P8 と同じ挙動に戻る。
//! - `VV_TTFA_P9_PRESET=mild|balanced` で強さを切り替えられる。
//! - 句読点・既存ポーズのある文には手を付けず、無ポーズの長い連続だけに短い息継ぎを挿す。

use std::sync::LazyLock;

use typed_floats::{NonNaNFinite, PositiveFinite};

use crate::{
    AccentPhrase, AudioQuery, Mora,
    engine::{PhonemeCode, acoustic_feature_extractor::NonConsonant},
};

/// 1 セントあたりの自然対数 F0 変化量（`pitch` は自然対数 F0 スケール）。
pub(crate) const CENTS_TO_LOG: f32 = std::f32::consts::LN_2 / 1200.0; // 1/1731.234

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PolishPreset {
    Mild,
    Balanced,
}

impl PolishPreset {
    fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "mild" | "light" => Some(Self::Mild),
            "balanced" | "default" | "normal" => Some(Self::Balanced),
            _ => None,
        }
    }

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Mild => "mild",
            Self::Balanced => "balanced",
        }
    }
}

/// P9 のオーディオ側（オンセット・レベル）補正の設定。単位ストリーミングの既定値にも埋め込む。
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct LevelPolishOptions {
    pub(crate) enabled: bool,
    /// 発話全体の目標アクティブ RMS（i16 LSB 基準）。0 以下なら無効。
    pub(crate) target_rms_lsb: f32,
    pub(crate) min_gain: f32,
    pub(crate) max_gain: f32,
    /// ソフトリミッタの天井（LSB）。0 以下ならリミッタ無効。
    pub(crate) soft_limit_lsb: f32,
    /// 初回有音チャンクのオンセット直後からゲインを目標へ寄せるランプ長（ms）。
    pub(crate) onset_ramp_ms: f32,
    /// 破裂音/母音で先頭フェードを微調整する（サブ閾値の前頭区間のみ）。
    pub(crate) adaptive_onset_fade: bool,
}

impl Default for LevelPolishOptions {
    fn default() -> Self {
        Self {
            enabled: false,
            target_rms_lsb: 1400.0,
            min_gain: 0.94,
            max_gain: 1.06,
            soft_limit_lsb: 29000.0,
            onset_ramp_ms: 5.0,
            adaptive_onset_fade: true,
        }
    }
}

/// P9 全体の設定。
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PolishOptions {
    pub(crate) enabled: bool,
    pub(crate) preset: PolishPreset,
    pub(crate) pause_enabled: bool,
    pub(crate) pause_min_run_moras: usize,
    pub(crate) pause_min_run_aps: usize,
    pub(crate) pause_target_moras: usize,
    pub(crate) pause_min_gap_moras: usize,
    pub(crate) pause_secs: f32,
    /// 挿入ポーズ直前の句末下降量（セント、正の値で下げる）。
    pub(crate) pause_final_lower_cents: f32,
    pub(crate) pause_final_lower_moras: usize,
    /// 挿入ポーズ直後の句頭リセット量（セント、正の値で上げる）。
    pub(crate) pause_start_reset_cents: f32,
    pub(crate) pause_start_reset_moras: usize,
    pub(crate) contour_enabled: bool,
    pub(crate) contour_range_scale: f32,
    pub(crate) contour_smooth: f32,
    /// 長い連続区間における下降（declination）の合計量（セント）。
    pub(crate) contour_declination_cents: f32,
    pub(crate) intonation_scale_mul: Option<f32>,
    pub(crate) level: LevelPolishOptions,
}

impl Default for PolishOptions {
    fn default() -> Self {
        Self::preset(PolishPreset::Balanced, false)
    }
}

fn env_off(v: &str) -> bool {
    matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "none")
}

fn env_truthy(v: &str) -> bool {
    matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes")
}

fn env_f32(key: &str) -> Option<f32> {
    std::env::var(key)
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
}

fn env_usize(key: &str) -> Option<usize> {
    std::env::var(key)
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
}

/// P8/P4/P3/UNIT_LEGACY の状態から P9 の既定有効/無効を決める。
fn p9_enabled_from_env() -> bool {
    let legacy = std::env::var("VV_TTFA_UNIT_LEGACY").as_deref() == Ok("1");
    let p3 = legacy || std::env::var("VV_TTFA_P3").as_deref() == Ok("1");
    let p4 = p3 || std::env::var("VV_TTFA_P4").as_deref() == Ok("1");
    if p4 {
        return false;
    }
    let p8_disabled = matches!(
        std::env::var("VV_TTFA_P8").ok().as_deref(),
        Some(v) if env_off(v)
    );
    match std::env::var("VV_TTFA_P9") {
        Ok(v) if env_off(&v) => false,
        Ok(v) if env_truthy(&v) => true,
        _ => !p8_disabled,
    }
}

impl PolishOptions {
    pub(crate) fn preset(preset: PolishPreset, enabled: bool) -> Self {
        let (
            pause_min_run_moras,
            pause_min_run_aps,
            pause_target_moras,
            pause_secs,
            pause_final_lower_cents,
            pause_final_lower_moras,
            pause_start_reset_cents,
            pause_start_reset_moras,
            contour_range_scale,
            contour_smooth,
            contour_declination_cents,
            min_gain,
            max_gain,
        ) = match preset {
            PolishPreset::Mild => (
                18usize, 4usize, 18usize, 0.06f32, 20.0f32, 1usize, 10.0f32, 1usize, 0.98f32,
                0.08f32, 55.0f32, 0.97f32, 1.03f32,
            ),
            PolishPreset::Balanced => (
                16usize, 4usize, 16usize, 0.075f32, 32.0f32, 2usize, 20.0f32, 2usize, 0.960f32,
                0.12f32, 28.0f32, 0.94f32, 1.06f32,
            ),
        };
        Self {
            enabled,
            preset,
            // Mild では無句読点長文への裸の pause_mora 挿入を既定 OFF にし、
            // 不自然な途中無音穴・二重ギャップを防止する（VV_TTFA_P9_PAUSES=1 で有効化可）。
            pause_enabled: matches!(preset, PolishPreset::Balanced),
            pause_min_run_moras,
            pause_min_run_aps,
            pause_target_moras,
            pause_min_gap_moras: 4,
            pause_secs,
            pause_final_lower_cents,
            pause_final_lower_moras,
            pause_start_reset_cents,
            pause_start_reset_moras,
            contour_enabled: true,
            contour_range_scale,
            contour_smooth,
            contour_declination_cents,
            intonation_scale_mul: None,
            level: LevelPolishOptions {
                enabled: true,
                target_rms_lsb: 1400.0,
                min_gain,
                max_gain,
                soft_limit_lsb: 29000.0,
                onset_ramp_ms: 5.0,
                adaptive_onset_fade: true,
            },
        }
    }

    pub(crate) fn off() -> Self {
        let mut o = Self::preset(PolishPreset::Balanced, false);
        o.pause_enabled = false;
        o.contour_enabled = false;
        o.level.enabled = false;
        o
    }

    /// 環境変数から設定を読む（プロセス起動後に固定されるため `OnceLock` でキャッシュ）。
    pub(crate) fn from_env() -> Self {
        static CACHED: LazyLock<PolishOptions> = LazyLock::new(PolishOptions::read_from_env);
        *CACHED
    }

    fn read_from_env() -> Self {
        let enabled = p9_enabled_from_env();
        if !enabled {
            return Self::off();
        }
        let preset = std::env::var("VV_TTFA_P9_PRESET")
            .ok()
            .and_then(|v| PolishPreset::parse(&v))
            .unwrap_or(PolishPreset::Mild);
        let mut o = Self::preset(preset, true);

        if let Ok(v) = std::env::var("VV_TTFA_P9_PAUSES") {
            o.pause_enabled = !env_off(&v);
        }
        if let Some(v) = env_usize("VV_TTFA_P9_PAUSE_MIN_MORAS") {
            o.pause_min_run_moras = v;
        }
        if let Some(v) = env_usize("VV_TTFA_P9_PAUSE_MIN_APS") {
            o.pause_min_run_aps = v;
        }
        if let Some(v) = env_usize("VV_TTFA_P9_PAUSE_TARGET_MORAS") {
            o.pause_target_moras = v.max(1);
        }
        if let Some(v) = env_usize("VV_TTFA_P9_PAUSE_MIN_GAP") {
            o.pause_min_gap_moras = v;
        }
        if let Some(v) = env_f32("VV_TTFA_P9_PAUSE_SECS") {
            if v > 0.0 {
                o.pause_secs = v;
            }
        }
        if let Some(v) = env_f32("VV_TTFA_P9_PAUSE_FINAL_LOWER_CENTS") {
            if (0.0..=300.0).contains(&v) {
                o.pause_final_lower_cents = v;
            }
        }
        if let Some(v) = env_usize("VV_TTFA_P9_PAUSE_FINAL_LOWER_MORAS") {
            o.pause_final_lower_moras = v;
        }
        if let Some(v) = env_f32("VV_TTFA_P9_PAUSE_START_RESET_CENTS") {
            if (0.0..=300.0).contains(&v) {
                o.pause_start_reset_cents = v;
            }
        }
        if let Some(v) = env_usize("VV_TTFA_P9_PAUSE_START_RESET_MORAS") {
            o.pause_start_reset_moras = v;
        }

        if let Ok(v) = std::env::var("VV_TTFA_P9_CONTOUR") {
            o.contour_enabled = !env_off(&v);
        }
        if let Some(v) = env_f32("VV_TTFA_P9_RANGE_SCALE") {
            if v > 0.0 {
                o.contour_range_scale = v;
            }
        }
        if let Some(v) = env_f32("VV_TTFA_P9_SMOOTH") {
            o.contour_smooth = v.clamp(0.0, 0.5);
        }
        if let Some(v) = env_f32("VV_TTFA_P9_DECLINATION_CENTS") {
            o.contour_declination_cents = v.clamp(0.0, 300.0);
        }
        if let Some(v) = env_f32("VV_TTFA_P9_INTONATION_SCALE") {
            if v > 0.0 {
                o.intonation_scale_mul = Some(v);
            }
        }

        // レベル/オンセット補正: `VV_TTFA_POLISH_LEVEL`（別名 `VV_TTFA_P9_LEVEL`）。
        // `0/off` で無効、数値なら目標 RMS（LSB）、それ以外の truthy/未設定なら既定値。
        let level_env = std::env::var("VV_TTFA_POLISH_LEVEL")
            .or_else(|_| std::env::var("VV_TTFA_P9_LEVEL"));
        match level_env {
            Ok(v) => {
                let t = v.trim();
                if env_off(t) {
                    o.level.enabled = false;
                } else if let Ok(rms) = t.parse::<f32>() {
                    if rms.is_finite() && rms > 0.0 {
                        o.level.target_rms_lsb = rms;
                        o.level.enabled = true;
                    }
                } else if env_truthy(t) {
                    o.level.enabled = true;
                }
            }
            Err(_) => {}
        }
        if let Some(v) = env_f32("VV_TTFA_P9_LEVEL_TARGET_RMS") {
            if v > 0.0 {
                o.level.target_rms_lsb = v;
            }
        }
        if let Some(v) = env_f32("VV_TTFA_P9_LEVEL_MIN_GAIN") {
            if v > 0.0 {
                o.level.min_gain = v;
            }
        }
        if let Some(v) = env_f32("VV_TTFA_P9_LEVEL_MAX_GAIN") {
            if v > 0.0 {
                o.level.max_gain = v;
            }
        }
        if o.level.min_gain > o.level.max_gain {
            std::mem::swap(&mut o.level.min_gain, &mut o.level.max_gain);
        }
        if let Some(v) = env_f32("VV_TTFA_P9_LEVEL_SOFT_LIMIT") {
            o.level.soft_limit_lsb = v.max(0.0);
        }
        if let Some(v) = env_f32("VV_TTFA_P9_LEVEL_RAMP_MS") {
            o.level.onset_ramp_ms = v.clamp(0.0, 50.0);
        }
        if let Ok(v) = std::env::var("VV_TTFA_P9_LEVEL_ADAPTIVE_FADE") {
            o.level.adaptive_onset_fade = !env_off(&v);
        }
        o
    }

    pub(crate) fn trace() -> bool {
        static TRACE: LazyLock<bool> =
            LazyLock::new(|| std::env::var("VV_TTFA_P9_TRACE").as_deref() == Ok("1"));
        *TRACE
    }
}

/// 挿入ポーズの境界種別（疑似句点 / 強読点 / 中読点 / 弱読点）。
/// 種別に応じて「読まない時間（ポーズ長）」と直前ピッチの落とし幅に自然な差をつける。
/// 疑似句点でも不自然に長くなりすぎないよう上限を抑え、4 段階でリズミカルに区切る。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PauseKind {
    /// 文末終止に相当する疑似句点（`マシタ` / `マセン` / `マス` / `デス` / `ダッタ` / `ダロウ` 等）。
    SentenceLike,
    /// 接続助詞・条件・理由などの強めの節境界（`ノデ` / `ノニ` / `カラ` / `ケド` / `バ` / `タメ` 等）。
    StrongClause,
    /// 主題・連用中止・主格などの中程度の読点（`ワ` / `テ` / `デ` / `ガ` / `モ`）。
    MidPause,
    /// 副助詞・格助詞などの軽めの息継ぎ（`ニ` / `ト` / `ヘ` / `トカ` / `ナド` / `ダケ` 等）。
    LightPause,
}

impl PauseKind {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::SentenceLike => "sentence_like",
            Self::StrongClause => "strong_clause",
            Self::MidPause => "mid_pause",
            Self::LightPause => "light_pause",
        }
    }

    /// 基準 `base_secs`（`mild=0.06`, `balanced=0.075`）に対する 4 段階のポーズ秒数。
    /// `post-predict` 挿入で新文リセットを起きなくしつつ、控えめな呼吸間を入れる。
    pub(crate) fn pause_secs(self, base_secs: f32) -> f32 {
        let base = if base_secs.is_finite() && base_secs > 0.0 {
            base_secs
        } else {
            0.06
        };
        let mul = match self {
            Self::SentenceLike => 1.67, // mild: ~0.100s / balanced: ~0.125s
            Self::StrongClause => 1.00, // mild: ~0.060s / balanced: ~0.075s
            Self::MidPause => 0.72,     // mild: ~0.043s / balanced: ~0.054s
            Self::LightPause => 0.55,   // mild: ~0.033s / balanced: ~0.041s
        };
        (base * mul).clamp(0.03, 0.20)
    }

    /// ポーズ直前のピッチ下げ幅（セント）：`(尻上がり時の下げ幅, 元々下降時の下げ幅)`。
    /// モデルの自然な抑揚を壊さないよう、元々下降している場合は追加下げを最小限に留める。
    #[cfg(test)]
    pub(crate) fn final_drop_cents(self) -> (f32, f32) {
        match self {
            Self::SentenceLike => (32.0, 10.0),
            Self::StrongClause => (18.0, 4.0),
            Self::MidPause => (10.0, 0.0),
            Self::LightPause => (6.0, 0.0),
        }
    }
}

/// Open JTalk の NJD 形態素情報から算出したアクセント句境界ヒント。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BoundaryHint {
    pub(crate) score: i32,
    pub(crate) kind: PauseKind,
    pub(crate) auto_comma: bool,
}

std::thread_local! {
    static LAST_BOUNDARY_HINTS: std::cell::RefCell<Vec<BoundaryHint>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

pub(crate) fn set_last_boundary_hints(hints: Vec<BoundaryHint>) {
    LAST_BOUNDARY_HINTS.with(|cell| {
        *cell.borrow_mut() = hints;
    });
}

pub(crate) fn take_last_boundary_hints() -> Vec<BoundaryHint> {
    LAST_BOUNDARY_HINTS.with(|cell| std::mem::take(&mut *cell.borrow_mut()))
}

/// 挿入ポーズの記録（トレース・テスト用）。
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PauseInsertion {
    /// このポーズを後ろに付けたアクセント句の元のインデックス。
    pub(crate) phrase_index: usize,
    /// 発話先頭からのモーラ数（ポーズを除く）。
    pub(crate) mora_offset: usize,
    /// 直前のポーズ（または先頭）からのモーラ数。
    pub(crate) moras_since_prev: usize,
    /// このポーズより後ろに残るモーラ数。
    pub(crate) moras_after: usize,
    /// 助詞・節末らしい境界か。
    pub(crate) particle_like: bool,
    /// 境界種別（疑似句点 / 強読点 / 弱読点）。
    pub(crate) kind: PauseKind,
    pub(crate) pause_secs: f32,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct PolishReport {
    pub(crate) inserted_pauses: Vec<PauseInsertion>,
    pub(crate) contour_long_run: bool,
    pub(crate) run_moras: usize,
    pub(crate) run_aps: usize,
}

/// アクセント句末尾の日本語節境界スコアと種別を判定する（ゼロアロケーション）。
/// 末尾最大 4 モーラだけをスタックバッファへ結合して判定する。
fn classify_clause_boundary(ap: &AccentPhrase) -> (i32, PauseKind) {
    let moras = &ap.moras;
    if moras.is_empty() {
        return (0, PauseKind::LightPause);
    }
    let tail_start = moras.len().saturating_sub(4);
    let mut buf = [0u8; 64];
    let mut len = 0usize;
    for m in &moras[tail_start..] {
        let bytes = m.text.as_bytes();
        if len + bytes.len() <= buf.len() {
            buf[len..len + bytes.len()].copy_from_slice(bytes);
            len += bytes.len();
        }
    }
    let tail = std::str::from_utf8(&buf[..len]).unwrap_or("");

    // 分断してはいけない連体修飾・慣用表現の末尾
    const AVOID_TWO: &[&str] = &["カモ", "コトニ", "タメニ", "タメノ", "ヨオナ", "ヨオニ"];
    if AVOID_TWO.iter().any(|suf| tail.ends_with(suf)) {
        return (-120, PauseKind::LightPause);
    }
    // 疑似句点（文末終止・丁寧体・推量相当）：最も明確な区切り（ただし長すぎない ~0.30s）
    const SENTENCE_END: &[&str] = &[
        "マシタ", "マセン", "デシタ", "マス", "デス", "ダッタ", "デアリ",
        "ダロウ", "ダロオ", "デショウ", "デショオ", "ナノダ", "ナンダ",
        "ヨネ", "ネエ", "カシラ", "マショウ", "マショオ",
    ];
    if SENTENCE_END.iter().any(|suf| tail.ends_with(suf)) {
        return (115, PauseKind::SentenceLike);
    }
    // 強い節境界（接続助詞・逆接・理由・条件・対比）
    const STRONG_MULTI: &[&str] = &[
        "ノデ", "ノニ", "カラ", "ケレドモ", "ケレド", "ケド", "ナガラ",
        "タラ", "ナラ", "テカラ", "ヨリ", "デワ", "ニワ", "デモ", "シテ",
        "モノノ", "トコロ", "クセニ", "タメ", "ツツ", "マデ", "ヤラ",
    ];
    if STRONG_MULTI.iter().any(|suf| tail.ends_with(suf)) {
        return (100, PauseKind::StrongClause);
    }
    // 軽めの副助詞（並列・限定・例示）：短い息継ぎ
    const LIGHT_MULTI: &[&str] = &["トカ", "ナド", "ダケ", "ホド", "クライ", "グライ", "バカリ"];
    if LIGHT_MULTI.iter().any(|suf| tail.ends_with(suf)) {
        return (40, PauseKind::LightPause);
    }
    let last = moras.last().map(|m| m.text.as_str()).unwrap_or("");
    // 強い単モーラ接続助詞
    if matches!(last, "バ") {
        return (100, PauseKind::StrongClause);
    }
    // 主題（発音カタカナの「ワ」）や自然な連用・格助詞（中程度の間）
    if matches!(last, "ワ" | "テ" | "デ") {
        return (65, PauseKind::MidPause);
    }
    // 「ガ」は接続助詞にも主格助詞にもなるため控えめにする
    if matches!(last, "ガ" | "モ") {
        return (50, PauseKind::MidPause);
    }
    if matches!(last, "ニ" | "ト" | "ヘ" | "シ") {
        return (35, PauseKind::LightPause);
    }
    // 並列の「〜や〜」や目的格「〜を」は分断を避ける
    if matches!(last, "ヤ") {
        return (-40, PauseKind::LightPause);
    }
    if matches!(last, "オ") {
        return (-60, PauseKind::LightPause);
    }
    // 連体修飾で後ろの名詞に強く結びつく末尾
    if matches!(last, "ノ" | "ナ" | "タ" | "ル" | "イ") {
        return (-100, PauseKind::LightPause);
    }
    (0, PauseKind::LightPause)
}

fn is_plosive_phoneme_code(code: usize) -> bool {
    matches!(code, 8 | 9 | 10 | 12 | 13 | 16 | 17 | 18 | 22 | 23 | 24 | 25 | 31 | 32 | 37 | 38 | 39)
}

/// 音素列の先頭（無音を除く）が破裂音・破擦音か。
pub(crate) fn onset_is_plosive(
    phoneme: &[[f32; PhonemeCode::num_phoneme()]],
    leading: usize,
) -> bool {
    let Some(row) = phoneme.get(leading) else {
        return false;
    };
    let code = row
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .map(|(i, _)| i)
        .unwrap_or(0);
    is_plosive_phoneme_code(code)
}

fn make_pause_mora(secs: f32) -> Mora {
    let secs = if secs.is_finite() && secs > 0.0 {
        secs.min(1.0)
    } else {
        0.12
    };
    let vowel_length = PositiveFinite::<f32>::try_from(secs)
        .unwrap_or_else(|_| PositiveFinite::<f32>::try_from(0.12).expect("0.12 is positive"));
    let pitch = NonNaNFinite::<f32>::try_from(0.0).expect("0.0 is finite");
    Mora {
        text: "、".to_owned(),
        consonant: None,
        consonant_length: None,
        vowel: NonConsonant::MorablePau,
        vowel_length,
        pitch,
    }
}

fn clamp_pitch(v: f32) -> Option<NonNaNFinite<f32>> {
    if v.is_finite() && v > 0.0 {
        // pitch は自然対数 F0 スケール（おおよそ 3.9=50Hz 〜 6.9=1000Hz）。
        NonNaNFinite::<f32>::try_from(v.clamp(2.5, 9.5)).ok()
    } else {
        None
    }
}

/// 長い無ポーズ区間の検出とポーズ挿入。
///
/// 既存の `pause_mora` が 1 つでもある文（句読点のある文）には一切手を付けない。
/// 無ポーズの長文だけを対象に、アクセント句境界に短い `pause_mora` を挿す。
fn insert_pauses(
    accent_phrases: &mut Vec<AccentPhrase>,
    opts: &PolishOptions,
    hints: &[BoundaryHint],
) -> (Vec<PauseInsertion>, bool, usize, usize) {
    let use_hints = hints.len() == accent_phrases.len();
    let classify = |i: usize, ap: &AccentPhrase| -> (i32, PauseKind) {
        if use_hints {
            (hints[i].score, hints[i].kind)
        } else {
            classify_clause_boundary(ap)
        }
    };
    let n = accent_phrases.len();
    if n < 2 || accent_phrases.iter().any(|ap| ap.pause_mora.is_some()) {
        let moras: usize = accent_phrases.iter().map(|ap| ap.moras.len()).sum();
        return (Vec::new(), false, moras, n);
    }
    // 疑問文の上昇・読みを崩さないため、疑問系の連続にはポーズを挿さない。
    if accent_phrases.iter().any(|ap| ap.is_interrogative) {
        let moras: usize = accent_phrases.iter().map(|ap| ap.moras.len()).sum();
        return (Vec::new(), false, moras, n);
    }
    let total_moras: usize = accent_phrases.iter().map(|ap| ap.moras.len()).sum();
    let total_aps = n;
    let triggered = total_moras >= opts.pause_min_run_moras
        || (total_aps >= opts.pause_min_run_aps && total_moras >= opts.pause_target_moras);
    if !triggered {
        return (Vec::new(), false, total_moras, total_aps);
    }
    if !opts.pause_enabled {
        return (Vec::new(), true, total_moras, total_aps);
    }

    let target = opts.pause_target_moras.max(1);
    let min_tail_strong = opts.pause_min_gap_moras.max(10);
    let min_tail_normal = opts.pause_min_gap_moras.max(14);
    let min_seg = target.saturating_sub(8).max(10);
    let max_seg = target + 8;
    let mut insert_after: Vec<Option<PauseKind>> = vec![None; n];
    let mut insertions = Vec::new();

    let mut start_idx = 0usize;
    let mut prefix_moras = 0usize;
    while start_idx + 1 < n {
        let rem_from_start = total_moras.saturating_sub(prefix_moras);
        if rem_from_start < min_seg + min_tail_strong {
            break;
        }
        // [min_seg, max_seg] のウィンドウ内で最も自然な節境界（bscore >= 35）を探す。
        let mut best: Option<(i32, usize, usize, usize, PauseKind)> = None;
        let mut best_wide: Option<(i32, usize, usize, usize, PauseKind)> = None;
        let mut seg_moras = 0usize;
        for i in start_idx..n - 1 {
            seg_moras += accent_phrases[i].moras.len();
            let remaining = total_moras.saturating_sub(prefix_moras + seg_moras);
            if remaining < min_tail_strong {
                break;
            }
            if seg_moras < min_seg {
                continue;
            }
            if seg_moras > max_seg + 8 {
                break;
            }
            let (bscore, kind) = classify(i, &accent_phrases[i]);
            if bscore < 50 {
                continue;
            }
            if bscore < 100 && remaining < min_tail_normal {
                continue;
            }
            let dist_pen = ((seg_moras as i32 - target as i32).abs()) * 2;
            let total_score = bscore - dist_pen;
            if seg_moras <= max_seg {
                if best.is_none_or(|(bs, _, _, _, _)| total_score > bs) {
                    best = Some((total_score, i, seg_moras, remaining, kind));
                }
            } else {
                if best_wide.is_none_or(|(bs, _, _, _, _)| total_score > bs) {
                    best_wide = Some((total_score, i, seg_moras, remaining, kind));
                }
            }
        }
        let chosen = best.or(best_wide);
        let Some((_, idx, seg_m, remaining, kind)) = chosen else {
            break;
        };
        let p_secs = kind.pause_secs(opts.pause_secs);
        insert_after[idx] = Some(kind);
        prefix_moras += seg_m;
        insertions.push(PauseInsertion {
            phrase_index: idx,
            mora_offset: prefix_moras,
            moras_since_prev: seg_m,
            moras_after: remaining,
            particle_like: classify(idx, &accent_phrases[idx]).0 >= 35,
            kind,
            pause_secs: p_secs,
        });
        start_idx = idx + 1;
    }

    // トリガされた長区間なのに通常ウィンドウで 1 つも選べなかった場合のみ中央寄りの最良境界に 1 箇所挿す。
    if insertions.is_empty() {
        let mut acc = 0usize;
        let mut best: Option<(i32, usize, usize, usize, PauseKind)> = None;
        for i in 0..n - 1 {
            acc += accent_phrases[i].moras.len();
            let remaining = total_moras.saturating_sub(acc);
            if remaining < opts.pause_min_gap_moras.max(1) || acc < opts.pause_min_gap_moras.max(1) {
                continue;
            }
            let (bscore, kind) = classify(i, &accent_phrases[i]);
            let score = bscore - ((acc as i32 - target as i32).abs()) * 2;
            if best.is_none_or(|(bs, _, _, _, _)| score > bs) {
                best = Some((score, i, acc, remaining, kind));
            }
        }
        if let Some((_, i, acc, remaining, kind)) = best {
            let p_secs = kind.pause_secs(opts.pause_secs);
            insert_after[i] = Some(kind);
            insertions.push(PauseInsertion {
                phrase_index: i,
                mora_offset: acc,
                moras_since_prev: acc,
                moras_after: remaining,
                particle_like: classify(i, &accent_phrases[i]).0 >= 35,
                kind,
                pause_secs: p_secs,
            });
        }
    }

    let final_vowel_scale = match opts.preset {
        // モデルの予測母音長と自然なイントネーションをそのまま保つ
        PolishPreset::Mild => 1.0f32,
        PolishPreset::Balanced => 1.12f32,
    };
    for (i, kind_opt) in insert_after.iter().enumerate() {
        if let Some(kind) = kind_opt {
            if final_vowel_scale > 1.0 {
                if let Some(last) = accent_phrases[i].moras.last_mut() {
                    if f32::from(last.pitch) > 0.0 {
                        let cur = last.vowel_length.get();
                        let next = (cur * final_vowel_scale).clamp(cur, 0.20);
                        if let Ok(pf) = PositiveFinite::<f32>::try_from(next) {
                            last.vowel_length = pf;
                        }
                    }
                }
            }
            accent_phrases[i].pause_mora = Some(make_pause_mora(kind.pause_secs(opts.pause_secs)));
        }
    }
    (insertions, true, total_moras, total_aps)
}

/// 長い無ポーズ区間のイントネーション整形。
///
/// 1. ゆるやかな下降（declination）
/// 2. 有声モーラの局所スムージング（過度なスパイクの緩和）
/// 3. 句内ピッチレンジの緩やかな圧縮（平ら/トゲトゲの均し）
/// 4. 挿入ポーズ直前の句末下降と直後のピッチリセット
fn shape_intonation(
    accent_phrases: &mut [AccentPhrase],
    inserted_after: &[bool],
    total_moras: usize,
    opts: &PolishOptions,
) {
    if !opts.contour_enabled || accent_phrases.is_empty() {
        return;
    }
    let declination_log = opts.contour_declination_cents.clamp(0.0, 300.0) * CENTS_TO_LOG;
    let smooth = opts.contour_smooth.clamp(0.0, 0.5);
    let range_scale = opts.contour_range_scale.clamp(0.5, 1.2);

    // 1) declination: 発話先頭からのモーラ進捗に応じて緩やかに下げる（対数 F0 に加算）。
    let mut pos = 0usize;
    let denom = total_moras.saturating_sub(1).max(1) as f32;
    for ap in accent_phrases.iter_mut() {
        for mora in ap.moras.iter_mut() {
            let mut p = f32::from(mora.pitch);
            if p > 0.0 && declination_log > 0.0 {
                let progress = (pos as f32 / denom).clamp(0.0, 1.0);
                p -= declination_log * progress;
                if let Some(np) = clamp_pitch(p) {
                    mora.pitch = np;
                }
            }
            pos += 1;
        }
    }

    // 2) 局所スムージング + 3) 句内レンジ圧縮（1 パスずつ）
    for ap in accent_phrases.iter_mut() {
        let mut voiced: Vec<usize> = ap
            .moras
            .iter()
            .enumerate()
            .filter(|(_, m)| f32::from(m.pitch) > 0.0)
            .map(|(i, _)| i)
            .collect();
        if voiced.is_empty() {
            continue;
        }
        // 疑問文の末尾上昇は触らない。
        let keep_last = ap.is_interrogative;
        let n_voiced = voiced.len();
        if smooth > 0.0 && n_voiced >= 3 {
            let orig: Vec<f32> = voiced.iter().map(|&i| f32::from(ap.moras[i].pitch)).collect();
            let end = if keep_last { n_voiced - 1 } else { n_voiced };
            if end >= 3 {
                for k in 1..end - 1 {
                    let avg = 0.5 * (orig[k - 1] + orig[k + 1]);
                    let new_p = orig[k] + smooth * (avg - orig[k]);
                    if let Some(np) = clamp_pitch(new_p) {
                        ap.moras[voiced[k]].pitch = np;
                    }
                }
            }
        }
        if (range_scale - 1.0).abs() > 1e-6 && n_voiced >= 2 {
            let mean = voiced
                .iter()
                .map(|&i| f32::from(ap.moras[i].pitch))
                .sum::<f32>()
                / n_voiced as f32;
            let end = if keep_last { n_voiced - 1 } else { n_voiced };
            for &idx in &voiced[..end] {
                let p = f32::from(ap.moras[idx].pitch);
                let new_p = mean + (p - mean) * range_scale;
                if let Some(np) = clamp_pitch(new_p) {
                    ap.moras[idx].pitch = np;
                }
            }
        }
        voiced.clear();
    }

    // 4) 挿入ポーズ周りの句末下降・句頭リセット（セント → 対数 F0 加算）。
    let lower_log = opts.pause_final_lower_cents.clamp(0.0, 300.0) * CENTS_TO_LOG;
    let reset_log = opts.pause_start_reset_cents.clamp(0.0, 300.0) * CENTS_TO_LOG;
    let m_lower = opts.pause_final_lower_moras;
    let m_reset = opts.pause_start_reset_moras;

    for i in 0..accent_phrases.len() {
        if inserted_after.get(i).copied().unwrap_or(false) && m_lower > 0 && lower_log > 0.0 {
            let mut k = 0usize;
            for mora in accent_phrases[i].moras.iter_mut().rev() {
                let p = f32::from(mora.pitch);
                if p <= 0.0 {
                    continue;
                }
                if k >= m_lower {
                    break;
                }
                let w = (m_lower - k) as f32 / m_lower as f32;
                if let Some(np) = clamp_pitch(p - lower_log * w) {
                    mora.pitch = np;
                }
                k += 1;
            }
        }
        let after_inserted = i > 0 && inserted_after.get(i - 1).copied().unwrap_or(false);
        if after_inserted && m_reset > 0 && reset_log > 0.0 {
            let mut k = 0usize;
            for mora in accent_phrases[i].moras.iter_mut() {
                let p = f32::from(mora.pitch);
                if p <= 0.0 {
                    continue;
                }
                if k >= m_reset {
                    break;
                }
                let w = (m_reset - k) as f32 / m_reset as f32;
                if let Some(np) = clamp_pitch(p + reset_log * w) {
                    mora.pitch = np;
                }
                k += 1;
            }
        }
    }
}

/// `accent_phrases` に P9 のクエリ側補正（ポーズ挿入・イントネーション整形）を適用する。
pub(crate) fn polish_accent_phrases(
    accent_phrases: &mut Vec<AccentPhrase>,
    opts: &PolishOptions,
) -> PolishReport {
    if !opts.enabled {
        return PolishReport::default();
    }
    let (insertions, long_run, total_moras, total_aps) = insert_pauses(accent_phrases, opts, &[]);
    let mut inserted_after = vec![false; accent_phrases.len()];
    for ins in &insertions {
        if ins.phrase_index < inserted_after.len() {
            inserted_after[ins.phrase_index] = true;
        }
    }
    if long_run && total_moras > 0 {
        shape_intonation(accent_phrases, &inserted_after, total_moras, opts);
    }
    PolishReport {
        inserted_pauses: insertions,
        contour_long_run: long_run,
        run_moras: total_moras,
        run_aps: total_aps,
    }
}

/// `AudioQuery` に P9 のクエリ側補正を適用する。`intonation_scale` の任意倍率も反映。

/// 自動挿入された読点（`hint.auto_comma == true`）だけを対象に、
/// 人間の自然な階層（強接続: 200〜280ms + 直前母音1.10x、軽接続: 130〜180ms + 直前母音1.18x）に整える。
/// ユーザーが書いた読点や文末句点には一切触れない。
pub(crate) fn shape_auto_comma_pauses(accent_phrases: &mut [AccentPhrase], hints: &[BoundaryHint]) {
    if hints.len() != accent_phrases.len() {
        return;
    }
    for (ap, hint) in accent_phrases.iter_mut().zip(hints.iter()) {
        if !hint.auto_comma {
            continue;
        }
        let Some(pm) = ap.pause_mora.as_mut() else {
            continue;
        };
        let (pause_mul, pause_min, pause_max, vowel_mul, vowel_cap) = match hint.kind {
            PauseKind::SentenceLike => continue,
            PauseKind::StrongClause => (0.65f32, 0.20f32, 0.28f32, 1.10f32, 0.18f32),
            PauseKind::MidPause | PauseKind::LightPause => {
                (0.42f32, 0.13f32, 0.18f32, 1.18f32, 0.19f32)
            }
        };
        let cur_pause = pm.vowel_length.get();
        let target_pause = (cur_pause * pause_mul).clamp(pause_min, pause_max);
        if let Ok(pf) = PositiveFinite::<f32>::try_from(target_pause) {
            pm.vowel_length = pf;
        }
        if let Some(last) = ap.moras.iter_mut().rev().find(|m| f32::from(m.pitch) > 0.0) {
            let cur_v = last.vowel_length.get();
            let next_v = (cur_v * vowel_mul).clamp(cur_v, vowel_cap);
            if let Ok(pf) = PositiveFinite::<f32>::try_from(next_v) {
                last.vowel_length = pf;
            }
        }
    }
}

/// `replace_mora_data`（`predict_duration` + `predict_intonation`）の **後に**
/// 無句読点長文の抑揚整形（`shape_intonation`：緩やかな下降 declination・スムージング）を行い、
/// `opts.pause_enabled` が有効な場合のみ Open JTalk の NJD 形態素ヒントで `pause_mora` を挿入する。
pub(crate) fn insert_pauses_post_predict_with_hints(
    query: &mut AudioQuery,
    opts: &PolishOptions,
    hints: &[BoundaryHint],
) -> PolishReport {
    if !opts.enabled {
        return PolishReport::default();
    }
    shape_auto_comma_pauses(&mut query.accent_phrases, hints);
    let (inserted_pauses, triggered, run_moras, run_aps) =
        insert_pauses(&mut query.accent_phrases, opts, hints);
    if triggered && run_moras > 0 && opts.contour_enabled {
        let mut inserted_after = vec![false; query.accent_phrases.len()];
        for ins in &inserted_pauses {
            if ins.phrase_index < inserted_after.len() {
                inserted_after[ins.phrase_index] = true;
            }
        }
        shape_intonation(&mut query.accent_phrases, &inserted_after, run_moras, opts);
    }
    if let Some(mul) = opts.intonation_scale_mul {
        let s = f32::from(query.intonation_scale) * mul;
        if s.is_finite() && s >= 0.0 {
            if let Ok(v) = NonNaNFinite::<f32>::try_from(s) {
                query.intonation_scale = v;
            }
        }
    }
    PolishReport {
        inserted_pauses,
        contour_long_run: triggered,
        run_moras,
        run_aps,
    }
}

/// `insert_pauses_pre_predict` → `replace_mora_data` 後の仕上げ（テスト互換用に保持）。
#[cfg(test)]
pub(crate) fn finalize_pre_predicted_query(
    query: &mut AudioQuery,
    opts: &PolishOptions,
    report: &mut PolishReport,
) {
    for ins in &mut report.inserted_pauses {
        let target_secs = ins.kind.pause_secs(opts.pause_secs);
        let (rise_drop_cents, mild_drop_cents) = ins.kind.final_drop_cents();
        let drop_log = rise_drop_cents * CENTS_TO_LOG;
        let mild_drop_log = mild_drop_cents * CENTS_TO_LOG;

        let prev_ap_last_voiced = query
            .accent_phrases
            .get(..ins.phrase_index)
            .and_then(|prev_aps| {
                prev_aps.iter().rev().find_map(|pap| {
                    pap.moras
                        .iter()
                        .rev()
                        .map(|m| f32::from(m.pitch))
                        .find(|&p| p > 0.0)
                })
            });
        if let Some(ap) = query.accent_phrases.get_mut(ins.phrase_index) {
            if let Some(pm) = ap.pause_mora.as_mut() {
                if let Ok(pf) = PositiveFinite::<f32>::try_from(target_secs) {
                    pm.vowel_length = pf;
                }
                ins.pause_secs = pm.vowel_length.get();
            }
            // pre_predict でモデルが直前母音を過剰に引き伸ばすのを防ぐ（間延び対策）
            if let Some(last) = ap.moras.last_mut() {
                let cap = match ins.kind {
                    PauseKind::SentenceLike => 0.16,
                    PauseKind::StrongClause => 0.14,
                    PauseKind::MidPause => 0.12,
                    PauseKind::LightPause => 0.11,
                };
                if last.vowel_length.get() > cap {
                    if let Ok(pf) = PositiveFinite::<f32>::try_from(cap) {
                        last.vowel_length = pf;
                    }
                }
            }
            // ゼロアロケーションで末尾から最大 2 個の有声モーラを拾う
            let mut last_voiced: Option<(usize, f32)> = None;
            let mut prev_voiced_p: Option<f32> = None;
            for (i, m) in ap.moras.iter().enumerate().rev() {
                let p = f32::from(m.pitch);
                if p > 0.0 {
                    if last_voiced.is_none() {
                        last_voiced = Some((i, p));
                    } else {
                        prev_voiced_p = Some(p);
                        break;
                    }
                }
            }
            if let Some((last_i, last_p)) = last_voiced {
                let prev_p = prev_voiced_p.unwrap_or_else(|| {
                    prev_ap_last_voiced
                        .map(|p| p.max(last_p - (350.0 * CENTS_TO_LOG)))
                        .unwrap_or(last_p)
                });
                let target_p = if last_p >= prev_p - (10.0 * CENTS_TO_LOG) {
                    prev_p - drop_log
                } else {
                    last_p - mild_drop_log
                };
                if let Some(clamped) = clamp_pitch(target_p) {
                    ap.moras[last_i].pitch = clamped;
                }
            }
        }
    }
    if let Some(mul) = opts.intonation_scale_mul {
        let cur = f32::from(query.intonation_scale);
        if let Ok(nf) = NonNaNFinite::<f32>::try_from(cur * mul) {
            query.intonation_scale = nf;
        }
    }
}

pub(crate) fn polish_query(query: &mut AudioQuery, opts: &PolishOptions) -> PolishReport {
    if !opts.enabled {
        return PolishReport::default();
    }
    let report = polish_accent_phrases(&mut query.accent_phrases, opts);
    if let Some(mul) = opts.intonation_scale_mul {
        let s = f32::from(query.intonation_scale) * mul;
        if s.is_finite() && s >= 0.0 {
            if let Ok(v) = NonNaNFinite::<f32>::try_from(s) {
                query.intonation_scale = v;
            }
        }
    }
    report
}

/// P7 の先頭チャンク境界で、後続チャンクの句頭ピッチを P9 有効時のみ補正する。
///
/// 全文一括の `predict_intonation` は発話全体の進行度に応じた缓やかな下降
/// （declination）を持つが、先頭チャンクだけ先に合成して後続を別クエリにすると、
/// 後続チャンクの句頭が「発話の先頭」として高めに予測される。先行チャンクのモーラ数から
/// 発話内の進行度を見積もり、後続チャンクの先頭アクセント句に缓やかな下降補正を掛ける。
/// 下降は句頭で最大、句内で線形に減衰させる。
pub(crate) fn align_chunk_boundary_pitch(
    prev_query: &AudioQuery,
    next_query: &mut AudioQuery,
    opts: &PolishOptions,
) -> Option<f32> {
    if !opts.enabled || !opts.contour_enabled {
        return None;
    }
    let prev_moras: usize = prev_query
        .accent_phrases
        .iter()
        .map(|ap| ap.moras.len())
        .sum();
    if prev_moras < 8 {
        return None;
    }
    // 実測: 先行 48 モーラで後続句頭が約 204 セント高い -> 約 4.2 セント/モーラ。
    const DECLINATION_PER_PRIOR_MORA_CENTS: f32 = 4.2;
    let base_offset = (-(prev_moras as f32 * DECLINATION_PER_PRIOR_MORA_CENTS * CENTS_TO_LOG))
        .clamp(-0.20, 0.0);
    if base_offset.abs() < 0.015 {
        return None;
    }
    let next_first_ap = next_query.accent_phrases.first_mut()?;
    let voiced: Vec<usize> = next_first_ap
        .moras
        .iter()
        .enumerate()
        .filter(|(_, m)| f32::from(m.pitch) > 0.0)
        .map(|(i, _)| i)
        .collect();
    if voiced.is_empty() {
        return None;
    }
    let n = voiced.len() as f32;
    let mut applied = false;
    for (k, &idx) in voiced.iter().enumerate() {
        let weight = (n - k as f32) / n;
        let p = f32::from(next_first_ap.moras[idx].pitch);
        if let Some(np) = clamp_pitch(p + base_offset * weight) {
            next_first_ap.moras[idx].pitch = np;
            applied = true;
        }
    }
    applied.then_some(base_offset)
}

#[cfg(test)]
mod tests {
    use std::num::NonZero;

    use typed_floats::{NonNaNFinite, PositiveFinite};

    use super::{
        LevelPolishOptions, PolishOptions, PolishPreset, polish_accent_phrases,
        polish_query,
    };
    use crate::{
        AccentPhrase, AudioQuery, Mora,
        engine::acoustic_feature_extractor::NonConsonant,
    };

    fn mora(text: &str, vowel: NonConsonant, pitch: f32) -> Mora {
        Mora {
            text: text.to_owned(),
            consonant: None,
            consonant_length: None,
            vowel,
            vowel_length: PositiveFinite::<f32>::try_from(0.12).unwrap(),
            pitch: NonNaNFinite::<f32>::try_from(pitch).unwrap(),
        }
    }

    fn ap(texts: &[&str], pitches: &[f32]) -> AccentPhrase {
        let moras = texts
            .iter()
            .zip(pitches)
            .map(|(t, &p)| mora(t, NonConsonant::VoicedVowelA, p))
            .collect();
        AccentPhrase {
            moras,
            accent: NonZero::new(1).unwrap(),
            pause_mora: None,
            is_interrogative: false,
        }
    }

    fn opts(preset: PolishPreset) -> PolishOptions {
        PolishOptions::preset(preset, true)
    }

    #[test]
    fn short_utterance_gets_no_pause() {
        let mut aps = vec![ap(&["キ", "ョ", "ウ", "ハ"], &[5.5, 5.6, 5.7, 5.4])];
        let report = polish_accent_phrases(&mut aps, &opts(PolishPreset::Balanced));
        assert!(report.inserted_pauses.is_empty());
        assert!(aps[0].pause_mora.is_none());
    }

    #[test]
    fn punctuated_utterance_is_untouched() {
        let mut aps = vec![
            ap(&["ア", "ア", "ア", "ア"], &[5.5, 5.6, 5.55, 5.45]),
            ap(&["イ", "イ", "イ", "イ"], &[5.4, 5.5, 5.45, 5.35]),
        ];
        aps[0].pause_mora = Some(mora("、", NonConsonant::MorablePau, 0.0));
        let before: Vec<(f32, Option<bool>)> = aps
            .iter()
            .flat_map(|ap| ap.moras.iter().map(|m| (f32::from(m.pitch), Some(ap.pause_mora.is_some()))))
            .collect();
        let report = polish_accent_phrases(&mut aps, &opts(PolishPreset::Balanced));
        assert!(report.inserted_pauses.is_empty());
        let after: Vec<(f32, Option<bool>)> = aps
            .iter()
            .flat_map(|ap| ap.moras.iter().map(|m| (f32::from(m.pitch), Some(ap.pause_mora.is_some()))))
            .collect();
        assert_eq!(before, after);
    }

    #[test]
    fn long_unpunctuated_gets_pauses_at_phrase_boundaries() {
        let texts = ["ア", "イ", "ウ", "エ", "オ", "カ", "キ", "ク", "ケ", "コ"];
        let mut aps: Vec<AccentPhrase> = (0..6)
            .map(|_| ap(&texts, &[5.5, 5.6, 5.7, 5.6, 5.5, 5.4, 5.3, 5.4, 5.5, 5.4]))
            .collect();
        // 助詞っぽい末尾を混ぜる
        aps[1].moras.last_mut().unwrap().text = "ガ".to_owned();
        let report = polish_accent_phrases(&mut aps, &opts(PolishPreset::Balanced));
        assert!(!report.inserted_pauses.is_empty());
        for ins in &report.inserted_pauses {
            assert!(ins.phrase_index < aps.len() - 1);
            assert!(aps[ins.phrase_index].pause_mora.is_some());
            let p = aps[ins.phrase_index].pause_mora.as_ref().unwrap();
            assert_eq!(p.vowel, NonConsonant::MorablePau);
            let expected = ins.kind.pause_secs(0.075);
            assert!((p.vowel_length.get() - expected).abs() < 1e-6);
            assert!(aps[ins.phrase_index].moras.last().unwrap().vowel_length.get() > 0.12);
            // 他のアクセント句の読み・アクセント核は不変
            assert!(ins.moras_after >= 4);
        }
        let total: usize = aps.iter().map(|a| a.moras.len()).sum();
        assert_eq!(total, 60);
        assert!(aps.iter().all(|a| a.accent.get() == 1));
    }

    #[test]
    fn pause_shaping_lowers_before_and_resets_after() {
        let mut aps: Vec<AccentPhrase> = (0..4)
            .map(|_| ap(&["ア", "イ", "ウ", "エ", "オ"], &[5.5, 5.5, 5.5, 5.5, 5.5]))
            .collect();
        let mut o = opts(PolishPreset::Balanced);
        o.contour_declination_cents = 0.0;
        o.contour_smooth = 0.0;
        o.contour_range_scale = 1.0;
        let report = polish_accent_phrases(&mut aps, &o);
        assert!(!report.inserted_pauses.is_empty());
        let idx = report.inserted_pauses[0].phrase_index;
        let end_pitch = f32::from(aps[idx].moras.last().unwrap().pitch);
        assert!(end_pitch < 5.5, "phrase-final lowering should apply: {end_pitch}");
        let start_pitch = f32::from(aps[idx + 1].moras.first().unwrap().pitch);
        assert!(start_pitch > 5.5, "pitch reset should apply: {start_pitch}");
    }

    #[test]
    fn contour_tuning_stays_finite_and_positive() {
        let mut aps: Vec<AccentPhrase> = (0..4)
            .map(|_| ap(&["ア", "イ", "ウ", "エ", "オ"], &[5.0, 5.8, 4.8, 6.0, 5.2]))
            .collect();
        aps[0].moras[1].pitch = NonNaNFinite::<f32>::try_from(0.0).unwrap();
        let mut o = opts(PolishPreset::Mild);
        o.pause_enabled = true;
        let report = polish_accent_phrases(&mut aps, &o);
        assert!(!report.inserted_pauses.is_empty());
        for ap in &aps {
            for m in &ap.moras {
                let p = f32::from(m.pitch);
                assert!(p.is_finite());
                assert!(p == 0.0 || p >= 2.5);
            }
        }
    }

    #[test]
    fn interrogative_run_is_untouched() {
        let mut aps: Vec<AccentPhrase> = (0..5)
            .map(|_| ap(&["ア", "イ", "ウ"], &[5.5, 5.6, 5.7]))
            .collect();
        aps.last_mut().unwrap().is_interrogative = true;
        let before: Vec<f32> = aps.iter().flat_map(|a| a.moras.iter().map(|m| f32::from(m.pitch))).collect();
        let report = polish_accent_phrases(&mut aps, &opts(PolishPreset::Balanced));
        assert!(report.inserted_pauses.is_empty());
        let after: Vec<f32> = aps.iter().flat_map(|a| a.moras.iter().map(|m| f32::from(m.pitch))).collect();
        assert_eq!(before, after);
    }

    #[test]
    fn disabled_options_do_nothing() {
        let mut aps: Vec<AccentPhrase> = (0..5)
            .map(|_| ap(&["ア", "イ", "ウ"], &[5.5, 5.6, 5.7]))
            .collect();
        let before: Vec<f32> = aps.iter().flat_map(|a| a.moras.iter().map(|m| f32::from(m.pitch))).collect();
        let off = PolishOptions::off();
        let report = polish_accent_phrases(&mut aps, &off);
        assert!(report.inserted_pauses.is_empty());
        let after: Vec<f32> = aps.iter().flat_map(|a| a.moras.iter().map(|m| f32::from(m.pitch))).collect();
        assert_eq!(before, after);
        assert!(aps.iter().all(|a| a.pause_mora.is_none()));
    }

    #[test]
    fn polish_query_applies_intonation_multiplier() {
        let mut q = AudioQuery::from_accent_phrases(vec![ap(&["ア", "イ"], &[5.5, 5.6])]);
        let mut o = opts(PolishPreset::Balanced);
        o.intonation_scale_mul = Some(0.9);
        let _ = polish_query(&mut q, &o);
        let s = f32::from(q.intonation_scale);
        assert!((s - 0.9).abs() < 1e-6, "{s}");
    }

    #[test]
    fn level_options_default_off() {
        let o = LevelPolishOptions::default();
        assert!(!o.enabled);
    }

    #[test]
    fn finalize_pre_predicted_lowers_single_voiced_mora_phrase() {
        let mut ap0 = ap(&["ア", "イ", "ウ"], &[5.8, 5.7, 5.65]);
        let mut ap1 = ap(&["シ", "テ"], &[0.0, 5.99]);
        ap1.pause_mora = Some(mora("、", NonConsonant::MorablePau, 0.0));
        let ap2 = ap(&["イ", "ル"], &[5.7, 5.5]);
        let mut q = AudioQuery::from_accent_phrases(vec![ap0.clone(), ap1, ap2]);
        let o = opts(PolishPreset::Mild);
        let mut rep = super::PolishReport {
            inserted_pauses: vec![super::PauseInsertion {
                phrase_index: 1,
                mora_offset: 5,
                moras_since_prev: 5,
                moras_after: 2,
                particle_like: true,
                kind: super::PauseKind::StrongClause,
                pause_secs: 0.28,
            }],
            contour_long_run: true,
            run_moras: 7,
            run_aps: 3,
        };
        super::finalize_pre_predicted_query(&mut q, &o, &mut rep);
        let p_te = f32::from(q.accent_phrases[1].moras[1].pitch);
        assert!(p_te < 5.85, "single voiced mora should drop toward prev phrase: {p_te}");
        let expected = super::PauseKind::StrongClause.pause_secs(0.06);
        assert!(
            (q.accent_phrases[1].pause_mora.as_ref().unwrap().vowel_length.get() - expected).abs()
                < 1e-6
        );
        let _ = &mut ap0;
    }

    #[test]
    fn pause_kind_differentiates_durations() {
        let mild = 0.06f32;
        let sent = super::PauseKind::SentenceLike.pause_secs(mild);
        let strong = super::PauseKind::StrongClause.pause_secs(mild);
        let mid = super::PauseKind::MidPause.pause_secs(mild);
        let light = super::PauseKind::LightPause.pause_secs(mild);
        assert!(
            sent > strong && strong > mid && mid > light,
            "expected sentence ({sent}) > strong ({strong}) > mid ({mid}) > light ({light})"
        );
        assert!(
            sent <= 0.12,
            "sentence-like pause should not feel unnaturally long: {sent}"
        );
        let (s_rise, _) = super::PauseKind::SentenceLike.final_drop_cents();
        let (c_rise, _) = super::PauseKind::StrongClause.final_drop_cents();
        let (m_rise, _) = super::PauseKind::MidPause.final_drop_cents();
        let (l_rise, _) = super::PauseKind::LightPause.final_drop_cents();
        assert!(s_rise > c_rise && c_rise > m_rise && m_rise > l_rise);

        let ap_sent = ap(&["キ", "マ", "シ", "タ"], &[5.5, 5.5, 5.5, 5.5]);
        let ap_strong = ap(&["イ", "ク", "カ", "ラ"], &[5.5, 5.5, 5.5, 5.5]);
        let ap_mid = ap(&["キ", "ョ", "ウ", "ワ"], &[5.5, 5.5, 5.5, 5.5]);
        let ap_light = ap(&["ソ", "レ", "ナ", "ド"], &[5.5, 5.5, 5.5, 5.5]);
        assert_eq!(
            super::classify_clause_boundary(&ap_sent).1,
            super::PauseKind::SentenceLike
        );
        assert_eq!(
            super::classify_clause_boundary(&ap_strong).1,
            super::PauseKind::StrongClause
        );
        assert_eq!(
            super::classify_clause_boundary(&ap_mid).1,
            super::PauseKind::MidPause
        );
        assert_eq!(
            super::classify_clause_boundary(&ap_light).1,
            super::PauseKind::LightPause
        );
    }

    #[test]
    fn shape_auto_comma_pauses_applies_hierarchy_and_lengthening() {
        let mut ap_strong = ap(&["ア", "ガ"], &[5.5, 5.5]);
        ap_strong.moras[1].vowel_length = PositiveFinite::<f32>::try_from(0.10).unwrap();
        let mut pm_s = mora("、", NonConsonant::MorablePau, 0.0);
        pm_s.vowel_length = PositiveFinite::<f32>::try_from(0.36).unwrap();
        ap_strong.pause_mora = Some(pm_s);

        let mut ap_mid = ap(&["ク", "テ"], &[5.5, 5.5]);
        ap_mid.moras[1].vowel_length = PositiveFinite::<f32>::try_from(0.10).unwrap();
        let mut pm_m = mora("、", NonConsonant::MorablePau, 0.0);
        pm_m.vowel_length = PositiveFinite::<f32>::try_from(0.36).unwrap();
        ap_mid.pause_mora = Some(pm_m);

        let mut ap_user = ap(&["ネ", "エ"], &[5.5, 5.5]);
        ap_user.moras[1].vowel_length = PositiveFinite::<f32>::try_from(0.10).unwrap();
        let mut pm_u = mora("、", NonConsonant::MorablePau, 0.0);
        pm_u.vowel_length = PositiveFinite::<f32>::try_from(0.36).unwrap();
        ap_user.pause_mora = Some(pm_u);

        let mut aps = vec![ap_strong, ap_mid, ap_user];
        let hints = vec![
            super::BoundaryHint {
                score: 105,
                kind: super::PauseKind::StrongClause,
                auto_comma: true,
            },
            super::BoundaryHint {
                score: 70,
                kind: super::PauseKind::MidPause,
                auto_comma: true,
            },
            super::BoundaryHint {
                score: 70,
                kind: super::PauseKind::MidPause,
                auto_comma: false,
            },
        ];
        super::shape_auto_comma_pauses(&mut aps, &hints);

        let p_strong = aps[0].pause_mora.as_ref().unwrap().vowel_length.get();
        let v_strong = aps[0].moras[1].vowel_length.get();
        assert!((0.20..=0.28).contains(&p_strong), "strong pause: {p_strong}");
        assert!((v_strong - 0.11).abs() < 1e-4, "strong vowel: {v_strong}");

        let p_mid = aps[1].pause_mora.as_ref().unwrap().vowel_length.get();
        let v_mid = aps[1].moras[1].vowel_length.get();
        assert!((0.13..=0.18).contains(&p_mid), "mid pause: {p_mid}");
        assert!((v_mid - 0.118).abs() < 1e-4, "mid vowel: {v_mid}");

        let p_user = aps[2].pause_mora.as_ref().unwrap().vowel_length.get();
        let v_user = aps[2].moras[1].vowel_length.get();
        assert!((p_user - 0.36).abs() < 1e-6, "user pause untouched: {p_user}");
        assert!((v_user - 0.10).abs() < 1e-6, "user vowel untouched: {v_user}");
    }
}
