use std::{
    fmt::{self, Debug},
    io::Write as _,
    sync::Mutex,
};

use anyhow::Context as _;
use camino::{Utf8Path, Utf8PathBuf};
use open_jtalk::{
    JpCommon, ManagedResource, Mecab, Njd, Text2MecabError, mecab_dict_index, text2mecab,
};
use tempfile::NamedTempFile;

use crate::error::ErrorRepr;

#[derive(thiserror::Error, Debug)]
#[error("`{function}`の実行が失敗しました")]
struct OpenjtalkFunctionError {
    function: &'static str,
    #[source]
    source: Option<Text2MecabError>,
}

/// # Panics
///
/// 出力結果が次の場合にパニックする。
///
/// - アクセント位置として`0`が存在する。
/// - 母音部分に母音以外の音素が置かれている。
pub(super) trait FullcontextExtractor {
    fn extract_fullcontext(&self, text: &str) -> anyhow::Result<Vec<String>>;
}

struct Inner {
    resources: std::sync::Mutex<Resources>,
    dict_dir: Utf8PathBuf,
}

impl Inner {
    fn new(open_jtalk_dict_dir: impl AsRef<Utf8Path>) -> crate::result::Result<Self> {
        let dict_dir = open_jtalk_dict_dir.as_ref().to_owned();

        let mut resources = Resources {
            mecab: ManagedResource::initialize(),
            njd: ManagedResource::initialize(),
            jpcommon: ManagedResource::initialize(),
        };

        // FIXME: 「システム辞書を読もうとしたけど読めなかった」というエラーをちゃんと用意する
        resources
            .mecab
            .load(&*dict_dir)
            .inspect_err(|e| tracing::error!("{e:?}"))
            .map_err(|_| ErrorRepr::NotLoadedOpenjtalkDict)?;

        Ok(Self {
            resources: Mutex::new(resources),
            dict_dir,
        })
    }

    // TODO: 中断可能にする
    fn use_user_dict(&self, words: &str) -> crate::result::Result<()> {
        // 空の辞書を読み込もうとするとクラッシュするのでユーザー辞書なしでロード
        if words.is_empty() {
            self.load_with_userdic(None)
        } else {
            // ユーザー辞書用のcsvを作成
            let mut temp_csv =
                NamedTempFile::new().map_err(|e| ErrorRepr::UseUserDict(e.into()))?;
            temp_csv
                .write_all(words.as_ref())
                .map_err(|e| ErrorRepr::UseUserDict(e.into()))?;
            let temp_csv_path = temp_csv.into_temp_path();
            let temp_dict = NamedTempFile::new().map_err(|e| ErrorRepr::UseUserDict(e.into()))?;
            let temp_dict_path = temp_dict.into_temp_path();

            // FIXME: `.unwrap()`ではなく、エラーとして回収する
            let temp_csv_path = Utf8Path::from_path(temp_csv_path.as_ref()).unwrap();
            let temp_dict_path = Utf8Path::from_path(temp_dict_path.as_ref()).unwrap();

            // Mecabでユーザー辞書をコンパイル
            // TODO: エラー（SEGV）が出るパターンを把握し、それをRust側で防ぐ。
            mecab_dict_index(&[
                "mecab-dict-index",
                "-d",
                self.dict_dir.as_ref(),
                "-u",
                temp_dict_path.as_ref(),
                "-f",
                "utf-8",
                "-t",
                "utf-8",
                temp_csv_path.as_ref(),
                "-q",
            ]);

            self.load_with_userdic(Some(temp_dict_path))
        }
    }

    fn load_with_userdic(&self, dict_path: Option<&Utf8Path>) -> crate::result::Result<()> {
        let Resources { mecab, .. } = &mut *self.resources.lock().unwrap();

        mecab
            .load_with_userdic(self.dict_dir.as_ref(), dict_path)
            .context("辞書を読み込めませんでした。")
            .map_err(ErrorRepr::UseUserDict)
            .map_err(Into::into)
    }
}

use crate::engine::polish::{BoundaryHint, PauseKind, set_last_boundary_hints};

fn is_auto_comma_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let env_on = *ENABLED.get_or_init(|| match std::env::var("VV_TTFA_AUTO_COMMA") {
        Ok(v) => {
            let trimmed = v.trim();
            !trimmed.eq_ignore_ascii_case("0")
                && !trimmed.eq_ignore_ascii_case("false")
                && !trimmed.eq_ignore_ascii_case("off")
        }
        Err(_) => true,
    });
    env_on && super::open_jtalk_normalize::is_enhance_enabled()
}

#[inline]
fn is_clause_punct(ch: char) -> bool {
    matches!(
        ch,
        '、' | '。' | '！' | '？' | '，' | ',' | '!' | '?' | '\n' | '\r'
    )
}

fn has_long_unpunctuated_clause(text: &str) -> bool {
    let mut run = 0usize;
    for ch in text.chars() {
        if is_clause_punct(ch) {
            run = 0;
        } else {
            run += 1;
            if run >= 26 {
                return true;
            }
        }
    }
    false
}

/// NJD 形態素列から、長すぎる無句読点スパンに対して最小限の自然な読点「、」を挿入した
/// テキストを生成する。句読点のない短文・通常文には一切触れない。
fn plan_sparse_commas_from_njd(njd: &Njd) -> Option<(String, Vec<usize>)> {
    const MIN_SPAN_CHARS: usize = 26;
    const MIN_SPAN_MORAS: usize = 34;
    const MIN_REMAINING_MORAS: usize = 24;
    const MAX_COMMAS_PER_SPAN: usize = 3;
    const MIN_HEAD_MORAS: usize = 13;
    const MIN_GAP_MORAS: usize = 12;
    const MIN_TAIL_MORAS: usize = 12;
    const WINDOW_MAX_MORAS: usize = 36;
    const TARGET_STEP_MORAS: usize = 20;

    let nodes: Vec<open_jtalk::NjdNodeRef<'_>> = njd.iter_nodes().collect();
    if nodes.is_empty() {
        return None;
    }

    let mut comma_after = vec![false; nodes.len()];
    let mut inserted = 0usize;

    let mut pos = 0usize;
    while pos < nodes.len() {
        while pos < nodes.len() && nodes[pos].string().chars().any(is_clause_punct) {
            pos += 1;
        }
        let span_start = pos;
        while pos < nodes.len() && !nodes[pos].string().chars().any(is_clause_punct) {
            pos += 1;
        }
        let span_end = pos;
        if span_end <= span_start {
            continue;
        }

        let mut span_chars = 0usize;
        let mut span_moras = 0usize;
        let mut cum_moras = Vec::with_capacity(span_end - span_start);
        for node in &nodes[span_start..span_end] {
            span_chars += node.string().chars().count();
            span_moras += node.mora_size().max(0) as usize;
            cum_moras.push(span_moras);
        }
        if span_chars < MIN_SPAN_CHARS || span_moras < MIN_SPAN_MORAS {
            continue;
        }

        #[derive(Clone, Copy)]
        struct Candidate {
            idx: usize,
            mora: usize,
            tier: i32,
        }

        let mut candidates = Vec::new();
        for i in span_start..span_end.saturating_sub(1) {
            let cur = nodes[i];
            let next = nodes[i + 1];
            // アクセント句境界のみを対象とする
            if next.chain_flag() == 1 {
                continue;
            }
            if cur.pos() == "記号" || cur.mora_size() <= 0 {
                continue;
            }
            if matches!(next.pos(), "助詞" | "助動詞" | "記号")
                || matches!(next.pos_group1(), "非自立" | "接尾")
            {
                continue;
            }
            let cum_mora = cum_moras[i - span_start];
            let tier = if (cur.pos() == "助詞"
                && cur.pos_group1() == "接続助詞"
                && !matches!(cur.orig(), "て" | "で"))
                || next.pos() == "接続詞"
            {
                100
            } else if cur.pos() == "助詞"
                && cur.pos_group1() == "接続助詞"
                && matches!(cur.orig(), "て" | "で")
            {
                85
            } else if cur.pos() == "動詞" && cur.cform() == "連用形" {
                75
            } else if cur.pos() == "助詞"
                && cur.pos_group1() == "係助詞"
                && cur.orig() == "は"
                && cum_mora >= 16
            {
                70
            } else {
                continue;
            };
            candidates.push(Candidate {
                idx: i,
                mora: cum_mora,
                tier,
            });
        }

        if candidates.is_empty() {
            continue;
        }

        let mut last_mora = 0usize;
        let mut span_commas = 0usize;
        while span_commas < MAX_COMMAS_PER_SPAN
            && span_moras.saturating_sub(last_mora) >= MIN_REMAINING_MORAS
        {
            let min_mora = if span_commas == 0 {
                last_mora + MIN_HEAD_MORAS
            } else {
                last_mora + MIN_GAP_MORAS
            };
            let max_mora = last_mora + WINDOW_MAX_MORAS;
            let target = last_mora + TARGET_STEP_MORAS;

            let best_in_window = candidates
                .iter()
                .copied()
                .filter(|c| {
                    c.mora >= min_mora
                        && span_moras.saturating_sub(c.mora) >= MIN_TAIL_MORAS
                        && c.mora <= max_mora
                })
                .max_by_key(|c| (c.tier, -((c.mora as isize - target as isize).abs())));

            let best = best_in_window.or_else(|| {
                candidates
                    .iter()
                    .copied()
                    .filter(|c| {
                        c.mora >= min_mora && span_moras.saturating_sub(c.mora) >= MIN_TAIL_MORAS
                    })
                    .max_by_key(|c| (c.tier, -((c.mora as isize - target as isize).abs())))
            });

            if let Some(chosen) = best {
                comma_after[chosen.idx] = true;
                last_mora = chosen.mora;
                span_commas += 1;
                inserted += 1;
            } else {
                break;
            }
        }
    }

    if inserted == 0 {
        return None;
    }

    let total_len: usize = nodes.iter().map(|n| n.string().len()).sum::<usize>() + inserted * 3;
    let mut out = String::with_capacity(total_len);
    let mut auto_comma_ordinals = Vec::with_capacity(inserted);
    let mut comma_ord = 0usize;
    for (idx, node) in nodes.iter().enumerate() {
        let s = node.string();
        for ch in s.chars() {
            if ch == '、' {
                comma_ord += 1;
            }
        }
        out.push_str(s);
        if comma_after[idx] {
            auto_comma_ordinals.push(comma_ord);
            comma_ord += 1;
            out.push('、');
        }
    }
    if std::env::var_os("VV_TTFA_P9_TRACE").is_some() {
        eprintln!(
            "[vv_ttfa][auto_comma] inserted={inserted} ordinals={auto_comma_ordinals:?} text={out}"
        );
    }
    Some((out, auto_comma_ordinals))
}

/// Open JTalk の NJD 形態素ノード列から、各アクセント句末尾の境界ヒントを算出する。
/// 発音カタカナ末尾の当てずっぽうではなく、MeCab/NJD の品詞・品詞細分類1・活用形・原形・
/// 後続ノードの品詞を直接見て「疑似句点 / 強読点 / 中読点 / 弱読点 / 分断禁止」を決める。
fn extract_boundary_hints_from_njd(
    njd: &Njd,
    auto_comma_ordinals: &[usize],
) -> Vec<BoundaryHint> {
    let mut nodes: Vec<open_jtalk::NjdNodeRef<'_>> = Vec::new();
    let mut after_auto_comma: Vec<bool> = Vec::new();
    let mut comma_ord = 0usize;
    for node in njd.iter_nodes() {
        let s = node.string();
        for ch in s.chars() {
            if ch == '、' {
                if auto_comma_ordinals.contains(&comma_ord) {
                    if let Some(flag) = after_auto_comma.last_mut() {
                        *flag = true;
                    }
                }
                comma_ord += 1;
            }
        }
        if node.mora_size() > 0 && node.pos() != "記号" {
            nodes.push(node);
            after_auto_comma.push(false);
        }
    }
    if nodes.is_empty() {
        return Vec::new();
    }

    // アクセント句境界: 次のノードの chain_flag != 1 で現在の句が終了する
    let mut hints = Vec::with_capacity(nodes.len() / 2 + 1);
    for i in 0..nodes.len() {
        let is_ap_end = i + 1 == nodes.len() || nodes[i + 1].chain_flag() != 1;
        if !is_ap_end {
            continue;
        }
        let prev = if i > 0 { Some(nodes[i - 1]) } else { None };
        let cur = nodes[i];
        let next = nodes.get(i + 1).copied();
        let mut hint = classify_njd_boundary(prev, cur, next);
        hint.auto_comma = after_auto_comma[i];
        hints.push(hint);
    }
    nodes.clear();
    hints
}

fn classify_njd_boundary(
    prev: Option<open_jtalk::NjdNodeRef<'_>>,
    cur: open_jtalk::NjdNodeRef<'_>,
    next: Option<open_jtalk::NjdNodeRef<'_>>,
) -> BoundaryHint {
    let pos = cur.pos();
    let g1 = cur.pos_group1();
    let cform = cur.cform();
    let orig = cur.orig();
    let prev_orig = prev.map(|n| n.orig()).unwrap_or("");
    let next_pos = next.map(|n| n.pos()).unwrap_or("");
    let next_g1 = next.map(|n| n.pos_group1()).unwrap_or("");

    // 後続が接続詞・感動詞・副詞（文の切り替わりが強い位置）か
    let next_starts_clause = matches!(next_pos, "接続詞" | "感動詞");

    // 1. 絶対に切らない連体修飾・強結合
    if pos == "助詞" && g1 == "連体化" {
        return BoundaryHint {
            score: -120,
            kind: PauseKind::LightPause,
            auto_comma: false,
        };
    }
    if pos == "助詞" && orig == "を" {
        return BoundaryHint {
            score: -80,
            kind: PauseKind::LightPause,
            auto_comma: false,
        };
    }
    if pos == "助詞" && g1 == "並立助詞" && orig == "や" {
        return BoundaryHint {
            score: -40,
            kind: PauseKind::LightPause,
            auto_comma: false,
        };
    }
    if matches!(cform, "体言接続" | "体言接続特殊" | "体言接続特殊２") && next_pos == "名詞" {
        return BoundaryHint {
            score: -100,
            kind: PauseKind::LightPause,
            auto_comma: false,
        };
    }
    if matches!(pos, "連体詞" | "接頭詞") || next_g1 == "接尾" || next_pos == "助詞" {
        return BoundaryHint {
            score: -120,
            kind: PauseKind::LightPause,
            auto_comma: false,
        };
    }

    // 2. 疑似句点（文末終止・丁寧体・終助詞）— 品詞と活用形を見るので「クリスマス」等を誤爆しない
    if pos == "助詞" && g1 == "終助詞" {
        return BoundaryHint {
            score: 120,
            kind: PauseKind::SentenceLike,
            auto_comma: false,
        };
    }
    if pos == "助動詞"
        && cform == "基本形"
        && (matches!(orig, "ます" | "です")
            || (orig == "た" && matches!(prev_orig, "ます" | "です"))
            || (matches!(orig, "だ" | "た" | "ない" | "ぬ" | "う" | "よう")
                && next_pos != "名詞"))
    {
        return BoundaryHint {
            score: 118,
            kind: PauseKind::SentenceLike,
            auto_comma: false,
        };
    }
    if matches!(pos, "動詞" | "形容詞") && cform == "基本形" && next_starts_clause {
        return BoundaryHint {
            score: 115,
            kind: PauseKind::SentenceLike,
            auto_comma: false,
        };
    }

    // 3. 強読点（接続助詞・仮定形・接続詞の直前）
    if pos == "助詞" && g1 == "接続助詞" {
        return BoundaryHint {
            score: if matches!(orig, "て" | "で") { 70 } else { 105 },
            kind: if matches!(orig, "て" | "で") {
                PauseKind::MidPause
            } else {
                PauseKind::StrongClause
            },
            auto_comma: false,
        };
    }
    if pos == "助動詞" && matches!(cform, "仮定形" | "ガル接続") {
        return BoundaryHint {
            score: 95,
            kind: PauseKind::StrongClause,
            auto_comma: false,
        };
    }
    if next_starts_clause {
        return BoundaryHint {
            score: 95,
            kind: PauseKind::StrongClause,
            auto_comma: false,
        };
    }

    // 4. 中読点（係助詞「は/も/こそ」・連用中止・格助詞「が/で」）
    if pos == "助詞" && g1 == "係助詞" {
        return BoundaryHint {
            score: if orig == "は" { 75 } else { 58 },
            kind: PauseKind::MidPause,
            auto_comma: false,
        };
    }
    if pos == "助詞" && g1 == "格助詞" && matches!(orig, "が" | "で") {
        return BoundaryHint {
            score: 55,
            kind: PauseKind::MidPause,
            auto_comma: false,
        };
    }
    if pos == "動詞" && cform == "連用形" {
        return BoundaryHint {
            score: 62,
            kind: PauseKind::MidPause,
            auto_comma: false,
        };
    }

    // 5. 弱読点（副助詞・並立助詞・軽い格助詞「に/と/へ/より/まで」）
    if pos == "助詞" && matches!(g1, "副助詞" | "並立助詞" | "副助詞／並立助詞／終助詞") {
        return BoundaryHint {
            score: 42,
            kind: PauseKind::LightPause,
            auto_comma: false,
        };
    }
    if pos == "助詞" && g1 == "格助詞" && matches!(orig, "に" | "と" | "へ" | "より" | "まで") {
        return BoundaryHint {
            score: 38,
            kind: PauseKind::LightPause,
            auto_comma: false,
        };
    }

    // 6. 連体修飾の名詞前（動詞/形容詞の基本形で次が名詞）は切るのを避ける
    if matches!(pos, "動詞" | "形容詞") && cform == "基本形" && next_pos == "名詞" {
        return BoundaryHint {
            score: -100,
            kind: PauseKind::LightPause,
            auto_comma: false,
        };
    }

    BoundaryHint {
        score: 0,
        kind: PauseKind::LightPause,
        auto_comma: false,
    }
}

impl Inner {
    fn extract_fullcontext_raw(&self, normalized: &str) -> anyhow::Result<Vec<String>> {
        let Resources {
            mecab,
            njd,
            jpcommon,
        } = &mut *self.resources.lock().unwrap();

        jpcommon.refresh();
        njd.refresh();
        mecab.refresh();

        let mecab_text = text2mecab(normalized).map_err(|e| OpenjtalkFunctionError {
            function: "text2mecab",
            source: Some(e),
        })?;
        if mecab.analysis(mecab_text) {
            njd.mecab2njd(
                mecab.get_feature().ok_or(OpenjtalkFunctionError {
                    function: "Mecab_get_feature",
                    source: None,
                })?,
                mecab.get_size(),
            );
            njd.set_pronunciation();
            njd.set_digit();
            njd.set_accent_phrase();
            let mut auto_comma_ordinals = Vec::new();
            if is_auto_comma_enabled() && has_long_unpunctuated_clause(normalized) {
                if let Some((with_commas, ordinals)) = plan_sparse_commas_from_njd(njd) {
                    let mecab_text2 = text2mecab(&with_commas).map_err(|e| OpenjtalkFunctionError {
                        function: "text2mecab",
                        source: Some(e),
                    })?;
                    njd.refresh();
                    mecab.refresh();
                    if !mecab.analysis(mecab_text2) {
                        return Err(OpenjtalkFunctionError {
                            function: "Mecab_analysis",
                            source: None,
                        }
                        .into());
                    }
                    njd.mecab2njd(
                        mecab.get_feature().ok_or(OpenjtalkFunctionError {
                            function: "Mecab_get_feature",
                            source: None,
                        })?,
                        mecab.get_size(),
                    );
                    njd.set_pronunciation();
                    njd.set_digit();
                    njd.set_accent_phrase();
                    auto_comma_ordinals = ordinals;
                }
            }
            njd.set_accent_type();
            njd.set_unvoiced_vowel();
            njd.set_long_vowel();
            let boundary_hints = extract_boundary_hints_from_njd(njd, &auto_comma_ordinals);
            jpcommon.njd2jpcommon(njd);
            jpcommon.make_label();
            let labels = jpcommon
                .get_label_feature_to_iter()
                .ok_or(OpenjtalkFunctionError {
                    function: "JPCommon_get_label_feature",
                    source: None,
                })
                .map(|iter| iter.map(|s| s.to_string()).collect())?;
            set_last_boundary_hints(boundary_hints);
            Ok(labels)
        } else {
            Err(OpenjtalkFunctionError {
                function: "Mecab_analysis",
                source: None,
            }
            .into())
        }
    }
}

struct NormalizedExtractor<'a> {
    inner: &'a Inner,
}

impl FullcontextExtractor for NormalizedExtractor<'_> {
    fn extract_fullcontext(&self, text: &str) -> anyhow::Result<Vec<String>> {
        self.inner.extract_fullcontext_raw(text)
    }
}

impl FullcontextExtractor for Inner {
    fn extract_fullcontext(&self, text: &str) -> anyhow::Result<Vec<String>> {
        let normalized = if !text.is_empty() && super::open_jtalk_normalize::is_enhance_enabled() {
            super::open_jtalk_normalize::normalize_for_open_jtalk(text)
        } else {
            std::borrow::Cow::Borrowed(text)
        };
        self.extract_fullcontext_raw(normalized.as_ref())
    }
}

struct Resources {
    mecab: ManagedResource<Mecab>,
    njd: ManagedResource<Njd>,
    jpcommon: ManagedResource<JpCommon>,
}

impl Debug for Resources {
    fn fmt(&self, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
        // FIXME: open_jtalk-rs側に`Debug`実装を入れる
        let Self {
            mecab: _,
            njd: _,
            jpcommon: _,
        } = self;
        fmt.debug_struct("Resources")
            .field("mecab", &format_args!("_"))
            .field("njd", &format_args!("_"))
            .field("jpcommon", &format_args!("_"))
            .finish()
    }
}

pub(crate) mod blocking {
    use std::{
        fmt::{self, Debug},
        sync::Arc,
    };

    use camino::Utf8Path;

    use crate::assert::assert_send_sync;

    use super::Inner;

    use super::{
        super::{AccentPhrase, extract_full_context_label},
        FullcontextExtractor,
    };

    /// テキスト解析器としてのOpen JTalk。
    #[cfg_attr(doc, doc(alias = "OpenJtalkRc"))]
    #[derive(Clone)]
    pub struct OpenJtalk(pub(super) Arc<Inner>);

    impl self::OpenJtalk {
        #[cfg_attr(doc, doc(alias = "voicevox_open_jtalk_rc_new"))]
        pub fn new(open_jtalk_dict_dir: impl AsRef<Utf8Path>) -> crate::result::Result<Self> {
            Inner::new(open_jtalk_dict_dir).map(Into::into).map(Self)
        }

        /// ユーザー辞書を設定する。
        ///
        /// この関数を呼び出した後にユーザー辞書を変更した場合は、再度この関数を呼ぶ必要がある。
        #[cfg_attr(doc, doc(alias = "voicevox_open_jtalk_rc_use_user_dict"))]
        pub fn use_user_dict(
            &self,
            user_dict: &crate::blocking::UserDict,
        ) -> crate::result::Result<()> {
            let words = &user_dict.to_mecab_format();
            self.0.use_user_dict(words)
        }
    }

    impl FullcontextExtractor for self::OpenJtalk {
        fn extract_fullcontext(&self, text: &str) -> anyhow::Result<Vec<String>> {
            self.0.extract_fullcontext(text)
        }
    }

    impl crate::blocking::TextAnalyzer for self::OpenJtalk {
        fn analyze(&self, text: &str) -> anyhow::Result<Vec<AccentPhrase>> {
            if text.is_empty() {
                return Ok(Vec::new());
            }
            let normalized = if super::super::open_jtalk_normalize::is_enhance_enabled() {
                super::super::open_jtalk_normalize::normalize_for_open_jtalk(text)
            } else {
                std::borrow::Cow::Borrowed(text)
            };
            if normalized.is_empty() {
                return Ok(Vec::new());
            }
            Ok(extract_full_context_label(
                &super::NormalizedExtractor { inner: &*self.0 },
                normalized.as_ref(),
            )?)
        }
    }

    impl Debug for self::OpenJtalk {
        fn fmt(&self, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
            let Self(inner) = self;
            let Inner {
                resources,
                dict_dir,
            } = &**inner;
            fmt.debug_struct("OpenJtalk")
                .field("resources", resources)
                .field("dict_dir", dict_dir)
                .finish()
        }
    }

    assert_send_sync!(self::OpenJtalk);
}

pub(crate) mod nonblocking {
    use camino::Utf8Path;

    use crate::assert::assert_send_sync;

    use super::super::{AccentPhrase, extract_full_context_label};

    /// テキスト解析器としてのOpen JTalk。
    ///
    /// # Performance
    ///
    /// [blocking]クレートにより動いている。詳しくは[`nonblocking`モジュールのドキュメント]を参照。
    ///
    /// [blocking]: https://docs.rs/crate/blocking
    /// [`nonblocking`モジュールのドキュメント]: crate::nonblocking
    #[derive(Clone, derive_more::Debug)]
    #[debug("{_0:?}")]
    pub struct OpenJtalk(pub(in super::super) super::blocking::OpenJtalk);

    impl self::OpenJtalk {
        pub async fn new(open_jtalk_dict_dir: impl AsRef<Utf8Path>) -> crate::result::Result<Self> {
            let open_jtalk_dict_dir = open_jtalk_dict_dir.as_ref().to_owned();
            let blocking =
                crate::task::asyncify(|| super::blocking::OpenJtalk::new(open_jtalk_dict_dir))
                    .await?;
            Ok(Self(blocking))
        }

        /// ユーザー辞書を設定する。
        ///
        /// この関数を呼び出した後にユーザー辞書を変更した場合は、再度この関数を呼ぶ必要がある。
        pub async fn use_user_dict(
            &self,
            user_dict: &crate::nonblocking::UserDict,
        ) -> crate::result::Result<()> {
            let inner = self.0.0.clone();
            let words = user_dict.to_mecab_format();
            crate::task::asyncify(move || inner.use_user_dict(&words)).await
        }
    }

    impl crate::nonblocking::TextAnalyzer for self::OpenJtalk {
        async fn analyze(&self, text: &str) -> anyhow::Result<Vec<AccentPhrase>> {
            if text.is_empty() {
                return Ok(Vec::new());
            }
            let text = if super::super::open_jtalk_normalize::is_enhance_enabled() {
                let normalized =
                    super::super::open_jtalk_normalize::normalize_for_open_jtalk(text);
                if normalized.is_empty() {
                    return Ok(Vec::new());
                }
                normalized.into_owned()
            } else {
                text.to_owned()
            };
            let inner = self.0.0.clone();
            crate::task::asyncify(move || {
                extract_full_context_label(&super::NormalizedExtractor { inner: &*inner }, &text)
            })
            .await
            .map_err(Into::into)
        }
    }

    assert_send_sync!(self::OpenJtalk);
}

#[cfg(test)]
mod tests {
    use ::test_util::OPEN_JTALK_DIC_DIR;
    use rstest::rstest;

    use crate::macros::tests::assert_debug_fmt_eq;

    use super::{FullcontextExtractor as _, OpenjtalkFunctionError};

    fn testdata_hello_hiho() -> Vec<String> {
        // こんにちは、ヒホです。の期待値
        vec![
            // sil (無音)
            String::from(
                "xx^xx-sil+k=o/A:xx+xx+xx/B:xx-xx_xx/C:xx_xx+xx/D:09+xx_xx/E:xx_xx!xx_xx-xx",
            ) + "/F:xx_xx#xx_xx@xx_xx|xx_xx/G:5_5%0_xx_xx/H:xx_xx/I:xx-xx"
                + "@xx+xx&xx-xx|xx+xx/J:1_5/K:2+2-9",
            // k
            String::from("xx^sil-k+o=N/A:-4+1+5/B:xx-xx_xx/C:09_xx+xx/D:09+xx_xx/E:xx_xx!xx_xx-xx")
                + "/F:5_5#0_xx@1_1|1_5/G:4_1%0_xx_0/H:xx_xx/I:1-5"
                + "@1+2&1-2|1+9/J:1_4/K:2+2-9",
            // o
            String::from("sil^k-o+N=n/A:-4+1+5/B:xx-xx_xx/C:09_xx+xx/D:09+xx_xx/E:xx_xx!xx_xx-xx")
                + "/F:5_5#0_xx@1_1|1_5/G:4_1%0_xx_0/H:xx_xx/I:1-5"
                + "@1+2&1-2|1+9/J:1_4/K:2+2-9",
            // N (ん)
            String::from("k^o-N+n=i/A:-3+2+4/B:xx-xx_xx/C:09_xx+xx/D:09+xx_xx/E:xx_xx!xx_xx-xx")
                + "/F:5_5#0_xx@1_1|1_5/G:4_1%0_xx_0/H:xx_xx/I:1-5"
                + "@1+2&1-2|1+9/J:1_4/K:2+2-9",
            // n
            String::from("o^N-n+i=ch/A:-2+3+3/B:xx-xx_xx/C:09_xx+xx/D:09+xx_xx/E:xx_xx!xx_xx-xx")
                + "/F:5_5#0_xx@1_1|1_5/G:4_1%0_xx_0/H:xx_xx/I:1-5"
                + "@1+2&1-2|1+9/J:1_4/K:2+2-9",
            // i
            String::from("N^n-i+ch=i/A:-2+3+3/B:xx-xx_xx/C:09_xx+xx/D:09+xx_xx/E:xx_xx!xx_xx-xx")
                + "/F:5_5#0_xx@1_1|1_5/G:4_1%0_xx_0/H:xx_xx/I:1-5"
                + "@1+2&1-2|1+9/J:1_4/K:2+2-9",
            // ch
            String::from("n^i-ch+i=w/A:-1+4+2/B:xx-xx_xx/C:09_xx+xx/D:09+xx_xx/E:xx_xx!xx_xx-xx")
                + "/F:5_5#0_xx@1_1|1_5/G:4_1%0_xx_0/H:xx_xx/I:1-5"
                + "@1+2&1-2|1+9/J:1_4/K:2+2-9",
            // i
            String::from("i^ch-i+w=a/A:-1+4+2/B:xx-xx_xx/C:09_xx+xx/D:09+xx_xx/E:xx_xx!xx_xx-xx")
                + "/F:5_5#0_xx@1_1|1_5/G:4_1%0_xx_0/H:xx_xx/I:1-5"
                + "@1+2&1-2|1+9/J:1_4/K:2+2-9",
            // w
            String::from("ch^i-w+a=pau/A:0+5+1/B:xx-xx_xx/C:09_xx+xx/D:09+xx_xx/E:xx_xx!xx_xx-xx")
                + "/F:5_5#0_xx@1_1|1_5/G:4_1%0_xx_0/H:xx_xx/I:1-5"
                + "@1+2&1-2|1+9/J:1_4/K:2+2-9",
            // a
            String::from("i^w-a+pau=h/A:0+5+1/B:xx-xx_xx/C:09_xx+xx/D:09+xx_xx/E:xx_xx!xx_xx-xx")
                + "/F:5_5#0_xx@1_1|1_5/G:4_1%0_xx_0/H:xx_xx/I:1-5"
                + "@1+2&1-2|1+9/J:1_4/K:2+2-9",
            // pau (読点)
            String::from("w^a-pau+h=i/A:xx+xx+xx/B:09-xx_xx/C:xx_xx+xx/D:09+xx_xx/E:5_5!0_xx-xx")
                + "/F:xx_xx#xx_xx@xx_xx|xx_xx/G:4_1%0_xx_xx/H:1_5/I:xx-xx"
                + "@xx+xx&xx-xx|xx+xx/J:1_4/K:2+2-9",
            // h
            String::from("a^pau-h+i=h/A:0+1+4/B:09-xx_xx/C:09_xx+xx/D:22+xx_xx/E:5_5!0_xx-0")
                + "/F:4_1#0_xx@1_1|1_4/G:xx_xx%xx_xx_xx/H:1_5/I:1-4"
                + "@2+1&2-1|6+4/J:xx_xx/K:2+2-9",
            // i
            String::from("pau^h-i+h=o/A:0+1+4/B:09-xx_xx/C:09_xx+xx/D:22+xx_xx/E:5_5!0_xx-0")
                + "/F:4_1#0_xx@1_1|1_4/G:xx_xx%xx_xx_xx/H:1_5/I:1-4"
                + "@2+1&2-1|6+4/J:xx_xx/K:2+2-9",
            // h
            String::from("h^i-h+o=d/A:1+2+3/B:09-xx_xx/C:22_xx+xx/D:10+7_2/E:5_5!0_xx-0")
                + "/F:4_1#0_xx@1_1|1_4/G:xx_xx%xx_xx_xx/H:1_5/I:1-4"
                + "@2+1&2-1|6+4/J:xx_xx/K:2+2-9",
            // o
            String::from("i^h-o+d=e/A:1+2+3/B:09-xx_xx/C:22_xx+xx/D:10+7_2/E:5_5!0_xx-0")
                + "/F:4_1#0_xx@1_1|1_4/G:xx_xx%xx_xx_xx/H:1_5/I:1-4"
                + "@2+1&2-1|6+4/J:xx_xx/K:2+2-9",
            // d
            String::from("h^o-d+e=s/A:2+3+2/B:22-xx_xx/C:10_7+2/D:xx+xx_xx/E:5_5!0_xx-0")
                + "/F:4_1#0_xx@1_1|1_4/G:xx_xx%xx_xx_xx/H:1_5/I:1-4"
                + "@2+1&2-1|6+4/J:xx_xx/K:2+2-9",
            // e
            String::from("o^d-e+s=U/A:2+3+2/B:22-xx_xx/C:10_7+2/D:xx+xx_xx/E:5_5!0_xx-0")
                + "/F:4_1#0_xx@1_1|1_4/G:xx_xx%xx_xx_xx/H:1_5/I:1-4"
                + "@2+1&2-1|6+4/J:xx_xx/K:2+2-9",
            // s
            String::from("d^e-s+U=sil/A:3+4+1/B:22-xx_xx/C:10_7+2/D:xx+xx_xx/E:5_5!0_xx-0")
                + "/F:4_1#0_xx@1_1|1_4/G:xx_xx%xx_xx_xx/H:1_5/I:1-4"
                + "@2+1&2-1|6+4/J:xx_xx/K:2+2-9",
            // U (無声母音)
            String::from("e^s-U+sil=xx/A:3+4+1/B:22-xx_xx/C:10_7+2/D:xx+xx_xx/E:5_5!0_xx-0")
                + "/F:4_1#0_xx@1_1|1_4/G:xx_xx%xx_xx_xx/H:1_5/I:1-4"
                + "@2+1&2-1|6+4/J:xx_xx/K:2+2-9",
            // sil (無音)
            String::from("s^U-sil+xx=xx/A:xx+xx+xx/B:10-7_2/C:xx_xx+xx/D:xx+xx_xx/E:4_1!0_xx-xx")
                + "/F:xx_xx#xx_xx@xx_xx|xx_xx/G:xx_xx%xx_xx_xx/H:1_4/I:xx-xx"
                + "@xx+xx&xx-xx|xx+xx/J:xx_xx/K:2+2-9",
        ]
    }

    #[rstest]
    #[case("", Err(OpenjtalkFunctionError { function: "Mecab_get_feature", source: None }.into()))]
    #[case("こんにちは、ヒホです。", Ok(testdata_hello_hiho()))]
    #[tokio::test]
    async fn extract_fullcontext_works(
        #[case] text: &str,
        #[case] expected: anyhow::Result<Vec<String>>,
    ) {
        let open_jtalk = super::nonblocking::OpenJtalk::new(OPEN_JTALK_DIC_DIR)
            .await
            .unwrap();
        let result = open_jtalk.0.extract_fullcontext(text);
        assert_debug_fmt_eq!(expected, result);
    }

    #[rstest]
    #[case("こんにちは、ヒホです。", Ok(testdata_hello_hiho()))]
    #[tokio::test]
    async fn extract_fullcontext_loop_works(
        #[case] text: &str,
        #[case] expected: anyhow::Result<Vec<String>>,
    ) {
        let open_jtalk = super::nonblocking::OpenJtalk::new(OPEN_JTALK_DIC_DIR)
            .await
            .unwrap();
        for _ in 0..10 {
            let result = open_jtalk.0.extract_fullcontext(text);
            assert_debug_fmt_eq!(expected, result);
        }
    }

    #[tokio::test]
    async fn m1_extreme_inputs_no_segv() {
        let open_jtalk = super::blocking::OpenJtalk::new(OPEN_JTALK_DIC_DIR).unwrap();
        let cases = [
            "ア".repeat(500),
            "みょウ".repeat(200),
            "！".repeat(300),
            "😂".repeat(200),
        ];
        for text in &cases {
            let _ = crate::blocking::TextAnalyzer::analyze(&open_jtalk, text);
        }
    }

    #[tokio::test]
    async fn m2_discord_and_unit_normalization_works() {
        let open_jtalk = super::blocking::OpenJtalk::new(OPEN_JTALK_DIC_DIR).unwrap();
        let empty = crate::blocking::TextAnalyzer::analyze(&open_jtalk, "<@123456789>").unwrap();
        assert!(empty.is_empty());

        let phrases =
            crate::blocking::TextAnalyzer::analyze(&open_jtalk, "遅延は37.5msです").unwrap();
        let reading: String = phrases
            .iter()
            .flat_map(|p| p.moras.iter().map(|m| m.text.as_str()))
            .collect();
        assert!(
            reading.contains("ミリビョオ") || reading.contains("ミリビョー") || reading.contains("ミリビョウ"),
            "unexpected reading: {reading}"
        );
    }

    #[tokio::test]
    async fn njd_boundary_hints_distinguish_pos() {
        let open_jtalk = super::blocking::OpenJtalk::new(OPEN_JTALK_DIC_DIR).unwrap();
        // 「クリスマス」は名詞なので疑似句点 (SentenceLike) に誤爆しない
        let aps = crate::blocking::TextAnalyzer::analyze(
            &open_jtalk,
            "クリスマスを楽しみにしていますけどまだ準備ができていません",
        )
        .unwrap();
        let hints = crate::engine::polish::take_last_boundary_hints();
        assert_eq!(hints.len(), aps.len(), "hints must align with accent phrases");
        let first_ap_text: String = aps[0].moras.iter().map(|m| m.text.as_str()).collect();
        assert!(
            first_ap_text.contains("クリスマス"),
            "unexpected first ap: {first_ap_text}"
        );
        assert_ne!(
            hints[0].kind,
            crate::engine::polish::PauseKind::SentenceLike,
            "noun ending in マス must not be classified as SentenceLike"
        );
        // 疑似句点（「公開しました」の末尾）は SentenceLike として検出される
        let aps2 = crate::blocking::TextAnalyzer::analyze(
            &open_jtalk,
            "新しいバージョンを公開しました次のアップデートではさらに低遅延になります",
        )
        .unwrap();
        let hints2 = crate::engine::polish::take_last_boundary_hints();
        assert_eq!(hints2.len(), aps2.len());
        assert!(
            hints2
                .iter()
                .any(|h| h.kind == crate::engine::polish::PauseKind::SentenceLike),
            "expected SentenceLike hint from NJD in {hints2:?}"
        );
    }

    #[tokio::test]
    async fn njd_sparse_auto_comma_inserts_natural_breaks() {
        assert!(!super::has_long_unpunctuated_clause("こんにちは、ヒホです。"));
        assert!(!super::has_long_unpunctuated_clause(
            "電車を降りてからコーヒーを買って帰ります"
        ));

        let open_jtalk = super::blocking::OpenJtalk::new(OPEN_JTALK_DIC_DIR).unwrap();

        let aps7 = crate::blocking::TextAnalyzer::analyze(
            &open_jtalk,
            "明日の午前中に会議があって午後からは資料を作って夕方に提出しないといけないんだよね本当に忙しい",
        )
        .unwrap();
        let hints7 = crate::engine::polish::take_last_boundary_hints();
        let pauses7 = aps7.iter().filter(|p| p.pause_mora.is_some()).count();
        assert_eq!(
            pauses7, 3,
            "expected 3 pauses (2 commas + 1 period) in s7: {aps7:?}"
        );
        assert_eq!(
            hints7.iter().filter(|h| h.auto_comma).count(),
            2,
            "expected 2 auto_comma hints in s7: {hints7:?}"
        );
        // 「提出しないといけない」の途中で分断されていないこと
        let joined7: String = aps7
            .iter()
            .map(|p| {
                let mut s: String = p.moras.iter().map(|m| m.text.as_str()).collect();
                if p.pause_mora.is_some() {
                    s.push('、');
                }
                s
            })
            .collect();
        assert!(
            !joined7.contains("シナイ、ト") && !joined7.contains("テ、イケ"),
            "must not split aux verb chain: {joined7}"
        );

        let aps1 = crate::blocking::TextAnalyzer::analyze(
            &open_jtalk,
            "昨日はたくさん雨が降りましたが今日はとてもいい天気になりましたので午後から公園にお散歩に行きましょう",
        )
        .unwrap();
        let hints1 = crate::engine::polish::take_last_boundary_hints();
        let pauses1 = aps1.iter().filter(|p| p.pause_mora.is_some()).count();
        assert_eq!(pauses1, 2, "expected 2 pauses in s1: {aps1:?}");
        assert_eq!(
            hints1.iter().filter(|h| h.auto_comma).count(),
            2,
            "expected 2 auto_comma hints in s1: {hints1:?}"
        );

        let aps2 = crate::blocking::TextAnalyzer::analyze(
            &open_jtalk,
            "新しいバージョンを公開しました次のアップデートではさらに低遅延になりメモリ使用量も大幅に減ります",
        )
        .unwrap();
        let hints2 = crate::engine::polish::take_last_boundary_hints();
        let pauses2 = aps2.iter().filter(|p| p.pause_mora.is_some()).count();
        assert_eq!(
            pauses2, 2,
            "expected 2 pauses (1 period + 1 comma) in s2: {aps2:?}"
        );
        assert_eq!(
            hints2.iter().filter(|h| h.auto_comma).count(),
            1,
            "expected 1 auto_comma hint in s2: {hints2:?}"
        );

        let aps3 = crate::blocking::TextAnalyzer::analyze(
            &open_jtalk,
            "クリスマスを楽しみにしていますけどまだ準備ができていませんから今日は買い物に出かけます",
        )
        .unwrap();
        let hints3 = crate::engine::polish::take_last_boundary_hints();
        let pauses3 = aps3.iter().filter(|p| p.pause_mora.is_some()).count();
        assert_eq!(pauses3, 2, "expected 2 pauses in s3: {aps3:?}");
        assert_eq!(
            hints3.iter().filter(|h| h.auto_comma).count(),
            2,
            "expected 2 auto_comma hints in s3: {hints3:?}"
        );
    }
}
