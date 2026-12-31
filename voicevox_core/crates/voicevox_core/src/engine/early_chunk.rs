//! P7: 先頭チャンク先行合成のためのテキスト分割。
//!
//! 句点類（`。！？!?`・改行）や読点（`、，,`）、文節っぽい境界、文字数上限で
//! 入力をチャンクに分ける。既定では無効で、実験用の環境変数
//! `VV_TTFA_EARLY_CHUNK` 等で切り替える（[`EarlyChunkOptions::from_env`]）。

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SplitMode {
    /// 文区切り（`。！？!?`・改行）だけで分割する。
    Sentence,
    /// 文区切りと読点（`、，,`）で分割する。
    Comma,
    /// 文区切り・読点・文節っぽい境界・文字数上限のフォールバックで分割する。
    Fallback,
    /// 文節っぽい境界・文字数上限で分割する（句読点がなくても分割）。
    Morpheme,
    /// 文字数上限だけで分割する。
    Char,
}

impl SplitMode {
    pub(crate) fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "sentence" | "sent" => Some(Self::Sentence),
            "comma" => Some(Self::Comma),
            "fallback" | "auto" => Some(Self::Fallback),
            "morpheme" | "morph" => Some(Self::Morpheme),
            "char" => Some(Self::Char),
            _ => None,
        }
    }

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Sentence => "sentence",
            Self::Comma => "comma",
            Self::Fallback => "fallback",
            Self::Morpheme => "morpheme",
            Self::Char => "char",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SplitOptions {
    pub(crate) mode: SplitMode,
    /// 2 番目以降のチャンクの文字数上限（0 は上限なし）。
    pub(crate) max_chars: usize,
    /// 先頭チャンクの文字数上限。`None`なら`max_chars`と同じ。
    pub(crate) max_first_chars: Option<usize>,
    /// `false`なら先頭チャンクの後は残り全部を 1 チャンクにする。
    pub(crate) split_rest: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TextChunk {
    pub(crate) start: usize,
    pub(crate) end: usize,
}

impl TextChunk {
    #[cfg(test)]
    pub(crate) fn text<'a>(&self, text: &'a str) -> &'a str {
        &text[self.start..self.end]
    }
}

/// P7 実験用の設定。既定は無効（`enabled == false`）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct EarlyChunkOptions {
    pub(crate) enabled: bool,
    pub(crate) split: SplitOptions,
    /// 後続チャンクを分析するとき、先頭に付けて読ませる文字数（0 で無効）。
    /// 句読点の直後に 1 文字以上あると OpenJTalk がその句読点に pause_mora を付ける。
    pub(crate) lookahead_chars: usize,
    /// `lookahead`のアクセント句を音素長・音高の予測に含める数（0 で含めない）。
    pub(crate) context_aps: usize,
}

impl Default for EarlyChunkOptions {
    fn default() -> Self {
        Self {
            enabled: false,
            split: SplitOptions {
                mode: SplitMode::Sentence,
                max_chars: 24,
                max_first_chars: None,
                split_rest: true,
            },
            lookahead_chars: 8,
            context_aps: 0,
        }
    }
}

impl EarlyChunkOptions {
    /// 環境変数から設定を読む。`VV_TTFA_EARLY_CHUNK` が未設定・`0`・`off`なら無効。
    ///
    /// - `VV_TTFA_EARLY_CHUNK`: `sentence` / `comma` / `fallback` / `morpheme` / `char:<N>`
    /// - `VV_TTFA_EARLY_CHUNK_MAX_CHARS`: 既定`24`
    /// - `VV_TTFA_EARLY_CHUNK_MAX_FIRST_CHARS`: 未設定なら`MAX_CHARS`と同じ
    /// - `VV_TTFA_EARLY_CHUNK_SPLIT_REST`: `0`/`off`で先頭のみ分割、既定は分割する
    /// - `VV_TTFA_EARLY_CHUNK_LOOKAHEAD`: 既定`8`
    /// - `VV_TTFA_EARLY_CHUNK_CONTEXT_APS`: 既定`0`
    pub(crate) fn from_env() -> Self {
        let Ok(value) = std::env::var("VV_TTFA_EARLY_CHUNK") else {
            return Self::default();
        };
        let value = value.trim().to_ascii_lowercase();
        if value.is_empty() || value == "0" || value == "off" || value == "false" {
            return Self::default();
        }
        let env_usize = |key: &str| {
            std::env::var(key)
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
        };
        let (mode_str, char_limit) = match value.split_once(':') {
            Some((mode, n)) => (mode, n.parse::<usize>().ok()),
            None => (value.as_str(), None),
        };
        let Some(mode) = SplitMode::parse(mode_str) else {
            return Self::default();
        };
        let max_chars = char_limit
            .or_else(|| env_usize("VV_TTFA_EARLY_CHUNK_MAX_CHARS"))
            .unwrap_or(24);
        let max_first_chars = env_usize("VV_TTFA_EARLY_CHUNK_MAX_FIRST_CHARS")
            .or(Some(max_chars));
        let split_rest = !matches!(
            std::env::var("VV_TTFA_EARLY_CHUNK_SPLIT_REST").as_deref(),
            Ok("0" | "off" | "false")
        );
        Self {
            enabled: true,
            split: SplitOptions {
                mode,
                max_chars,
                max_first_chars,
                split_rest,
            },
            lookahead_chars: env_usize("VV_TTFA_EARLY_CHUNK_LOOKAHEAD").unwrap_or(8),
            context_aps: env_usize("VV_TTFA_EARLY_CHUNK_CONTEXT_APS").unwrap_or(0),
        }
    }
}

pub(crate) fn is_sentence_terminator(c: char) -> bool {
    matches!(c, '。' | '！' | '？' | '!' | '?' | '\n')
}

pub(crate) fn is_comma(c: char) -> bool {
    matches!(c, '、' | '，' | ',')
}

/// 句読点の後ろに付く閉じ括弧や空白。境界の塊として一緒に前のチャンクへ含める。
fn is_trailing_of_boundary(c: char) -> bool {
    matches!(
        c,
        '」' | '』' | '）' | ')' | '】' | ']' | '〉' | '》' | '"' | '\'' | ' ' | '　' | '\t' | '\r'
    )
}

/// 文節っぽい境界とみなす語尾（ひらがな）。
/// 助詞・接続助詞・活用語尾を粗く拾う。形態素解析そのものではない。
const MORPHEME_SUFFIXES: &[&str] = &[
    "けれど", "ながら", "ていた", "ている", "てる", "ので", "から", "けど", "のに", "たり",
    "ため", "なら", "まで", "より", "して", "しま", "いました", "ました", "ません", "です",
    "ます", "だった", "でした", "れば", "った", "って", "が", "は", "も", "を", "に", "で",
    "と", "て", "の", "へ", "や", "ね", "よ", "な",
];

fn looks_like_morpheme_boundary(s: &str) -> bool {
    if s.chars().count() < 2 {
        return false;
    }
    MORPHEME_SUFFIXES.iter().any(|suffix| s.ends_with(suffix))
}

struct Boundary {
    /// 境界の終わり（文字インデックス、exclusive）。
    end: usize,
    sentence: bool,
}

fn punctuation_boundaries(chars: &[(usize, char)]) -> Vec<Boundary> {
    let n = chars.len();
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let c = chars[i].1;
        let sentence = is_sentence_terminator(c);
        let comma = is_comma(c);
        if sentence || comma {
            let mut j = i + 1;
            let mut has_sentence = sentence;
            while j < n {
                let d = chars[j].1;
                if is_sentence_terminator(d) {
                    has_sentence = true;
                } else if !is_comma(d) && !is_trailing_of_boundary(d) {
                    break;
                }
                j += 1;
            }
            out.push(Boundary {
                end: j,
                sentence: has_sentence,
            });
            i = j;
        } else {
            i += 1;
        }
    }
    out
}

/// 文字インデックス`pos`から`limit`文字以内で、句読点や文節境界を優先して
/// チャンクの終わり（exclusive の文字インデックス）を選ぶ。
fn choose_greedy_end(
    text: &str,
    chars: &[(usize, char)],
    boundaries: &[Boundary],
    pos: usize,
    limit: usize,
    mode: SplitMode,
) -> usize {
    let n = chars.len();
    let window_end = (pos + limit).min(n);
    let byte_at = |idx: usize| -> usize {
        if idx < n {
            chars[idx].0
        } else {
            text.len()
        }
    };
    if mode == SplitMode::Char {
        let e = adjust_ascii_boundary(chars, pos, window_end);
        return e;
    }

    // 句点・読点を優先
    let mut best_punct = None;
    for b in boundaries {
        if b.end <= pos || b.end > window_end {
            continue;
        }
        best_punct = Some(b.end);
    }
    if let Some(end) = best_punct {
        return end;
    }

    // 文節っぽい境界（後ろから探す）
    for e in (pos + 1..=window_end).rev() {
        let end_byte = byte_at(e);
        let start_byte = byte_at(pos);
        if looks_like_morpheme_boundary(&text[start_byte..end_byte]) {
            return e;
        }
    }

    // 強制改行（文字数上限。ASCII英数字の途中は避ける）
    adjust_ascii_boundary(chars, pos, window_end)
}

/// 文字数上限の位置が ASCII 英数字の途中なら、語の切れ目へ寄せる。
/// 戻り先がチャンク先頭より前になる場合は、語の終わりへ進める。
fn adjust_ascii_boundary(chars: &[(usize, char)], pos: usize, candidate: usize) -> usize {
    let n = chars.len();
    if candidate <= pos || candidate >= n {
        return candidate;
    }
    if !(chars[candidate - 1].1.is_ascii_alphanumeric()
        && chars[candidate].1.is_ascii_alphanumeric())
    {
        return candidate;
    }
    let mut run_start = candidate - 1;
    while run_start > pos && chars[run_start - 1].1.is_ascii_alphanumeric() {
        run_start -= 1;
    }
    if run_start > pos {
        return run_start;
    }
    let mut run_end = candidate;
    while run_end < n && chars[run_end].1.is_ascii_alphanumeric() {
        run_end += 1;
    }
    if run_end > pos { run_end } else { candidate }
}

/// テキストをチャンクに分ける。チャンクは `text` のバイト範囲で、入力全体を被覆する。
pub(crate) fn split_chunks(text: &str, options: &SplitOptions) -> Vec<TextChunk> {
    if text.is_empty() {
        return vec![];
    }
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let byte_at = |idx: usize| -> usize {
        if idx < n { chars[idx].0 } else { text.len() }
    };
    let boundaries = punctuation_boundaries(&chars);

    let mut chunks: Vec<TextChunk> = Vec::new();
    let push_chars = |chunks: &mut Vec<TextChunk>, start: usize, end: usize| {
        if end > start {
            chunks.push(TextChunk {
                start: byte_at(start),
                end: byte_at(end),
            });
        }
    };

    match options.mode {
        SplitMode::Sentence | SplitMode::Comma => {
            let include_comma = options.mode == SplitMode::Comma;
            let mut start = 0usize;
            for b in &boundaries {
                if !include_comma && !b.sentence {
                    continue;
                }
                if b.end <= start {
                    continue;
                }
                push_chars(&mut chunks, start, b.end);
                start = b.end;
                if !options.split_rest {
                    break;
                }
            }
            if start < n {
                push_chars(&mut chunks, start, n);
            }
        }
        SplitMode::Fallback | SplitMode::Morpheme | SplitMode::Char => {
            let mut start = 0usize;
            while start < n {
                if !options.split_rest && !chunks.is_empty() {
                    push_chars(&mut chunks, start, n);
                    break;
                }
                let some_limit = if chunks.is_empty() {
                    options.max_first_chars.unwrap_or(options.max_chars)
                } else {
                    options.max_chars
                };
                let limit = if some_limit == 0 { n - start } else { some_limit };
                if limit == 0 || n - start <= limit {
                    push_chars(&mut chunks, start, n);
                    break;
                }
                let end = choose_greedy_end(text, &chars, &boundaries, start, limit, options.mode);
                if end <= start {
                    push_chars(&mut chunks, start, n);
                    break;
                }
                push_chars(&mut chunks, start, end);
                start = end;
            }
        }
    }

    // 念のため空チャンクや重複を除き、被覆を保証する
    chunks.retain(|c| c.end > c.start);
    chunks
}

#[cfg(test)]
mod tests {
    use super::{SplitMode, SplitOptions, split_chunks};

    fn names(text: &str, options: &SplitOptions) -> Vec<String> {
        let chunks = split_chunks(text, options);
        let joined: String = chunks.iter().map(|c| c.text(text)).collect();
        assert_eq!(joined, text, "chunks must cover the whole input");
        chunks.iter().map(|c| c.text(text).to_owned()).collect()
    }

    #[test]
    fn sentence_splits_at_punctuation_and_newline() {
        let opts = SplitOptions {
            mode: SplitMode::Sentence,
            max_chars: 0,
            max_first_chars: None,
            split_rest: true,
        };
        assert_eq!(
            names("今日は雨です。明日は晴れ！本当？Yes!次\n終わり", &opts),
            ["今日は雨です。", "明日は晴れ！", "本当？", "Yes!", "次\n", "終わり"],
        );
        // 連続する句読点は一つにまとめる
        assert_eq!(
            names("えっ？！そう。次", &opts),
            ["えっ？！", "そう。", "次"],
        );
        // 読点では切らない
        assert_eq!(names("赤、青、緑。", &opts), ["赤、青、緑。"]);
    }

    #[test]
    fn sentence_first_only_leaves_rest_as_one_chunk() {
        let opts = SplitOptions {
            mode: SplitMode::Sentence,
            max_chars: 0,
            max_first_chars: None,
            split_rest: false,
        };
        assert_eq!(names("一文目。二文目。三文目。", &opts), ["一文目。", "二文目。三文目。"]);
    }

    #[test]
    fn comma_splits_at_commas_too() {
        let opts = SplitOptions {
            mode: SplitMode::Comma,
            max_chars: 0,
            max_first_chars: None,
            split_rest: true,
        };
        assert_eq!(
            names("今日は、朝から雨で、少し寒いです。次の文。", &opts),
            ["今日は、", "朝から雨で、", "少し寒いです。", "次の文。"],
        );
    }

    #[test]
    fn fallback_respects_limits_without_punctuation() {
        let opts = SplitOptions {
            mode: SplitMode::Fallback,
            max_chars: 12,
            max_first_chars: Some(8),
            split_rest: true,
        };
        let text = "今日は朝から雨が降っていたので駅前の喫茶店で友達と待ち合わせをしてゆっくり話をしました";
        let chunks = names(text, &opts);
        assert!(chunks.len() > 2);
        assert!(chunks[0].chars().count() <= 8, "{:?}", chunks);
        for c in &chunks[1..] {
            assert!(c.chars().count() <= 12, "{:?}", chunks);
        }
        assert!(chunks.iter().all(|c| !c.is_empty()));
    }

    #[test]
    fn char_mode_splits_at_fixed_width_and_avoids_ascii_splits() {
        let opts = SplitOptions {
            mode: SplitMode::Char,
            max_chars: 4,
            max_first_chars: None,
            split_rest: true,
        };
        assert_eq!(names("あいうえおかきく", &opts), ["あいうえ", "おかきく"]);
        assert_eq!(names("abcde", &opts), ["abcde"]);
        assert_eq!(names("ab cdefg", &opts), ["ab ", "cdefg"]);
    }

    #[test]
    fn long_no_punct_is_one_chunk_in_sentence_mode() {
        let opts = SplitOptions {
            mode: SplitMode::Sentence,
            max_chars: 0,
            max_first_chars: None,
            split_rest: true,
        };
        let text = "今日は朝から雨が降っていたので駅前の喫茶店で友達と待ち合わせをしてゆっくり話をしてから買い物に行きました。";
        // 末尾の句点で 1 チャンクだけ
        assert_eq!(names(text, &opts).len(), 1);
        let no_end = "今日は朝から雨が降っていたので駅前の喫茶店で友達と待ち合わせをしてゆっくり話をしてから買い物に行きました";
        assert_eq!(names(no_end, &opts), [no_end]);
    }
}
