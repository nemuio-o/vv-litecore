use std::borrow::Cow;

use once_cell::sync::Lazy;
use regex::{Captures, Regex};

/// `VV_OJT_ENHANCE=0` で M2 正規化を無効化できる（デフォルト有効）。
pub(crate) fn is_enhance_enabled() -> bool {
    static ENABLED: Lazy<bool> = Lazy::new(|| {
        std::env::var("VV_OJT_ENHANCE")
            .map(|v| v.trim() != "0")
            .unwrap_or(true)
    });
    *ENABLED
}

/// テストや環境変数切替時のために明示フラグでも呼べる正規化関数。
/// 純粋な日本語文（ASCII数字・記号・URL・Discordタグを含まない場合）は
/// 高速パスでほぼゼロオーバーヘッド（< 1 us）で通過する。
pub(crate) fn normalize_for_open_jtalk(text: &str) -> Cow<'_, str> {
    if text.is_empty() {
        return Cow::Borrowed(text);
    }

    // 高速パス判定: 単一パスで正規化対象になり得る文字があるかだけを確認する
    let maybe_implicit_sentence = text.len() >= 45
        && !text.contains('。')
        && !text.contains('！')
        && !text.contains('？');
    let trimmed_start = text.trim_start();
    let has_leading_bullet = trimmed_start.starts_with("- ")
        || trimmed_start.starts_with("* ")
        || trimmed_start.starts_with('・')
        || trimmed_start.starts_with('•');
    let has_contextual_kanji = text.contains("一日")
        || text.contains("何人")
        || text.contains("人気")
        || text.contains("行っ")
        || text.contains("行う")
        || text.contains("行い")
        || text.contains("行わ")
        || text.contains("行え");
    let needs_work = maybe_implicit_sentence
        || has_leading_bullet
        || has_contextual_kanji
        || text.chars().any(|ch| {
            if ch.is_ascii() {
                ch.is_ascii_digit()
                    || matches!(
                        ch,
                        '<' | '|' | ':' | 'h' | 'w' | 'W' | '!' | '?' | '(' | 'v' | 'V' | '\n'
                    )
            } else {
                matches!(ch, '〒' | 'ｗ' | 'Ｗ' | '（' | '℃' | '％' | '！' | '？' | '降')
            }
        });

    if !needs_work {
        return Cow::Borrowed(text);
    }

    let mut s = text.to_owned();

    // 1. Discord スポイラー ||text|| -> text
    if s.contains("||") {
        static RE_SPOILER: Lazy<Regex> = Lazy::new(|| Regex::new(r"\|\|([^|]+)\|\|").unwrap());
        s = RE_SPOILER.replace_all(&s, "$1").into_owned();
    }

    // 2. URL 省略 (http://... / https://...) -> ユーアールエル
    if s.contains("http://") || s.contains("https://") {
        static RE_URL: Lazy<Regex> = Lazy::new(|| Regex::new(r#"https?://[^\s\u{3000}<>"')\]）]+"#).unwrap());
        s = RE_URL.replace_all(&s, "ユーアールエル").into_owned();
    }

    // 3. Discord メンション・チャンネル・カスタム絵文字・タイムスタンプ除去
    if s.contains('<') {
        static RE_DISCORD_TAG: Lazy<Regex> = Lazy::new(|| {
            Regex::new(r"<(?:@[!&]?\d+|#\d+|a?:[A-Za-z0-9_]+:\d+|t:\d+(?::[tTdDfFR])?)>").unwrap()
        });
        s = RE_DISCORD_TAG.replace_all(&s, " ").into_owned();
    }

    // 4. 典型的な顔文字のスキップ
    if s.contains('(') || s.contains('（') || s.contains("m(_") {
        static RE_KAOMOJI: Lazy<Regex> = Lazy::new(|| {
            Regex::new(
                r"(?:m\(_ _\)m|[(（][^）)\n]{1,18}[・ω∀▽Дﾟ°□┻ノシ;´｀^><T_]{2,}[^）)\n]{0,18}[)）])",
            )
            .unwrap()
        });
        s = RE_KAOMOJI.replace_all(&s, " ").into_owned();
    }

    // 5. 郵便番号 (〒123-4567) -> 1桁ずつ読み
    if s.contains('〒') {
        static RE_POSTAL: Lazy<Regex> =
            Lazy::new(|| Regex::new(r"〒\s*(\d{3})-(\d{4})").unwrap());
        s = RE_POSTAL
            .replace_all(&s, |caps: &Captures<'_>| {
                format!(
                    "郵便番号{}の{}",
                    digits_to_kana(&caps[1]),
                    digits_to_kana(&caps[2])
                )
            })
            .into_owned();
    }

    // 6. 電話番号 (090-1234-5678 / 03-1234-5678 / 0120-123-456)
    if s.contains('-') && s.bytes().any(|b| b.is_ascii_digit()) {
        static RE_PHONE: Lazy<Regex> =
            Lazy::new(|| Regex::new(r"(?P<a>0\d{1,3})-(?P<b>\d{2,4})-(?P<c>\d{3,4})").unwrap());
        s = RE_PHONE
            .replace_all(&s, |caps: &Captures<'_>| {
                format!(
                    "{}、{}、{}",
                    digits_to_kana(&caps["a"]),
                    digits_to_kana(&caps["b"]),
                    digits_to_kana(&caps["c"])
                )
            })
            .into_owned();
    }

    // 7. ゼロ埋め日付・時刻 (2026/01/05, 01月05日, 09時05分)
    if s.bytes().any(|b| b.is_ascii_digit()) {
        static RE_SLASH_DATE: Lazy<Regex> =
            Lazy::new(|| Regex::new(r"(\d{4})/0?(\d{1,2})/0?(\d{1,2})").unwrap());
        s = RE_SLASH_DATE
            .replace_all(&s, "$1年$2月$3日")
            .into_owned();

        static RE_ZERO_DATE: Lazy<Regex> =
            Lazy::new(|| Regex::new(r"(^|[^\d])0([1-9])(月|日|時|分|秒)").unwrap());
        for _ in 0..2 {
            let next = RE_ZERO_DATE.replace_all(&s, "$1$2$3");
            if let Cow::Owned(owned) = next {
                s = owned;
            } else {
                break;
            }
        }

        // 8. 概数表現 (2、3日 / 2,3人 / 3、4回 / 1、2時間)
        static RE_APPROX: Lazy<Regex> = Lazy::new(|| {
            Regex::new(r"([1-9])[、,]([1-9])(日|人|回|個|枚|本|時間|週間|ヶ月|か月|年|分|秒)")
                .unwrap()
        });
        s = RE_APPROX
            .replace_all(&s, |caps: &Captures<'_>| {
                let d1 = single_digit_kana(&caps[1]);
                let d2 = single_digit_kana(&caps[2]);
                let unit = &caps[3];
                if unit == "日" {
                    format!("{d1}{d2}ニチ")
                } else {
                    format!("{d1}{d2}{unit}")
                }
            })
            .into_owned();

        // 9. バージョン表記 (v0.17.1, ver.2.0, 0.17.1)
        static RE_VERSION: Lazy<Regex> = Lazy::new(|| {
            Regex::new(r"(?i)\b(?:ver\.?|v)(\d+(?:\.\d+)+)\b").unwrap()
        });
        s = RE_VERSION
            .replace_all(&s, |caps: &Captures<'_>| {
                let ver = caps[1].replace('.', "テン");
                format!("バージョン{ver}")
            })
            .into_owned();

        static RE_SEMVER: Lazy<Regex> =
            Lazy::new(|| Regex::new(r"\b(\d+)\.(\d+)\.(\d+)\b").unwrap());
        s = RE_SEMVER
            .replace_all(&s, "$1テン$2テン$3")
            .into_owned();

        // 10. 数値 + 技術/一般単位 (100ms, 3.5GB, 48kHz, 60fps, 50% 等)
        static RE_UNIT: Lazy<Regex> = Lazy::new(|| {
            Regex::new(
                r"(?P<num>\d+(?:\.\d+)?)\s*(?P<unit>kbps|Mbps|Gbps|kHz|MHz|GHz|Hz|fps|FPS|ms|KB|MB|GB|TB|px|pt|dB|km|cm|mm|kg|mg|mL|ml|℃|%|％)(?P<tail>[^A-Za-z0-9]|$)",
            )
            .unwrap()
        });
        s = RE_UNIT
            .replace_all(&s, |caps: &Captures<'_>| {
                let num = &caps["num"];
                let unit_jp = match &caps["unit"] {
                    "ms" => "ミリ秒",
                    "fps" | "FPS" => "エフピーエス",
                    "Hz" => "ヘルツ",
                    "kHz" => "キロヘルツ",
                    "MHz" => "メガヘルツ",
                    "GHz" => "ギガヘルツ",
                    "kbps" => "キロビーピーエス",
                    "Mbps" => "メガビーピーエス",
                    "Gbps" => "ギガビーピーエス",
                    "KB" => "キロバイト",
                    "MB" => "メガバイト",
                    "GB" => "ギガバイト",
                    "TB" => "テラバイト",
                    "px" => "ピクセル",
                    "pt" => "ポイント",
                    "dB" => "デシベル",
                    "km" => "キロメートル",
                    "cm" => "センチメートル",
                    "mm" => "ミリメートル",
                    "kg" => "キログラム",
                    "mg" => "ミリグラム",
                    "ml" | "mL" => "ミリリットル",
                    "℃" => "度",
                    "%" | "％" => "パーセント",
                    other => other,
                };
                format!("{num}{unit_jp}{}", &caps["tail"])
            })
            .into_owned();
    }

    // 11. ネットスラングの草表現 (www / ｗｗｗ 3連以上) -> ワラ
    if s.contains("www") || s.contains("WWW") || s.contains("ｗｗｗ") || s.contains("ＷＷＷ") {
        static RE_LAUGH: Lazy<Regex> =
            Lazy::new(|| Regex::new(r"(?:[wWｗＷ]{3,})").unwrap());
        s = RE_LAUGH.replace_all(&s, "ワラ").into_owned();
    }

    // 12. 連続する感嘆符・疑問符の正規化 (!!! -> !, ？？？ -> ？)
    if s.contains("!!") || s.contains("！！") || s.contains("??") || s.contains("？？") {
        static RE_MULTI_EXCL: Lazy<Regex> = Lazy::new(|| Regex::new(r"[!！]{2,}").unwrap());
        static RE_MULTI_QUEST: Lazy<Regex> = Lazy::new(|| Regex::new(r"[?？]{2,}").unwrap());
        s = RE_MULTI_EXCL.replace_all(&s, "！").into_owned();
        s = RE_MULTI_QUEST.replace_all(&s, "？").into_owned();
    }

    // 13. 同形異音語の文脈読み補正
    if s.contains('降') {
        static RE_RAIN_FURI: Lazy<Regex> = Lazy::new(|| {
            Regex::new(r"(雨|雪|雹|霰|みぞれ|霧雨|小雨|大雨|豪雨)(が|も|は)?降り").unwrap()
        });
        s = RE_RAIN_FURI.replace_all(&s, "${1}${2}ふり").into_owned();
    }
    if s.contains("一日") {
        s = s.replace("一日中", "いちにちじゅう");
        static RE_TSUITACHI: Lazy<Regex> = Lazy::new(|| {
            Regex::new(r"(毎月|今月|来月|先月|\d+月)一日").unwrap()
        });
        if let Cow::Owned(r) = RE_TSUITACHI.replace_all(&s, "${1}ついたち") {
            s = r;
        }
    }
    if s.contains("何人") {
        static RE_NANNIN: Lazy<Regex> = Lazy::new(|| {
            Regex::new(r"何人(か|も|い|お|来|集|参加|います|ですか)").unwrap()
        });
        if let Cow::Owned(r) = RE_NANNIN.replace_all(&s, "なんにん${1}") {
            s = r;
        }
    }
    if s.contains("人気") {
        static RE_NINKI: Lazy<Regex> = Lazy::new(|| {
            Regex::new(r"(大|すごい|すごく|とても|超|一番|一番の|今)人気").unwrap()
        });
        if let Cow::Owned(r) = RE_NINKI.replace_all(&s, "${1}にんき") {
            s = r;
        }
    }
    if s.contains('行') {
        static RE_OKONAU: Lazy<Regex> = Lazy::new(|| {
            Regex::new(r"(検証|テスト|実装|調査|確認|計算|処理|実行|更新|配信|会議|作業|比較|計測)(を|が|も)行(う|い|っ|わ|え)").unwrap()
        });
        if let Cow::Owned(r) = RE_OKONAU.replace_all(&s, "${1}${2}おこな${3}") {
            s = r;
        }
    }

    // 14. 無句読点長文の明確な文末境界にだけ本物の句点「。」を補う。
    // Open JTalk + VOICEVOX が本来の 2 文プロソディ（自然な語尾下降・呼吸・次の文頭立ち上がり）を生成できる。
    if !s.contains('。') && !s.contains('！') && !s.contains('？') && !s.contains('\n') && s.chars().count() >= 18 {
        static RE_IMPLICIT_SENTENCE: Lazy<Regex> = Lazy::new(|| {
            Regex::new(r"(ました|ません|でした|だよね|ですね|ますね|ですよ|ますよ)([\p{Han}\p{Katakana}])").unwrap()
        });
        if let Cow::Owned(replaced) = RE_IMPLICIT_SENTENCE.replace_all(&s, "${1}。${2}") {
            s = replaced;
        }
    }

    // 15. 改行・箇条書きの正規化: Discord 等の複数行メッセージ・箇条書きに自然な句点を補う。
    // 単一行（split_first_sentence で分割された 1 行目など）の先頭箇条書き記号も除去する。
    let s_trim_start = s.trim_start();
    let single_line_bullet = s_trim_start.starts_with("- ")
        || s_trim_start.starts_with("* ")
        || s_trim_start.starts_with('・')
        || s_trim_start.starts_with('•');
    if s.contains('\n') {
        let mut out = String::with_capacity(s.len() + 16);
        let mut count = 0usize;
        for raw in s.lines() {
            let line = raw.trim();
            if line.is_empty() {
                continue;
            }
            let cleaned = line
                .strip_prefix("- ")
                .or_else(|| line.strip_prefix("* "))
                .or_else(|| line.strip_prefix('・'))
                .or_else(|| line.strip_prefix('•'))
                .map(str::trim_start)
                .unwrap_or(line);
            if cleaned.is_empty() {
                continue;
            }
            if count > 0 {
                out.push('\n');
            }
            out.push_str(cleaned);
            if !cleaned.ends_with(['。', '！', '？', '!', '?', '、', '，', ',']) {
                out.push('。');
            }
            count += 1;
        }
        if count > 0 {
            s = out;
        }
    } else if single_line_bullet {
        let cleaned = s_trim_start
            .strip_prefix("- ")
            .or_else(|| s_trim_start.strip_prefix("* "))
            .or_else(|| s_trim_start.strip_prefix('・'))
            .or_else(|| s_trim_start.strip_prefix('•'))
            .map(str::trim_start)
            .unwrap_or(s_trim_start);
        s = cleaned.to_owned();
    }

    let trimmed = s.trim();
    if trimmed.len() == s.len() {
        Cow::Owned(s)
    } else {
        Cow::Owned(trimmed.to_owned())
    }
}

fn single_digit_kana(d: &str) -> &'static str {
    match d {
        "0" => "ゼロ",
        "1" => "イチ",
        "2" => "ニ",
        "3" => "サン",
        "4" => "ヨン",
        "5" => "ゴ",
        "6" => "ロク",
        "7" => "ナナ",
        "8" => "ハチ",
        "9" => "キュウ",
        _ => "",
    }
}

fn digits_to_kana(digits: &str) -> String {
    let mut out = String::with_capacity(digits.len() * 6);
    for ch in digits.chars() {
        let s = match ch {
            '0' => "ゼロ",
            '1' => "イチ",
            '2' => "ニー",
            '3' => "サン",
            '4' => "ヨン",
            '5' => "ゴー",
            '6' => "ロク",
            '7' => "ナナ",
            '8' => "ハチ",
            '9' => "キュー",
            _ => continue,
        };
        out.push_str(s);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::normalize_for_open_jtalk;

    #[test]
    fn fast_path_plain_japanese_unchanged() {
        let s = "こんにちは、ヒホです。";
        assert_eq!(normalize_for_open_jtalk(s), s);
    }

    #[test]
    fn discord_artifacts_normalized() {
        assert_eq!(
            normalize_for_open_jtalk("<@123456> 見て https://example.com/a?b=1 <:pepe:999>"),
            "見て ユーアールエル"
        );
        assert_eq!(normalize_for_open_jtalk("||ネタバレ||注意"), "ネタバレ注意");
        assert_eq!(normalize_for_open_jtalk("了解(´・ω・｀)"), "了解");
        assert_eq!(normalize_for_open_jtalk("すごすぎwww"), "すごすぎワラ");
        assert_eq!(normalize_for_open_jtalk("マジか！！！"), "マジか！");
    }

    #[test]
    fn numbers_dates_units_normalized() {
        assert_eq!(normalize_for_open_jtalk("2026/01/05"), "2026年1月5日");
        assert_eq!(normalize_for_open_jtalk("01月05日 09時05分"), "1月5日 9時5分");
        assert_eq!(normalize_for_open_jtalk("2、3日かかります"), "ニサンニチかかります");
        assert_eq!(normalize_for_open_jtalk("遅延は37.5msです"), "遅延は37.5ミリ秒です");
        assert_eq!(normalize_for_open_jtalk("メモリ3.5GBと48kHz"), "メモリ3.5ギガバイトと48キロヘルツ");
        assert_eq!(normalize_for_open_jtalk("VOICEVOX v0.17.1"), "VOICEVOX バージョン0テン17テン1");
        assert_eq!(
            normalize_for_open_jtalk("〒123-4567"),
            "郵便番号イチニーサンのヨンゴーロクナナ"
        );
        assert_eq!(
            normalize_for_open_jtalk("昨日はたくさん雨が降りましたが電車を降りました"),
            "昨日はたくさん雨がふりましたが電車を降りました"
        );
    }

    #[test]
    fn implicit_sentence_boundary_period() {
        assert_eq!(
            normalize_for_open_jtalk(
                "新しいバージョンを公開しました次のアップデートではさらに低遅延になりメモリ使用量も大幅に減ります"
            ),
            "新しいバージョンを公開しました。次のアップデートではさらに低遅延になりメモリ使用量も大幅に減ります"
        );
        assert_eq!(
            normalize_for_open_jtalk(
                "明日の午前中に会議があって午後からは資料を作って夕方に提出しないといけないんだよね本当に忙しい"
            ),
            "明日の午前中に会議があって午後からは資料を作って夕方に提出しないといけないんだよね。本当に忙しい"
        );
        assert_eq!(
            normalize_for_open_jtalk(
                "昨日はたくさん雨が降りましたが今日はとてもいい天気になりましたので午後から公園にお散歩に行きましょう"
            ),
            "昨日はたくさん雨がふりましたが今日はとてもいい天気になりましたので午後から公園にお散歩に行きましょう"
        );
        assert_eq!(
            normalize_for_open_jtalk(
                "クリスマスを楽しみにしていますけどまだ準備ができていませんから今日は買い物に出かけます"
            ),
            "クリスマスを楽しみにしていますけどまだ準備ができていませんから今日は買い物に出かけます"
        );
        let plain = "こんにちは、ヒホです。";
        assert!(matches!(normalize_for_open_jtalk(plain), std::borrow::Cow::Borrowed(_)));
    }

    #[test]
    fn contextual_homographs_and_bullets_normalized() {
        assert_eq!(
            normalize_for_open_jtalk("今月一日に何人か集まって大人気イベントの検証を行います"),
            "今月ついたちに何にんか".replace("何にんか", "なんにんか")
                + "集まって大にんきイベントの検証をおこないます"
        );
        assert_eq!(
            normalize_for_open_jtalk("一日中眠いです"),
            "いちにちじゅう眠いです"
        );
        assert_eq!(
            normalize_for_open_jtalk("テストです。\n- 軽量化の確認\n・48kHz出力のテスト"),
            "テストです。\n軽量化の確認。\n48キロヘルツ出力のテスト。"
        );
        // 単一行の箇条書き（split_first_sentence で分割された 1 行目想定）
        assert_eq!(normalize_for_open_jtalk("- 項目1"), "項目1");
        // 通常文（今日・行きましょう）はゼロアロケーション高速パスを維持
        let normal = "今日はいい天気ですね。お散歩に行きましょう。";
        assert!(matches!(normalize_for_open_jtalk(normal), std::borrow::Cow::Borrowed(_)));
    }
}
