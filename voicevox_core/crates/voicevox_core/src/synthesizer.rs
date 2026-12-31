//! 音声シンセサイザ。
//!
//! メインの部分。[`crate::core`]と[`crate::engine`]の二つはここで用いる。

use anyhow::{Context as _, anyhow, bail, ensure};
use easy_ext::ext;
use educe::Educe;
use enum_map::enum_map;
use futures_core::{FusedStream, Stream};
use futures_lite::FutureExt as _;
use futures_util::TryFutureExt as _;
use std::{
    fmt::{self, Debug},
    marker::PhantomData,
    num::Saturating,
    pin::Pin,
    sync::Arc,
    task::{Context, Poll, ready},
};
use sync_wrapper::SyncFuture;
use tracing::info;
use typed_floats::{NonNaNFinite, PositiveFinite, tf32};

use crate::{
    AccentPhrase, AudioFeatureSlice, AudioQuery, OnExistingVoiceModelId, Result, StyleId,
    VoiceModelId, VoiceModelMeta,
    asyncs::{Async, BlockingThreadPool, SingleTasked},
    audio_feature::AudioFeature,
    collections::{NonEmptyIterator as _, NonEmptySlice, NonEmptyVec},
    core::{
        Array1ExtForPostProcess as _, Array1ExtForPreProcess as _, ArrayExt as _,
        adjust::{MARGIN, PADDING_FRAME_LENGTH},
        devices::{self, DeviceSpec, GpuSpec},
        ensure_minimum_phoneme_length, ensure_non_nan_finite, ensure_positive_finite,
        infer::{
            self, InferenceRuntime, InferenceSessionOptions, SessionRole,
            domains::{
                DecodeInput, DecodeOutput, FrameDecodeDomain, FrameDecodeOperation,
                GenerateFullIntermediateInput, GenerateFullIntermediateOutput, InferenceDomainMap,
                PredictSingConsonantLengthInput, PredictSingConsonantLengthOutput,
                PredictSingF0Input, PredictSingF0Output, PredictSingVolumeInput,
                PredictSingVolumeOutput, RenderAudioSegmentInput, RenderAudioSegmentOutput,
                SfDecodeInput, SfDecodeOutput, SingingTeacherDomain, SingingTeacherOperation,
                StreamingTalkDomain, StreamingTalkOperation, TalkDomain, TalkOperation,
                streaming_talk, talk,
            },
        },
        pad_decoder_feature,
        status::Status,
        trim_margin_from_wave, trim_margin_from_wave_asym, voice_model,
    },
    dim::AUDIO_FEATURE_BINS,
    engine::{
        IteratorExt as _, PcmOptions, PhonemeCode, WAV_PREFIX_LEN,
        audio_length::AudioSegmentation,
        polish::{LevelPolishOptions, PolishOptions},
        utterance_plan::{BlendCurve, OnsetSkip, UnitPlanOptions, unit_bounds, unit_cuts},
        s16le_wav_prefix,
        song::{
            self,
            interpret::{ConsonantLengthsFeature, PhonemeFeature, SfDecoderFeature},
            queries::{FrameAudioQuery, FramePhoneme, Score},
            validate::{ValidatedNote, ValidatedScore},
        },
        talk::{
            DEFAULT_ENABLE_INTERROGATIVE_UPSPEAK, DecoderFeature, LengthedPhoneme,
            ValidatedAccentPhrase, ValidatedMora, create_kana, initial_process, parse_kana,
            split_mora,
        },
        to_s16le_pcm, wav_from_s16le,
    },
    error::ErrorRepr,
    frame::{DEFAULT_SAMPLING_RATE, WAVE_SAMPLES_PER_FRAME},
    future::FutureExt as _,
    numerics::{non_nan_finite_f32, positive_finite_f32},
};

pub const DEFAULT_CPU_NUM_THREADS: u16 = 0;
pub const DEFAULT_HEAVY_INFERENCE_CANCELLABLE: bool =
    <BlockingThreadPool as infer::AsyncExt>::DEFAULT_HEAVY_INFERENCE_CANCELLABLE;

#[derive(derive_more::Debug)]
#[debug(bound(A::Cancellable: Debug))]
struct SynthesisOptions<A: infer::AsyncExt> {
    enable_interrogative_upspeak: bool,
    cancellable: A::Cancellable,
}

impl<A: infer::AsyncExt> Default for SynthesisOptions<A> {
    fn default() -> Self {
        Self {
            enable_interrogative_upspeak: DEFAULT_ENABLE_INTERROGATIVE_UPSPEAK,
            cancellable: A::DEFAULT_HEAVY_INFERENCE_CANCELLABLE,
        }
    }
}

// FIXME: this is dead code
impl<A: infer::AsyncExt> AsRef<SynthesisOptions<A>> for SynthesisOptions<A> {
    fn as_ref(&self) -> &SynthesisOptions<A> {
        self
    }
}

#[derive(Educe, derive_more::Debug)]
#[educe(Default(bound = "A: infer::AsyncExt"))]
#[debug(bound(A::Cancellable: Debug))]
struct TtsOptions<A: infer::AsyncExt> {
    synthesis: SynthesisOptions<A>,
}

impl<A: infer::AsyncExt> AsRef<SynthesisOptions<A>> for TtsOptions<A> {
    fn as_ref(&self) -> &SynthesisOptions<A> {
        &self.synthesis
    }
}

#[derive(derive_more::Debug)]
#[debug(bound(A::Cancellable: Debug))]
struct FrameSynthesisOptions<A: infer::AsyncExt> {
    cancellable: A::Cancellable,
}

impl<A: infer::AsyncExt> Default for FrameSynthesisOptions<A> {
    fn default() -> Self {
        Self {
            cancellable: A::DEFAULT_HEAVY_INFERENCE_CANCELLABLE,
        }
    }
}

#[derive(derive_more::Debug)]
#[debug(bound(A::Cancellable: Debug))]
struct StreamingSynthesisOptions<A: infer::AsyncExt> {
    synthesis: SynthesisOptions<A>,
    segmentation: AudioSegmentation,
}

impl<A: infer::AsyncExt> Default for StreamingSynthesisOptions<A> {
    fn default() -> Self {
        Self {
            synthesis: Default::default(),
            segmentation: Default::default(),
        }
    }
}

/// ハードウェアアクセラレーションモードを設定する設定値。
#[cfg_attr(doc, doc(alias = "VoicevoxAccelerationMode"))]
#[expect(
    clippy::manual_non_exhaustive,
    reason = "バインディングを作るときはexhaustiveとして扱いたい"
)]
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AccelerationMode {
    /// 実行環境に合った適切なハードウェアアクセラレーションモードを選択する。
    #[default]
    Auto,
    /// ハードウェアアクセラレーションモードを"CPU"に設定する。
    Cpu,
    /// ハードウェアアクセラレーションモードを"GPU"に設定する。
    Gpu,
    #[doc(hidden)]
    __NonExhaustive,
}

#[derive(Debug)]
struct InitializeOptions {
    acceleration_mode: AccelerationMode,
    cpu_num_threads: u16,
}

impl Default for InitializeOptions {
    fn default() -> Self {
        Self {
            acceleration_mode: Default::default(),
            cpu_num_threads: DEFAULT_CPU_NUM_THREADS,
        }
    }
}

#[derive(Default, Clone, Copy, Debug)]
struct LoadVoiceModelOptions {
    on_existing: OnExistingVoiceModelId,
    domains: crate::LoadDomains,
}

trait AsyncExt: infer::AsyncExt {
    async fn unblock<T, F>(f: F) -> T
    where
        F: FnOnce() -> T + Send + 'static,
        T: Send + 'static;
}

impl AsyncExt for SingleTasked {
    async fn unblock<T, F>(f: F) -> T
    where
        F: FnOnce() -> T + Send + 'static,
        T: Send + 'static,
    {
        f()
    }
}

impl AsyncExt for BlockingThreadPool {
    async fn unblock<T, F>(f: F) -> T
    where
        F: FnOnce() -> T + Send + 'static,
        T: Send + 'static,
    {
        ::blocking::unblock(f).await
    }
}

#[derive(derive_more::Debug)]
struct Inner<T, A: Async> {
    status: Arc<Status<crate::blocking::Onnxruntime>>,
    text_analyzer: T,
    use_gpu: bool,
    #[debug(ignore)]
    _marker: PhantomData<fn(A) -> A>,
}

#[derive(derive_more::Debug)]
struct InnerRefWithoutTextAnalyzer<'a, A: Async> {
    status: &'a Arc<Status<crate::blocking::Onnxruntime>>,
    use_gpu: bool,
    #[debug(ignore)]
    _marker: PhantomData<fn(A) -> A>,
}

impl<T> From<Inner<T, BlockingThreadPool>>
    for Inner<AssumeSingleTasked<AssumeBlockable<T>>, SingleTasked>
{
    fn from(from: Inner<T, BlockingThreadPool>) -> Self {
        Self {
            status: from.status,
            text_analyzer: AssumeSingleTasked(AssumeBlockable(from.text_analyzer)),
            use_gpu: from.use_gpu,
            _marker: PhantomData,
        }
    }
}

#[derive(derive_more::Debug)]
#[debug("{_0:?}")]
struct AssumeSingleTasked<T>(T);

impl<T: crate::blocking::TextAnalyzer> crate::nonblocking::TextAnalyzer for AssumeSingleTasked<T> {
    async fn analyze(&self, text: &str) -> anyhow::Result<Vec<AccentPhrase>> {
        self.0.analyze(text)
    }
}

pub struct AssumeBlockable<T>(T);

impl<T: crate::nonblocking::TextAnalyzer> crate::blocking::TextAnalyzer for AssumeBlockable<T> {
    fn analyze(&self, text: &str) -> anyhow::Result<Vec<AccentPhrase>> {
        self.0.analyze(text).block_on()
    }
}

impl<T, A: AsyncExt> Inner<T, A> {
    fn new(
        onnxruntime: &'static crate::blocking::Onnxruntime,
        text_analyzer: T,
        options: &InitializeOptions,
    ) -> Result<Self> {
        #[cfg(windows)]
        list_windows_video_cards();

        let gpu_candidates = match std::env::var("VV_GPU_BACKEND")
            .ok()
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref()
        {
            Some("cuda") => vec![GpuSpec::Cuda],
            Some("dml") | Some("directml") => vec![GpuSpec::Dml],
            _ => GpuSpec::defaults(),
        };

        let test_gpus = || {
            info!("GPUをテストします:");
            let availabilities = devices::test_gpus(
                gpu_candidates.clone(),
                crate::blocking::Onnxruntime::DISPLAY_NAME,
                onnxruntime.supported_devices()?,
                |gpu| onnxruntime.test_gpu(gpu),
            );
            for line in availabilities.to_string().lines() {
                info!("  {line}");
            }
            crate::Result::Ok(availabilities)
        };

        let device_for_heavy = match options.acceleration_mode {
            AccelerationMode::Auto => match *test_gpus()?.oks() {
                [] => DeviceSpec::Cpu,
                [gpu, ..] => DeviceSpec::Gpu(gpu),
            },
            AccelerationMode::Cpu => DeviceSpec::Cpu,
            AccelerationMode::Gpu => {
                let availabilities = test_gpus()?;
                match *availabilities.oks() {
                    [] => return Err(ErrorRepr::GpuSupport(availabilities).into()),
                    [gpu, ..] => DeviceSpec::Gpu(gpu),
                }
            }
            AccelerationMode::__NonExhaustive => unreachable!(),
        };

        let gpu_gfi = matches!(device_for_heavy, DeviceSpec::Gpu(_))
            && std::env::var("VV_GPU_GFI").ok().as_deref() == Some("1");

        info!(
            "{device_for_heavy}を利用します (gfi={})",
            if gpu_gfi { device_for_heavy } else { DeviceSpec::Cpu }
        );

        // 軽いモデルはこちらを使う（CPU 既定）
        let light_session_options =
            InferenceSessionOptions::new(options.cpu_num_threads, DeviceSpec::Cpu);
        // gfi モデル: 既定はハイブリッド（CPU 維持）。VV_GPU_GFI=1 指定時のみ GPU へオフロード。
        let gfi_session_options = InferenceSessionOptions::new(
            options.cpu_num_threads,
            if gpu_gfi {
                device_for_heavy
            } else {
                DeviceSpec::Cpu
            },
        );
        // 継続長（pd.bin, 50KB）モデルは小さく、常に CPU 1 スレッド固定で PCIe 転送と同期オーバーヘッドを削減する
        let duration_session_options =
            InferenceSessionOptions::new(options.cpu_num_threads, DeviceSpec::Cpu)
                .with_role(SessionRole::Duration);
        // 音高（intonation）モデルは自己回帰ループで小さな演算が多く、常に CPU 1 スレッドの方が速い
        let intonation_session_options =
            InferenceSessionOptions::new(options.cpu_num_threads, DeviceSpec::Cpu)
                .with_role(SessionRole::Intonation);

        // 重いモデルはこちらを使う
        let heavy_session_options = InferenceSessionOptions::new(options.cpu_num_threads, device_for_heavy)
            .with_role(SessionRole::Heavy);

        let status = Status::new(
            onnxruntime,
            InferenceDomainMap {
                talk: enum_map! {
                    TalkOperation::PredictDuration => duration_session_options,
                    TalkOperation::PredictIntonation => intonation_session_options,
                    TalkOperation::Decode => heavy_session_options,
                },
                streaming_talk: enum_map! {
                    StreamingTalkOperation::PredictDuration => duration_session_options,
                    StreamingTalkOperation::GenerateFullIntermediate => gfi_session_options,
                    StreamingTalkOperation::PredictIntonation => intonation_session_options,
                    StreamingTalkOperation::RenderAudioSegment => heavy_session_options,
                },
                singing_teacher: enum_map! {
                    SingingTeacherOperation::PredictSingConsonantLength
                    | SingingTeacherOperation::PredictSingF0
                    | SingingTeacherOperation::PredictSingVolume => light_session_options,
                },
                frame_decode: enum_map! {
                    FrameDecodeOperation::SfDecode => heavy_session_options,
                },
            },
        )
        .into();

        let use_gpu = matches!(device_for_heavy, DeviceSpec::Gpu(_));

        Ok(Self {
            status,
            text_analyzer,
            use_gpu,
            _marker: PhantomData,
        })
    }

    fn without_text_analyzer(&self) -> InnerRefWithoutTextAnalyzer<'_, A> {
        InnerRefWithoutTextAnalyzer {
            status: &self.status,
            use_gpu: self.use_gpu,
            _marker: PhantomData,
        }
    }

    fn fill_debug_struct_body(&self, mut fmt: fmt::DebugStruct<'_, '_>) -> fmt::Result
    where
        T: Debug,
    {
        let Self {
            status,
            text_analyzer,
            use_gpu,
            _marker: _,
        } = self;

        fmt.field("status", status)
            .field("text_analyzer", text_analyzer)
            .field("use_gpu", use_gpu)
            .finish_non_exhaustive()
    }
}

trait AsInner {
    type TextAnalyzer;
    type Async: AsyncExt;
    fn status(&self) -> &Arc<Status<crate::blocking::Onnxruntime>>;
    fn text_analyzer(&self) -> &Self::TextAnalyzer;
    fn use_gpu(&self) -> bool;

    fn without_text_analyzer_cloned(&self) -> Inner<(), Self::Async> {
        Inner {
            status: self.status().clone(),
            text_analyzer: (),
            use_gpu: self.use_gpu(),
            _marker: PhantomData,
        }
    }

    fn onnxruntime(&self) -> &'static crate::blocking::Onnxruntime {
        self.status().rt
    }

    fn is_gpu_mode(&self) -> bool {
        self.use_gpu()
    }

    async fn load_voice_model(
        &self,
        model: &voice_model::Inner<Self::Async>,
        options: LoadVoiceModelOptions,
    ) -> crate::Result<()> {
        // TOCTOUが起きたとしてもモデルを二度ロードするだけで済む。
        // それよりも`Status`のロック期間を最小にすることを優先したい。
        if options.on_existing == OnExistingVoiceModelId::Skip
            && self.is_loaded_voice_model(model.id())
        {
            return Ok(());
        }

        let model_bytes = model.read_inference_models(options.domains).await?;

        let status = self.status().clone();
        let header = model.header().clone();
        Self::Async::unblock(move || {
            status.insert_model(&header, &model_bytes, options.on_existing)
        })
        .await
    }

    fn unload_voice_model(&self, voice_model_id: VoiceModelId) -> Result<()> {
        self.status().unload_model(voice_model_id)
    }

    fn is_loaded_voice_model(&self, voice_model_id: VoiceModelId) -> bool {
        self.status().is_loaded_model(voice_model_id)
    }

    fn is_loaded_model_by_style_id(&self, style_id: StyleId) -> bool {
        self.status().is_loaded_model_by_style_id(style_id)
    }

    fn metas(&self) -> VoiceModelMeta {
        self.status().metas()
    }

    async fn create_audio_feature(
        &self,
        audio_query: &AudioQuery,
        style_id: StyleId,
        options: &SynthesisOptions<Self::Async>,
    ) -> Result<AudioFeature> {
        let Saturating(frame_length) = audio_query
            .frame_length()
            .enable_interrogative_upspeak(options.enable_interrogative_upspeak)
            .calculate();

        let audio_query = audio_query.to_validated()?;

        let DecoderFeature { f0, phoneme } =
            audio_query.decoder_feature(options.enable_interrogative_upspeak);

        let spec = self
            .generate_full_intermediate(
                f0.len(),
                PhonemeCode::num_phoneme(),
                &f0,
                phoneme.as_flattened(),
                style_id,
            )
            .await?;

        let audio_feature = AudioFeature::new(spec, style_id, audio_query.pcm_options());

        assert_eq!(
            frame_length,
            audio_feature.len(),
            "the actual `AudioFeature` length is different from expected value. this is a bug",
        );

        Ok(audio_feature)
    }

    // ここで`impl Into<…>`を要求すると、futureが`Send`ではなくなってしまうらしい。
    async fn render(&self, audio: AudioFeatureSlice<'_>) -> Result<Vec<u8>> {
        // TODO: 44.1kHzなどの対応
        let spec_segment = audio.segment_with_margin();
        let wave_with_margin = self
            .render_audio_segment(spec_segment.to_owned(), audio.style_id())
            .await?;
        let wave = trim_margin_from_wave(wave_with_margin);
        Ok(to_s16le_pcm(
            wave.as_slice()
                .expect("`trim_margin_from_wave` should just trim an array"),
            audio.pcm_options(),
        ))
    }

    async fn synthesis(
        &self,
        audio_query: &AudioQuery,
        style_id: StyleId,
        options: &SynthesisOptions<Self::Async>,
    ) -> Result<Vec<u8>> {
        if self.status().contains_domain::<TalkDomain>(style_id) {
            let audio_query = audio_query.to_validated()?;
            let DecoderFeature { f0, phoneme } =
                audio_query.decoder_feature(options.enable_interrogative_upspeak);
            let wave = &self
                .decode(
                    f0.len(),
                    PhonemeCode::num_phoneme(),
                    &f0,
                    phoneme.as_flattened(),
                    style_id,
                    options.cancellable,
                )
                .await?;
            return Ok(wav_from_s16le(
                &to_s16le_pcm(wave, audio_query.pcm_options()),
                audio_query.output_sampling_rate.get().get(),
                audio_query.output_stereo,
            ));
        }
        let audio = self
            .create_audio_feature(audio_query, style_id, options)
            .await?;
        let pcm = self.render((&audio).into()).await?;
        Ok(wav_from_s16le(
            &pcm,
            audio_query.output_sampling_rate.get().get(),
            audio_query.output_stereo,
        ))
    }

    async fn create_accent_phrases_from_kana(
        &self,
        kana: &str,
        style_id: StyleId,
    ) -> Result<Vec<AccentPhrase>> {
        let accent_phrases = parse_kana(kana)?;
        self.replace_mora_data(&accent_phrases, style_id).await
    }

    async fn replace_mora_data(
        &self,
        accent_phrases: &[AccentPhrase],
        style_id: StyleId,
    ) -> Result<Vec<AccentPhrase>> {
        let accent_phrases = self
            .replace_phoneme_length(accent_phrases, style_id)
            .await?;
        self.replace_mora_pitch(&accent_phrases, style_id).await
    }

    async fn replace_phoneme_length(
        &self,
        accent_phrases: &[AccentPhrase],
        style_id: StyleId,
    ) -> Result<Vec<AccentPhrase>> {
        let accent_phrases = &accent_phrases
            .iter()
            .map(AccentPhrase::to_validated)
            .collect::<std::result::Result<Vec<_>, _>>()?;

        let (_, phoneme_data_list) = initial_process(accent_phrases);

        let (_, _, vowel_indexes_data) = split_mora(&phoneme_data_list);

        let phoneme_list_s = bytemuck::must_cast_slice(&phoneme_data_list);
        let phoneme_length = self.predict_duration(phoneme_list_s, style_id).await?;

        let mut index = 0;
        let new_accent_phrases = accent_phrases
            .iter()
            .map(|accent_phrase| ValidatedAccentPhrase {
                moras: accent_phrase
                    .moras
                    .iter()
                    .map(|mora| {
                        let new_mora = ValidatedMora {
                            consonant: mora.consonant.as_ref().map(|consonant| {
                                consonant.with_length(
                                    phoneme_length[vowel_indexes_data[index + 1] as usize - 1],
                                )
                            }),
                            vowel: mora.vowel.with_length(
                                phoneme_length[vowel_indexes_data[index + 1] as usize],
                            ),
                            ..mora.clone()
                        };
                        index += 1;
                        new_mora
                    })
                    .collect(),
                pause_mora: accent_phrase.pause_mora.as_ref().map(|pause_mora| {
                    let new_pause_mora = ValidatedMora {
                        vowel: pause_mora
                            .vowel
                            .with_length(phoneme_length[vowel_indexes_data[index + 1] as usize]),
                        ..pause_mora.clone()
                    };
                    index += 1;
                    new_pause_mora
                }),
                ..accent_phrase.clone()
            })
            .map(Into::into)
            .collect();

        return Ok(new_accent_phrases);

        #[ext]
        impl<P: Clone> LengthedPhoneme<P> {
            fn with_length(&self, length: PositiveFinite<f32>) -> LengthedPhoneme<P> {
                LengthedPhoneme {
                    phoneme: self.phoneme.clone(),
                    length,
                }
            }
        }
    }

    async fn replace_mora_pitch(
        &self,
        accent_phrases: &[AccentPhrase],
        style_id: StyleId,
    ) -> Result<Vec<AccentPhrase>> {
        let accent_phrases = &accent_phrases
            .iter()
            .map(AccentPhrase::to_validated)
            .collect::<std::result::Result<Vec<_>, _>>()?;

        let (_, phoneme_data_list) = initial_process(accent_phrases);

        let mut base_start_accent_list = vec![0];
        let mut base_end_accent_list = vec![0];
        let mut base_start_accent_phrase_list = vec![0];
        let mut base_end_accent_phrase_list = vec![0];
        for accent_phrase in accent_phrases {
            let mut accent = usize::from(accent_phrase.accent.get() != 1);
            create_one_accent_list(&mut base_start_accent_list, accent_phrase, accent as i32);

            accent = accent_phrase.accent.get() - 1;
            create_one_accent_list(&mut base_end_accent_list, accent_phrase, accent as i32);
            create_one_accent_list(&mut base_start_accent_phrase_list, accent_phrase, 0);
            create_one_accent_list(&mut base_end_accent_phrase_list, accent_phrase, -1);
        }
        base_start_accent_list.push(0);
        base_end_accent_list.push(0);
        base_start_accent_phrase_list.push(0);
        base_end_accent_phrase_list.push(0);

        let (consonant_phoneme_data_list, vowel_phoneme_data_list, vowel_indexes) =
            split_mora(&phoneme_data_list);

        let consonant_phoneme_list = bytemuck::must_cast_slice(&consonant_phoneme_data_list);
        let vowel_phoneme_list = bytemuck::must_cast_slice(&vowel_phoneme_data_list);

        let mut start_accent_list = Vec::with_capacity(vowel_indexes.len());
        let mut end_accent_list = Vec::with_capacity(vowel_indexes.len());
        let mut start_accent_phrase_list = Vec::with_capacity(vowel_indexes.len());
        let mut end_accent_phrase_list = Vec::with_capacity(vowel_indexes.len());

        for vowel_index in vowel_indexes {
            start_accent_list.push(base_start_accent_list[vowel_index as usize]);
            end_accent_list.push(base_end_accent_list[vowel_index as usize]);
            start_accent_phrase_list.push(base_start_accent_phrase_list[vowel_index as usize]);
            end_accent_phrase_list.push(base_end_accent_phrase_list[vowel_index as usize]);
        }

        let mut f0_list = self
            .predict_intonation(
                vowel_phoneme_list.len(),
                vowel_phoneme_list,
                consonant_phoneme_list,
                &start_accent_list,
                &end_accent_list,
                &start_accent_phrase_list,
                &end_accent_phrase_list,
                style_id,
            )
            .await?;

        for i in 0..vowel_phoneme_data_list.len() {
            if vowel_phoneme_data_list[i].is_unvoiced() {
                f0_list[i] = tf32::ZERO.into();
            }
        }

        let mut index = 0;
        let new_accent_phrases = accent_phrases
            .iter()
            .map(|accent_phrase| ValidatedAccentPhrase {
                moras: accent_phrase
                    .moras
                    .iter()
                    .map(|mora| {
                        let new_mora = ValidatedMora {
                            pitch: f0_list[index + 1],
                            ..mora.clone()
                        };
                        index += 1;
                        new_mora
                    })
                    .collect(),
                pause_mora: accent_phrase.pause_mora.as_ref().map(|pause_mora| {
                    let new_pause_mora = ValidatedMora {
                        pitch: f0_list[index + 1],
                        ..pause_mora.clone()
                    };
                    index += 1;
                    new_pause_mora
                }),
                ..accent_phrase.clone()
            })
            .map(Into::into)
            .collect();

        return Ok(new_accent_phrases);

        fn create_one_accent_list(
            accent_list: &mut Vec<i64>,
            accent_phrase: &ValidatedAccentPhrase<'_>,
            point: i32,
        ) {
            let mut one_accent_list: Vec<i64> = Vec::new();

            for (i, mora) in accent_phrase.moras.iter().enumerate() {
                let value = (i as i32 == point
                    || (point < 0 && i == (accent_phrase.moras.len() as i32 + point) as usize))
                    .into();
                one_accent_list.push(value);
                if mora.consonant.is_some() {
                    one_accent_list.push(value);
                }
            }
            if accent_phrase.pause_mora.is_some() {
                one_accent_list.push(0);
            }
            accent_list.extend(one_accent_list)
        }
    }

    async fn create_audio_query_from_kana(
        &self,
        kana: &str,
        style_id: StyleId,
    ) -> Result<AudioQuery> {
        let accent_phrases = self.create_accent_phrases_from_kana(kana, style_id).await?;
        let mut query =
            AudioQuery::from_accent_phrases(accent_phrases).with_kana(Some(kana.to_owned()));
        apply_p9_query_polish(&mut query);
        Ok(query)
    }

    async fn tts_from_kana(
        &self,
        kana: &str,
        style_id: StyleId,
        options: &TtsOptions<Self::Async>,
    ) -> Result<Vec<u8>> {
        let audio_query = &self.create_audio_query_from_kana(kana, style_id).await?;
        self.synthesis(audio_query, style_id, options.as_ref())
            .await
    }

    async fn create_accent_phrases(
        &self,
        text: &str,
        style_id: StyleId,
    ) -> Result<Vec<AccentPhrase>>
    where
        Self::TextAnalyzer: crate::nonblocking::TextAnalyzer,
    {
        let accent_phrases = self.text_analyzer().analyze_(text).await?;
        self.replace_mora_data(&accent_phrases, style_id).await
    }

    async fn create_audio_query(&self, text: &str, style_id: StyleId) -> Result<AudioQuery>
    where
        Self::TextAnalyzer: crate::nonblocking::TextAnalyzer,
    {
        let accent_phrases = self.text_analyzer().analyze_(text).await?;
        let boundary_hints = crate::engine::polish::take_last_boundary_hints();
        let p9_opts = PolishOptions::from_env();
        let accent_phrases = self.replace_mora_data(&accent_phrases, style_id).await?;
        let mut query: AudioQuery = accent_phrases.into();
        if p9_opts.enabled {
            let report = crate::engine::polish::insert_pauses_post_predict_with_hints(
                &mut query,
                &p9_opts,
                &boundary_hints,
            );
            if !report.inserted_pauses.is_empty() || report.contour_long_run {
                emit_p9_query_trace(&p9_opts, &report);
            }
        }
        Ok(query)
    }

    async fn tts(
        &self,
        text: &str,
        style_id: StyleId,
        options: &TtsOptions<Self::Async>,
    ) -> Result<Vec<u8>>
    where
        Self::TextAnalyzer: crate::nonblocking::TextAnalyzer,
    {
        let audio_query = &self.create_audio_query(text, style_id).await?;
        self.synthesis(audio_query, style_id, options.as_ref())
            .await
    }

    async fn create_sing_frame_audio_query(
        &self,
        score: &Score,
        style_id: StyleId,
    ) -> Result<FrameAudioQuery> {
        let ValidatedScore { notes } = &score.try_into()?;

        let ConsonantLengthsFeature {
            note_lengths,
            note_constants,
            note_vowels,
        } = notes.into();

        let consonant_lengths = &self
            .status()
            .predict_sing_consonant_length::<Self::Async>(
                note_constants,
                note_vowels,
                note_lengths,
                style_id,
            )
            .await?
            .into_vec();

        let consonant_lengths = (|| {
            let consonant_lengths = NonEmptySlice::new(consonant_lengths)
                .with_context(|| "output is an empty array")?;
            ensure!(consonant_lengths.len() == notes.len(), "wrong length");
            for (
                &consonant_length,
                ValidatedNote {
                    pau_or_key_and_lyric,
                    ..
                },
            ) in itertools::zip_eq(consonant_lengths, notes)
            {
                if consonant_length == 0 && pau_or_key_and_lyric.has_consonant() {
                    bail!("inferred `0` for mora with a consonant");
                }
                if consonant_length != 0 && !pau_or_key_and_lyric.has_consonant() {
                    bail!("inferred non-zero for mora without a consonant")
                }
            }
            Ok(consonant_lengths)
        })()
        .map_err(|source| ErrorRepr::RunModel { note: None, source })?;

        let phoneme_lengths = song::interpret::phoneme_lengths(
            consonant_lengths,
            &notes
                .iter()
                .map(|&ValidatedNote { frame_length, .. }| frame_length)
                .collect::<NonEmptyVec<_>>(),
        );

        let frame_phonemes = itertools::zip_eq(Vec::from(notes), phoneme_lengths)
            .map(
                |(PhonemeFeature { phoneme, note_id }, frame_length)| FramePhoneme {
                    phoneme: phoneme.into(),
                    frame_length,
                    note_id,
                },
            )
            .collect::<Vec<_>>();

        let (phonemes_by_frame, keys_by_frame) =
            song::validate::frame_phoneme_note_pairs(&frame_phonemes, notes.as_ref())
                .expect("`frame_phonemes`' phonemes should come from `notes`")
                .flat_map(|(p, n)| song::interpret::repeat_phoneme_code_and_key(p, n))
                .unzip_into_array1s();

        let f0s = self
            .create_sing_frame_f0_(phonemes_by_frame.clone(), keys_by_frame.clone(), style_id)
            .await?;

        let volumes = self
            .create_sing_frame_volume_(phonemes_by_frame, keys_by_frame, &f0s, style_id)
            .await?;

        Ok(FrameAudioQuery {
            f0: f0s,
            volume: volumes,
            phonemes: frame_phonemes,
            volume_scale: positive_finite_f32!(1.),
            output_sampling_rate: Default::default(),
            output_stereo: false,
        })
    }

    async fn create_sing_frame_f0(
        &self,
        score: &Score,
        frame_audio_query: &FrameAudioQuery,
        style_id: StyleId,
    ) -> Result<Vec<PositiveFinite<f32>>> {
        let ValidatedScore { notes } = score.try_into()?;
        frame_audio_query.validate();

        let (phonemes_by_frame, keys_by_frame) =
            song::validate::frame_phoneme_note_pairs(&frame_audio_query.phonemes, notes.as_ref())?
                .flat_map(|(p, n)| song::interpret::repeat_phoneme_code_and_key(p, n))
                .unzip_into_array1s();

        self.create_sing_frame_f0_(phonemes_by_frame, keys_by_frame, style_id)
            .await
    }

    async fn create_sing_frame_f0_(
        &self,
        phonemes_by_frame: ndarray::Array1<i64>,
        keys_by_frame: ndarray::Array1<i64>,
        style_id: StyleId,
    ) -> Result<Vec<PositiveFinite<f32>>> {
        if phonemes_by_frame.is_empty() && keys_by_frame.is_empty() {
            // 一貫性の観点から、推論を行わない場合でも`StyleNotFound`エラーが出るようにする。
            self.status().ids_for::<SingingTeacherDomain>(style_id)?;
            return Ok(vec![]);
        }

        // TODO: typed_floatsにissueかPRを出しに行き、スライス変換かbytemuck対応を入れてもらう

        let f0s = self
            .status()
            .predict_sing_f0::<Self::Async>(phonemes_by_frame, keys_by_frame, style_id)
            .await?;

        ensure_positive_finite(&f0s.into_vec(), |invalid| {
            anyhow!("`predict_sing_f0` returned an array that contains: {invalid}")
        })
    }

    async fn create_sing_frame_volume(
        &self,
        score: &Score,
        frame_audio_query: &FrameAudioQuery,
        style_id: StyleId,
    ) -> Result<Vec<NonNaNFinite<f32>>> {
        let ValidatedScore { notes } = score.try_into()?;
        frame_audio_query.validate();

        frame_audio_query.warn_for_f0_len();

        let (phonemes_by_frame, keys_by_frame) =
            song::validate::frame_phoneme_note_pairs(&frame_audio_query.phonemes, notes.as_ref())?
                .flat_map(|(p, n)| song::interpret::repeat_phoneme_code_and_key(p, n))
                .unzip_into_array1s();

        self.create_sing_frame_volume_(
            phonemes_by_frame,
            keys_by_frame,
            &frame_audio_query.f0,
            style_id,
        )
        .await
        .map_err(|mut err| {
            if let crate::Error(ErrorRepr::RunModel { note, .. }) = &mut err {
                assert!(note.is_none());
                *note = (frame_audio_query.f0.len() != frame_audio_query.total_frame_length())
                    .then_some("おそらく`f0`の長さが、`frame_length`の合計値と異なるためです");
            }
            err
        })
    }

    async fn create_sing_frame_volume_(
        &self,
        phonemes_by_frame: ndarray::Array1<i64>,
        keys_by_frame: ndarray::Array1<i64>,
        f0s: &[PositiveFinite<f32>],
        style_id: StyleId,
    ) -> Result<Vec<NonNaNFinite<f32>>> {
        if phonemes_by_frame.is_empty() && keys_by_frame.is_empty() && f0s.is_empty() {
            // 一貫性の観点から、推論を行わない場合でも`StyleNotFound`エラーが出るようにする。
            self.status().ids_for::<SingingTeacherDomain>(style_id)?;
            return Ok(vec![]);
        }

        // TODO: typed_floatsにissueかPRを出しに行き、スライス変換かbytemuck対応を入れてもらう

        let f0s = f0s.iter().copied().map(Into::into).collect();

        let volumes = self
            .status()
            .predict_sing_volume::<Self::Async>(phonemes_by_frame, keys_by_frame, f0s, style_id)
            .await?;

        ensure_non_nan_finite(&volumes.into_vec(), |invalid| {
            anyhow!("`predict_sing_volume` returned an array that contains: {invalid}")
        })
    }

    async fn frame_synthesis(
        &self,
        frame_audio_query: &FrameAudioQuery,
        style_id: StyleId,
        options: &SynthesisOptions<Self::Async>,
    ) -> Result<Vec<u8>> {
        frame_audio_query.validate();

        frame_audio_query.warn_for_f0_len();
        frame_audio_query.warn_for_volume_len();

        let SfDecoderFeature {
            frame_phonemes,
            f0s,
            volumes,
        } = frame_audio_query.into();

        let wave = &if frame_phonemes.is_empty() && f0s.is_empty() && volumes.is_empty() {
            // 一貫性の観点から、推論を行わない場合でも`StyleNotFound`エラーが出るようにする。
            self.status().ids_for::<SingingTeacherDomain>(style_id)?;
            vec![]
        } else {
            self.status()
                .sf_decode::<Self::Async>(
                    frame_phonemes,
                    f0s,
                    volumes,
                    style_id,
                    options.cancellable,
                )
                .await
                .map_err(|mut err| {
                    if let crate::Error(ErrorRepr::RunModel { note, .. }) = &mut err {
                        assert!(note.is_none());
                        *note = (frame_audio_query.f0.len()
                            != frame_audio_query.total_frame_length()
                            || frame_audio_query.volume.len()
                                != frame_audio_query.total_frame_length())
                        .then_some(
                            "おそらく`f0`または`volume`の長さが、\
                             `frame_length`の合計値と異なるためです",
                        );
                    }
                    err
                })?
                .into_vec()
        };

        Ok(wav_from_s16le(
            &to_s16le_pcm(wave, frame_audio_query.pcm_options()),
            frame_audio_query.output_sampling_rate.get().get(),
            frame_audio_query.output_stereo,
        ))
    }

    // TODO: この層を破壊する
    async fn predict_duration(
        &self,
        phoneme_vector: &[i64],
        style_id: StyleId,
    ) -> Result<Vec<PositiveFinite<f32>>> {
        let status = self.status().clone();
        let phoneme_vector = ndarray::arr1(phoneme_vector);
        status
            .predict_duration::<Self::Async>(phoneme_vector, style_id)
            .await
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "compatible_engineでの`predict_intonation`の形を考えると、ここの引数を構造体に\
                  まとめたりしても可読性に寄与しない"
    )]
    async fn predict_intonation(
        &self,
        length: usize,
        vowel_phoneme_vector: &[i64],
        consonant_phoneme_vector: &[i64],
        start_accent_vector: &[i64],
        end_accent_vector: &[i64],
        start_accent_phrase_vector: &[i64],
        end_accent_phrase_vector: &[i64],
        style_id: StyleId,
    ) -> Result<Vec<NonNaNFinite<f32>>> {
        let status = self.status().clone();
        let vowel_phoneme_vector = ndarray::arr1(vowel_phoneme_vector);
        let consonant_phoneme_vector = ndarray::arr1(consonant_phoneme_vector);
        let start_accent_vector = ndarray::arr1(start_accent_vector);
        let end_accent_vector = ndarray::arr1(end_accent_vector);
        let start_accent_phrase_vector = ndarray::arr1(start_accent_phrase_vector);
        let end_accent_phrase_vector = ndarray::arr1(end_accent_phrase_vector);
        status
            .predict_intonation::<Self::Async>(
                length,
                vowel_phoneme_vector,
                consonant_phoneme_vector,
                start_accent_vector,
                end_accent_vector,
                start_accent_phrase_vector,
                end_accent_phrase_vector,
                style_id,
            )
            .await
    }

    async fn generate_full_intermediate(
        &self,
        length: usize,
        phoneme_size: usize,
        f0: &[f32],
        phoneme_vector: &[f32],
        style_id: StyleId,
    ) -> Result<Box<[[f32; AUDIO_FEATURE_BINS]]>> {
        let status = self.status().clone();
        let f0 = ndarray::arr1(f0);
        let phoneme_vector = ndarray::arr1(phoneme_vector);
        status
            .generate_full_intermediate::<Self::Async>(
                length,
                phoneme_size,
                f0,
                phoneme_vector,
                style_id,
            )
            .await
    }

    async fn render_audio_segment(
        &self,
        spec: ndarray::Array2<f32>,
        style_id: StyleId,
    ) -> Result<ndarray::Array1<f32>> {
        let status = self.status().clone();
        status
            .render_audio_segment::<Self::Async>(spec, style_id)
            .await
    }

    async fn decode(
        &self,
        length: usize,
        phoneme_size: usize,
        f0: &[f32],
        phoneme_vector: &[f32],
        style_id: StyleId,
        cancellable: <Self::Async as infer::AsyncExt>::Cancellable,
    ) -> Result<Vec<f32>> {
        let status = self.status().clone();
        let f0 = ndarray::arr1(f0);
        let phoneme_vector = ndarray::arr1(phoneme_vector);
        status
            .decode::<Self::Async>(
                length,
                phoneme_size,
                f0,
                phoneme_vector,
                style_id,
                cancellable,
            )
            .await
    }
}

impl<T, A: AsyncExt> AsInner for Inner<T, A> {
    type TextAnalyzer = T;
    type Async = A;

    fn status(&self) -> &Arc<Status<crate::blocking::Onnxruntime>> {
        &self.status
    }

    fn text_analyzer(&self) -> &Self::TextAnalyzer {
        &self.text_analyzer
    }

    fn use_gpu(&self) -> bool {
        self.use_gpu
    }
}

impl<A: AsyncExt> AsInner for InnerRefWithoutTextAnalyzer<'_, A> {
    type TextAnalyzer = ();
    type Async = A;

    fn status(&self) -> &Arc<Status<crate::blocking::Onnxruntime>> {
        self.status
    }

    fn text_analyzer(&self) -> &Self::TextAnalyzer {
        &()
    }

    fn use_gpu(&self) -> bool {
        self.use_gpu
    }
}

impl<R: InferenceRuntime> Status<R> {
    async fn predict_duration<A: infer::AsyncExt>(
        &self,
        phoneme_vector: ndarray::Array1<i64>,
        style_id: StyleId,
    ) -> Result<Vec<PositiveFinite<f32>>> {
        // `TalkDomain`と`StreamingTalkDomain`の両方がある場合、`TalkDomain`を優先
        if self.contains_domain::<TalkDomain>(style_id) {
            let (model_id, inner_voice_id) = self.ids_for::<TalkDomain>(style_id)?;
            let talk::PredictDurationOutput {
                phoneme_length: output,
            } = self
                .run_session::<A, _>(
                    model_id,
                    talk::PredictDurationInput {
                        phoneme_list: phoneme_vector,
                        speaker_id: ndarray::arr1(&[inner_voice_id.raw_id().into()]),
                    },
                    A::LIGHT_INFERENCE_CANCELLABLE,
                )
                .await?;
            let output = ensure_non_nan_finite(&output.into_vec(), |invalid| {
                anyhow!("`predict_duration` returned an array that contains: {invalid}")
            })?;
            return Ok(ensure_minimum_phoneme_length(output));
        }
        let (model_id, inner_voice_id) = self.ids_for::<StreamingTalkDomain>(style_id)?;

        let streaming_talk::PredictDurationOutput {
            phoneme_length: output,
        } = self
            .run_session::<A, _>(
                model_id,
                streaming_talk::PredictDurationInput {
                    phoneme_list: phoneme_vector,
                    speaker_id: ndarray::arr1(&[inner_voice_id.raw_id().into()]),
                },
                A::LIGHT_INFERENCE_CANCELLABLE,
            )
            .await?;
        let output = ensure_non_nan_finite(&output.into_vec(), |invalid| {
            anyhow!("`predict_duration` returned an array that contains: {invalid}")
        })?;
        Ok(ensure_minimum_phoneme_length(output))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "compatible_engineでの`predict_intonation`の形を考えると、ここの引数を構造体に\
                  まとめたりしても可読性に寄与しない"
    )]
    async fn predict_intonation<A: infer::AsyncExt>(
        &self,
        length: usize,
        vowel_phoneme_vector: ndarray::Array1<i64>,
        consonant_phoneme_vector: ndarray::Array1<i64>,
        start_accent_vector: ndarray::Array1<i64>,
        end_accent_vector: ndarray::Array1<i64>,
        start_accent_phrase_vector: ndarray::Array1<i64>,
        end_accent_phrase_vector: ndarray::Array1<i64>,
        style_id: StyleId,
    ) -> Result<Vec<NonNaNFinite<f32>>> {
        // `TalkDomain`と`StreamingTalkDomain`の両方がある場合、`TalkDomain`を優先
        if self.contains_domain::<TalkDomain>(style_id) {
            let (model_id, inner_voice_id) = self.ids_for::<TalkDomain>(style_id)?;
            let talk::PredictIntonationOutput { f0_list: output } = self
                .run_session::<A, _>(
                    model_id,
                    talk::PredictIntonationInput {
                        length: ndarray::arr0(length as i64),
                        vowel_phoneme_list: vowel_phoneme_vector,
                        consonant_phoneme_list: consonant_phoneme_vector,
                        start_accent_list: start_accent_vector,
                        end_accent_list: end_accent_vector,
                        start_accent_phrase_list: start_accent_phrase_vector,
                        end_accent_phrase_list: end_accent_phrase_vector,
                        speaker_id: ndarray::arr1(&[inner_voice_id.raw_id().into()]),
                    },
                    A::LIGHT_INFERENCE_CANCELLABLE,
                )
                .await?;
            return ensure_non_nan_finite(&output.into_vec(), |invalid| {
                anyhow!("`predict_intonation` returned an array that contains: {invalid}")
            });
        }
        let (model_id, inner_voice_id) = self.ids_for::<StreamingTalkDomain>(style_id)?;

        let streaming_talk::PredictIntonationOutput { f0_list: output } = self
            .run_session::<A, _>(
                model_id,
                streaming_talk::PredictIntonationInput {
                    length: ndarray::arr0(length as i64),
                    vowel_phoneme_list: vowel_phoneme_vector,
                    consonant_phoneme_list: consonant_phoneme_vector,
                    start_accent_list: start_accent_vector,
                    end_accent_list: end_accent_vector,
                    start_accent_phrase_list: start_accent_phrase_vector,
                    end_accent_phrase_list: end_accent_phrase_vector,
                    speaker_id: ndarray::arr1(&[inner_voice_id.raw_id().into()]),
                },
                A::LIGHT_INFERENCE_CANCELLABLE,
            )
            .await?;

        ensure_non_nan_finite(&output.into_vec(), |invalid| {
            anyhow!("`predict_intonation` returned an array that contains: {invalid}")
        })
    }

    /// モデル`generate_full_intermediate`の実行と、その前後の処理を行う。
    ///
    /// 無音パディングを付加して音声特徴量を計算し、マージン込みの音声特徴量を返す。
    async fn generate_full_intermediate<A: infer::AsyncExt>(
        &self,
        length: usize,
        phoneme_size: usize,
        f0: ndarray::Array1<f32>,
        phoneme_vector: ndarray::Array1<f32>,
        style_id: StyleId,
    ) -> Result<Box<[[f32; AUDIO_FEATURE_BINS]]>> {
        let (model_id, inner_voice_id) = self.ids_for::<StreamingTalkDomain>(style_id)?;

        let (length_with_padding, f0_with_padding, phoneme_with_padding) = pad_decoder_feature(
            f0,
            phoneme_vector
                .into_shape_with_order([length, phoneme_size])
                .unwrap(),
        );

        let f0_with_padding_len = f0_with_padding.len();

        let GenerateFullIntermediateOutput {
            spec: spec_with_padding,
        } = self
            .run_session::<A, _>(
                model_id,
                GenerateFullIntermediateInput {
                    f0: f0_with_padding
                        .into_shape_with_order([length_with_padding, 1])
                        .unwrap(),
                    phoneme: phoneme_with_padding,
                    speaker_id: ndarray::arr1(&[inner_voice_id.raw_id().into()]),
                },
                A::LIGHT_INFERENCE_CANCELLABLE,
            )
            .await?;

        if spec_with_padding.nrows() != f0_with_padding_len {
            return Err(ErrorRepr::RunModel {
                note: None,
                source: anyhow!(
                    "`generate_full_intermediate` returned an output with a different number \
                     of frames than the input: \
                     expected {f0_with_padding_len} frames, got {actual} frames",
                    actual = spec_with_padding.nrows(),
                ),
            }
            .into());
        }

        if spec_with_padding.ncols() != AUDIO_FEATURE_BINS {
            return Err(ErrorRepr::RunModel {
                note: None,
                source: anyhow!(
                    "`generate_full_intermediate` returned an output with {actual} columns. \
                     expected {AUDIO_FEATURE_BINS} columns",
                    actual = spec_with_padding.ncols(),
                ),
            }
            .into());
        }

        let (spec_with_padding, &[]) = spec_with_padding
            .as_slice()
            .expect("`ort` is not considered to output non standard ndarrays")
            .as_chunks()
        else {
            unreachable!("we've checked `ncols`");
        };

        // マージンがデータからはみ出さないことを保証
        // cf. https://github.com/VOICEVOX/voicevox_core/pull/854#discussion_r1803691291
        if MARGIN > PADDING_FRAME_LENGTH {
            unreachable!(
                "Validation error: Too short padding for input, please report this issue on GitHub."
            );
        }
        // マージン分を両端に残して音声特徴量を返す
        Ok((&spec_with_padding[PADDING_FRAME_LENGTH - MARGIN
            ..spec_with_padding.len() - PADDING_FRAME_LENGTH + MARGIN])
            .into())
    }

    /// 与えられた音声特徴量で音声生成。
    async fn render_audio_segment<A: infer::AsyncExt>(
        &self,
        spec: ndarray::Array2<f32>,
        style_id: StyleId,
    ) -> Result<ndarray::Array1<f32>> {
        let (model_id, _inner_voice_id) = self.ids_for::<StreamingTalkDomain>(style_id)?;
        let RenderAudioSegmentOutput { wave } = self
            .run_session::<A, _>(
                model_id,
                RenderAudioSegmentInput { spec },
                A::DEFAULT_HEAVY_INFERENCE_CANCELLABLE, // TODO: 外部から指定可能にする
            )
            .await?;
        Ok(wave)
    }

    async fn decode<A: infer::AsyncExt>(
        &self,
        length: usize,
        phoneme_size: usize,
        f0: ndarray::Array1<f32>,
        phoneme_vector: ndarray::Array1<f32>,
        style_id: StyleId,
        cancellable: A::Cancellable,
    ) -> Result<Vec<f32>> {
        // `TalkDomain`と`StreamingTalkDomain`の両方がある場合、`TalkDomain`を優先
        if self.contains_domain::<TalkDomain>(style_id) {
            let (model_id, inner_voice_id) = self.ids_for::<TalkDomain>(style_id)?;
            let (length_with_padding, f0_with_padding, phoneme_with_padding) = pad_decoder_feature(
                f0,
                phoneme_vector
                    .into_shape_with_order([length, phoneme_size])
                    .unwrap(),
            );
            let DecodeOutput { wave: output } = self
                .run_session::<A, _>(
                    model_id,
                    DecodeInput {
                        f0: f0_with_padding
                            .into_shape_with_order([length_with_padding, 1])
                            .unwrap(),
                        phoneme: phoneme_with_padding,
                        speaker_id: ndarray::arr1(&[inner_voice_id.raw_id().into()]),
                    },
                    cancellable,
                )
                .await?;
            let len = output.len();
            return Ok(output
                .slice_move(ndarray::s![
                    PADDING_FRAME_LENGTH * WAVE_SAMPLES_PER_FRAME
                        ..len - PADDING_FRAME_LENGTH * WAVE_SAMPLES_PER_FRAME,
                ])
                .as_standard_layout()
                .into_owned()
                .into_vec());
        }
        let intermediate = self
            .generate_full_intermediate::<A>(length, phoneme_size, f0, phoneme_vector, style_id)
            .await?
            .into_vec()
            .into();
        let output_with_margin = self
            .render_audio_segment::<A>(intermediate, style_id)
            .await?;
        let output = trim_margin_from_wave(output_with_margin);
        Ok(output.to_vec())
    }

    async fn predict_sing_consonant_length<A: infer::AsyncExt>(
        &self,
        consonant: ndarray::Array1<i64>,
        vowel: ndarray::Array1<i64>,
        note_duration: ndarray::Array1<i64>,
        style_id: StyleId,
    ) -> Result<ndarray::Array1<i64>> {
        let (model_id, inner_voice_id) = self.ids_for::<SingingTeacherDomain>(style_id)?;

        let PredictSingConsonantLengthOutput { consonant_lengths } = self
            .run_session::<A, _>(
                model_id,
                PredictSingConsonantLengthInput {
                    consonants: consonant.into_one_row(),
                    vowels: vowel.into_one_row(),
                    note_durations: note_duration.into_one_row(),
                    speaker_id: ndarray::array![inner_voice_id.raw_id().into()],
                },
                A::LIGHT_INFERENCE_CANCELLABLE,
            )
            .await?;

        consonant_lengths.squeeze_into_1d()
    }

    async fn predict_sing_f0<A: infer::AsyncExt>(
        &self,
        phoneme: ndarray::Array1<i64>,
        note: ndarray::Array1<i64>,
        style_id: StyleId,
    ) -> Result<ndarray::Array1<f32>> {
        let (model_id, inner_voice_id) = self.ids_for::<SingingTeacherDomain>(style_id)?;

        let PredictSingF0Output { f0s } = self
            .run_session::<A, _>(
                model_id,
                PredictSingF0Input {
                    phonemes: phoneme.into_one_row(),
                    notes: note.into_one_row(),
                    speaker_id: ndarray::array![inner_voice_id.raw_id().into()],
                },
                A::LIGHT_INFERENCE_CANCELLABLE,
            )
            .await?;

        f0s.squeeze_into_1d()
    }

    async fn predict_sing_volume<A: infer::AsyncExt>(
        &self,
        phoneme: ndarray::Array1<i64>,
        note: ndarray::Array1<i64>,
        f0: ndarray::Array1<f32>,
        style_id: StyleId,
    ) -> Result<ndarray::Array1<f32>> {
        let (model_id, inner_voice_id) = self.ids_for::<SingingTeacherDomain>(style_id)?;

        let PredictSingVolumeOutput { volumes } = self
            .run_session::<A, _>(
                model_id,
                PredictSingVolumeInput {
                    phonemes: phoneme.into_one_row(),
                    notes: note.into_one_row(),
                    frame_f0s: f0.into_one_row(),
                    speaker_id: ndarray::array![inner_voice_id.raw_id().into()],
                },
                A::LIGHT_INFERENCE_CANCELLABLE,
            )
            .await?;

        volumes.squeeze_into_1d()
    }

    async fn sf_decode<A: infer::AsyncExt>(
        &self,
        phoneme: ndarray::Array1<i64>,
        f0: ndarray::Array1<f32>,
        volume: ndarray::Array1<f32>,
        style_id: StyleId,
        cancellable: A::Cancellable,
    ) -> Result<ndarray::Array1<f32>> {
        let (model_id, inner_voice_id) = self.ids_for::<FrameDecodeDomain>(style_id)?;

        let SfDecodeOutput { wav } = self
            .run_session::<A, _>(
                model_id,
                SfDecodeInput {
                    frame_phonemes: phoneme.into_one_row(),
                    frame_f0s: f0.into_one_row(),
                    frame_volumes: volume.into_one_row(),
                    speaker_id: ndarray::array![inner_voice_id.raw_id().into()],
                },
                cancellable,
            )
            .await?;

        wav.squeeze_into_1d()
    }
}

#[cfg(windows)]
fn list_windows_video_cards() {
    use std::{ffi::OsString, os::windows::ffi::OsStringExt as _};

    use humansize::BINARY;
    use tracing::{error, info};
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory, DXGI_ADAPTER_DESC, DXGI_ERROR_NOT_FOUND, IDXGIFactory,
    };

    info!("検出されたGPU (DirectMLにはGPU 0が使われます):");
    match list_windows_video_cards() {
        Ok(descs) => {
            for (device_id, desc) in descs.into_iter().enumerate() {
                let description = OsString::from_wide(trim_nul(&desc.Description));
                let vram = humansize::format_size(desc.DedicatedVideoMemory, BINARY);
                info!("  GPU {device_id}: {description:?} ({vram})");
            }
        }
        Err(err) => error!("{err}"),
    }

    fn list_windows_video_cards() -> windows::core::Result<Vec<DXGI_ADAPTER_DESC>> {
        unsafe {
            let factory = CreateDXGIFactory::<IDXGIFactory>()?;
            (0..)
                .map(|i| factory.EnumAdapters(i)?.GetDesc())
                .take_while(|r| !matches!(r, Err(e) if e.code() == DXGI_ERROR_NOT_FOUND))
                .collect()
        }
    }

    fn trim_nul(s: &[u16]) -> &[u16] {
        &s[..s.iter().position(|&c| c == 0x0000).unwrap_or(s.len())]
    }
}

struct SynthesisStreamInner<'a, A: Async> {
    synthesizer: InnerRefWithoutTextAnalyzer<'a, A>,
    audio_feature: Arc<AudioFeature>,
    cursor: SegmentCursor,
    header: Option<Box<[u8; WAV_PREFIX_LEN]>>,
    pending_pcm: Option<BoxSyncFuture<'static, crate::Result<Vec<u8>>>>,
}

type BoxSyncFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + Sync + 'a>>;

impl<'a, A: AsyncExt> SynthesisStreamInner<'a, A> {
    /// コンストラクトする。
    ///
    /// # Panics
    ///
    /// [総フレーム数]に対する[`AudioSegmentation::to_frames`]のパニックをそのまま返す。
    ///
    /// [総フレーム数]: AudioQuery::frame_length
    async fn new(
        synthesizer: InnerRefWithoutTextAnalyzer<'a, A>,
        audio_query: &'_ AudioQuery,
        style_id: StyleId,
        options: StreamingSynthesisOptions<A>,
    ) -> crate::Result<Self> {
        let Saturating(frame_length) = audio_query
            .frame_length()
            .enable_interrogative_upspeak(options.synthesis.enable_interrogative_upspeak)
            .calculate();
        let (offset_frames, segment_frames) = options.segmentation.to_frames(frame_length);
        let first_segment_frames = options.segmentation.first_segment_frames(segment_frames);
        let audio_feature = synthesizer
            .create_audio_feature(audio_query, style_id, &options.synthesis)
            .await?;
        let full_frames = audio_feature.len();
        let render_frames = full_frames - offset_frames;
        let render_wave_length = render_frames * WAVE_SAMPLES_PER_FRAME;
        let output_sampling_rate = audio_query.output_sampling_rate.get().get();
        let output_stereo = audio_query.output_stereo;
        let num_channels: u16 = if output_stereo { 2 } else { 1 };
        let repeat_count: u32 =
            (output_sampling_rate / DEFAULT_SAMPLING_RATE) * num_channels as u32;
        let render_pcm_length = (render_wave_length as u32 * repeat_count * 2) as usize;
        Ok(Self {
            synthesizer,
            audio_feature: audio_feature.into(),
            cursor: SegmentCursor::new(
                offset_frames,
                full_frames,
                first_segment_frames.get(),
                segment_frames.get(),
                options.segmentation.max_segment_frames(),
            ),
            header: Some(Box::new(s16le_wav_prefix(
                render_pcm_length,
                output_sampling_rate,
                output_stereo,
            ))),
            pending_pcm: None,
        })
    }

    fn num_oks(&self) -> usize {
        // ヘッダーが残っている場合はそれを含める
        usize::from(self.header.is_some()) + self.cursor.len()
    }

    fn is_empty(&self) -> bool {
        self.num_oks() == 0
    }
}

/// 空打ち（`warm_up`）に使う文。
const WARM_UP_TEXT: &str = "あ。";
/// 空打ちで描く最初の区間の長さ（秒）。普段の最初の区間と同じ大きさにする。
const WARM_UP_FIRST_SEGMENT_LENGTH: f64 = 0.15;

/// ストリーミング合成の区間の開始フレームを返すイテレータ。
///
/// 区間の長さ（フレーム数）は、`k`番目（0始まり）について次のとおり。
///
/// - `max`が`None`: `k == 0`なら`first`、以降は`step`。
/// - `max`が`Some`: `k == 0, 1`なら`first`、`k == 2`なら`step`、以降は前の区間の2倍（`max`で頭打ち）。
///   最初の区間を描いている間に2番目の区間を描き終えられるよう、2番目も短くしてから大きくしていく。
#[derive(Clone, Debug)]
struct SegmentCursor {
    next: usize,
    end: usize,
    first: usize,
    /// 2 番目（`k == 1`）の区間のフレーム数。既定は`first`。
    second: usize,
    /// P8: 3 番目（`k == 2`）の区間のフレーム数。`None`なら`step`。
    third: Option<usize>,
    step: usize,
    /// 区間を大きくしていくときの上限のフレーム数。
    max: Option<usize>,
    /// これまでに返した区間の数。
    emitted: usize,
}

impl SegmentCursor {
    fn new(next: usize, end: usize, first: usize, step: usize, max: Option<usize>) -> Self {
        Self {
            next,
            end,
            first,
            second: first,
            third: None,
            step,
            max: max.map(|max| max.max(step)),
            emitted: 0,
        }
    }

    fn with_second(mut self, second: usize) -> Self {
        self.second = second;
        self
    }

    fn with_third(mut self, third: Option<usize>) -> Self {
        self.third = third.map(|t| t.max(1));
        self
    }

    /// `k`番目（0始まり）の区間のフレーム数。
    fn length_at(&self, k: usize) -> usize {
        match (self.max, k) {
            (_, 0) => self.first,
            (None, _) => self.step,
            (Some(_), 1) => self.second,
            (Some(max), 2) => self.third.map(|t| t.min(max)).unwrap_or(self.step.min(max)),
            (Some(max), k) => {
                let doublings = if self.third.is_some() {
                    u32::try_from(k - 3).unwrap_or(u32::MAX)
                } else {
                    u32::try_from(k - 2).unwrap_or(u32::MAX)
                };
                self.step
                    .checked_mul(2usize.checked_pow(doublings).unwrap_or(usize::MAX))
                    .unwrap_or(usize::MAX)
                    .min(max)
            }
        }
    }
}

impl Iterator for SegmentCursor {
    type Item = usize;

    fn next(&mut self) -> Option<usize> {
        if self.next >= self.end {
            return None;
        }
        let current = self.next;
        self.next = current.saturating_add(self.length_at(self.emitted));
        self.emitted += 1;
        Some(current)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        if self.next >= self.end {
            return (0, Some(0));
        }
        let n = match self.max {
            None => {
                if self.emitted == 0 {
                    let after = self.next.saturating_add(self.first);
                    1 + self.end.saturating_sub(after).div_ceil(self.step)
                } else {
                    (self.end - self.next).div_ceil(self.step)
                }
            }
            Some(_) => {
                // 区間は倍々に大きくなるので、数えても回数は少ない
                let (mut pos, mut k, mut n) = (self.next, self.emitted, 0);
                while pos < self.end {
                    pos = pos.saturating_add(self.length_at(k));
                    k += 1;
                    n += 1;
                }
                n
            }
        };
        (n, Some(n))
    }
}

impl ExactSizeIterator for SegmentCursor {}

#[cfg(test)]
mod segment_cursor_tests {
    use super::SegmentCursor;

    /// 開始フレームの並び。`size_hint`が各時点で残りの個数と一致することも確かめる。
    fn starts(mut c: SegmentCursor) -> Vec<usize> {
        let mut v = vec![];
        loop {
            let left = c.clone().count();
            assert_eq!(c.len(), left, "size_hint after {v:?}");
            match c.next() {
                Some(s) => v.push(s),
                None => break,
            }
        }
        v
    }

    #[test]
    fn fixed_step_is_unchanged() {
        // 従来（先頭も以降も同じ）
        assert_eq!(starts(SegmentCursor::new(0, 100, 28, 28, None)), [0, 28, 56, 84]);
        // 実験1（先頭だけ短い）
        assert_eq!(starts(SegmentCursor::new(0, 100, 14, 28, None)), [0, 14, 42, 70, 98]);
        // 始点がずれている
        assert_eq!(starts(SegmentCursor::new(10, 100, 14, 28, None)), [10, 24, 52, 80]);
        // 先頭より短い音
        assert_eq!(starts(SegmentCursor::new(0, 5, 14, 28, None)), [0]);
        // 音がない
        assert_eq!(starts(SegmentCursor::new(7, 7, 14, 28, None)), Vec::<usize>::new());
    }

    #[test]
    fn growing_steps() {
        // 14 → 14 → 28 → 56 → 112 → 112 …
        assert_eq!(
            starts(SegmentCursor::new(0, 600, 14, 28, Some(112))),
            [0, 14, 28, 56, 112, 224, 336, 448, 560],
        );
        // 区間の長さそのもの
        let c = SegmentCursor::new(0, 1, 14, 28, Some(112));
        assert_eq!((0..7).map(|k| c.length_at(k)).collect::<Vec<_>>(), [14, 14, 28, 56, 112, 112, 112]);
        // 上限が倍の途中なら上限で止まる
        let c = SegmentCursor::new(0, 1, 14, 28, Some(80));
        assert_eq!((0..5).map(|k| c.length_at(k)).collect::<Vec<_>>(), [14, 14, 28, 56, 80]);
        // 上限が区間より短ければ区間に合わせる（検査は AudioSegmentation 側）
        let c = SegmentCursor::new(0, 1, 14, 28, Some(10));
        assert_eq!((0..4).map(|k| c.length_at(k)).collect::<Vec<_>>(), [14, 14, 28, 28]);
        // 短い音
        assert_eq!(starts(SegmentCursor::new(0, 20, 14, 28, Some(112))), [0, 14]);
        assert_eq!(starts(SegmentCursor::new(0, 14, 14, 28, Some(112))), [0]);
        // 大きな k でもあふれない
        let c = SegmentCursor::new(0, 1, 14, 28, Some(112));
        assert_eq!(c.length_at(usize::MAX), 112);
    }

    #[test]
    fn covers_every_frame_once() {
        for max in [None, Some(28), Some(112), Some(1000)] {
            for end in [0, 1, 13, 14, 15, 27, 28, 29, 99, 100, 1877, 6431] {
                let s = starts(SegmentCursor::new(0, end, 14, 28, max));
                let mut bounds = s.clone();
                bounds.push(end);
                assert!(bounds.windows(2).all(|w| w[0] < w[1] || end == 0), "{max:?} {end} {s:?}");
                assert_eq!(s.first().copied(), (end > 0).then_some(0));
            }
        }
    }
}

impl<A: Async> Debug for SynthesisStreamInner<'_, A> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SynthesisStreamInner")
            .field("synthesizer", &self.synthesizer)
            .field("audio_feature", &self.audio_feature)
            .field("cursor", &self.cursor)
            .field("header", &self.header)
            .field(
                "pending_pcm",
                &self.pending_pcm.as_ref().map(|_| format_args!("_")),
            )
            .finish()
    }
}

impl<A: AsyncExt> Stream for SynthesisStreamInner<'_, A> {
    type Item = crate::Result<Vec<u8>>;

    fn size_hint(&self) -> (usize, Option<usize>) {
        // Errを返す場合も考慮して、上限は不明とする
        (self.num_oks(), None)
    }

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        // まずヘッダーが残っていればそれを返す
        if let Some(header) = self.header.take() {
            return Poll::Ready(Some(Ok(<[_]>::into_vec(header))));
        }
        // 処理中のPCMデータがあればそれをpollする
        if let Some(pending) = &mut self.pending_pcm {
            let result = ready!(pending.poll(cx));
            // 処理が完了しているので結果を返す
            self.pending_pcm = None;
            let pcm = match result {
                Ok(pcm) => pcm,
                Err(err) => return Poll::Ready(Some(Err(err))),
            };
            // PCMデータの生成に成功したのでカーソルをひとつ進める
            self.cursor.next();
            return Poll::Ready(Some(Ok(pcm)));
        }
        // 終了するか次のPCMデータを生成する
        let mut tmp_cursor = self.cursor.clone();
        match tmp_cursor.next() {
            None => Poll::Ready(None),
            Some(start_frame) => {
                let end_frame = tmp_cursor
                    .next()
                    .unwrap_or_else(|| self.audio_feature.len());
                let inner = self.synthesizer.without_text_analyzer_cloned();
                let audio_feature = self.audio_feature.clone();
                let range = start_frame..end_frame;
                self.pending_pcm = Some(Box::pin(SyncFuture::new(async move {
                    inner.render(audio_feature.slice(range)).await
                })));
                cx.waker().wake_by_ref();
                Poll::Pending
            }
        }
    }
}

impl<A: AsyncExt> FusedStream for SynthesisStreamInner<'_, A> {
    fn is_terminated(&self) -> bool {
        self.is_empty()
    }
}

// ---------------------------------------------------------------------------------------------
// 方式B: 単位ごとのストリーミング合成
//
// 解析・音素長・音高・特徴量は全文で 1 回だけ作る（呼び出し側の`AudioQuery`をそのまま使う）。
// スペクトログラム（`generate_full_intermediate`）だけを、アクセント句の境目で区切った単位ごとに、
// 前後に文脈のフレームを付けて作り、つないで 1 本の行の並びにする。音（`render_audio_segment`）は
// その並びから、従来と同じ区間割りで作る。
// ---------------------------------------------------------------------------------------------

/// スペクトログラムの 1 フレーム分。
type FeatureRow = [f32; AUDIO_FEATURE_BINS];

/// 方式Bの旧既定の区間割り: 最初 0.15 秒（14 フレーム）→ 0.15 秒 → 0.3 秒 → 倍々 → 1.2 秒で頭打ち。
const UNIT_STREAMING_FIRST_SEGMENT_LENGTH: f64 = 0.15;
/// P4 既定の初回区間長（0.12 秒 = 11 フレーム）。P4 復元（`VV_TTFA_P4=1`）でも使う。
const P4_FIRST_SEGMENT_LENGTH: f64 = 0.12;
/// P5 既定の初回区間長（0.18 秒 = 17 フレーム。先頭無音カット後の初回デコード長）。
const DEFAULT_FIRST_SEGMENT_LENGTH: f64 = 0.18;
    /// P5 既定の 3 番目以降の区間長（0.18 秒 = 17 フレーム）。短い区間から徐々に倍々にする。
const P5_SEGMENT_LENGTH: f64 = 0.18;
const UNIT_STREAMING_MAX_SEGMENT_LENGTH: f64 = 1.2;

fn p8_trace() -> bool {
    static TRACE: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var("VV_TTFA_P8_TRACE").as_deref() == Ok("1"));
    *TRACE
}

/// P9: 作られた `AudioQuery` にクエリ側ポリッシュ（ポーズ挿入・イントネーション整形）を適用する。
fn emit_p9_query_trace(options: &PolishOptions, report: &crate::engine::polish::PolishReport) {
    if PolishOptions::trace() {
        let pauses: Vec<_> = report
            .inserted_pauses
            .iter()
            .map(|p| {
                serde_json::json!({
                    "phrase": p.phrase_index,
                    "mora_offset": p.mora_offset,
                    "since_prev": p.moras_since_prev,
                    "after": p.moras_after,
                    "particle": p.particle_like,
                    "kind": p.kind.as_str(),
                    "secs": p.pause_secs,
                })
            })
            .collect();
        eprintln!(
            "{}",
            serde_json::json!({
                "kind": "p9_query",
                "preset": options.preset.as_str(),
                "inserted_pauses": pauses,
                "contour_long_run": report.contour_long_run,
                "run_moras": report.run_moras,
                "run_aps": report.run_aps,
            })
        );
    }
}

fn apply_p9_query_polish(query: &mut AudioQuery) {
    let options = PolishOptions::from_env();
    if !options.enabled {
        return;
    }
    let report = crate::engine::polish::polish_query(query, &options);
    if PolishOptions::trace() {
        let pauses: Vec<_> = report
            .inserted_pauses
            .iter()
            .map(|p| {
                serde_json::json!({
                    "phrase": p.phrase_index,
                    "mora_offset": p.mora_offset,
                    "since_prev": p.moras_since_prev,
                    "after": p.moras_after,
                    "particle": p.particle_like,
                    "kind": p.kind.as_str(),
                    "secs": p.pause_secs,
                })
            })
            .collect();
        eprintln!(
            "{}",
            serde_json::json!({
                "kind": "p9_query",
                "preset": options.preset.as_str(),
                "inserted_pauses": pauses,
                "contour_long_run": report.contour_long_run,
                "run_moras": report.run_moras,
                "run_aps": report.run_aps,
            })
        );
    }
}

fn active_rms_lsb(pcm: &[u8], threshold_lsb: i32, channels: usize) -> f32 {
    let bpf = 2 * channels;
    let nframes = pcm.len() / bpf;
    let th = threshold_lsb.max(0);
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for f in 0..nframes {
        for ch in 0..channels {
            let p = f * bpf + ch * 2;
            let s = i16::from_le_bytes([pcm[p], pcm[p + 1]]) as i32;
            if s.abs() >= th {
                let v = s as f64;
                sum += v * v;
                count += 1;
            }
        }
    }
    if count == 0 {
        0.0
    } else {
        (sum / count as f64).sqrt() as f32
    }
}

fn level_gain_for(measured_rms: f32, options: &LevelPolishOptions) -> f32 {
    if !(measured_rms.is_finite() && measured_rms > 0.0 && options.target_rms_lsb > 0.0) {
        return 1.0;
    }
    let g = options.target_rms_lsb / measured_rms;
    let min = options.min_gain.min(options.max_gain).max(0.1);
    let max = options.max_gain.max(options.min_gain).max(min);
    g.clamp(min, max)
}

/// P9: 1 チャンク分の PCM に一定ゲインとソフトリミッタを適用する（ゼロルックアヘッド）。
///
/// `ramp_start_frames` から `ramp_frames` フレームかけて 1.0 → `gain` へ滑らかに移行する。
/// 初回チャンクでは有音オンセット開始位置からランプを始め、先頭子音を減衰させない。
fn apply_level_polish(
    pcm: &mut [u8],
    gain: f32,
    ramp_start_frames: usize,
    ramp_frames: usize,
    options: &LevelPolishOptions,
    channels: usize,
) {
    if !(gain.is_finite() && gain > 0.0) {
        return;
    }
    let bpf = 2 * channels;
    let nframes = pcm.len() / bpf;
    if nframes == 0 {
        return;
    }
    let lim = options.soft_limit_lsb;
    let use_limiter = lim.is_finite() && lim > 0.0;
    let knee = (lim * 0.82).max(0.0);
    let room = (lim - knee).max(1.0);
    let ramp_frames = ramp_frames.max(1);
    let do_gain = (gain - 1.0).abs() > 1e-6;
    if !do_gain && !use_limiter {
        return;
    }
    for f in 0..nframes {
        let mut factor = 1.0f32;
        if do_gain {
            if f < ramp_start_frames {
                factor = 1.0;
            } else if ramp_frames > 0 && f < ramp_start_frames + ramp_frames {
                let t = (f - ramp_start_frames) as f32 / ramp_frames as f32;
                factor = 1.0 + (gain - 1.0) * t;
            } else {
                factor = gain;
            }
        }
        let base = f * bpf;
        for ch in 0..channels {
            let p = base + ch * 2;
            let s = i16::from_le_bytes([pcm[p], pcm[p + 1]]) as f32;
            let mut v = s * factor;
            if use_limiter && v.abs() > knee {
                let sign = v.signum();
                let a = v.abs();
                let x = (a - knee) / room;
                v = sign * (knee + room * x.tanh());
            }
            let out = v
                .round()
                .clamp(i16::MIN as f32, i16::MAX as f32) as i16;
            pcm[p..p + 2].copy_from_slice(&out.to_le_bytes());
        }
    }
}

/// P8: 音素列から有音オンセット前の無音（破裂音の閉鎖区間など）に相当する
/// フレーム数を保守的に推定する。破裂音・破擦音の子音の前半のみを飛ばす。
fn auto_onset_skip_frames(phoneme: &[[f32; PhonemeCode::num_phoneme()]], leading: usize) -> usize {
    if leading >= phoneme.len() {
        return 0;
    }
    let code_of = |row: &[f32; PhonemeCode::num_phoneme()]| -> usize {
        row.iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i)
            .unwrap_or(0)
    };
    let code = code_of(&phoneme[leading]);
    // 破裂音・破擦音（p/t/k/ky/kw/b/by/d/dy/g/gw/gy/p/py/ch/ts/ty/j）
    let is_plosive = matches!(code, 8 | 9 | 10 | 12 | 13 | 16 | 17 | 18 | 22 | 23 | 24 | 25 | 31 | 32 | 37 | 38 | 39);
    if !is_plosive {
        return 0;
    }
    let mut dur = 0usize;
    while leading + dur < phoneme.len() && code_of(&phoneme[leading + dur]) == code {
        dur += 1;
    }
    (dur / 2).min(8)
}

#[derive(derive_more::Debug)]
#[debug(bound(A::Cancellable: Debug))]
struct UnitStreamingSynthesisOptions<A: infer::AsyncExt> {
    synthesis: SynthesisOptions<A>,
    segmentation: AudioSegmentation,
    plan: UnitPlanOptions,
}

impl<A: infer::AsyncExt> Default for UnitStreamingSynthesisOptions<A> {
    fn default() -> Self {
        let legacy = std::env::var("VV_TTFA_UNIT_LEGACY").as_deref() == Ok("1");
        let p3 = legacy || std::env::var("VV_TTFA_P3").as_deref() == Ok("1");
        let p4 = p3 || std::env::var("VV_TTFA_P4").as_deref() == Ok("1");
        let first_segment_length = if p3 {
            UNIT_STREAMING_FIRST_SEGMENT_LENGTH
        } else if p4 {
            P4_FIRST_SEGMENT_LENGTH
        } else {
            std::env::var("VV_TTFA_FIRST_SEGMENT_SECS")
                .ok()
                .and_then(|v| v.parse::<f64>().ok())
                .filter(|v| *v > 0.0)
                .unwrap_or(DEFAULT_FIRST_SEGMENT_LENGTH)
        };
        let segment_length = if p4 {
            0.3
        } else {
            std::env::var("VV_TTFA_SEGMENT_SECS")
                .ok()
                .and_then(|v| v.parse::<f64>().ok())
                .filter(|v| *v > 0.0)
                .unwrap_or(P5_SEGMENT_LENGTH)
        };
        Self {
            synthesis: Default::default(),
            segmentation: AudioSegmentation {
                segment_length_in_secs: segment_length,
                first_segment_length_in_secs: Some(first_segment_length),
                max_segment_length_in_secs: Some(UNIT_STREAMING_MAX_SEGMENT_LENGTH),
                ..Default::default()
            },
            plan: Default::default(),
        }
    }
}

/// 全文で 1 回だけ作った入力と、単位の境目。
struct UnitSource {
    f0: Vec<f32>,
    phoneme: Vec<[f32; PhonemeCode::num_phoneme()]>,
    /// 単位の境目のフレーム位置。`bounds[i]..bounds[i + 1]`が`i`番目の単位。
    bounds: Vec<usize>,
    left_context_frames: usize,
    right_context_frames: usize,
    blend_frames: usize,
    blend_curve: BlendCurve,
    /// ボコーダ（decode）の前後に確保するマージン（フレーム数）。`1..=MARGIN`。
    margin_frames: usize,
    /// 初回区間の先頭（左）だけに適用するマージン（フレーム数）。`0..=MARGIN`。
    first_left_margin_frames: usize,
    /// 初回区間の末尾（右）だけに適用するマージン（フレーム数）。
    first_right_margin_frames: usize,
    /// 初回区間の先頭で、デコードせずに PCM ゼロを出力するフレーム数。
    first_skip_frames: usize,
    /// 最初にデコードする区間の開始フレーム（先頭無音を分離した場合はその分だけ後ろ。
    /// P8 のオンセット読み飛ばし後は、読み飛ばした分だけ後ろ）。
    first_decoded_start: usize,
    /// 初回区間の終端フレーム（元の `first_decoded_start + first_segment_frames`）。
    first_range_end: usize,
    /// 初回オンセット読み飛ばしでデコード開始を後ろにずらしたフレーム数。
    first_onset_skip_frames: usize,
    /// P8: 先頭単位の gfi を局所化するときの右文脈フレーム数。
    first_spec_right_context_frames: Option<usize>,
    /// P8: 局所化時の先読みフレーム数。
    first_spec_lookahead_frames: usize,
    /// P8: 2 番目の区間の左右マージン。
    second_margin_frames: Option<usize>,
    /// 初回有音チャンクの先頭に付ける PCM ゼロのフレーム数（先頭無音を残す場合）。
    first_in_chunk_silence_frames: usize,
    /// 初回有音チャンクの先頭に掛けるフェードインのサンプル数（24 kHz 基準）。
    fade_in_samples: usize,
    /// チャンク 0→1 継ぎ目の真のオーバーラップ・クロスフェード長（サンプル数、24 kHz 基準）。
    seam_xfade_samples: usize,
    /// P9: オンセット・レベル補正の設定。
    level_polish: LevelPolishOptions,
    /// P9: 先頭音素が破裂音・破擦音か（適応フェードとオンセット保護用）。
    onset_is_plosive: bool,
    /// 最初の有音サンプルまでの微小音を出力から削るか（P5）。
    trim_to_audible: bool,
    /// 有音オンセット判定の |sample| 閾値（LSB）。
    audible_threshold_lsb: i32,
    /// 有音オンセットの前に残すフレーム数（`trim_to_audible`時）。
    retain_audible_frames: usize,
    /// 有音トリム前の PCM 長（ヘッダを遅延生成するときに使う）。
    base_render_pcm_length: usize,
    output_sampling_rate: u32,
    output_stereo: bool,
    style_id: StyleId,
    pcm_options: PcmOptions,
}

impl UnitSource {
    fn total_frames(&self) -> usize {
        self.f0.len()
    }

    fn num_units(&self) -> usize {
        self.bounds.len().saturating_sub(1)
    }

    /// 区間の左右マージン（P8: 2 番目の区間だけ別マージンにできる）。
    fn margins_for(&self, range_start: usize) -> (usize, usize) {
        if range_start == self.first_decoded_start {
            (self.first_left_margin_frames, self.first_right_margin_frames)
        } else {
            let m = if range_start == self.first_range_end {
                self.second_margin_frames.unwrap_or(self.margin_frames)
            } else {
                self.margin_frames
            };
            (m, m)
        }
    }
}

type UnitRenderOutput = (UnitFillState, crate::Result<(Vec<u8>, Option<Vec<u8>>)>);

struct UnitFillState {
    /// これまでに確定したスペクトログラムの行。`rows[r]`はフレーム`r - MARGIN`。
    rows: Vec<FeatureRow>,
    /// 次にスペクトログラムを作る単位。
    next_unit: usize,
    /// 1つ前の単位の境界直後の予測。次の単位とのブレンドに使う。
    prev_after: Vec<FeatureRow>,
    /// P8: 先頭単位の局所化 gfi で、左パディング行を追加済みか。
    unit0_left_pad_appended: bool,
    /// P8: 先頭単位で次に追加するフレーム位置。
    unit0_next_frame: usize,
}

struct UnitSynthesisStreamInner<'a, A: Async> {
    synthesizer: InnerRefWithoutTextAnalyzer<'a, A>,
    source: Arc<UnitSource>,
    /// これまでに作ったスペクトログラムの行と次の単位。スペクトログラムを作っている間は`None`
    /// （`pending`の中にある）。
    state: Option<UnitFillState>,
    cursor: SegmentCursor,
    header: Option<Box<[u8; WAV_PREFIX_LEN]>>,
    /// P5: 初回チャンク完了後にトリム済み PCM と共にヘッダを生成する（`header`は`None`）。
    header_delayed: bool,
    /// 初回有音チャンクが完了し、まだ呼び出し側へ返していないトリム済み PCM。
    buffered_pcm: Option<Vec<u8>>,
    /// 初回チャンクは有音トリム待ちか。
    first_trim_pending: bool,
    /// 最初に独立チャンクとして出力する先頭無音のフレーム数（0 なら分離しない）。
    pre_silence_frames: usize,
    /// チャンク 0 末尾の右マージンから保持したオーバーラップ PCM（真のクロスフェード用）。
    prev_overlap_tail: Option<Vec<u8>>,
    /// P9: 初回チャンクから求めた発話一貫のレベルゲインとその確定フラグ。
    level_gain: f32,
    level_gain_ready: bool,
    pending: Option<BoxSyncFuture<'static, UnitRenderOutput>>,
}

impl<'a, A: AsyncExt> UnitSynthesisStreamInner<'a, A> {
    /// コンストラクトする。重い推論はしない（最初の区間を求められたときに始める）。
    ///
    /// # Panics
    ///
    /// [総フレーム数]に対する[`AudioSegmentation::to_frames`]のパニックをそのまま返す。
    ///
    /// [総フレーム数]: AudioQuery::frame_length
    fn new(
        synthesizer: InnerRefWithoutTextAnalyzer<'a, A>,
        audio_query: &'_ AudioQuery,
        style_id: StyleId,
        mut options: UnitStreamingSynthesisOptions<A>,
    ) -> crate::Result<Self> {
        // 話者がいなければ、従来の`streaming_synthesis`と同じくここでエラーにする
        synthesizer.status().ids_for::<StreamingTalkDomain>(style_id)?;

        // GPU モードでは初回チャンク長（TTFA）を維持しつつ、2 番目以降のチャンクを大きくして
        // カーネル起動・PCIe 転送オーバーヘッドを大幅に削減する。
        if synthesizer.is_gpu_mode() {
            if std::env::var("VV_TTFA_SEGMENT_SECS")
                .ok()
                .filter(|v| !v.is_empty())
                .is_none()
            {
                let gpu_seg = std::env::var("VV_GPU_SEGMENT_SECS")
                    .ok()
                    .and_then(|v| v.parse::<f64>().ok())
                    .filter(|v| *v > 0.0)
                    .unwrap_or(1.2);
                options.segmentation.segment_length_in_secs = gpu_seg;
                options.segmentation.max_segment_length_in_secs = Some(gpu_seg.max(2.0));
            }
            if std::env::var("VV_TTFA_UNIT_MORAS")
                .ok()
                .filter(|v| !v.is_empty())
                .is_none()
            {
                let gpu_moras = std::env::var("VV_GPU_UNIT_MORAS")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .filter(|v| *v > 0)
                    .unwrap_or(48);
                options.plan.unit_moras = gpu_moras;
            }
        }

        let upspeak = options.synthesis.enable_interrogative_upspeak;
        let Saturating(frame_length) = audio_query
            .frame_length()
            .enable_interrogative_upspeak(upspeak)
            .calculate();
        let (offset_frames, segment_frames) = options.segmentation.to_frames(frame_length);
        let first_segment_frames = options.segmentation.first_segment_frames(segment_frames);

        let validated = audio_query.to_validated()?;
        let DecoderFeature { f0, phoneme } = validated.decoder_feature(upspeak);
        assert_eq!(
            frame_length,
            f0.len(),
            "the actual feature length is different from expected value. this is a bug",
        );
        let ends = validated.accent_phrase_end_frames(upspeak);
        debug_assert!(ends.last().is_none_or(|&end| end <= frame_length));
        let cuts = unit_cuts(
            &validated.accent_phrase_mora_counts(),
            options.plan.first_unit_moras,
            options.plan.unit_moras,
        );
        let bounds = unit_bounds(&cuts, &ends, frame_length);
        let pcm_options = validated.pcm_options();
        let margin_frames = options.plan.margin_frames.clamp(1, MARGIN);
        let first_left_margin_frames = options
            .plan
            .first_left_margin_frames
            .map(|m| m.min(MARGIN))
            .unwrap_or(margin_frames);
        let first_right_margin_frames = options
            .plan
            .first_right_margin_frames
            .map(|m| m.min(MARGIN))
            .unwrap_or(margin_frames);
        // 先頭無音（発話冒頭の `pre_phoneme_length`）は無音フレームのみなので、
        // 初回区間ではデコードせずに PCM ゼロを出すことで TTFA を縮められる。
        let silence_phoneme = usize::from(PhonemeCode::MorablePau);
        let leading_silence_frames = phoneme
            .iter()
            .take_while(|row| row[silence_phoneme] > 0.5)
            .count();
        let onset_is_plosive =
            crate::engine::polish::onset_is_plosive(&phoneme, leading_silence_frames);
        let first_skip_frames = options
            .plan
            .first_skip_frames
            .unwrap_or(leading_silence_frames)
            .min(leading_silence_frames);
        // P5: 先頭無音を出力から削り、有音オンセットから始める。
        // gfi への入力文脈は元通り（フレーム位置は不変）保ち、出力だけを詰める。
        let output_leading_silence_frames = leading_silence_frames.saturating_sub(offset_frames);
        let p5_cut = options.plan.cut_leading_silence && output_leading_silence_frames > 0;
        let trim_to_audible = p5_cut && options.plan.trim_to_audible;
        let (pre_silence_frames, first_in_chunk_silence_frames, first_decoded_start, first_skip_frames, trim_frames) =
            if p5_cut {
                let retain = if trim_to_audible {
                    0
                } else {
                    options.plan.retain_leading_silence_frames.min(output_leading_silence_frames)
                };
                let trim = output_leading_silence_frames - retain;
                (
                    0,
                    retain,
                    offset_frames + output_leading_silence_frames,
                    0,
                    trim,
                )
            } else if options.plan.separate_first_silence && first_skip_frames > 0 {
                // 先頭無音を独立チャンクとして先に出す場合、その分だけデコード開始をずらす。
                (
                    first_skip_frames,
                    0,
                    offset_frames + first_skip_frames,
                    0,
                    0,
                )
            } else {
                (0, 0, offset_frames, first_skip_frames, 0)
            };

        let render_frames = frame_length - offset_frames - trim_frames;
        // P8: 先頭の有音オンセット前（破裂音の閉鎖など）をデコード前に読み飛ばす。
        // `trim_to_audible`（P5 既定）のときだけ適用する。出力は後段の audible トリムが
        // 同じ絶対位置から始まるように調整するので、有音長・総長は変わらない。
        let first_onset_skip_frames = if trim_to_audible {
            match options.plan.first_onset_skip_frames {
                None => 0,
                Some(OnsetSkip::Fixed(n)) => n,
                Some(OnsetSkip::Auto) => {
                    auto_onset_skip_frames(&phoneme, leading_silence_frames)
                }
            }
        } else {
            0
        }
        .min(first_segment_frames.get().saturating_sub(1));
        let first_range_end = first_decoded_start + first_segment_frames.get();
        let first_segment_len = first_segment_frames.get() - first_onset_skip_frames;
        let first_decoded_start = first_decoded_start + first_onset_skip_frames;
        let render_wave_length = render_frames * WAVE_SAMPLES_PER_FRAME;
        let output_sampling_rate = audio_query.output_sampling_rate.get().get();
        let output_stereo = audio_query.output_stereo;
        let num_channels: u16 = if output_stereo { 2 } else { 1 };
        let repeat_count: u32 =
            (output_sampling_rate / DEFAULT_SAMPLING_RATE) * num_channels as u32;
        let render_pcm_length = (render_wave_length as u32 * repeat_count * 2) as usize;
        let header = if trim_to_audible {
            None
        } else {
            Some(Box::new(s16le_wav_prefix(
                render_pcm_length,
                output_sampling_rate,
                output_stereo,
            )))
        };

        Ok(Self {
            synthesizer,
            source: Arc::new(UnitSource {
                f0,
                phoneme,
                bounds,
                left_context_frames: options.plan.left_context_frames,
                right_context_frames: options.plan.right_context_frames,
                blend_frames: options.plan.blend_frames,
                blend_curve: options.plan.blend_curve,
                margin_frames,
                first_left_margin_frames,
                first_right_margin_frames,
                first_skip_frames,
                first_decoded_start,
                first_range_end,
                first_onset_skip_frames,
                first_spec_right_context_frames: options.plan.first_spec_right_context_frames,
                first_spec_lookahead_frames: options.plan.first_spec_lookahead_frames,
                second_margin_frames: options
                    .plan
                    .second_margin_frames
                    .map(|m| m.clamp(1, MARGIN)),
                first_in_chunk_silence_frames,
                fade_in_samples: options.plan.fade_in_samples,
                seam_xfade_samples: {
                    let is_prior = std::env::var("VV_TTFA_UNIT_LEGACY").as_deref() == Ok("1")
                        || std::env::var("VV_TTFA_P3").as_deref() == Ok("1")
                        || std::env::var("VV_TTFA_P4").as_deref() == Ok("1");
                    if is_prior {
                        0
                    } else {
                        match std::env::var("VV_TTFA_SEAM_XFADE_MS")
                            .ok()
                            .and_then(|v| v.parse::<f64>().ok())
                        {
                            Some(ms) if ms >= 0.0 => (ms * 24.0).round() as usize,
                            _ => (8.0f64 * 24.0).round() as usize,
                        }
                    }
                },
                level_polish: options.plan.level_polish,
                onset_is_plosive,
                trim_to_audible,
                audible_threshold_lsb: options.plan.audible_threshold_lsb,
                retain_audible_frames: options.plan.retain_leading_silence_frames,
                base_render_pcm_length: render_pcm_length,
                output_sampling_rate,
                output_stereo,
                style_id,
                pcm_options,
            }),
            state: Some(UnitFillState {
                rows: Vec::with_capacity(frame_length + 2 * margin_frames),
                next_unit: 0,
                prev_after: Vec::new(),
                unit0_left_pad_appended: false,
                unit0_next_frame: 0,
            }),
            cursor: SegmentCursor::new(
                first_decoded_start,
                frame_length,
                first_segment_len,
                segment_frames.get(),
                options.segmentation.max_segment_frames(),
            )
            .with_second(
                options
                    .plan
                    .second_segment_frames
                    .unwrap_or(first_segment_frames.get()),
            )
            .with_third(options.plan.third_segment_frames),
            pre_silence_frames,
            header,
            header_delayed: trim_to_audible,
            buffered_pcm: None,
            first_trim_pending: trim_to_audible,
            prev_overlap_tail: None,
            level_gain: 1.0,
            level_gain_ready: false,
            pending: None,
        })
    }

    fn num_oks(&self) -> usize {
        usize::from(self.header.is_some())
            + usize::from(self.header_delayed)
            + usize::from(self.buffered_pcm.is_some())
            + usize::from(self.pre_silence_frames > 0)
            + self.cursor.len()
    }

    fn is_empty(&self) -> bool {
        self.num_oks() == 0
    }
}

/// `rows`が`needed_rows`行に届くまで、単位ごとにスペクトログラムを作って足していく。
async fn fill_unit_rows<A: AsyncExt>(
    inner: &Inner<(), A>,
    source: &UnitSource,
    state: &mut UnitFillState,
    needed_rows: usize,
) -> crate::Result<()> {
    let total = source.total_frames();
    let last_unit = source.num_units();
    let blend_frames = source.blend_frames;
    let before = blend_frames / 2;
    let after = blend_frames - before;
    while state.rows.len() < needed_rows && state.next_unit < last_unit {
        let i = state.next_unit;
        let (a, b) = (source.bounds[i], source.bounds[i + 1]);
        let lo = a.saturating_sub(source.left_context_frames);
        let hi_full = (b + source.right_context_frames).min(total);
        // 先頭単位を局所化 gfi で途中まで作ってしまった後の再取得では、
        // 後続チャンクとの一貫性のため先頭単位を全長の gfi で作り直す。
        let refill_full = i == 0
            && state.unit0_left_pad_appended
            && source.first_spec_right_context_frames.is_some()
            && i + 1 < last_unit
            && blend_frames == 0;
        if refill_full {
            state.rows.clear();
            state.unit0_left_pad_appended = false;
            state.unit0_next_frame = 0;
        }
        // P8: 先頭単位の gfi を、必要フレーム + 右文脈だけの入力に局所化する。
        // 破裂音/破擦音始まりは base_ctx (既定24)、母音・共鳴音始まりは広めの右文脈
        // (既定192、VV_TTFA_NON_PLOSIVE_CTX で上書き可) を使い立ち上がり音量を保護する。
        let localized = i == 0
            && !refill_full
            && source.first_spec_right_context_frames.is_some()
            && i + 1 < last_unit
            && blend_frames == 0;
        // 局所化時に、この gfi 呼び出しで作ってよい最終フレーム（含む）。
        let localized_last_frame = if localized {
            let need_frame = needed_rows.saturating_sub(1 + MARGIN);
            Some(need_frame.saturating_add(source.first_spec_lookahead_frames).min(b - 1))
        } else {
            None
        };
        let hi = if let Some(last) = localized_last_frame {
            let base_ctx = source.first_spec_right_context_frames.expect("checked is_some");
            let ctx = if source.onset_is_plosive {
                base_ctx
            } else {
                static NON_PLOSIVE_CTX: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
                let np_ctx = *NON_PLOSIVE_CTX.get_or_init(|| {
                    std::env::var("VV_TTFA_NON_PLOSIVE_CTX")
                        .ok()
                        .and_then(|v| v.parse::<usize>().ok())
                        .unwrap_or(192)
                });
                base_ctx.max(np_ctx)
            };
            (last + 1 + ctx).min(hi_full).max(lo + 1)
        } else {
            hi_full
        };
        // `spec[j]`はフレーム`lo + j - MARGIN`（`generate_full_intermediate`が返す余白は常に既定のMARGIN）
        let t_gfi = std::time::Instant::now();
        let spec = inner
            .generate_full_intermediate(
                hi - lo,
                PhonemeCode::num_phoneme(),
                &source.f0[lo..hi],
                source.phoneme[lo..hi].as_flattened(),
                source.style_id,
            )
            .await?;
        if p8_trace() {
            eprintln!(
                "{{\"kind\":\"p8_gfi\",\"unit\":{i},\"lo\":{lo},\"hi\":{hi},\"input_frames\":{},\"localized\":{localized},\"ms\":{:.3}}}",
                hi - lo,
                t_gfi.elapsed().as_secs_f64() * 1000.0
            );
        }
        let spec_row = |frame: usize| -> Option<&FeatureRow> {
            let idx = frame.checked_add(MARGIN)?.checked_sub(lo)?;
            spec.get(idx)
        };
        if i == 0 {
            if !state.unit0_left_pad_appended {
                // 先頭の左マージン（フレーム -MARGIN..0）。行の原点は常に -MARGIN。
                state.rows.extend_from_slice(&spec[..MARGIN]);
                state.unit0_left_pad_appended = true;
                state.unit0_next_frame = a;
            }
            let append_end = if let Some(last) = localized_last_frame {
                b.min(last + 1)
            } else {
                b
            };
            let mut appended = state.unit0_next_frame.max(a);
            for frame in appended..append_end {
                let Some(row) = spec_row(frame) else {
                    break;
                };
                state.rows.push(*row);
                appended = frame + 1;
            }
            state.unit0_next_frame = appended;
            if state.unit0_next_frame < b {
                // 先頭単位はまだ途中。必要な行は揃っているはず。
                break;
            }
            if i + 1 == last_unit {
                // 末尾の右マージン（フレーム b..b+margin）
                for frame in b..b + source.margin_frames {
                    let Some(row) = spec_row(frame) else {
                        break;
                    };
                    state.rows.push(*row);
                }
            }
            if after > 0 && i + 1 < last_unit {
                let end = (b + after).min(total);
                let mut next_after = Vec::with_capacity(after);
                for frame in b..end {
                    if frame >= b + source.right_context_frames {
                        break;
                    }
                    let Some(row) = spec_row(frame) else {
                        break;
                    };
                    next_after.push(*row);
                }
                state.prev_after = next_after;
            } else {
                state.prev_after.clear();
            }
            state.next_unit += 1;
            continue;
        }
        if blend_frames > 0 {
            // 境界の前側（フレーム a-before..a）を前の単位の行と今の単位の予測で混ぜる
            for k in 0..before {
                let frame = a as isize - before as isize + k as isize;
                if frame < 0 {
                    continue;
                }
                let frame = frame as usize;
                if frame >= a {
                    break;
                }
                let Some(new_row) = spec_row(frame) else {
                    continue;
                };
                let idx = frame + MARGIN;
                if idx >= state.rows.len() {
                    continue;
                }
                let w = source.blend_curve.weight(k, blend_frames);
                let old = state.rows[idx];
                let mut row = [0.0f32; AUDIO_FEATURE_BINS];
                for c in 0..AUDIO_FEATURE_BINS {
                    row[c] = old[c] * (1.0 - w) + new_row[c] * w;
                }
                state.rows[idx] = row;
            }
        }
        // 単位本体のフレーム a..b を追加
        for frame in a..b {
            let new_row = &spec[frame + MARGIN - lo];
            let row = if blend_frames > 0 {
                let k = frame - a + before;
                if k < blend_frames {
                    if let Some(old_row) = state.prev_after.get(frame - a).copied() {
                        let w = source.blend_curve.weight(k, blend_frames);
                        let mut row = [0.0f32; AUDIO_FEATURE_BINS];
                        for c in 0..AUDIO_FEATURE_BINS {
                            row[c] = old_row[c] * (1.0 - w) + new_row[c] * w;
                        }
                        row
                    } else {
                        *new_row
                    }
                } else {
                    *new_row
                }
            } else {
                *new_row
            };
            state.rows.push(row);
        }
        if i + 1 == last_unit {
            // 末尾の右マージン（フレーム b..b+margin）
            for frame in b..b + source.margin_frames {
                let Some(row) = spec_row(frame) else {
                    break;
                };
                state.rows.push(*row);
            }
        }
        if after > 0 && i + 1 < last_unit {
            // 次の境界の後側で使うため、この単位の境界直後の予測を保存する
            let end = (b + after).min(total);
            let mut next_after = Vec::with_capacity(after);
            for frame in b..end {
                if frame >= b + source.right_context_frames {
                    break;
                }
                let Some(row) = spec_row(frame) else {
                    break;
                };
                next_after.push(*row);
            }
            state.prev_after = next_after;
        } else {
            state.prev_after.clear();
        }
        state.next_unit += 1;
    }
    Ok(())
}

/// つないだ行の並びから、フレーム`range`の音を作る。
async fn render_unit_rows<A: AsyncExt>(
    inner: &Inner<(), A>,
    source: &UnitSource,
    rows: &[FeatureRow],
    range: std::ops::Range<usize>,
) -> crate::Result<(Vec<u8>, Option<Vec<u8>>)> {
    let is_first = range.start == source.first_decoded_start;
    let (left_margin, right_margin) = source.margins_for(range.start);
    // 先頭の無音フレームはデコードせず PCM ゼロを出力する（発話の先頭区間のみ）
    let range_len = range.end - range.start;
    let skip = if is_first && range.start == 0 {
        source.first_skip_frames.min(range_len)
    } else {
        0
    };
    let skip_samples = skip * WAVE_SAMPLES_PER_FRAME;
    if skip == range_len && range_len > 0 {
        return Ok((
            to_s16le_pcm(&vec![0.0f32; skip_samples], source.pcm_options),
            None,
        ));
    }
    let decode_start = range.start + skip;
    // 行の原点は常に -MARGIN
    let seg_start = decode_start + MARGIN - left_margin;
    let seg_end = range.end + MARGIN + right_margin;
    let segment = &rows[seg_start..seg_end];
    let spec = ndarray::Array2::from_shape_vec(
        (segment.len(), AUDIO_FEATURE_BINS),
        segment.as_flattened().to_vec(),
    )
    .expect("the shape should be consistent");
    let t_decode = std::time::Instant::now();
    let wave_with_margin = inner.render_audio_segment(spec, source.style_id).await?;
    let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
    let t_post = std::time::Instant::now();
    let overlap_tail = if is_first && source.seam_xfade_samples > 0 && right_margin > 0 {
        let raw = wave_with_margin
            .as_slice()
            .expect("`render_audio_segment` should return a contiguous slice");
        let body_end = raw
            .len()
            .saturating_sub(right_margin * WAVE_SAMPLES_PER_FRAME);
        let tail_len = source
            .seam_xfade_samples
            .min(raw.len().saturating_sub(body_end));
        if tail_len > 0 {
            Some(to_s16le_pcm(
                &raw[body_end..body_end + tail_len],
                source.pcm_options,
            ))
        } else {
            None
        }
    } else {
        None
    };
    let wave = trim_margin_from_wave_asym(wave_with_margin, left_margin, right_margin);
    let decoded = wave
        .as_slice()
        .expect("`trim_margin_from_wave` should just trim an array");
    // 初回有音チャンクの先頭に極短フェードインを掛ける（クリック・DC段差の緩和）。
    // 有音トリム時はトリム後にストリーム側で適用するためここでは掛けない。
    let mut faded = Vec::new();
    let decoded = if is_first && source.fade_in_samples > 0 && !source.trim_to_audible {
        faded.extend_from_slice(decoded);
        let n = source.fade_in_samples.min(faded.len());
        for (i, s) in faded[..n].iter_mut().enumerate() {
            *s *= (i as f32 + 0.5) / n as f32;
        }
        faded.as_slice()
    } else {
        decoded
    };
    // 先頭無音を残す場合、その分を PCM ゼロとして初回チャンクの先頭に付ける。
    let in_chunk_silence_samples = if is_first {
        source.first_in_chunk_silence_frames * WAVE_SAMPLES_PER_FRAME
    } else {
        0
    };
    let pad_samples = skip_samples + in_chunk_silence_samples;
    let pcm = if pad_samples > 0 {
        let mut padded = vec![0.0f32; pad_samples];
        padded.extend_from_slice(decoded);
        to_s16le_pcm(&padded, source.pcm_options)
    } else {
        to_s16le_pcm(decoded, source.pcm_options)
    };
    if p8_trace() {
        eprintln!(
            "{{\"kind\":\"p8_decode\",\"range\":[{},{}],\"is_first\":{is_first},\"input_frames\":{},\"left\":{left_margin},\"right\":{right_margin},\"decode_ms\":{:.3},\"post_ms\":{:.3},\"out_bytes\":{}}}",
            range.start,
            range.end,
            segment.len(),
            decode_ms,
            t_post.elapsed().as_secs_f64() * 1000.0,
            pcm.len()
        );
    }
    Ok((pcm, overlap_tail))
}

async fn render_unit_segment<A: AsyncExt>(
    inner: Inner<(), A>,
    source: Arc<UnitSource>,
    mut state: UnitFillState,
    range: std::ops::Range<usize>,
) -> UnitRenderOutput {
    let right_margin = source.margins_for(range.start).1;
    let needed_rows = range.end + right_margin + MARGIN;
    let t_fill = std::time::Instant::now();
    let result = match fill_unit_rows(&inner, &source, &mut state, needed_rows).await {
        Ok(()) => {
            let fill_ms = t_fill.elapsed().as_secs_f64() * 1000.0;
            let t_render = std::time::Instant::now();
            let out = render_unit_rows(&inner, &source, &state.rows, range).await;
            if p8_trace() {
                eprintln!(
                    "{{\"kind\":\"p8_segment\",\"fill_ms\":{fill_ms:.3},\"render_total_ms\":{:.3}}}",
                    t_render.elapsed().as_secs_f64() * 1000.0
                );
            }
            out
        }
        Err(err) => Err(err),
    };
    (state, result)
}

/// 初回有音チャンクから、閾値未満の先頭サンプルを削る（P5）。
///
/// `retain_audible_frames` フレーム分だけ最初の有音サンプルの手前を残し、`fade_in_samples` で
/// フェードインを掛ける。戻り値は`(基準長からの削りバイト数（負なら先頭ゼロ追加）, トリム後の PCM)`。
/// P8 のオンセット読み飛ばしがあるときは、その分をオフセットとして戻り値に含める。
fn trim_first_chunk_pcm(pcm: &[u8], source: &UnitSource) -> (i64, Vec<u8>) {
    let channels = if source.output_stereo { 2usize } else { 1 };
    let bytes_per_frame = 2 * channels;
    let nframes = pcm.len() / bytes_per_frame;
    if nframes == 0 {
        return (0, Vec::new());
    }
    let threshold = source.audible_threshold_lsb;
    let mut audible_frame = None;
    'scan: for f in 0..nframes {
        for ch in 0..channels {
            let p = f * bytes_per_frame + ch * 2;
            let s = i16::from_le_bytes([pcm[p], pcm[p + 1]]) as i32;
            if s.abs() >= threshold {
                audible_frame = Some(f);
                break 'scan;
            }
        }
    }
    let Some(a) = audible_frame else {
        return (0, pcm.to_vec());
    };
    let repeat_rate = (source.output_sampling_rate / DEFAULT_SAMPLING_RATE) as usize;
    let retain_frames = source.retain_audible_frames * WAVE_SAMPLES_PER_FRAME * repeat_rate;
    let base_fade_frames = source.fade_in_samples * repeat_rate;
    let adaptive_fade =
        source.level_polish.enabled && source.level_polish.adaptive_onset_fade;
    // P9: 破裂音の閉鎖区間はノイズなのでフェードを少し短く、母音/共鳴音はそのまま。
    let fade_frames = if adaptive_fade && source.onset_is_plosive && base_fade_frames > 2 {
        (base_fade_frames * 3 / 4).max(1)
    } else {
        base_fade_frames
    };
    let skip_samples =
        source.first_onset_skip_frames * WAVE_SAMPLES_PER_FRAME * repeat_rate;
    // フェードインは有音オンセットの手前（閾値未満の微小音区間）に置き、オンセット本体は
    // 減衰させない。フェード分のサンプルだけ余分に残すが、その区間は元々無音/微小音。
    let keep_before = retain_frames + fade_frames;
    let mut out;
    let delta_samples: i64;
    if a >= keep_before {
        let start = a - keep_before;
        let trim_bytes = start * bytes_per_frame;
        out = pcm[trim_bytes..].to_vec();
        delta_samples = skip_samples as i64 + start as i64;
    } else {
        // 読み飛ばしで有音オンセット手前の余白が足りない分はゼロで補う
        // （元々閾値未満の微小音なので聴感上の差はない）。
        let pad_samples = keep_before - a;
        let mut padded = vec![0u8; pad_samples * bytes_per_frame];
        padded.extend_from_slice(pcm);
        out = padded;
        delta_samples = skip_samples as i64 - pad_samples as i64;
    }
    let n_fade = fade_frames.min(out.len() / bytes_per_frame);
    if n_fade > 0 {
        for f in 0..n_fade {
            let t = (f as f32 + 0.5) / n_fade as f32;
            // P9: サブ閾値の前頭区間をより滑らかに（smoothstep）。有音オンセット本体には掛けない。
            let factor = if adaptive_fade { t * t * (3.0 - 2.0 * t) } else { t };
            let base = f * bytes_per_frame;
            for ch in 0..channels {
                let p = base + ch * 2;
                let s = i16::from_le_bytes([out[p], out[p + 1]]);
                let v = (s as f32 * factor).round() as i16;
                out[p..p + 2].copy_from_slice(&v.to_le_bytes());
            }
        }
    }
    (delta_samples * bytes_per_frame as i64, out)
}

/// チャンク 0 の右マージンから保持したオーバーラップ PCM とチャンク 1 先頭を
/// ハニング（raised-cosine）カーブで真にクロスフェードする（TTFA 増加 0 ms・DC 段差ゼロ・長不変）。
fn apply_seam_xfade(pcm: &mut [u8], overlap_tail: &[u8], stereo: bool) {
    let channels = if stereo { 2usize } else { 1 };
    let bpf = 2 * channels;
    let n = (pcm.len() / bpf).min(overlap_tail.len() / bpf);
    if n == 0 {
        return;
    }
    let nf = n as f32;
    for f in 0..n {
        let t = (f as f32 + 0.5) / nf;
        let w_new = 0.5 * (1.0 - (std::f32::consts::PI * t).cos());
        let w_old = 1.0 - w_new;
        let base = f * bpf;
        for ch in 0..channels {
            let p = base + ch * 2;
            let s_old = i16::from_le_bytes([overlap_tail[p], overlap_tail[p + 1]]) as f32;
            let s_new = i16::from_le_bytes([pcm[p], pcm[p + 1]]) as f32;
            let v = (s_old * w_old + s_new * w_new)
                .round()
                .clamp(i16::MIN as f32, i16::MAX as f32) as i16;
            pcm[p..p + 2].copy_from_slice(&v.to_le_bytes());
        }
    }
}

impl<A: Async> Debug for UnitSynthesisStreamInner<'_, A> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UnitSynthesisStreamInner")
            .field("synthesizer", &self.synthesizer)
            .field("total_frames", &self.source.total_frames())
            .field("unit_bounds", &self.source.bounds)
            .field("left_context_frames", &self.source.left_context_frames)
            .field("right_context_frames", &self.source.right_context_frames)
            .field("blend_frames", &self.source.blend_frames)
            .field("blend_curve", &self.source.blend_curve)
            .field("rows", &self.state.as_ref().map(|s| s.rows.len()))
            .field("next_unit", &self.state.as_ref().map(|s| s.next_unit))
            .field("cursor", &self.cursor)
            .field("header", &self.header)
            .field("pending", &self.pending.as_ref().map(|_| format_args!("_")))
            .finish()
    }
}

impl<A: AsyncExt> Stream for UnitSynthesisStreamInner<'_, A> {
    type Item = crate::Result<Vec<u8>>;

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.num_oks(), None)
    }

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if let Some(header) = self.header.take() {
            return Poll::Ready(Some(Ok(<[_]>::into_vec(header))));
        }
        if let Some(pcm) = self.buffered_pcm.take() {
            return Poll::Ready(Some(Ok(pcm)));
        }
        if self.pre_silence_frames > 0 {
            let frames = std::mem::take(&mut self.pre_silence_frames);
            let pcm = to_s16le_pcm(
                &vec![0.0f32; frames * WAVE_SAMPLES_PER_FRAME],
                self.source.pcm_options,
            );
            return Poll::Ready(Some(Ok(pcm)));
        }
        if let Some(pending) = &mut self.pending {
            let (state, result) = ready!(pending.poll(cx));
            self.pending = None;
            // 失敗しても、それまでに作った行は残す（次の呼び出しで続きから作る）
            self.state = Some(state);
            let (mut pcm, mut overlap_tail) = match result {
                Ok(out) => out,
                Err(err) => return Poll::Ready(Some(Err(err))),
            };
            self.cursor.next();
            if self.first_trim_pending {
                self.first_trim_pending = false;
                if self.source.trim_to_audible {
                    let (trim_bytes, mut trimmed) = trim_first_chunk_pcm(&pcm, &self.source);
                    if self.source.level_polish.enabled {
                        let channels = if self.source.output_stereo { 2 } else { 1 };
                        let measured = active_rms_lsb(
                            &trimmed,
                            self.source.audible_threshold_lsb,
                            channels,
                        );
                        let gain = level_gain_for(measured, &self.source.level_polish);
                        self.level_gain = gain;
                        self.level_gain_ready = true;
                        let sr = self.source.output_sampling_rate as f64;
                        let ramp_start_frames = (self.source.fade_in_samples as f64
                            * self.source.output_sampling_rate as f64
                            / DEFAULT_SAMPLING_RATE.get() as f64)
                            .round() as usize;
                        let ramp_frames = (self.source.level_polish.onset_ramp_ms as f64 / 1000.0
                            * sr)
                            .round() as usize;
                        apply_level_polish(
                            &mut trimmed,
                            gain,
                            ramp_start_frames,
                            ramp_frames,
                            &self.source.level_polish,
                            channels,
                        );
                        if let Some(tail) = overlap_tail.as_mut() {
                            apply_level_polish(
                                tail,
                                gain,
                                0,
                                1,
                                &self.source.level_polish,
                                channels,
                            );
                        }
                    }
                    self.prev_overlap_tail = overlap_tail;
                    let new_len = (self.source.base_render_pcm_length as i64 - trim_bytes).max(0)
                        as usize;
                    let header = s16le_wav_prefix(
                        new_len,
                        self.source.output_sampling_rate,
                        self.source.output_stereo,
                    );
                    self.header_delayed = false;
                    self.buffered_pcm = Some(trimmed);
                    return Poll::Ready(Some(Ok(header.to_vec())));
                }
            }
            if self.source.level_polish.enabled {
                let channels = if self.source.output_stereo { 2 } else { 1 };
                if !self.level_gain_ready {
                    let measured = active_rms_lsb(
                        &pcm,
                        self.source.audible_threshold_lsb,
                        channels,
                    );
                    let gain = level_gain_for(measured, &self.source.level_polish);
                    self.level_gain = gain;
                    self.level_gain_ready = true;
                    let sr = self.source.output_sampling_rate as f64;
                    let ramp_frames = (self.source.level_polish.onset_ramp_ms as f64 / 1000.0
                        * sr)
                        .round() as usize;
                    apply_level_polish(
                        &mut pcm,
                        gain,
                        0,
                        ramp_frames,
                        &self.source.level_polish,
                        channels,
                    );
                    if let Some(tail) = overlap_tail.as_mut() {
                        apply_level_polish(
                            tail,
                            gain,
                            0,
                            1,
                            &self.source.level_polish,
                            channels,
                        );
                    }
                } else {
                    apply_level_polish(
                        &mut pcm,
                        self.level_gain,
                        0,
                        1,
                        &self.source.level_polish,
                        channels,
                    );
                }
            }
            if let Some(prev_overlap) = self.prev_overlap_tail.take() {
                apply_seam_xfade(&mut pcm, &prev_overlap, self.source.output_stereo);
            } else if overlap_tail.is_some() {
                self.prev_overlap_tail = overlap_tail;
            }
            return Poll::Ready(Some(Ok(pcm)));
        }
        let mut tmp_cursor = self.cursor.clone();
        match tmp_cursor.next() {
            None => Poll::Ready(None),
            Some(start_frame) => {
                let end_frame = tmp_cursor
                    .next()
                    .unwrap_or_else(|| self.source.total_frames());
                let inner = self.synthesizer.without_text_analyzer_cloned();
                let source = self.source.clone();
                let state = self.state.take().expect("`state` should be present here");
                self.pending = Some(Box::pin(SyncFuture::new(render_unit_segment(
                    inner,
                    source,
                    state,
                    start_frame..end_frame,
                ))));
                cx.waker().wake_by_ref();
                Poll::Pending
            }
        }
    }
}

impl<A: AsyncExt> FusedStream for UnitSynthesisStreamInner<'_, A> {
    fn is_terminated(&self) -> bool {
        self.is_empty()
    }
}

impl AudioQuery {
    /// アクセント句の配列からAudioQueryを作る。
    #[cfg_attr(doc, doc(alias = "voicevox_audio_query_create_from_accent_phrases"))]
    pub fn from_accent_phrases(accent_phrases: Vec<AccentPhrase>) -> Self {
        let kana = create_kana(&accent_phrases);
        Self {
            accent_phrases,
            kana: Some(kana),
            ..Default::default()
        }
    }
}

#[ext(BlockingTextAnalyzerExt)]
impl<T: crate::blocking::TextAnalyzer> T {
    pub fn analyze_(&self, text: &str) -> crate::Result<Vec<AccentPhrase>> {
        self.analyze(text).map_err(|source| {
            ErrorRepr::AnalyzeText {
                text: text.to_owned(),
                source,
            }
            .into()
        })
    }
}

#[ext(NonblockingTextAnalyzerExt)]
impl<T: crate::nonblocking::TextAnalyzer> T {
    pub fn analyze_(
        &self,
        text: &str,
    ) -> impl Future<Output = crate::Result<Vec<AccentPhrase>>> + Send {
        self.analyze(text).map_err(|source| {
            ErrorRepr::AnalyzeText {
                text: text.to_owned(),
                source,
            }
            .into()
        })
    }
}

impl Default for AudioQuery {
    fn default() -> Self {
        Self {
            accent_phrases: vec![],
            speed_scale: positive_finite_f32!(1.),
            pitch_scale: non_nan_finite_f32!(0.),
            intonation_scale: non_nan_finite_f32!(1.),
            volume_scale: positive_finite_f32!(1.),
            pre_phoneme_length: positive_finite_f32!(0.1),
            post_phoneme_length: positive_finite_f32!(0.1),
            output_sampling_rate: Default::default(),
            output_stereo: false,
            kana: None,
        }
    }
}

impl From<Vec<AccentPhrase>> for AudioQuery {
    fn from(accent_phrases: Vec<AccentPhrase>) -> Self {
        Self::from_accent_phrases(accent_phrases)
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "`PerformInference::predict_intonation`用。compatible_engineでの`predict_intonation`の\
              形を考えると、ここの引数を構造体にまとめたりしても可読性に寄与しない"
)]
pub(crate) mod blocking {
    use std::{
        fmt::{self, Debug},
        iter::FusedIterator,
    };

    use easy_ext::ext;
    use futures_core::Stream as _;
    use futures_util::StreamExt as _;
    use typed_floats::{NonNaNFinite, PositiveFinite};

    use crate::{
        __internal::interop::PeekIfEmpty, AccentPhrase, AudioFeatureSlice, AudioQuery,
        FrameAudioQuery, OnExistingVoiceModelId, Score, StyleId, VoiceModelId, VoiceModelMeta,
        assert::assert_send_sync, asyncs::SingleTasked, dim::AUDIO_FEATURE_BINS,
        future::FutureExt as _,
    };

    use super::{
        AccelerationMode, AsInner as _, AssumeSingleTasked, AudioFeature, InitializeOptions, Inner,
        InnerRefWithoutTextAnalyzer, LoadVoiceModelOptions, OnsetSkip, StreamingSynthesisOptions,
        SynthesisOptions, SynthesisStreamInner, TtsOptions, UnitStreamingSynthesisOptions,
        UnitSynthesisStreamInner,
    };

    /// 音声シンセサイザ。
    #[cfg_attr(doc, doc(alias = "VoicevoxSynthesizer"))]
    pub struct Synthesizer<T>(pub(super) Inner<AssumeSingleTasked<T>, SingleTasked>);

    impl self::Synthesizer<()> {
        /// `Synthesizer`のビルダーをコンストラクトする。
        ///
        /// # Example
        ///
        #[cfg_attr(feature = "load-onnxruntime", doc = "```")]
        #[cfg_attr(not(feature = "load-onnxruntime"), doc = "```compile_fail")]
        /// # fn main() -> anyhow::Result<()> {
        /// # use test_util::OPEN_JTALK_DIC_DIR;
        /// #
        /// # const ACCELERATION_MODE: AccelerationMode = AccelerationMode::Cpu;
        /// #
        /// use std::sync::Arc;
        ///
        /// use voicevox_core::{
        ///     blocking::{Onnxruntime, OpenJtalk, Synthesizer},
        ///     AccelerationMode,
        /// };
        ///
        /// # voicevox_core::blocking::Onnxruntime::load_once()
        /// #     .filename(test_util::ONNXRUNTIME_DYLIB_PATH)
        /// #     .perform()?;
        /// #
        /// let syntesizer = Synthesizer::builder(Onnxruntime::load_once().perform()?)
        ///     .text_analyzer(OpenJtalk::new(OPEN_JTALK_DIC_DIR).unwrap())
        ///     .acceleration_mode(ACCELERATION_MODE)
        ///     .build()?;
        /// #
        /// # Ok(())
        /// # }
        /// ```
        #[cfg_attr(doc, doc(alias = "voicevox_synthesizer_new"))]
        pub fn builder(onnxruntime: &'static crate::blocking::Onnxruntime) -> Builder<()> {
            Builder {
                onnxruntime,
                text_analyzer: (),
                options: Default::default(),
            }
        }
    }

    impl<T> self::Synthesizer<T> {
        #[cfg_attr(doc, doc(alias = "voicevox_synthesizer_get_onnxruntime"))]
        pub fn onnxruntime(&self) -> &'static crate::blocking::Onnxruntime {
            self.0.onnxruntime()
        }

        /// テキスト解析器。
        pub fn text_analyzer(&self) -> &T {
            &self.0.text_analyzer().0
        }

        /// ハードウェアアクセラレーションがGPUモードか判定する。
        #[cfg_attr(doc, doc(alias = "voicevox_synthesizer_is_gpu_mode"))]
        pub fn is_gpu_mode(&self) -> bool {
            self.0.is_gpu_mode()
        }

        /// 音声モデルを読み込む。
        #[cfg_attr(doc, doc(alias = "voicevox_synthesizer_load_voice_model"))]
        pub fn load_voice_model<'a>(
            &'a self,
            model: &'a crate::blocking::VoiceModelFile,
        ) -> LoadVoiceModel<'a> {
            LoadVoiceModel {
                synthesizer: self.0.without_text_analyzer(),
                model,
                options: Default::default(),
            }
        }

        /// 音声モデルの読み込みを解除する。
        #[cfg_attr(doc, doc(alias = "voicevox_synthesizer_unload_voice_model"))]
        pub fn unload_voice_model(&self, voice_model_id: VoiceModelId) -> crate::Result<()> {
            self.0.unload_voice_model(voice_model_id)
        }

        /// 指定したIDの音声モデルが読み込まれているか判定する。
        #[cfg_attr(doc, doc(alias = "voicevox_synthesizer_is_loaded_voice_model"))]
        pub fn is_loaded_voice_model(&self, voice_model_id: VoiceModelId) -> bool {
            self.0.is_loaded_voice_model(voice_model_id)
        }

        #[doc(hidden)]
        pub fn is_loaded_model_by_style_id(&self, style_id: StyleId) -> bool {
            self.0.is_loaded_model_by_style_id(style_id)
        }

        /// 今読み込んでいる音声モデルのメタ情報を返す。
        #[cfg_attr(doc, doc(alias = "voicevox_synthesizer_create_metas_json"))]
        pub fn metas(&self) -> VoiceModelMeta {
            self.0.metas()
        }

        /// AudioQueryから音声合成用の中間表現を生成する。
        ///
        /// <div class="warning">
        ///   ストリーミング音声合成にはいくつか注意事項がある。ユーザーガイドの<a
        ///   href="https://github.com/VOICEVOX/voicevox_core/blob/main/docs/guide/user/usage.md#ストリーミング音声合成">ストリーミング音声合成</a>を参照。
        /// </div>
        #[cfg_attr(doc, doc(alias = "voicevox_synthesizer_create_audio_feature"))]
        pub fn create_audio_feature<'a>(
            &'a self,
            audio_query: &'a AudioQuery,
            style_id: StyleId,
        ) -> CreateAudioFeature<'a> {
            CreateAudioFeature {
                synthesizer: self.0.without_text_analyzer(),
                audio_query,
                style_id,
                options: Default::default(),
            }
        }

        /// 中間表現から16bit PCMで音声波形を生成する。
        #[cfg_attr(doc, doc(alias = "voicevox_synthesizer_render"))]
        pub fn render<'a>(
            &self,
            audio: impl Into<AudioFeatureSlice<'a>>,
        ) -> crate::Result<Vec<u8>> {
            self.0.render(audio.into()).block_on()
        }

        /// AudioQueryから直接WAVフォーマットで音声波形を生成する。
        #[cfg_attr(doc, doc(alias = "voicevox_synthesizer_synthesis"))]
        pub fn synthesis<'a>(
            &'a self,
            audio_query: &'a AudioQuery,
            style_id: StyleId,
        ) -> Synthesis<'a> {
            Synthesis {
                synthesizer: self.0.without_text_analyzer(),
                audio_query,
                style_id,
                options: Default::default(),
            }
        }

        /// [AudioQuery]からストリーミングで音声合成する。
        ///
        /// このメソッド自体の実行は一瞬で終わる。
        ///
        /// このメソッドが返す[`SynthesisStream`]は最初に必ず、WAVデータの先頭部分を示す44バイトのデータを返す。このときエラーが返されることはない。[Rustの`waveadapter`クレート]や[Pythonの`wave`]のようなツールを利用するなどすれば情報を読み取ることができる。音声をリアルタイムに再生するだけなら多くの場合この44バイトのデータは不要。
        ///
        /// ２番目以降の要素からが`s16le`形式の音声波形。要素が要求されていない間は音声合成が行われない。そのため例えば再生バッファへの書き込みがスレッドを長時間ブロックする場合に、滞りなく音声合成し続けるためにFIFOキューなどを利用しなければならないことがある。このような対処を１行で行えるAPIを[#1467]で議論中。
        ///
        /// <div class="warning">
        ///   ストリーミング音声合成には他にもいくつか注意事項がある。ユーザーガイドの<a
        ///   href="https://github.com/VOICEVOX/voicevox_core/blob/main/docs/guide/user/usage.md#ストリーミング音声合成">ストリーミング音声合成</a>を参照。
        /// </div>
        ///
        /// # Errors
        ///
        /// - `audio_query`が[不正]な場合[`ErrorKind::InvalidQuery`]を表すエラーを返す。
        /// - `style_id`に対応する[`StyleType::StreamingTalk`]のスタイルが見つからなかった場合[`ErrorKind::StyleNotFound`]を表すエラーを返す。
        /// - 推論に失敗した、または推論結果が異常だった場合[`ErrorKind::RunModel`]を表すエラーを返す。
        ///
        /// # Examples
        ///
        /// ```
        /// # fn main() -> anyhow::Result<()> {
        /// # use pollster::FutureExt as _;
        /// # use voicevox_core::{__internal::doctest_fixtures::IntoBlocking as _, blocking::Synthesizer};
        /// #
        /// # let synth =
        /// #     &voicevox_core::__internal::doctest_fixtures::synthesizer_with_sample_voice_model(
        /// #         test_util::SAMPLE_VOICE_MODEL_FILE_PATH,
        /// #         test_util::ONNXRUNTIME_DYLIB_PATH,
        /// #         test_util::OPEN_JTALK_DIC_DIR,
        /// #     )
        /// #     .block_on()?
        /// #     .into_blocking();
        /// #
        /// use voicevox_core::{AudioQuery, StyleId};
        ///
        /// # const STYLE_ID: StyleId = StyleId(302);
        /// # let query = &AudioQuery::from_accent_phrases(vec![]);
        /// #
        /// const _: StyleId = STYLE_ID;
        /// let _: &Synthesizer<_> = synth;
        /// let _: &AudioQuery = query;
        ///
        /// // ストリームの作成は一瞬。
        /// let mut stream = synth.streaming_synthesis(query, STYLE_ID).perform()?;
        ///
        /// let _wav_header = &*stream
        ///     .next()
        ///     .expect("`SynthesisStream` returns the pre-PCM part first")
        ///     .expect("getting the pre-PCM part is infallible");
        ///
        /// // 少しずつ音声合成。デフォルトでは28フレーム ≒ 0.3秒ずつ生成。
        /// for pcm in stream {
        ///     let pcm = pcm?;
        ///     // …
        /// }
        /// #
        /// # Ok(())
        /// # }
        /// ```
        ///
        /// ```
        /// # fn main() -> anyhow::Result<()> {
        /// # use pollster::FutureExt as _;
        /// # use voicevox_core::{__internal::doctest_fixtures::IntoBlocking as _, AudioQuery, StyleId};
        /// #
        /// # let synth =
        /// #     &voicevox_core::__internal::doctest_fixtures::synthesizer_with_sample_voice_model(
        /// #         test_util::SAMPLE_VOICE_MODEL_FILE_PATH,
        /// #         test_util::ONNXRUNTIME_DYLIB_PATH,
        /// #         test_util::OPEN_JTALK_DIC_DIR,
        /// #     )
        /// #     .block_on()?
        /// #     .into_blocking();
        /// #
        /// # const STYLE_ID: StyleId = StyleId(302);
        /// # let query = &AudioQuery::from_accent_phrases(vec![]);
        /// #
        /// use voicevox_core::FRAME_RATE;
        ///
        /// let frame_length = query.frame_length().calculate().0;
        ///
        /// if frame_length < 2 {
        ///     unimplemented!();
        /// }
        ///
        /// let [_wav_header, segment1, segment2] = synth
        ///     .streaming_synthesis(query, STYLE_ID)
        ///     .segment_length((frame_length as f64 + 0.5) / FRAME_RATE / 2.) // ２分割
        ///     .perform()?
        ///     .collect::<Result<Vec<_>, _>>()?
        ///     .try_into()
        ///     .expect("the PCM must be divided into two parts");
        /// #
        /// # Ok(())
        /// # }
        /// ```
        ///
        /// ```should_panic
        /// # fn main() -> anyhow::Result<()> {
        /// # use pollster::FutureExt as _;
        /// # use voicevox_core::{
        /// #     __internal::doctest_fixtures::IntoBlocking as _, AudioFeature, AudioQuery, FRAME_RATE, StyleId,
        /// # };
        /// #
        /// # let synth =
        /// #     &voicevox_core::__internal::doctest_fixtures::synthesizer_with_sample_voice_model(
        /// #         test_util::SAMPLE_VOICE_MODEL_FILE_PATH,
        /// #         test_util::ONNXRUNTIME_DYLIB_PATH,
        /// #         test_util::OPEN_JTALK_DIC_DIR,
        /// #     )
        /// #     .block_on()?
        /// #     .into_blocking();
        /// #
        /// # const STYLE_ID: StyleId = StyleId(302);
        /// # let query = &AudioQuery::from_accent_phrases(vec![]);
        /// #
        /// let _ = synth
        ///     .streaming_synthesis(query, STYLE_ID)
        ///     .segment_length(0.5 / FRAME_RATE) // 0.005333333333333333
        ///     .perform();
        /// #
        /// # Ok(())
        /// # }
        /// ```
        ///
        /// ```
        /// # fn main() -> anyhow::Result<()> {
        /// # use pollster::FutureExt as _;
        /// # use voicevox_core::{
        /// #    __internal::doctest_fixtures::IntoBlocking as _, AudioQuery, FRAME_RATE, StyleId,
        /// # };
        /// #
        /// # let synth =
        /// #     &voicevox_core::__internal::doctest_fixtures::synthesizer_with_sample_voice_model(
        /// #         test_util::SAMPLE_VOICE_MODEL_FILE_PATH,
        /// #         test_util::ONNXRUNTIME_DYLIB_PATH,
        /// #         test_util::OPEN_JTALK_DIC_DIR,
        /// #     )
        /// #     .block_on()?
        /// #     .into_blocking();
        /// #
        /// # const STYLE_ID: StyleId = StyleId(302);
        /// # let query = &AudioQuery::from_accent_phrases(vec![]);
        /// #
        /// # let frame_length = query.frame_length().calculate().0;
        /// #
        /// # let mut stream = synth.streaming_synthesis(query, STYLE_ID).perform()?;
        /// #
        /// # let _wav_header = &*stream
        /// #     .next()
        /// #     .expect("`SynthesisStream` returns the pre-PCM part first")
        /// #     .expect("getting the pre-PCM part is infallible");
        /// #
        /// // WAVデータ先頭部分の中身を見る場合
        /// let wav_header = _wav_header;
        ///
        /// use std::{io::Cursor, mem};
        ///
        /// use waveadapter::WavParams;
        ///
        /// let WavParams { data_length, .. } =
        ///     waveadapter::header::read_wav_header(Cursor::new(wav_header))
        ///         .expect("the pre-PCM part has enough information for `waveadapter::WavParams`");
        ///
        /// if query.output_sampling_rate.get().get() == 24000 {
        ///     assert_eq!(
        ///         (frame_length
        ///             * (24000. / FRAME_RATE) as usize
        ///             * if query.output_stereo { 2 } else { 1 }
        ///             * mem::size_of::<i16>()) as u64,
        ///         data_length,
        ///     );
        /// }
        /// #
        /// # Ok(())
        /// # }
        /// ```
        ///
        /// [Rustの`waveadapter`クレート]: https://docs.rs/crate/waveadapter
        /// [Pythonの`wave`]: https://docs.python.org/3/library/wave.html
        /// [#1467]: https://github.com/VOICEVOX/voicevox_core/issues/1467
        /// [不正]: AudioQuery::validate
        /// [`ErrorKind::InvalidQuery`]: crate::ErrorKind::InvalidQuery
        /// [`StyleType::StreamingTalk`]: crate::StyleType::StreamingTalk
        /// [`ErrorKind::StyleNotFound`]: crate::ErrorKind::StyleNotFound
        /// [`ErrorKind::RunModel`]: crate::ErrorKind::RunModel
        #[cfg_attr(doc, doc(alias = "voicevox_synthesizer_streaming_synthesis"))]
        pub fn streaming_synthesis<'synthesizer, 'audio_query>(
            &'synthesizer self,
            audio_query: &'audio_query AudioQuery,
            style_id: StyleId,
        ) -> StreamingSynthesis<'synthesizer, 'audio_query> {
            StreamingSynthesis {
                synthesizer: self.0.without_text_analyzer(),
                audio_query,
                style_id,
                options: Default::default(),
            }
        }

        /// 方式B: [AudioQuery]から、単位ごとにスペクトログラムを作りながら音声を分割で返す。
        ///
        /// 解析・音素長・音高は`audio_query`のものを 1 度だけ使う（作り直さない）。スペクトログラムは
        /// アクセント句の境目で区切った単位ごとに、前後に文脈のフレーム（既定`94`）を付けて作り、つなぐ。
        /// 句読点は区切りに使わない。返すものの形は[`Self::streaming_synthesis`]と同じ
        /// （最初にWAVヘッダー、続いてPCM）。
        ///
        /// 全文のスペクトログラムとは少しだけ値が変わる。長い文でもメモリが全文の長さで増えない。
        pub fn unit_streaming_synthesis<'synthesizer, 'audio_query>(
            &'synthesizer self,
            audio_query: &'audio_query AudioQuery,
            style_id: StyleId,
        ) -> UnitStreamingSynthesis<'synthesizer, 'audio_query> {
            UnitStreamingSynthesis {
                synthesizer: self.0.without_text_analyzer(),
                audio_query,
                style_id,
                options: Default::default(),
            }
        }

        /// AquesTalk風記法からAccentPhrase (アクセント句)の配列を生成する。
        ///
        /// # Example
        ///
        /// ```
        /// # fn main() -> anyhow::Result<()> {
        /// # use pollster::FutureExt as _;
        /// # use voicevox_core::__internal::doctest_fixtures::IntoBlocking as _;
        /// #
        /// # let synthesizer =
        /// #     voicevox_core::__internal::doctest_fixtures::synthesizer_with_sample_voice_model(
        /// #         test_util::SAMPLE_VOICE_MODEL_FILE_PATH,
        /// #         test_util::ONNXRUNTIME_DYLIB_PATH,
        /// #         test_util::OPEN_JTALK_DIC_DIR,
        /// #     )
        /// #     .block_on()?
        /// #     .into_blocking();
        /// #
        /// use voicevox_core::StyleId;
        ///
        /// let accent_phrases = synthesizer
        ///     .create_accent_phrases_from_kana("コンニチワ'", StyleId::new(302))?;
        /// #
        /// # Ok(())
        /// # }
        /// ```
        #[cfg_attr(
            doc,
            doc(alias = "voicevox_synthesizer_create_accent_phrases_from_kana")
        )]
        pub fn create_accent_phrases_from_kana(
            &self,
            kana: &str,
            style_id: StyleId,
        ) -> crate::Result<Vec<AccentPhrase>> {
            self.0
                .create_accent_phrases_from_kana(kana, style_id)
                .block_on()
        }

        /// AccentPhraseの配列の音高・音素長を、特定の声で生成しなおす。
        ///
        /// [`replace_phoneme_length`]と[`replace_mora_pitch`]が一体になったショートハンド。詳細は[音声の調整]の節。
        ///
        /// [`replace_phoneme_length`]: Self::replace_phoneme_length
        /// [`replace_mora_pitch`]: Self::replace_mora_pitch
        /// [音声の調整]: ../index.html#音声の調整
        #[cfg_attr(doc, doc(alias = "voicevox_synthesizer_replace_mora_data"))]
        pub fn replace_mora_data(
            &self,
            accent_phrases: &[AccentPhrase],
            style_id: StyleId,
        ) -> crate::Result<Vec<AccentPhrase>> {
            self.0
                .replace_mora_data(accent_phrases, style_id)
                .block_on()
        }

        /// AccentPhraseの配列の音素長を、特定の声で生成しなおす。
        #[cfg_attr(doc, doc(alias = "voicevox_synthesizer_replace_phoneme_length"))]
        pub fn replace_phoneme_length(
            &self,
            accent_phrases: &[AccentPhrase],
            style_id: StyleId,
        ) -> crate::Result<Vec<AccentPhrase>> {
            self.0
                .replace_phoneme_length(accent_phrases, style_id)
                .block_on()
        }

        /// AccentPhraseの配列の音高を、特定の声で生成しなおす。
        #[cfg_attr(doc, doc(alias = "voicevox_synthesizer_replace_mora_pitch"))]
        pub fn replace_mora_pitch(
            &self,
            accent_phrases: &[AccentPhrase],
            style_id: StyleId,
        ) -> crate::Result<Vec<AccentPhrase>> {
            self.0
                .replace_mora_pitch(accent_phrases, style_id)
                .block_on()
        }

        /// AquesTalk風記法から[AudioQuery]を生成する。
        ///
        /// # Example
        ///
        /// ```
        /// # fn main() -> anyhow::Result<()> {
        /// # use pollster::FutureExt as _;
        /// # use voicevox_core::__internal::doctest_fixtures::IntoBlocking as _;
        /// #
        /// # let synthesizer =
        /// #     voicevox_core::__internal::doctest_fixtures::synthesizer_with_sample_voice_model(
        /// #         test_util::SAMPLE_VOICE_MODEL_FILE_PATH,
        /// #         test_util::ONNXRUNTIME_DYLIB_PATH,
        /// #         test_util::OPEN_JTALK_DIC_DIR,
        /// #     )
        /// #     .block_on()?
        /// #     .into_blocking();
        /// #
        /// use voicevox_core::StyleId;
        ///
        /// let audio_query = synthesizer.create_audio_query_from_kana("コンニチワ'", StyleId::new(302))?;
        /// #
        /// # Ok(())
        /// # }
        /// ```
        ///
        /// [AudioQuery]: crate::AudioQuery
        #[cfg_attr(doc, doc(alias = "voicevox_synthesizer_create_audio_query_from_kana"))]
        pub fn create_audio_query_from_kana(
            &self,
            kana: &str,
            style_id: StyleId,
        ) -> crate::Result<AudioQuery> {
            self.0
                .create_audio_query_from_kana(kana, style_id)
                .block_on()
        }

        /// AquesTalk風記法から音声合成を行う。
        #[cfg_attr(doc, doc(alias = "voicevox_synthesizer_tts_from_kana"))]
        pub fn tts_from_kana<'a>(&'a self, kana: &'a str, style_id: StyleId) -> TtsFromKana<'a> {
            TtsFromKana {
                synthesizer: self.0.without_text_analyzer(),
                kana,
                style_id,
                options: TtsOptions::default(),
            }
        }

        /// [楽譜]から[歌唱音声合成用のクエリ]を作成する。
        ///
        /// 詳細はユーザーガイド[歌唱音声合成]を参照。
        ///
        /// # Example
        ///
        /// ```
        /// # fn main() -> anyhow::Result<()> {
        /// # use pollster::FutureExt as _;
        /// # use voicevox_core::__internal::doctest_fixtures::IntoBlocking as _;
        /// #
        /// # let synthesizer =
        /// #     voicevox_core::__internal::doctest_fixtures::synthesizer_with_sample_voice_model(
        /// #         test_util::SAMPLE_VOICE_MODEL_FILE_PATH,
        /// #         test_util::ONNXRUNTIME_DYLIB_PATH,
        /// #         test_util::OPEN_JTALK_DIC_DIR,
        /// #     )
        /// #     .block_on()?
        /// #     .into_blocking();
        /// #
        /// use voicevox_core::{Score, StyleId};
        ///
        /// const SINGING_TEACHER: StyleId = StyleId(6000);
        ///
        /// let score = &serde_json::from_str::<Score>(
        ///     r#"
        /// {
        ///   "notes": [
        ///     { "key": null, "frame_length": 15, "lyric": "" },
        ///     { "key": 60, "frame_length": 45, "lyric": "ド" },
        ///     { "key": 62, "frame_length": 45, "lyric": "レ" },
        ///     { "key": 64, "frame_length": 45, "lyric": "ミ" },
        ///     { "key": null, "frame_length": 15, "lyric": "" }
        ///   ]
        /// }
        ///     "#,
        /// )
        /// .unwrap();
        ///
        /// let frame_audio_query = synthesizer.create_sing_frame_audio_query(score, SINGING_TEACHER)?;
        /// #
        /// # Ok(())
        /// # }
        /// ```
        ///
        /// [楽譜]: Score
        /// [歌唱音声合成用のクエリ]: FrameAudioQuery
        /// [歌唱音声合成]: https://github.com/VOICEVOX/voicevox_core/blob/main/docs/guide/user/song.md
        #[cfg_attr(doc, doc(alias = "voicevox_synthesizer_create_sing_frame_audio_query"))]
        pub fn create_sing_frame_audio_query(
            &self,
            score: &Score,
            style_id: StyleId,
        ) -> crate::Result<FrameAudioQuery> {
            self.0
                .create_sing_frame_audio_query(score, style_id)
                .block_on()
        }

        // TODO: docs/guide/user/song-process.mdを作り、そこにリンクする。
        // https://github.com/VOICEVOX/voicevox_core/issues/1249#issuecomment-3691580447
        /// [楽譜]と[歌唱音声合成用のクエリ]から、フレームごとの基本周波数を生成する。
        ///
        /// 詳細はユーザーガイド[歌唱音声合成]を参照。
        ///
        /// # Example
        ///
        /// ```
        /// # fn main() -> anyhow::Result<()> {
        /// # use pollster::FutureExt as _;
        /// # use voicevox_core::__internal::doctest_fixtures::IntoBlocking as _;
        /// #
        /// # let synthesizer =
        /// #     voicevox_core::__internal::doctest_fixtures::synthesizer_with_sample_voice_model(
        /// #         test_util::SAMPLE_VOICE_MODEL_FILE_PATH,
        /// #         test_util::ONNXRUNTIME_DYLIB_PATH,
        /// #         test_util::OPEN_JTALK_DIC_DIR,
        /// #     )
        /// #     .block_on()?
        /// #     .into_blocking();
        /// #
        /// use voicevox_core::{Note, StyleId};
        ///
        /// const SINGING_TEACHER: StyleId = StyleId(6000);
        ///
        /// # let mut score = serde_json::from_str::<voicevox_core::Score>(
        /// #     r#"
        /// # {
        /// #   "notes": [
        /// #     { "key": null, "frame_length": 15, "lyric": "" },
        /// #     { "key": 60, "frame_length": 45, "lyric": "ド" },
        /// #     { "key": 62, "frame_length": 45, "lyric": "レ" },
        /// #     { "key": 64, "frame_length": 45, "lyric": "ミ" },
        /// #     { "key": null, "frame_length": 15, "lyric": "" }
        /// #   ]
        /// # }
        /// #     "#,
        /// # )
        /// # .unwrap();
        /// #
        /// let mut frame_audio_query = synthesizer
        ///     .create_sing_frame_audio_query(&score, SINGING_TEACHER)?;
        ///
        /// // `Note.key`や`FramePhoneme.frame_length`を変更
        /// for Note { key, .. } in &mut score.notes {
        ///     if let Some(key) = key {
        ///         *key = key.saturating_add(1);
        ///     }
        /// }
        ///
        /// let new_f0 = synthesizer.create_sing_frame_f0(&score, &frame_audio_query, SINGING_TEACHER)?;
        /// frame_audio_query.f0 = new_f0;
        /// #
        /// # Ok(())
        /// # }
        /// ```
        ///
        /// [楽譜]: Score
        /// [歌唱音声合成用のクエリ]: FrameAudioQuery
        /// [歌唱音声合成]: https://github.com/VOICEVOX/voicevox_core/blob/main/docs/guide/user/song.md
        #[cfg_attr(doc, doc(alias = "voicevox_synthesizer_create_sing_frame_f0"))]
        pub fn create_sing_frame_f0(
            &self,
            score: &Score,
            frame_audio_query: &FrameAudioQuery,
            style_id: StyleId,
        ) -> crate::Result<Vec<PositiveFinite<f32>>> {
            self.0
                .create_sing_frame_f0(score, frame_audio_query, style_id)
                .block_on()
        }

        // TODO: docs/guide/user/song-process.mdを作り、そこにリンクする。
        // https://github.com/VOICEVOX/voicevox_core/issues/1249#issuecomment-3691580447
        /// [楽譜]と[歌唱音声合成用のクエリ]から、フレームごとの音量を生成する。
        ///
        /// 詳細はユーザーガイド[歌唱音声合成]を参照。
        ///
        /// # Example
        ///
        /// ```
        /// # fn main() -> anyhow::Result<()> {
        /// # use pollster::FutureExt as _;
        /// # use voicevox_core::__internal::doctest_fixtures::IntoBlocking as _;
        /// #
        /// # let synthesizer =
        /// #     voicevox_core::__internal::doctest_fixtures::synthesizer_with_sample_voice_model(
        /// #         test_util::SAMPLE_VOICE_MODEL_FILE_PATH,
        /// #         test_util::ONNXRUNTIME_DYLIB_PATH,
        /// #         test_util::OPEN_JTALK_DIC_DIR,
        /// #     )
        /// #     .block_on()?
        /// #     .into_blocking();
        /// #
        /// use voicevox_core::{Note, StyleId};
        ///
        /// const SINGING_TEACHER: StyleId = StyleId(6000);
        ///
        /// # let mut score = serde_json::from_str::<voicevox_core::Score>(
        /// #     r#"
        /// # {
        /// #   "notes": [
        /// #     { "key": null, "frame_length": 15, "lyric": "" },
        /// #     { "key": 60, "frame_length": 45, "lyric": "ド" },
        /// #     { "key": 62, "frame_length": 45, "lyric": "レ" },
        /// #     { "key": 64, "frame_length": 45, "lyric": "ミ" },
        /// #     { "key": null, "frame_length": 15, "lyric": "" }
        /// #   ]
        /// # }
        /// #     "#,
        /// # )
        /// # .unwrap();
        /// #
        /// let mut frame_audio_query = synthesizer
        ///     .create_sing_frame_audio_query(&score, SINGING_TEACHER)?;
        ///
        /// // `Note.key`や`FramePhoneme.frame_length`を変更
        /// for Note { key, .. } in &mut score.notes {
        ///     if let Some(key) = key {
        ///         *key = key.saturating_add(1);
        ///     }
        /// }
        ///
        /// let new_f0 = synthesizer.create_sing_frame_f0(&score, &frame_audio_query, SINGING_TEACHER)?;
        /// frame_audio_query.f0 = new_f0;
        ///
        /// let new_volume = synthesizer
        ///     .create_sing_frame_volume(&score, &frame_audio_query, SINGING_TEACHER)?;
        /// frame_audio_query.volume = new_volume;
        /// #
        /// # Ok(())
        /// # }
        /// ```
        ///
        /// [楽譜]: Score
        /// [歌唱音声合成用のクエリ]: FrameAudioQuery
        /// [歌唱音声合成]: https://github.com/VOICEVOX/voicevox_core/blob/main/docs/guide/user/song.md
        #[cfg_attr(doc, doc(alias = "voicevox_synthesizer_create_sing_frame_volume"))]
        pub fn create_sing_frame_volume(
            &self,
            score: &Score,
            frame_audio_query: &FrameAudioQuery,
            style_id: StyleId,
        ) -> crate::Result<Vec<NonNaNFinite<f32>>> {
            self.0
                .create_sing_frame_volume(score, frame_audio_query, style_id)
                .block_on()
        }

        /// 歌唱音声合成を行う。
        ///
        /// 詳細はユーザーガイド[歌唱音声合成]を参照。
        ///
        /// # Example
        ///
        /// ```
        /// # fn main() -> anyhow::Result<()> {
        /// # use pollster::FutureExt as _;
        /// # use voicevox_core::__internal::doctest_fixtures::IntoBlocking as _;
        /// #
        /// # let synthesizer =
        /// #     voicevox_core::__internal::doctest_fixtures::synthesizer_with_sample_voice_model(
        /// #         test_util::SAMPLE_VOICE_MODEL_FILE_PATH,
        /// #         test_util::ONNXRUNTIME_DYLIB_PATH,
        /// #         test_util::OPEN_JTALK_DIC_DIR,
        /// #     )
        /// #     .block_on()?
        /// #     .into_blocking();
        /// #
        /// use voicevox_core::StyleId;
        ///
        /// # const SINGING_TEACHER: StyleId = StyleId(6000);
        /// const SINGER: StyleId = StyleId(3000);
        ///
        /// # let score = &serde_json::from_str::<voicevox_core::Score>(
        /// #     r#"
        /// # {
        /// #   "notes": [
        /// #     { "key": null, "frame_length": 15, "lyric": "" },
        /// #     { "key": 60, "frame_length": 45, "lyric": "ド" },
        /// #     { "key": 62, "frame_length": 45, "lyric": "レ" },
        /// #     { "key": 64, "frame_length": 45, "lyric": "ミ" },
        /// #     { "key": null, "frame_length": 15, "lyric": "" }
        /// #   ]
        /// # }
        /// #     "#,
        /// # )
        /// # .unwrap();
        /// #
        /// # let frame_audio_query = &synthesizer.create_sing_frame_audio_query(score, SINGING_TEACHER)?;
        /// #
        /// let wav = synthesizer
        ///     .frame_synthesis(&frame_audio_query, SINGER)
        ///     .perform()?;
        /// #
        /// # Ok(())
        /// # }
        /// ```
        ///
        /// [歌唱音声合成]: https://github.com/VOICEVOX/voicevox_core/blob/main/docs/guide/user/song.md
        #[cfg_attr(doc, doc(alias = "voicevox_synthesizer_frame_synthesis"))]
        pub fn frame_synthesis<'a>(
            &'a self,
            frame_audio_query: &'a FrameAudioQuery,
            style_id: StyleId,
        ) -> FrameSynthesis<'a> {
            FrameSynthesis {
                synthesizer: self.0.without_text_analyzer(),
                frame_audio_query,
                style_id,
            }
        }
    }

    assert_send_sync!(for<T: ..> self::Synthesizer<T>);

    /// 音声合成を都度行うことで、WAVデータを分割で返す[`Iterator`]。
    ///
    /// [`Synthesizer::streaming_synthesis`]により作られる。
    ///
    /// # Errors
    ///
    /// - 利用中の音声モデルが[アンロード]されていた場合[`ErrorKind::StyleNotFound`]を表すエラーを返す。
    /// - 推論に失敗した、または推論結果が異常だった場合[`ErrorKind::RunModel`]を表すエラーを返す。
    ///
    /// [アンロード]: self::Synthesizer::unload_voice_model
    /// [`ErrorKind::StyleNotFound`]: crate::ErrorKind::StyleNotFound
    /// [`ErrorKind::RunModel`]: crate::ErrorKind::RunModel
    #[derive(Debug)]
    pub struct SynthesisStream<'a>(SynthesisStreamInner<'a, SingleTasked>);

    impl Iterator for SynthesisStream<'_> {
        type Item = crate::Result<Vec<u8>>;

        fn size_hint(&self) -> (usize, Option<usize>) {
            self.0.size_hint()
        }

        fn next(&mut self) -> Option<Self::Item> {
            self.0.next().block_on()
        }
    }

    impl FusedIterator for SynthesisStream<'_> {}

    impl PeekIfEmpty for SynthesisStream<'_> {
        fn is_empty(&self) -> bool {
            self.0.is_empty()
        }
    }

    assert_send_sync!(SynthesisStream<'_>);

    /// 方式B: 単位ごとにスペクトログラムを作りながら、WAVデータを分割で返す[`Iterator`]。
    ///
    /// [`Synthesizer::unit_streaming_synthesis`]により作られる。返すものとエラーは[`SynthesisStream`]と同じ。
    #[derive(Debug)]
    pub struct UnitSynthesisStream<'a>(UnitSynthesisStreamInner<'a, SingleTasked>);

    impl Iterator for UnitSynthesisStream<'_> {
        type Item = crate::Result<Vec<u8>>;

        fn size_hint(&self) -> (usize, Option<usize>) {
            self.0.size_hint()
        }

        fn next(&mut self) -> Option<Self::Item> {
            self.0.next().block_on()
        }
    }

    impl FusedIterator for UnitSynthesisStream<'_> {}

    impl PeekIfEmpty for UnitSynthesisStream<'_> {
        fn is_empty(&self) -> bool {
            self.0.is_empty()
        }
    }

    assert_send_sync!(UnitSynthesisStream<'_>);

    impl<T: crate::blocking::TextAnalyzer> self::Synthesizer<T> {
        /// 日本語のテキストからAccentPhrase (アクセント句)の配列を生成する。
        ///
        /// [`TextAnalyzer::analyze`]と[`replace_mora_data`]が一体になったショートハンド。詳細は[音声の調整]の節。
        ///
        /// # Example
        ///
        /// ```
        /// # fn main() -> anyhow::Result<()> {
        /// # use pollster::FutureExt as _;
        /// # use voicevox_core::__internal::doctest_fixtures::IntoBlocking as _;
        /// #
        /// # let synthesizer =
        /// #     voicevox_core::__internal::doctest_fixtures::synthesizer_with_sample_voice_model(
        /// #         test_util::SAMPLE_VOICE_MODEL_FILE_PATH,
        /// #         test_util::ONNXRUNTIME_DYLIB_PATH,
        /// #         test_util::OPEN_JTALK_DIC_DIR,
        /// #     )
        /// #     .block_on()?
        /// #     .into_blocking();
        /// #
        /// use voicevox_core::StyleId;
        ///
        /// let accent_phrases = synthesizer.create_accent_phrases("こんにちは", StyleId::new(302))?;
        /// #
        /// # Ok(())
        /// # }
        /// ```
        ///
        /// [`TextAnalyzer::analyze`]: crate::blocking::TextAnalyzer::analyze
        /// [`replace_mora_data`]: Self::replace_mora_data
        /// [音声の調整]: ../index.html#音声の調整
        #[cfg_attr(doc, doc(alias = "voicevox_synthesizer_create_accent_phrases"))]
        pub fn create_accent_phrases(
            &self,
            text: &str,
            style_id: StyleId,
        ) -> crate::Result<Vec<AccentPhrase>> {
            self.0.create_accent_phrases(text, style_id).block_on()
        }

        /// 日本語のテキストから[AudioQuery]を生成する。
        ///
        /// [`create_accent_phrases`]と[`AudioQuery::from_accent_phrases`]が一体になったショートハンド。詳細は[音声の調整]の節。
        ///
        /// # Examples
        ///
        /// ```
        /// # fn main() -> anyhow::Result<()> {
        /// # use pollster::FutureExt as _;
        /// # use voicevox_core::__internal::doctest_fixtures::IntoBlocking as _;
        /// #
        /// # let synthesizer =
        /// #     voicevox_core::__internal::doctest_fixtures::synthesizer_with_sample_voice_model(
        /// #         test_util::SAMPLE_VOICE_MODEL_FILE_PATH,
        /// #         test_util::ONNXRUNTIME_DYLIB_PATH,
        /// #         test_util::OPEN_JTALK_DIC_DIR,
        /// #     )
        /// #     .block_on()?
        /// #     .into_blocking();
        /// #
        /// use voicevox_core::StyleId;
        ///
        /// let audio_query = synthesizer.create_audio_query("こんにちは", StyleId::new(302))?;
        /// #
        /// # Ok(())
        /// # }
        /// ```
        ///
        /// [AudioQuery]: crate::AudioQuery
        /// [`create_accent_phrases`]: Self::create_accent_phrases
        /// [音声の調整]: ../index.html#音声の調整
        #[cfg_attr(doc, doc(alias = "voicevox_synthesizer_create_audio_query"))]
        pub fn create_audio_query(
            &self,
            text: &str,
            style_id: StyleId,
        ) -> crate::Result<AudioQuery> {
            self.0.create_audio_query(text, style_id).block_on()
        }

        /// 日本語のテキストから音声合成を行う。
        ///
        /// [`create_audio_query`]と[`synthesis`]が一体になったショートハンド。詳細は[音声の調整]の節。
        ///
        /// [`create_audio_query`]: Self::create_audio_query
        /// [`synthesis`]: Self::synthesis
        /// [音声の調整]: ../index.html#音声の調整
        #[cfg_attr(doc, doc(alias = "voicevox_synthesizer_tts"))]
        pub fn tts<'a>(&'a self, text: &'a str, style_id: StyleId) -> Tts<'a, T> {
            Tts {
                synthesizer: &self.0,
                text,
                style_id,
                options: TtsOptions::default(),
            }
        }

        /// 起動直後の空打ち。短い文（「あ。」）で、解析からストリーミング合成の最初の区間までを1回通し、結果は捨てる。
        ///
        /// 読み込んだ直後の最初の依頼だけが遅い（辞書ファイルとモデルをOSが初めて読む待ち）のを、
        /// 最初の依頼の前に済ませておくためのもの。この呼び出し自体に数百ミリ秒かかり、その間に来た依頼は待たされる。
        ///
        /// # Errors
        ///
        /// [`create_audio_query`]・[`streaming_synthesis`]と同じ。
        ///
        /// [`create_audio_query`]: Self::create_audio_query
        /// [`streaming_synthesis`]: Self::streaming_synthesis
        pub fn warm_up(&self, style_id: StyleId) -> crate::Result<()> {
            let audio_query = self.create_audio_query(super::WARM_UP_TEXT, style_id)?;
            let mut stream = self
                .streaming_synthesis(&audio_query, style_id)
                .first_segment_length(super::WARM_UP_FIRST_SEGMENT_LENGTH)
                .perform()?;
            // ヘッダーと最初のPCMの区間
            for chunk in stream.by_ref().take(2) {
                chunk?;
            }
            Ok(())
        }
    }

    impl<T: Debug> Debug for self::Synthesizer<T> {
        fn fmt(&self, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
            let fmt = fmt.debug_struct("Synthesizer");
            self.0.fill_debug_struct_body(fmt)
        }
    }

    #[ext(PerformInference)]
    impl self::Synthesizer<()> {
        pub fn predict_duration(
            &self,
            phoneme_vector: &[i64],
            style_id: StyleId,
        ) -> crate::Result<Vec<f32>> {
            // TODO: typed_floatsにissueかPRを出しに行き、スライス変換かbytemuck対応を入れてもらう
            self.0
                .predict_duration(phoneme_vector, style_id)
                .block_on()
                .map(|o| o.into_iter().map(Into::into).collect())
        }

        pub fn predict_intonation(
            &self,
            length: usize,
            vowel_phoneme_vector: &[i64],
            consonant_phoneme_vector: &[i64],
            start_accent_vector: &[i64],
            end_accent_vector: &[i64],
            start_accent_phrase_vector: &[i64],
            end_accent_phrase_vector: &[i64],
            style_id: StyleId,
        ) -> crate::Result<Vec<f32>> {
            // TODO: typed_floatsにissueかPRを出しに行き、スライス変換かbytemuck対応を入れてもらう
            self.0
                .predict_intonation(
                    length,
                    vowel_phoneme_vector,
                    consonant_phoneme_vector,
                    start_accent_vector,
                    end_accent_vector,
                    start_accent_phrase_vector,
                    end_accent_phrase_vector,
                    style_id,
                )
                .block_on()
                .map(|o| o.into_iter().map(Into::into).collect())
        }

        pub fn generate_full_intermediate(
            &self,
            length: usize,
            phoneme_size: usize,
            f0: &[f32],
            phoneme_vector: &[f32],
            style_id: StyleId,
        ) -> crate::Result<Box<[[f32; AUDIO_FEATURE_BINS]]>> {
            self.0
                .generate_full_intermediate(length, phoneme_size, f0, phoneme_vector, style_id)
                .block_on()
        }

        pub fn render_audio_segment(
            &self,
            spec: ndarray::Array2<f32>,
            style_id: StyleId,
        ) -> crate::Result<ndarray::Array1<f32>> {
            self.0.render_audio_segment(spec, style_id).block_on()
        }

        pub fn decode(
            &self,
            length: usize,
            phoneme_size: usize,
            f0: &[f32],
            phoneme_vector: &[f32],
            style_id: StyleId,
        ) -> crate::Result<Vec<f32>> {
            self.0
                .decode(length, phoneme_size, f0, phoneme_vector, style_id, ())
                .block_on()
        }

        pub fn predict_sing_consonant_length(
            &self,
            consonant: ndarray::Array1<i64>,
            vowel: ndarray::Array1<i64>,
            note_duration: ndarray::Array1<i64>,
            style_id: StyleId,
        ) -> crate::Result<ndarray::Array1<i64>> {
            self.0
                .status
                .predict_sing_consonant_length::<SingleTasked>(
                    consonant,
                    vowel,
                    note_duration,
                    style_id,
                )
                .block_on()
        }

        pub fn predict_sing_f0(
            &self,
            phoneme: ndarray::Array1<i64>,
            note: ndarray::Array1<i64>,
            style_id: StyleId,
        ) -> crate::Result<ndarray::Array1<f32>> {
            self.0
                .status
                .predict_sing_f0::<SingleTasked>(phoneme, note, style_id)
                .block_on()
        }

        pub fn predict_sing_volume(
            &self,
            phoneme: ndarray::Array1<i64>,
            note: ndarray::Array1<i64>,
            f0: ndarray::Array1<f32>,
            style_id: StyleId,
        ) -> crate::Result<ndarray::Array1<f32>> {
            self.0
                .status
                .predict_sing_volume::<SingleTasked>(phoneme, note, f0, style_id)
                .block_on()
        }

        pub fn sf_decode(
            &self,
            phoneme: ndarray::Array1<i64>,
            f0: ndarray::Array1<f32>,
            volume: ndarray::Array1<f32>,
            style_id: StyleId,
        ) -> crate::Result<ndarray::Array1<f32>> {
            self.0
                .status
                .sf_decode::<SingleTasked>(phoneme, f0, volume, style_id, ())
                .block_on()
        }
    }

    #[must_use]
    #[derive(Debug)]
    pub struct Builder<T> {
        onnxruntime: &'static crate::blocking::Onnxruntime,
        text_analyzer: T,
        options: InitializeOptions,
    }

    impl<T> Builder<T> {
        /// テキスト解析器。
        pub fn text_analyzer<T2>(self, text_analyzer: T2) -> Builder<T2> {
            Builder {
                text_analyzer,
                onnxruntime: self.onnxruntime,
                options: self.options,
            }
        }

        pub fn acceleration_mode(mut self, acceleration_mode: AccelerationMode) -> Self {
            self.options.acceleration_mode = acceleration_mode;
            self
        }

        /// CPU利用数を指定。0を指定すると環境に合わせたCPUが利用される。
        pub fn cpu_num_threads(mut self, cpu_num_threads: u16) -> Self {
            self.options.cpu_num_threads = cpu_num_threads;
            self
        }

        /// [`Synthesizer`]をコンストラクトする。
        pub fn build(self) -> crate::Result<Synthesizer<T>> {
            Inner::new(
                self.onnxruntime,
                AssumeSingleTasked(self.text_analyzer),
                &self.options,
            )
            .map(Synthesizer)
        }
    }

    #[must_use = "this is a builder. it does nothing until `perform`ed"]
    #[derive(Debug)]
    pub struct LoadVoiceModel<'a> {
        synthesizer: InnerRefWithoutTextAnalyzer<'a, SingleTasked>,
        model: &'a crate::blocking::VoiceModelFile,
        options: LoadVoiceModelOptions,
    }

    impl LoadVoiceModel<'_> {
        /// 同じ`id`の[`VoiceModelFile`]が既に読み込まれていたときのふるまい。
        ///
        /// [`VoiceModelFile`]: crate::blocking::VoiceModelFile
        pub fn on_existing(mut self, on_existing: OnExistingVoiceModelId) -> Self {
            self.options.on_existing = on_existing;
            self
        }

        /// どの推論ドメインのモデルを読み込むか。デフォルトはすべて。
        ///
        /// 詳しくは[`LoadDomains`](crate::LoadDomains)を参照。
        pub fn domains(mut self, domains: crate::LoadDomains) -> Self {
            self.options.domains = domains;
            self
        }

        /// 実行する。
        pub fn perform(self) -> crate::Result<()> {
            self.synthesizer
                .load_voice_model(self.model.inner(), self.options)
                .block_on()
        }
    }

    #[must_use = "this is a builder. it does nothing until `perform`ed"]
    #[derive(Debug)]
    pub struct CreateAudioFeature<'a> {
        synthesizer: InnerRefWithoutTextAnalyzer<'a, SingleTasked>,
        audio_query: &'a AudioQuery,
        style_id: StyleId,
        options: SynthesisOptions<SingleTasked>,
    }

    impl CreateAudioFeature<'_> {
        pub fn enable_interrogative_upspeak(mut self, enable_interrogative_upspeak: bool) -> Self {
            self.options.enable_interrogative_upspeak = enable_interrogative_upspeak;
            self
        }

        /// 実行する。
        pub fn perform(self) -> crate::Result<AudioFeature> {
            self.synthesizer
                .create_audio_feature(self.audio_query, self.style_id, &self.options)
                .block_on()
        }
    }

    #[must_use = "this is a builder. it does nothing until `perform`ed"]
    #[derive(Debug)]
    pub struct Synthesis<'a> {
        synthesizer: InnerRefWithoutTextAnalyzer<'a, SingleTasked>,
        audio_query: &'a AudioQuery,
        style_id: StyleId,
        options: SynthesisOptions<SingleTasked>,
    }

    impl Synthesis<'_> {
        pub fn enable_interrogative_upspeak(mut self, enable_interrogative_upspeak: bool) -> Self {
            self.options.enable_interrogative_upspeak = enable_interrogative_upspeak;
            self
        }

        /// 実行する。
        pub fn perform(self) -> crate::Result<Vec<u8>> {
            self.synthesizer
                .synthesis(self.audio_query, self.style_id, &self.options)
                .block_on()
        }
    }

    #[must_use = "this is a builder. it does nothing until `perform`ed"]
    #[derive(Debug)]
    pub struct StreamingSynthesis<'synthesizer, 'audio_query> {
        synthesizer: InnerRefWithoutTextAnalyzer<'synthesizer, SingleTasked>,
        audio_query: &'audio_query AudioQuery,
        style_id: StyleId,
        options: StreamingSynthesisOptions<SingleTasked>,
    }

    impl<'synthesizer> StreamingSynthesis<'synthesizer, '_> {
        /// 疑問文の調整を有効にするかどうか。
        ///
        /// 具体的には、[`AccentPhrase::is_interrogative`]を考慮するかどうか。
        ///
        /// この値を`false`にすることにより[総フレーム数]が<code>[start_offset] * [FRAME_RATE]</code>を下回る場合、[実行]時にパニックする。
        ///
        /// [総フレーム数]: AudioQuery::frame_length
        /// [start_offset]: Self::start_offset
        /// [FRAME_RATE]: crate::FRAME_RATE
        /// [実行]: Self::perform
        pub fn enable_interrogative_upspeak(mut self, enable_interrogative_upspeak: bool) -> Self {
            self.options.synthesis.enable_interrogative_upspeak = enable_interrogative_upspeak;
            self
        }

        /// 音声の開始位置。単位は秒。
        ///
        /// <code>[start_offset] * [FRAME_RATE]</code>が`0.0`以上[総フレーム数]以下でなければ[実行]時にパニックする。総フレーム数は[`enable_interrogative_upspeak`]により変わることに注意。
        ///
        /// [start_offset]: Self::start_offset
        /// [FRAME_RATE]: crate::FRAME_RATE
        /// [総フレーム数]: AudioQuery::frame_length
        /// [実行]: Self::perform
        /// [`enable_interrogative_upspeak`]: Self::enable_interrogative_upspeak
        pub fn start_offset(mut self, start_offset: f64) -> Self {
            self.options.segmentation.start_offset_in_secs = start_offset;
            self
        }

        /// 一度に合成する音声の長さ。単位は秒。
        ///
        /// <code>[segment_length] * [FRAME_RATE]</code>が`0.5`を超えていなければ[実行]時にパニックする。
        ///
        /// [FRAME_RATE]: crate::FRAME_RATE
        /// [segment_length]: Self::segment_length
        /// [実行]: Self::perform
        pub fn segment_length(mut self, segment_length: f64) -> Self {
            self.options.segmentation.segment_length_in_secs = segment_length;
            self
        }

        /// 最初の区間だけの長さ。単位は秒。指定しなければ[segment_length]と同じ。
        ///
        /// <code>first_segment_length * [FRAME_RATE]</code>が`0.5`を超えていなければ[実行]時にパニックする。
        ///
        /// [FRAME_RATE]: crate::FRAME_RATE
        /// [segment_length]: Self::segment_length
        /// [実行]: Self::perform
        pub fn first_segment_length(mut self, first_segment_length: f64) -> Self {
            self.options.segmentation.first_segment_length_in_secs = Some(first_segment_length);
            self
        }

        /// 区間をだんだん大きくする。単位は秒（上限）。
        ///
        /// 区間の長さは「[first_segment_length] → [first_segment_length] → [segment_length] → その2倍 → …」となり、
        /// `max_segment_length`で頭打ちになる。2番目の区間の音が出るまでの余裕が増え、途切れにくくなる。
        /// 指定しなければ従来どおり2番目以降は[segment_length]で一定。
        ///
        /// `max_segment_length`が[segment_length]より短ければ[実行]時にパニックする。
        ///
        /// [first_segment_length]: Self::first_segment_length
        /// [segment_length]: Self::segment_length
        /// [実行]: Self::perform
        pub fn growing_segments(mut self, max_segment_length: f64) -> Self {
            self.options.segmentation.max_segment_length_in_secs = Some(max_segment_length);
            self
        }

        /// 実行する。
        ///
        /// 詳細は[`Synthesizer::streaming_synthesis`]を参照。
        ///
        /// # Panics
        ///
        /// - <code>[start_offset] * [FRAME_RATE]</code>が`0.0`以上[総フレーム数]以下でなければパニックする。
        /// - <code>[segment_length] * [FRAME_RATE]</code>が`0.5`を超えていなければパニックする。
        ///
        /// 総フレーム数は[`enable_interrogative_upspeak`]により変わることに注意。
        ///
        /// [start_offset]: Self::start_offset
        /// [FRAME_RATE]: crate::FRAME_RATE
        /// [総フレーム数]: AudioQuery::frame_length
        /// [segment_length]: Self::segment_length
        /// [`enable_interrogative_upspeak`]: Self::enable_interrogative_upspeak
        pub fn perform(self) -> crate::Result<SynthesisStream<'synthesizer>> {
            SynthesisStreamInner::new(
                self.synthesizer,
                self.audio_query,
                self.style_id,
                self.options,
            )
            .block_on()
            .map(SynthesisStream)
        }
    }

    /// 方式B（単位ごとのストリーミング合成）のビルダー。
    ///
    /// [`Synthesizer::unit_streaming_synthesis`]により作られる。
    #[must_use = "this is a builder. it does nothing until `perform`ed"]
    #[derive(Debug)]
    pub struct UnitStreamingSynthesis<'synthesizer, 'audio_query> {
        synthesizer: InnerRefWithoutTextAnalyzer<'synthesizer, SingleTasked>,
        audio_query: &'audio_query AudioQuery,
        style_id: StyleId,
        options: UnitStreamingSynthesisOptions<SingleTasked>,
    }

    impl<'synthesizer> UnitStreamingSynthesis<'synthesizer, '_> {
        /// 疑問文の調整を有効にするかどうか。[`StreamingSynthesis::enable_interrogative_upspeak`]と同じ。
        pub fn enable_interrogative_upspeak(mut self, enable_interrogative_upspeak: bool) -> Self {
            self.options.synthesis.enable_interrogative_upspeak = enable_interrogative_upspeak;
            self
        }

        /// 音声の開始位置。単位は秒。[`StreamingSynthesis::start_offset`]と同じ。
        pub fn start_offset(mut self, start_offset: f64) -> Self {
            self.options.segmentation.start_offset_in_secs = start_offset;
            self
        }

        /// 一度に合成する音声の長さ（3番目の区間）。単位は秒。既定は`0.3`。
        pub fn segment_length(mut self, segment_length: f64) -> Self {
            self.options.segmentation.segment_length_in_secs = segment_length;
            self
        }

        /// 2 番目の区間の長さ（秒）。2 番目だけ短くして初回再生中の余裕を確保する。
        pub fn second_segment_length(mut self, secs: f64) -> Self {
            let frames = (secs * crate::FRAME_RATE).round_ties_even() as usize;
            self.options.plan.second_segment_frames = (frames > 0).then_some(frames);
            self
        }

        /// P8: 3 番目の区間の長さ（秒）。0 以下で既定（`segment_length`）に戻す。
        pub fn third_segment_length(mut self, secs: f64) -> Self {
            let frames = (secs * crate::FRAME_RATE).round_ties_even() as usize;
            self.options.plan.third_segment_frames = (secs > 0.0 && frames > 0).then_some(frames);
            self
        }

        /// P8: 2 番目の区間だけに適用する左右マージン（フレーム数）。0 で無効。
        pub fn second_margin_frames(mut self, margin_frames: usize) -> Self {
            self.options.plan.second_margin_frames = (margin_frames > 0).then_some(margin_frames);
            self
        }

        /// P8: 初回デコード前に読み飛ばす有音オンセット前フレーム数。0 で無効。
        pub fn first_onset_skip_frames(mut self, frames: usize) -> Self {
            self.options.plan.first_onset_skip_frames = (frames > 0).then_some(OnsetSkip::Fixed(frames));
            self
        }

        /// P8: 初回デコード前のオンセット読み飛ばしを音素列から自動推定する。
        pub fn first_onset_skip_auto(mut self) -> Self {
            self.options.plan.first_onset_skip_frames = Some(OnsetSkip::Auto);
            self
        }

        /// P8: 先頭単位の gfi を局所化するときの右文脈フレーム数。0 で無効。
        pub fn first_spec_right_context_frames(mut self, frames: usize) -> Self {
            self.options.plan.first_spec_right_context_frames = (frames > 0).then_some(frames);
            self
        }

        /// P8: 先頭単位の gfi 局所化で初回区間の必要フレームに足す先読みフレーム数。
        pub fn first_spec_lookahead_frames(mut self, frames: usize) -> Self {
            self.options.plan.first_spec_lookahead_frames = frames;
            self
        }

        /// 最初の区間の長さ。単位は秒。既定は`0.15`。
        pub fn first_segment_length(mut self, first_segment_length: f64) -> Self {
            self.options.segmentation.first_segment_length_in_secs = Some(first_segment_length);
            self
        }

        /// 区間をだんだん大きくするときの上限。単位は秒。既定は`1.2`。
        ///
        /// [`StreamingSynthesis::growing_segments`]と同じ。
        pub fn growing_segments(mut self, max_segment_length: f64) -> Self {
            self.options.segmentation.max_segment_length_in_secs = Some(max_segment_length);
            self
        }

        /// 区間を大きくしていかない（2番目以降は[`segment_length`](Self::segment_length)で一定）。
        pub fn constant_segments(mut self) -> Self {
            self.options.segmentation.max_segment_length_in_secs = None;
            self
        }

        /// 単位のスペクトログラムを作るときに前に付ける文脈のフレーム数。
        pub fn left_context_frames(mut self, frames: usize) -> Self {
            self.options.plan.left_context_frames = frames;
            self
        }

        /// 単位のスペクトログラムを作るときに後ろに付ける文脈のフレーム数。
        pub fn right_context_frames(mut self, frames: usize) -> Self {
            self.options.plan.right_context_frames = frames;
            self
        }

        /// 単位のスペクトログラムを作るときに前後に付ける文脈のフレーム数（左右同値）。
        pub fn context_frames(mut self, context_frames: usize) -> Self {
            self.options.plan.left_context_frames = context_frames;
            self.options.plan.right_context_frames = context_frames;
            self
        }

        /// 単位境界で前後の単位のスペクトログラムを重ねて混ぜる幅（フレーム数）。`0`なら混ぜない。
        pub fn blend_frames(mut self, blend_frames: usize) -> Self {
            self.options.plan.blend_frames = blend_frames;
            self
        }

        /// 単位境界のブレンドの重みを対称シグモイド（`1 - sigma`, `sigma`）にする。
        pub fn blend_sigmoid(mut self) -> Self {
            self.options.plan.blend_curve = super::BlendCurve::Sigmoid;
            self
        }

        /// 単位境界のブレンドの重みを線形補間にする。
        pub fn blend_linear(mut self) -> Self {
            self.options.plan.blend_curve = super::BlendCurve::Linear;
            self
        }

        /// 単位の大きさ（モーラ数）。既定は最初`8`、以降`16`。区切りはアクセント句の境目にしか置かない。
        pub fn unit_moras(mut self, first: usize, rest: usize) -> Self {
            self.options.plan.first_unit_moras = first;
            self.options.plan.unit_moras = rest;
            self
        }

        /// ボコーダ（decode）の前後に確保するマージンのフレーム数。既定は`14`（`1..=14`）。
        pub fn margin_frames(mut self, margin_frames: usize) -> Self {
            self.options.plan.margin_frames = margin_frames;
            self
        }

        /// 初回区間の先頭（左）だけに適用するマージンのフレーム数。既定は`margin_frames`と同じ（`0..=14`）。
        pub fn first_left_margin_frames(mut self, margin_frames: usize) -> Self {
            self.options.plan.first_left_margin_frames = Some(margin_frames);
            self
        }

        /// 初回区間の末尾（右）だけに適用するマージンのフレーム数。既定は`margin_frames`と同じ（`0..=14`）。
        pub fn first_right_margin_frames(mut self, margin_frames: usize) -> Self {
            self.options.plan.first_right_margin_frames = Some(margin_frames);
            self
        }

        /// 初回区間の先頭で、デコードせずに PCM ゼロを出力するフレーム数。
        /// 既定は先頭無音フレームの自動検出（`0`で無効）。
        pub fn first_skip_frames(mut self, skip_frames: usize) -> Self {
            self.options.plan.first_skip_frames = Some(skip_frames);
            self
        }

        /// 先頭無音を独立した PCM ゼロのチャンクとして最初に出力するか。既定は `false`。
        pub fn separate_first_silence(mut self, separate: bool) -> Self {
            self.options.plan.separate_first_silence = separate;
            self
        }

        /// 先頭無音フレームを出力から削り、有音オンセットから始めるか（P5 既定: `true`）。
        pub fn cut_leading_silence(mut self, cut: bool) -> Self {
            self.options.plan.cut_leading_silence = cut;
            self
        }

        /// 先頭無音のうち出力に残すフレーム数（`cut_leading_silence`有効時のみ）。
        /// `trim_to_audible`有効時は最初の有音サンプルの手前に残すフレーム数。
        pub fn retain_leading_silence_frames(mut self, frames: usize) -> Self {
            self.options.plan.retain_leading_silence_frames = frames;
            self
        }

        /// 最初の有音サンプル（`audible_threshold_lsb`以上）までの微小音も出力から削るか（P5 既定: `true`）。
        pub fn trim_to_audible(mut self, trim: bool) -> Self {
            self.options.plan.trim_to_audible = trim;
            self
        }

        /// 有音オンセット判定の |sample| 閾値（LSB）。既定は `200`（約 -44 dBFS）。
        pub fn audible_threshold_lsb(mut self, threshold: i32) -> Self {
            self.options.plan.audible_threshold_lsb = threshold;
            self
        }

        /// 初回有音チャンクの先頭に掛けるフェードインの時間（ミリ秒）。`0`で無効。
        pub fn fade_in_ms(mut self, ms: f64) -> Self {
            self.options.plan.fade_in_samples = if ms > 0.0 {
                (ms * 24.0).round() as usize
            } else {
                0
            };
            self
        }

        /// P9: オンセット・レベル補正（初回チャンクから求めた発話一貫ゲイン＋ソフトリミッタ）を
        /// 有効/無効にする。既定は環境変数（`VV_TTFA_P9` / `VV_TTFA_POLISH_LEVEL`）に従う。
        pub fn polish_level(mut self, enabled: bool) -> Self {
            self.options.plan.level_polish.enabled = enabled;
            self
        }

        /// P9: レベル補正の目標アクティブ RMS（i16 LSB 基準）。
        pub fn polish_level_target_rms_lsb(mut self, rms_lsb: f32) -> Self {
            self.options.plan.level_polish.target_rms_lsb = rms_lsb;
            self
        }

        /// P9: レベル補正ゲインの下限・上限（リニア倍率）。
        pub fn polish_level_gain_bounds(mut self, min_gain: f32, max_gain: f32) -> Self {
            self.options.plan.level_polish.min_gain = min_gain;
            self.options.plan.level_polish.max_gain = max_gain;
            self
        }

        /// P9: ソフトリミッタの天井（i16 LSB）。0 以下で無効。
        pub fn polish_level_soft_limit_lsb(mut self, limit_lsb: f32) -> Self {
            self.options.plan.level_polish.soft_limit_lsb = limit_lsb;
            self
        }

        /// P9: 初回有音チャンクのオンセット直後からゲインを目標へ寄せるランプ長（ms）。
        pub fn polish_onset_ramp_ms(mut self, ms: f64) -> Self {
            self.options.plan.level_polish.onset_ramp_ms = ms.clamp(0.0, 50.0) as f32;
            self
        }

        /// P9: 破裂音/母音でサブ閾値の先頭フェードを微調整するか。
        pub fn polish_adaptive_onset_fade(mut self, enabled: bool) -> Self {
            self.options.plan.level_polish.adaptive_onset_fade = enabled;
            self
        }

        /// 実行する。重い推論は、最初の区間が求められたときに始まる。
        ///
        /// # Panics
        ///
        /// [`StreamingSynthesis::perform`]と同じ。
        pub fn perform(self) -> crate::Result<UnitSynthesisStream<'synthesizer>> {
            UnitSynthesisStreamInner::new(
                self.synthesizer,
                self.audio_query,
                self.style_id,
                self.options,
            )
            .map(UnitSynthesisStream)
        }
    }

    #[must_use = "this is a builder. it does nothing until `perform`ed"]
    #[derive(Debug)]
    pub struct TtsFromKana<'a> {
        synthesizer: InnerRefWithoutTextAnalyzer<'a, SingleTasked>,
        kana: &'a str,
        style_id: StyleId,
        options: TtsOptions<SingleTasked>,
    }

    impl TtsFromKana<'_> {
        pub fn enable_interrogative_upspeak(mut self, enable_interrogative_upspeak: bool) -> Self {
            self.options.synthesis.enable_interrogative_upspeak = enable_interrogative_upspeak;
            self
        }

        /// 実行する。
        pub fn perform(self) -> crate::Result<Vec<u8>> {
            self.synthesizer
                .tts_from_kana(self.kana, self.style_id, &self.options)
                .block_on()
        }
    }

    #[must_use = "this is a builder. it does nothing until `perform`ed"]
    #[derive(Debug)]
    pub struct FrameSynthesis<'a> {
        synthesizer: InnerRefWithoutTextAnalyzer<'a, SingleTasked>,
        frame_audio_query: &'a FrameAudioQuery,
        style_id: StyleId,
    }

    impl FrameSynthesis<'_> {
        /// 実行する。
        pub fn perform(self) -> crate::Result<Vec<u8>> {
            self.synthesizer
                .frame_synthesis(self.frame_audio_query, self.style_id, &Default::default())
                .block_on()
        }
    }

    #[must_use = "this is a builder. it does nothing until `perform`ed"]
    #[derive(Debug)]
    pub struct Tts<'a, T> {
        synthesizer: &'a Inner<AssumeSingleTasked<T>, SingleTasked>,
        text: &'a str,
        style_id: StyleId,
        options: TtsOptions<SingleTasked>,
    }

    impl<T: crate::blocking::TextAnalyzer> Tts<'_, T> {
        pub fn enable_interrogative_upspeak(mut self, enable_interrogative_upspeak: bool) -> Self {
            self.options.synthesis.enable_interrogative_upspeak = enable_interrogative_upspeak;
            self
        }

        /// 実行する。
        pub fn perform(self) -> crate::Result<Vec<u8>> {
            self.synthesizer
                .tts(self.text, self.style_id, &self.options)
                .block_on()
        }
    }
}

pub(crate) mod nonblocking {
    use std::{
        fmt::{self, Debug},
        pin::Pin,
        task::{Context, Poll},
    };

    use easy_ext::ext;
    use futures_core::{FusedStream, Stream};
    use typed_floats::{NonNaNFinite, PositiveFinite};

    use crate::{
        __internal::interop::PeekIfEmpty, AccentPhrase, AudioFeatureSlice, AudioQuery,
        FrameAudioQuery, OnExistingVoiceModelId, Result, Score, StyleId, VoiceModelId,
        VoiceModelMeta, assert::assert_send_sync, asyncs::BlockingThreadPool,
    };

    use super::{
        AccelerationMode, AsInner as _, AssumeBlockable, AudioFeature, FrameSynthesisOptions,
        InitializeOptions, Inner, InnerRefWithoutTextAnalyzer, LoadVoiceModelOptions, OnsetSkip,
        StreamingSynthesisOptions, SynthesisOptions, SynthesisStreamInner, TtsOptions,
        UnitStreamingSynthesisOptions, UnitSynthesisStreamInner,
    };

    /// 音声シンセサイザ。
    ///
    /// # Performance
    ///
    /// [blocking]クレートにより動いている。詳しくは[`nonblocking`モジュールのドキュメント]を参照。
    ///
    /// [blocking]: https://docs.rs/crate/blocking
    /// [`nonblocking`モジュールのドキュメント]: crate::nonblocking
    pub struct Synthesizer<T>(pub(super) Inner<T, BlockingThreadPool>);

    impl self::Synthesizer<()> {
        /// `Synthesizer`のビルダーをコンストラクトする。
        ///
        /// # Example
        ///
        #[cfg_attr(feature = "load-onnxruntime", doc = "```")]
        #[cfg_attr(not(feature = "load-onnxruntime"), doc = "```compile_fail")]
        /// # #[pollster::main]
        /// # async fn main() -> anyhow::Result<()> {
        /// # use test_util::OPEN_JTALK_DIC_DIR;
        /// #
        /// # const ACCELERATION_MODE: AccelerationMode = AccelerationMode::Cpu;
        /// #
        /// use std::sync::Arc;
        ///
        /// use voicevox_core::{
        ///     nonblocking::{Onnxruntime, OpenJtalk, Synthesizer},
        ///     AccelerationMode,
        /// };
        ///
        /// # voicevox_core::blocking::Onnxruntime::load_once()
        /// #     .filename(test_util::ONNXRUNTIME_DYLIB_PATH)
        /// #     .perform()?;
        /// #
        /// let syntesizer = Synthesizer::builder(Onnxruntime::load_once().perform().await?)
        ///     .text_analyzer(OpenJtalk::new(OPEN_JTALK_DIC_DIR).await.unwrap())
        ///     .acceleration_mode(ACCELERATION_MODE)
        ///     .build()?;
        /// #
        /// # Ok(())
        /// # }
        /// ```
        pub fn builder(onnxruntime: &'static crate::nonblocking::Onnxruntime) -> Builder<()> {
            Builder {
                onnxruntime,
                text_analyzer: (),
                options: Default::default(),
            }
        }
    }

    impl<T: Send + Sync + 'static> self::Synthesizer<T> {
        pub fn onnxruntime(&self) -> &'static crate::nonblocking::Onnxruntime {
            crate::nonblocking::Onnxruntime::from_blocking(self.0.onnxruntime())
        }

        /// テキスト解析器。
        pub fn text_analyzer(&self) -> &T {
            self.0.text_analyzer()
        }

        /// ハードウェアアクセラレーションがGPUモードか判定する。
        pub fn is_gpu_mode(&self) -> bool {
            self.0.is_gpu_mode()
        }

        /// 音声モデルを読み込む。
        pub fn load_voice_model<'a>(
            &'a self,
            model: &'a crate::nonblocking::VoiceModelFile,
        ) -> LoadVoiceModel<'a> {
            LoadVoiceModel {
                synthesizer: self.0.without_text_analyzer(),
                model,
                options: Default::default(),
            }
        }

        /// 音声モデルの読み込みを解除する。
        pub fn unload_voice_model(&self, voice_model_id: VoiceModelId) -> Result<()> {
            self.0.unload_voice_model(voice_model_id)
        }

        /// 指定したIDの音声モデルが読み込まれているか判定する。
        pub fn is_loaded_voice_model(&self, voice_model_id: VoiceModelId) -> bool {
            self.0.is_loaded_voice_model(voice_model_id)
        }

        #[doc(hidden)]
        pub fn is_loaded_model_by_style_id(&self, style_id: StyleId) -> bool {
            self.0.is_loaded_model_by_style_id(style_id)
        }

        /// 今読み込んでいる音声モデルのメタ情報を返す。
        pub fn metas(&self) -> VoiceModelMeta {
            self.0.metas()
        }

        /// AudioQueryから音声合成用の中間表現を生成する。
        ///
        /// <div class="warning">
        ///   ストリーミング音声合成にはいくつか注意事項がある。ユーザーガイドの<a
        ///   href="https://github.com/VOICEVOX/voicevox_core/blob/main/docs/guide/user/usage.md#ストリーミング音声合成">ストリーミング音声合成</a>を参照。
        /// </div>
        pub fn create_audio_feature<'a>(
            &'a self,
            audio_query: &'a AudioQuery,
            style_id: StyleId,
        ) -> CreateAudioFeature<'a> {
            CreateAudioFeature {
                synthesizer: self.0.without_text_analyzer(),
                audio_query,
                style_id,
                options: Default::default(),
            }
        }

        /// 中間表現から16bit PCMで音声波形を生成する。
        pub async fn render(
            &self,
            audio: impl Into<AudioFeatureSlice<'_>>,
        ) -> crate::Result<Vec<u8>> {
            self.0.render(audio.into()).await
        }

        /// AudioQueryから音声合成を行う。
        ///
        /// # Caveats
        ///
        /// [`cancellable`]を有効化しない限り、非同期タスクとしてキャンセルしても終わるまで停止しない。
        ///
        /// [`cancellable`]: Synthesis::cancellable
        pub fn synthesis<'a>(
            &'a self,
            audio_query: &'a AudioQuery,
            style_id: StyleId,
        ) -> Synthesis<'a> {
            Synthesis {
                synthesizer: self.0.without_text_analyzer(),
                audio_query,
                style_id,
                options: Default::default(),
            }
        }

        /// [AudioQuery]からストリーミングで音声合成する。
        ///
        /// このメソッド自体の実行は一瞬で終わる。
        ///
        /// このメソッドが返す[`SynthesisStream`]は最初に必ず、WAVデータの先頭部分を示す44バイトのデータを返す。このときエラーが返されることはない。[Rustの`waveadapter`クレート]や[Pythonの`wave`]のようなツールを利用するなどすれば情報を読み取ることができる。音声をリアルタイムに再生するだけなら多くの場合この44バイトのデータは不要。
        ///
        /// ２番目以降の要素からが`s16le`形式の音声波形。要素が要求されていない間は音声合成が行われない。そのため例えば再生バッファへの書き込みがスレッドを長時間ブロックする場合に、滞りなく音声合成し続けるためにFIFOキューなどを利用しなければならないことがある。このような対処を１行で行えるAPIを[#1467]で議論中。
        ///
        /// <div class="warning">
        ///   ストリーミング音声合成には他にもいくつか注意事項がある。ユーザーガイドの<a
        ///   href="https://github.com/VOICEVOX/voicevox_core/blob/main/docs/guide/user/usage.md#ストリーミング音声合成">ストリーミング音声合成</a>を参照。
        /// </div>
        ///
        /// # Errors
        ///
        /// - `audio_query`が[不正]な場合[`ErrorKind::InvalidQuery`]を表すエラーを返す。
        /// - `style_id`に対応する[`StyleType::StreamingTalk`]のスタイルが見つからなかった場合[`ErrorKind::StyleNotFound`]を表すエラーを返す。
        /// - 推論に失敗した、または推論結果が異常だった場合[`ErrorKind::RunModel`]を表すエラーを返す。
        ///
        /// # Examples
        ///
        /// ```
        /// # #[pollster::main]
        /// # async fn main() -> anyhow::Result<()> {
        /// # use voicevox_core::nonblocking::Synthesizer;
        /// #
        /// # let synth =
        /// #     &voicevox_core::__internal::doctest_fixtures::synthesizer_with_sample_voice_model(
        /// #         test_util::SAMPLE_VOICE_MODEL_FILE_PATH,
        /// #         test_util::ONNXRUNTIME_DYLIB_PATH,
        /// #         test_util::OPEN_JTALK_DIC_DIR,
        /// #     )
        /// #     .await?;
        /// #
        /// use futures_util::{StreamExt as _, TryStreamExt as _};
        /// use voicevox_core::{AudioQuery, StyleId};
        ///
        /// # const STYLE_ID: StyleId = StyleId(302);
        /// # let query = &AudioQuery::from_accent_phrases(vec![]);
        /// #
        /// const _: StyleId = STYLE_ID;
        /// let _: &Synthesizer<_> = synth;
        /// let _: &AudioQuery = query;
        ///
        /// // ストリームの作成は一瞬。
        /// let mut stream = synth.streaming_synthesis(query, STYLE_ID).perform().await?;
        ///
        /// let _wav_header = &*stream
        ///     .next()
        ///     .await
        ///     .expect("`SynthesisStream` returns the pre-PCM part first")
        ///     .expect("getting the pre-PCM part is infallible");
        ///
        /// // 少しずつ音声合成。デフォルトでは28フレーム ≒ 0.3秒ずつ生成。
        /// while let Some(pcm) = stream.try_next().await? {
        ///     // …
        /// }
        /// #
        /// # Ok(())
        /// # }
        /// ```
        ///
        /// ```
        /// # #[pollster::main]
        /// # async fn main() -> anyhow::Result<()> {
        /// # use futures_util::TryStreamExt as _;
        /// # use voicevox_core::{AudioQuery, StyleId};
        /// #
        /// # let synth =
        /// #     &voicevox_core::__internal::doctest_fixtures::synthesizer_with_sample_voice_model(
        /// #         test_util::SAMPLE_VOICE_MODEL_FILE_PATH,
        /// #         test_util::ONNXRUNTIME_DYLIB_PATH,
        /// #         test_util::OPEN_JTALK_DIC_DIR,
        /// #     )
        /// #     .await?;
        /// #
        /// # const STYLE_ID: StyleId = StyleId(302);
        /// # let query = &AudioQuery::from_accent_phrases(vec![]);
        /// #
        /// use voicevox_core::FRAME_RATE;
        ///
        /// let frame_length = query.frame_length().calculate().0;
        ///
        /// if frame_length < 2 {
        ///     unimplemented!();
        /// }
        ///
        /// let [_wav_header, segment1, segment2] = synth
        ///     .streaming_synthesis(query, STYLE_ID)
        ///     .segment_length((frame_length as f64 + 0.5) / FRAME_RATE / 2.) // ２分割
        ///     .perform()
        ///     .await?
        ///     .try_collect::<Vec<_>>()
        ///     .await?
        ///     .try_into()
        ///     .expect("the PCM must be divided into two parts");
        /// #
        /// # Ok(())
        /// # }
        /// ```
        ///
        /// ```should_panic
        /// # #[pollster::main]
        /// # async fn main() -> anyhow::Result<()> {
        /// # use voicevox_core::{AudioFeature, AudioQuery, FRAME_RATE, StyleId};
        /// #
        /// # let synth =
        /// #     &voicevox_core::__internal::doctest_fixtures::synthesizer_with_sample_voice_model(
        /// #         test_util::SAMPLE_VOICE_MODEL_FILE_PATH,
        /// #         test_util::ONNXRUNTIME_DYLIB_PATH,
        /// #         test_util::OPEN_JTALK_DIC_DIR,
        /// #     )
        /// #     .await?;
        /// #
        /// # const STYLE_ID: StyleId = StyleId(302);
        /// # let query = &AudioQuery::from_accent_phrases(vec![]);
        /// #
        /// let _ = synth
        ///     .streaming_synthesis(query, STYLE_ID)
        ///     .segment_length(0.5 / FRAME_RATE) // 0.005333333333333333
        ///     .perform()
        ///     .await;
        /// #
        /// # Ok(())
        /// # }
        /// ```
        ///
        /// ```
        /// # #[pollster::main]
        /// # async fn main() -> anyhow::Result<()> {
        /// # use futures_util::StreamExt as _;
        /// # use voicevox_core::{AudioQuery, FRAME_RATE, StyleId};
        /// #
        /// # let synth =
        /// #     &voicevox_core::__internal::doctest_fixtures::synthesizer_with_sample_voice_model(
        /// #         test_util::SAMPLE_VOICE_MODEL_FILE_PATH,
        /// #         test_util::ONNXRUNTIME_DYLIB_PATH,
        /// #         test_util::OPEN_JTALK_DIC_DIR,
        /// #     )
        /// #     .await?;
        /// #
        /// # const STYLE_ID: StyleId = StyleId(302);
        /// # let query = &AudioQuery::from_accent_phrases(vec![]);
        /// #
        /// # let frame_length = query.frame_length().calculate().0;
        /// #
        /// # let mut stream = synth.streaming_synthesis(query, STYLE_ID).perform().await?;
        /// #
        /// # let _wav_header = &*stream
        /// #     .next()
        /// #     .await
        /// #     .expect("`SynthesisStream` returns the pre-PCM part first")
        /// #     .expect("getting the pre-PCM part is infallible");
        /// // WAVデータ先頭部分の中身を見る場合
        /// let wav_header = _wav_header;
        ///
        /// use std::{io::Cursor, mem};
        ///
        /// use waveadapter::WavParams;
        ///
        /// let WavParams { data_length, .. } =
        ///     waveadapter::header::read_wav_header(Cursor::new(wav_header))
        ///         .expect("the pre-PCM part has enough information for `waveadapter::WavParams`");
        ///
        /// if query.output_sampling_rate.get().get() == 24000 {
        ///     assert_eq!(
        ///         (frame_length
        ///             * (24000. / FRAME_RATE) as usize
        ///             * if query.output_stereo { 2 } else { 1 }
        ///             * mem::size_of::<i16>()) as u64,
        ///         data_length,
        ///     );
        /// }
        /// #
        /// # Ok(())
        /// # }
        /// ```
        ///
        /// [Rustの`waveadapter`クレート]: https://docs.rs/crate/waveadapter
        /// [Pythonの`wave`]: https://docs.python.org/3/library/wave.html
        /// [#1467]: https://github.com/VOICEVOX/voicevox_core/issues/1467
        /// [不正]: AudioQuery::validate
        /// [`ErrorKind::InvalidQuery`]: crate::ErrorKind::InvalidQuery
        /// [`StyleType::StreamingTalk`]: crate::StyleType::StreamingTalk
        /// [`ErrorKind::StyleNotFound`]: crate::ErrorKind::StyleNotFound
        /// [`ErrorKind::RunModel`]: crate::ErrorKind::RunModel
        pub fn streaming_synthesis<'synthesizer, 'audio_query>(
            &'synthesizer self,
            audio_query: &'audio_query AudioQuery,
            style_id: StyleId,
        ) -> StreamingSynthesis<'synthesizer, 'audio_query> {
            StreamingSynthesis {
                synthesizer: self.0.without_text_analyzer(),
                audio_query,
                style_id,
                options: Default::default(),
            }
        }

        /// 方式B: [AudioQuery]から、単位ごとにスペクトログラムを作りながら音声を分割で返す。
        ///
        /// 解析・音素長・音高は`audio_query`のものを 1 度だけ使う（作り直さない）。スペクトログラムは
        /// アクセント句の境目で区切った単位ごとに、前後に文脈のフレーム（既定`94`）を付けて作り、つなぐ。
        /// 句読点は区切りに使わない。返すものの形は[`Self::streaming_synthesis`]と同じ
        /// （最初にWAVヘッダー、続いてPCM）。
        ///
        /// 全文のスペクトログラムとは少しだけ値が変わる。長い文でもメモリが全文の長さで増えない。
        pub fn unit_streaming_synthesis<'synthesizer, 'audio_query>(
            &'synthesizer self,
            audio_query: &'audio_query AudioQuery,
            style_id: StyleId,
        ) -> UnitStreamingSynthesis<'synthesizer, 'audio_query> {
            UnitStreamingSynthesis {
                synthesizer: self.0.without_text_analyzer(),
                audio_query,
                style_id,
                options: Default::default(),
            }
        }

        /// AquesTalk風記法からAccentPhrase (アクセント句)の配列を生成する。
        ///
        /// # Example
        ///
        /// ```
        /// # #[pollster::main]
        /// # async fn main() -> anyhow::Result<()> {
        /// # let synthesizer =
        /// #     voicevox_core::__internal::doctest_fixtures::synthesizer_with_sample_voice_model(
        /// #         test_util::SAMPLE_VOICE_MODEL_FILE_PATH,
        /// #         test_util::ONNXRUNTIME_DYLIB_PATH,
        /// #         test_util::OPEN_JTALK_DIC_DIR,
        /// #     )
        /// #     .await?;
        /// #
        /// use voicevox_core::StyleId;
        ///
        /// let accent_phrases = synthesizer
        ///     .create_accent_phrases_from_kana("コンニチワ'", StyleId::new(302))
        ///     .await?;
        /// #
        /// # Ok(())
        /// # }
        /// ```
        pub async fn create_accent_phrases_from_kana(
            &self,
            kana: &str,
            style_id: StyleId,
        ) -> Result<Vec<AccentPhrase>> {
            self.0.create_accent_phrases_from_kana(kana, style_id).await
        }

        /// AccentPhraseの配列の音高・音素長を、特定の声で生成しなおす。
        ///
        /// [`replace_phoneme_length`]と[`replace_mora_pitch`]が一体になったショートハンド。詳細は[音声の調整]の節。
        ///
        /// [`replace_phoneme_length`]: Self::replace_phoneme_length
        /// [`replace_mora_pitch`]: Self::replace_mora_pitch
        /// [音声の調整]: ../index.html#音声の調整
        pub async fn replace_mora_data(
            &self,
            accent_phrases: &[AccentPhrase],
            style_id: StyleId,
        ) -> Result<Vec<AccentPhrase>> {
            self.0.replace_mora_data(accent_phrases, style_id).await
        }

        /// AccentPhraseの配列の音素長を、特定の声で生成しなおす。
        pub async fn replace_phoneme_length(
            &self,
            accent_phrases: &[AccentPhrase],
            style_id: StyleId,
        ) -> Result<Vec<AccentPhrase>> {
            self.0
                .replace_phoneme_length(accent_phrases, style_id)
                .await
        }

        /// AccentPhraseの配列の音高を、特定の声で生成しなおす。
        pub async fn replace_mora_pitch(
            &self,
            accent_phrases: &[AccentPhrase],
            style_id: StyleId,
        ) -> Result<Vec<AccentPhrase>> {
            self.0.replace_mora_pitch(accent_phrases, style_id).await
        }

        /// AquesTalk風記法から[AudioQuery]を生成する。
        ///
        /// # Example
        ///
        /// ```
        /// # #[pollster::main]
        /// # async fn main() -> anyhow::Result<()> {
        /// # let synthesizer =
        /// #     voicevox_core::__internal::doctest_fixtures::synthesizer_with_sample_voice_model(
        /// #         test_util::SAMPLE_VOICE_MODEL_FILE_PATH,
        /// #         test_util::ONNXRUNTIME_DYLIB_PATH,
        /// #         test_util::OPEN_JTALK_DIC_DIR,
        /// #     )
        /// #     .await?;
        /// #
        /// use voicevox_core::StyleId;
        ///
        /// let audio_query = synthesizer
        ///     .create_audio_query_from_kana("コンニチワ'", StyleId::new(302))
        ///     .await?;
        /// #
        /// # Ok(())
        /// # }
        /// ```
        ///
        /// [AudioQuery]: crate::AudioQuery
        pub async fn create_audio_query_from_kana(
            &self,
            kana: &str,
            style_id: StyleId,
        ) -> Result<AudioQuery> {
            self.0.create_audio_query_from_kana(kana, style_id).await
        }

        /// AquesTalk風記法から音声合成を行う。
        ///
        /// # Caveats
        ///
        /// [`cancellable`]を有効化しない限り、非同期タスクとしてキャンセルしても終わるまで停止しない。
        ///
        /// [`cancellable`]: TtsFromKana::cancellable
        pub fn tts_from_kana<'a>(&'a self, kana: &'a str, style_id: StyleId) -> TtsFromKana<'a> {
            TtsFromKana {
                synthesizer: self.0.without_text_analyzer(),
                kana,
                style_id,
                options: Default::default(),
            }
        }

        /// [楽譜]から[歌唱音声合成用のクエリ]を作成する。
        ///
        /// 詳細はユーザーガイド[歌唱音声合成]を参照。
        ///
        /// # Example
        ///
        /// ```
        /// # #[pollster::main]
        /// # async fn main() -> anyhow::Result<()> {
        /// # let synthesizer =
        /// #     voicevox_core::__internal::doctest_fixtures::synthesizer_with_sample_voice_model(
        /// #         test_util::SAMPLE_VOICE_MODEL_FILE_PATH,
        /// #         test_util::ONNXRUNTIME_DYLIB_PATH,
        /// #         test_util::OPEN_JTALK_DIC_DIR,
        /// #     )
        /// #     .await?;
        /// #
        /// use voicevox_core::{Score, StyleId};
        ///
        /// const SINGING_TEACHER: StyleId = StyleId(6000);
        ///
        /// let score = &serde_json::from_str::<Score>(
        ///     r#"
        /// {
        ///   "notes": [
        ///     { "key": null, "frame_length": 15, "lyric": "" },
        ///     { "key": 60, "frame_length": 45, "lyric": "ド" },
        ///     { "key": 62, "frame_length": 45, "lyric": "レ" },
        ///     { "key": 64, "frame_length": 45, "lyric": "ミ" },
        ///     { "key": null, "frame_length": 15, "lyric": "" }
        ///   ]
        /// }
        ///     "#,
        /// )
        /// .unwrap();
        ///
        /// let frame_audio_query = &synthesizer
        ///     .create_sing_frame_audio_query(score, SINGING_TEACHER)
        ///     .await?;
        /// #
        /// # Ok(())
        /// # }
        /// ```
        ///
        /// [楽譜]: Score
        /// [歌唱音声合成用のクエリ]: FrameAudioQuery
        /// [歌唱音声合成]: https://github.com/VOICEVOX/voicevox_core/blob/main/docs/guide/user/song.md
        pub async fn create_sing_frame_audio_query(
            &self,
            score: &Score,
            style_id: StyleId,
        ) -> Result<FrameAudioQuery> {
            self.0.create_sing_frame_audio_query(score, style_id).await
        }

        // TODO: docs/guide/user/song-process.mdを作り、そこにリンクする。
        // https://github.com/VOICEVOX/voicevox_core/issues/1249#issuecomment-3691580447
        /// [楽譜]と[歌唱音声合成用のクエリ]から、フレームごとの基本周波数を生成する。
        ///
        /// 詳細はユーザーガイド[歌唱音声合成]を参照。
        ///
        /// # Example
        ///
        /// ```
        /// # #[pollster::main]
        /// # async fn main() -> anyhow::Result<()> {
        /// # let synthesizer =
        /// #     voicevox_core::__internal::doctest_fixtures::synthesizer_with_sample_voice_model(
        /// #         test_util::SAMPLE_VOICE_MODEL_FILE_PATH,
        /// #         test_util::ONNXRUNTIME_DYLIB_PATH,
        /// #         test_util::OPEN_JTALK_DIC_DIR,
        /// #     )
        /// #     .await?;
        /// #
        /// use voicevox_core::{Note, StyleId};
        ///
        /// const SINGING_TEACHER: StyleId = StyleId(6000);
        ///
        /// # let mut score = serde_json::from_str::<voicevox_core::Score>(
        /// #     r#"
        /// # {
        /// #   "notes": [
        /// #     { "key": null, "frame_length": 15, "lyric": "" },
        /// #     { "key": 60, "frame_length": 45, "lyric": "ド" },
        /// #     { "key": 62, "frame_length": 45, "lyric": "レ" },
        /// #     { "key": 64, "frame_length": 45, "lyric": "ミ" },
        /// #     { "key": null, "frame_length": 15, "lyric": "" }
        /// #   ]
        /// # }
        /// #     "#,
        /// # )
        /// # .unwrap();
        /// #
        /// let mut frame_audio_query = synthesizer
        ///     .create_sing_frame_audio_query(&score, SINGING_TEACHER)
        ///     .await?;
        ///
        /// // `Note.key`や`FramePhoneme.frame_length`を変更
        /// for Note { key, .. } in &mut score.notes {
        ///     if let Some(key) = key {
        ///         *key = key.saturating_add(1);
        ///     }
        /// }
        ///
        /// let new_f0 = synthesizer
        ///     .create_sing_frame_f0(&score, &frame_audio_query, SINGING_TEACHER)
        ///     .await?;
        /// frame_audio_query.f0 = new_f0;
        /// #
        /// # Ok(())
        /// # }
        /// ```
        ///
        /// [楽譜]: Score
        /// [歌唱音声合成用のクエリ]: FrameAudioQuery
        /// [歌唱音声合成]: https://github.com/VOICEVOX/voicevox_core/blob/main/docs/guide/user/song.md
        pub async fn create_sing_frame_f0(
            &self,
            score: &Score,
            frame_audio_query: &FrameAudioQuery,
            style_id: StyleId,
        ) -> crate::Result<Vec<PositiveFinite<f32>>> {
            self.0
                .create_sing_frame_f0(score, frame_audio_query, style_id)
                .await
        }

        // TODO: docs/guide/user/song-process.mdを作り、そこにリンクする。
        // https://github.com/VOICEVOX/voicevox_core/issues/1249#issuecomment-3691580447
        /// [楽譜]と[歌唱音声合成用のクエリ]から、フレームごとの音量を生成する。
        ///
        /// 詳細はユーザーガイド[歌唱音声合成]を参照。
        ///
        /// # Example
        ///
        /// ```
        /// # #[pollster::main]
        /// # async fn main() -> anyhow::Result<()> {
        /// # let synthesizer =
        /// #     voicevox_core::__internal::doctest_fixtures::synthesizer_with_sample_voice_model(
        /// #         test_util::SAMPLE_VOICE_MODEL_FILE_PATH,
        /// #         test_util::ONNXRUNTIME_DYLIB_PATH,
        /// #         test_util::OPEN_JTALK_DIC_DIR,
        /// #     )
        /// #     .await?;
        /// #
        /// use voicevox_core::{Note, StyleId};
        ///
        /// const SINGING_TEACHER: StyleId = StyleId(6000);
        ///
        /// # let mut score = serde_json::from_str::<voicevox_core::Score>(
        /// #     r#"
        /// # {
        /// #   "notes": [
        /// #     { "key": null, "frame_length": 15, "lyric": "" },
        /// #     { "key": 60, "frame_length": 45, "lyric": "ド" },
        /// #     { "key": 62, "frame_length": 45, "lyric": "レ" },
        /// #     { "key": 64, "frame_length": 45, "lyric": "ミ" },
        /// #     { "key": null, "frame_length": 15, "lyric": "" }
        /// #   ]
        /// # }
        /// #     "#,
        /// # )
        /// # .unwrap();
        /// #
        /// let mut frame_audio_query = synthesizer
        ///     .create_sing_frame_audio_query(&score, SINGING_TEACHER)
        ///     .await?;
        ///
        /// // `Note.key`や`FramePhoneme.frame_length`を変更
        /// for Note { key, .. } in &mut score.notes {
        ///     if let Some(key) = key {
        ///         *key = key.saturating_add(1);
        ///     }
        /// }
        ///
        /// let new_f0 = synthesizer
        ///     .create_sing_frame_f0(&score, &frame_audio_query, SINGING_TEACHER)
        ///     .await?;
        /// frame_audio_query.f0 = new_f0;
        ///
        /// let new_volume = synthesizer
        ///     .create_sing_frame_volume(&score, &frame_audio_query, SINGING_TEACHER)
        ///     .await?;
        /// frame_audio_query.volume = new_volume;
        /// #
        /// # Ok(())
        /// # }
        /// ```
        ///
        /// [楽譜]: Score
        /// [歌唱音声合成用のクエリ]: FrameAudioQuery
        /// [歌唱音声合成]: https://github.com/VOICEVOX/voicevox_core/blob/main/docs/guide/user/song.md
        pub async fn create_sing_frame_volume(
            &self,
            score: &Score,
            frame_audio_query: &FrameAudioQuery,
            style_id: StyleId,
        ) -> crate::Result<Vec<NonNaNFinite<f32>>> {
            self.0
                .create_sing_frame_volume(score, frame_audio_query, style_id)
                .await
        }

        /// 歌唱音声合成を行う。
        ///
        /// 詳細はユーザーガイド[歌唱音声合成]を参照。
        ///
        /// # Caveats
        ///
        /// [`cancellable`]を有効化しない限り、非同期タスクとしてキャンセルしても終わるまで停止しない。
        ///
        /// # Example
        ///
        /// ```
        /// # #[pollster::main]
        /// # async fn main() -> anyhow::Result<()> {
        /// # let synthesizer =
        /// #     voicevox_core::__internal::doctest_fixtures::synthesizer_with_sample_voice_model(
        /// #         test_util::SAMPLE_VOICE_MODEL_FILE_PATH,
        /// #         test_util::ONNXRUNTIME_DYLIB_PATH,
        /// #         test_util::OPEN_JTALK_DIC_DIR,
        /// #     )
        /// #     .await?;
        /// #
        /// use voicevox_core::StyleId;
        ///
        /// # const SINGING_TEACHER: StyleId = StyleId(6000);
        /// const SINGER: StyleId = StyleId(3000);
        ///
        /// # let score = &serde_json::from_str::<voicevox_core::Score>(
        /// #     r#"
        /// # {
        /// #   "notes": [
        /// #     { "key": null, "frame_length": 15, "lyric": "" },
        /// #     { "key": 60, "frame_length": 45, "lyric": "ド" },
        /// #     { "key": 62, "frame_length": 45, "lyric": "レ" },
        /// #     { "key": 64, "frame_length": 45, "lyric": "ミ" },
        /// #     { "key": null, "frame_length": 15, "lyric": "" }
        /// #   ]
        /// # }
        /// #     "#,
        /// # )
        /// # .unwrap();
        /// #
        /// # let frame_audio_query = &synthesizer
        /// #     .create_sing_frame_audio_query(score, SINGING_TEACHER)
        /// #     .await?;
        /// #
        /// let wav = synthesizer
        ///     .frame_synthesis(&frame_audio_query, SINGER)
        ///     .perform()
        ///     .await?;
        /// #
        /// # Ok(())
        /// # }
        /// ```
        ///
        /// [`cancellable`]: FrameSynthesis::cancellable
        /// [歌唱音声合成]: https://github.com/VOICEVOX/voicevox_core/blob/main/docs/guide/user/song.md
        pub fn frame_synthesis<'a>(
            &'a self,
            frame_audio_query: &'a FrameAudioQuery,
            style_id: StyleId,
        ) -> FrameSynthesis<'a> {
            FrameSynthesis {
                synthesizer: self.0.without_text_analyzer(),
                frame_audio_query,
                style_id,
                options: Default::default(),
            }
        }
    }

    assert_send_sync!(for<T: ..> self::Synthesizer<T>);

    /// 音声合成を都度行うことで、WAVデータを分割で返す[`Stream`]。
    ///
    /// [`Synthesizer::streaming_synthesis`]により作られる。
    ///
    /// # Errors
    ///
    /// - 利用中の音声モデルが[アンロード]されていた場合[`ErrorKind::StyleNotFound`]を表すエラーを返す。
    /// - 推論に失敗した、または推論結果が異常だった場合[`ErrorKind::RunModel`]を表すエラーを返す。
    ///
    /// [アンロード]: self::Synthesizer::unload_voice_model
    /// [`ErrorKind::StyleNotFound`]: crate::ErrorKind::StyleNotFound
    /// [`ErrorKind::RunModel`]: crate::ErrorKind::RunModel
    #[derive(Debug)]
    pub struct SynthesisStream<'a>(SynthesisStreamInner<'a, BlockingThreadPool>);

    impl Stream for SynthesisStream<'_> {
        type Item = crate::Result<Vec<u8>>;

        fn size_hint(&self) -> (usize, Option<usize>) {
            self.0.size_hint()
        }

        fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
            Pin::new(&mut self.0).poll_next(cx)
        }
    }

    impl FusedStream for SynthesisStream<'_> {
        fn is_terminated(&self) -> bool {
            self.0.is_terminated()
        }
    }

    impl PeekIfEmpty for SynthesisStream<'_> {
        fn is_empty(&self) -> bool {
            self.0.is_empty()
        }
    }

    assert_send_sync!(SynthesisStream<'_>);

    /// 方式B: 単位ごとにスペクトログラムを作りながら、WAVデータを分割で返す[`Stream`]。
    ///
    /// [`Synthesizer::unit_streaming_synthesis`]により作られる。返すものとエラーは[`SynthesisStream`]と同じ。
    #[derive(Debug)]
    pub struct UnitSynthesisStream<'a>(UnitSynthesisStreamInner<'a, BlockingThreadPool>);

    impl Stream for UnitSynthesisStream<'_> {
        type Item = crate::Result<Vec<u8>>;

        fn size_hint(&self) -> (usize, Option<usize>) {
            self.0.size_hint()
        }

        fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
            Pin::new(&mut self.0).poll_next(cx)
        }
    }

    impl FusedStream for UnitSynthesisStream<'_> {
        fn is_terminated(&self) -> bool {
            self.0.is_terminated()
        }
    }

    impl PeekIfEmpty for UnitSynthesisStream<'_> {
        fn is_empty(&self) -> bool {
            self.0.is_empty()
        }
    }

    assert_send_sync!(UnitSynthesisStream<'_>);

    impl<T: crate::nonblocking::TextAnalyzer> self::Synthesizer<T> {
        /// 日本語のテキストからAccentPhrase (アクセント句)の配列を生成する。
        ///
        /// [`TextAnalyzer::analyze`]と[`replace_mora_data`]が一体になったショートハンド。詳細は[音声の調整]の節。
        ///
        /// # Example
        ///
        /// ```
        /// # #[pollster::main]
        /// # async fn main() -> anyhow::Result<()> {
        /// # let synthesizer =
        /// #     voicevox_core::__internal::doctest_fixtures::synthesizer_with_sample_voice_model(
        /// #         test_util::SAMPLE_VOICE_MODEL_FILE_PATH,
        /// #         test_util::ONNXRUNTIME_DYLIB_PATH,
        /// #         test_util::OPEN_JTALK_DIC_DIR,
        /// #     )
        /// #     .await?;
        /// #
        /// use voicevox_core::StyleId;
        ///
        /// let accent_phrases = synthesizer
        ///     .create_accent_phrases("こんにちは", StyleId::new(302))
        ///     .await?;
        /// #
        /// # Ok(())
        /// # }
        /// ```
        ///
        /// [`TextAnalyzer::analyze`]: crate::nonblocking::TextAnalyzer::analyze
        /// [`replace_mora_data`]: Self::replace_mora_data
        /// [音声の調整]: ../index.html#音声の調整
        pub async fn create_accent_phrases(
            &self,
            text: &str,
            style_id: StyleId,
        ) -> Result<Vec<AccentPhrase>> {
            self.0.create_accent_phrases(text, style_id).await
        }

        /// 日本語のテキストから[AudioQuery]を生成する。
        ///
        /// [`create_accent_phrases`]と[`AudioQuery::from_accent_phrases`]が一体になったショートハンド。詳細は[音声の調整]の節。
        ///
        /// # Examples
        ///
        /// ```
        /// # #[pollster::main]
        /// # async fn main() -> anyhow::Result<()> {
        /// # let synthesizer =
        /// #     voicevox_core::__internal::doctest_fixtures::synthesizer_with_sample_voice_model(
        /// #         test_util::SAMPLE_VOICE_MODEL_FILE_PATH,
        /// #         test_util::ONNXRUNTIME_DYLIB_PATH,
        /// #         test_util::OPEN_JTALK_DIC_DIR,
        /// #     )
        /// #     .await?;
        /// #
        /// use voicevox_core::StyleId;
        ///
        /// let audio_query = synthesizer
        ///     .create_audio_query("こんにちは", StyleId::new(302))
        ///     .await?;
        /// #
        /// # Ok(())
        /// # }
        /// ```
        ///
        /// [AudioQuery]: crate::AudioQuery
        /// [`create_accent_phrases`]: Self::create_accent_phrases
        /// [音声の調整]: ../index.html#音声の調整
        pub async fn create_audio_query(
            &self,
            text: &str,
            style_id: StyleId,
        ) -> Result<AudioQuery> {
            self.0.create_audio_query(text, style_id).await
        }

        /// 日本語のテキストから音声合成を行う。
        ///
        /// [`create_audio_query`]と[`synthesis`]が一体になったショートハンド。詳細は[音声の調整]の節。
        ///
        /// # Caveats
        ///
        /// [`cancellable`]を有効化しない限り、非同期タスクとしてキャンセルしても終わるまで停止しない。
        ///
        /// [`create_audio_query`]: Self::create_audio_query
        /// [`synthesis`]: Self::synthesis
        /// [音声の調整]: ../index.html#音声の調整
        /// [`cancellable`]: Tts::cancellable
        pub fn tts<'a>(&'a self, text: &'a str, style_id: StyleId) -> Tts<'a, T> {
            Tts {
                synthesizer: &self.0,
                text,
                style_id,
                options: Default::default(),
            }
        }

        /// 起動直後の空打ち。短い文（「あ。」）で、解析からストリーミング合成の最初の区間までを1回通し、結果は捨てる。
        ///
        /// 読み込んだ直後の最初の依頼だけが遅い（辞書ファイルとモデルをOSが初めて読む待ち）のを、
        /// 最初の依頼の前に済ませておくためのもの。この呼び出し自体に数百ミリ秒かかり、その間に来た依頼は待たされる。
        ///
        /// # Errors
        ///
        /// [`create_audio_query`]・[`streaming_synthesis`]と同じ。
        ///
        /// [`create_audio_query`]: Self::create_audio_query
        /// [`streaming_synthesis`]: Self::streaming_synthesis
        pub async fn warm_up(&self, style_id: StyleId) -> crate::Result<()>
        where
            T: Send + Sync + 'static,
        {
            use futures_util::StreamExt as _;

            let audio_query = self.create_audio_query(super::WARM_UP_TEXT, style_id).await?;
            let stream = self
                .streaming_synthesis(&audio_query, style_id)
                .first_segment_length(super::WARM_UP_FIRST_SEGMENT_LENGTH)
                .perform()
                .await?;
            // ヘッダーと最初のPCMの区間
            let mut stream = stream.take(2);
            while let Some(chunk) = stream.next().await {
                chunk?;
            }
            Ok(())
        }
    }

    impl<T: Debug> Debug for self::Synthesizer<T> {
        fn fmt(&self, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
            let fmt = fmt.debug_struct("Synthesizer");
            self.0.fill_debug_struct_body(fmt)
        }
    }

    #[ext(IntoBlocking)]
    impl<T> self::Synthesizer<T> {
        pub fn into_blocking(self) -> super::blocking::Synthesizer<AssumeBlockable<T>> {
            let x = self.0;
            super::blocking::Synthesizer(x.into())
        }
    }

    #[must_use]
    #[derive(Debug)]
    pub struct Builder<T> {
        onnxruntime: &'static crate::nonblocking::Onnxruntime,
        text_analyzer: T,
        options: InitializeOptions,
    }

    impl<T> Builder<T> {
        /// テキスト解析器。
        pub fn text_analyzer<T2>(self, text_analyzer: T2) -> Builder<T2> {
            Builder {
                text_analyzer,
                onnxruntime: self.onnxruntime,
                options: self.options,
            }
        }

        pub fn acceleration_mode(mut self, acceleration_mode: AccelerationMode) -> Self {
            self.options.acceleration_mode = acceleration_mode;
            self
        }

        /// CPU利用数を指定。0を指定すると環境に合わせたCPUが利用される。
        ///
        /// # Performance
        ///
        /// 未調査ではあるが、物理コアの数+1とするのが適切な可能性がある
        /// ([VOICEVOX/voicevox_core#902])。
        ///
        /// [VOICEVOX/voicevox_core#902]: https://github.com/VOICEVOX/voicevox_core/issues/902
        pub fn cpu_num_threads(mut self, cpu_num_threads: u16) -> Self {
            self.options.cpu_num_threads = cpu_num_threads;
            self
        }

        /// [`Synthesizer`]をコンストラクトする。
        pub fn build(self) -> crate::Result<Synthesizer<T>> {
            Inner::new(&self.onnxruntime.0, self.text_analyzer, &self.options).map(Synthesizer)
        }
    }

    #[must_use = "this is a builder. it does nothing until `perform`ed"]
    #[derive(Debug)]
    pub struct LoadVoiceModel<'a> {
        synthesizer: InnerRefWithoutTextAnalyzer<'a, BlockingThreadPool>,
        model: &'a crate::nonblocking::VoiceModelFile,
        options: LoadVoiceModelOptions,
    }

    impl LoadVoiceModel<'_> {
        /// 同じ`id`の[`VoiceModelFile`]が既に読み込まれていたときのふるまい。
        ///
        /// [`VoiceModelFile`]: crate::nonblocking::VoiceModelFile
        pub fn on_existing(mut self, on_existing: OnExistingVoiceModelId) -> Self {
            self.options.on_existing = on_existing;
            self
        }

        /// どの推論ドメインのモデルを読み込むか。デフォルトはすべて。
        ///
        /// 詳しくは[`LoadDomains`](crate::LoadDomains)を参照。
        pub fn domains(mut self, domains: crate::LoadDomains) -> Self {
            self.options.domains = domains;
            self
        }

        /// 実行する。
        pub async fn perform(self) -> crate::Result<()> {
            self.synthesizer
                .load_voice_model(self.model.inner(), self.options)
                .await
        }
    }

    #[must_use = "this is a builder. it does nothing until `perform`ed"]
    #[derive(Debug)]
    pub struct CreateAudioFeature<'a> {
        synthesizer: InnerRefWithoutTextAnalyzer<'a, BlockingThreadPool>,
        audio_query: &'a AudioQuery,
        style_id: StyleId,
        options: SynthesisOptions<BlockingThreadPool>,
    }

    impl CreateAudioFeature<'_> {
        pub fn enable_interrogative_upspeak(mut self, enable_interrogative_upspeak: bool) -> Self {
            self.options.enable_interrogative_upspeak = enable_interrogative_upspeak;
            self
        }

        /// 実行する。
        pub async fn perform(self) -> crate::Result<AudioFeature> {
            self.synthesizer
                .create_audio_feature(self.audio_query, self.style_id, &self.options)
                .await
        }
    }

    #[must_use = "this is a builder. it does nothing until `perform`ed"]
    #[derive(Debug)]
    pub struct Synthesis<'a> {
        synthesizer: InnerRefWithoutTextAnalyzer<'a, BlockingThreadPool>,
        audio_query: &'a AudioQuery,
        style_id: StyleId,
        options: SynthesisOptions<BlockingThreadPool>,
    }

    impl Synthesis<'_> {
        pub fn enable_interrogative_upspeak(mut self, enable_interrogative_upspeak: bool) -> Self {
            self.options.enable_interrogative_upspeak = enable_interrogative_upspeak;
            self
        }

        /// 音声モデルの実行をキャンセル可能にするかどうか。
        ///
        /// このオプションを有効にすると、負荷がかかっている状況下でハングする可能性がある。そのためデフォルトでは無効化されている。[VOICEVOX/voicevox_core#968]を参照。
        ///
        /// [VOICEVOX/voicevox_core#968]: https://github.com/VOICEVOX/voicevox_core/issues/968
        pub fn cancellable(mut self, cancellable: bool) -> Self {
            self.options.cancellable = cancellable;
            self
        }

        /// 実行する。
        pub async fn perform(self) -> crate::Result<Vec<u8>> {
            self.synthesizer
                .synthesis(self.audio_query, self.style_id, &self.options)
                .await
        }
    }

    #[must_use = "this is a builder. it does nothing until `perform`ed"]
    #[derive(Debug)]
    pub struct StreamingSynthesis<'synthesizer, 'audio_query> {
        synthesizer: InnerRefWithoutTextAnalyzer<'synthesizer, BlockingThreadPool>,
        audio_query: &'audio_query AudioQuery,
        style_id: StyleId,
        options: StreamingSynthesisOptions<BlockingThreadPool>,
    }

    impl<'synthesizer> StreamingSynthesis<'synthesizer, '_> {
        /// 疑問文の調整を有効にするかどうか。
        ///
        /// 具体的には、[`AccentPhrase::is_interrogative`]を考慮するかどうか。
        ///
        /// この値を`false`にすることにより[総フレーム数]が<code>[start_offset] * [FRAME_RATE]</code>を下回る場合、[実行]時にパニックする。
        ///
        /// [総フレーム数]: AudioQuery::frame_length
        /// [start_offset]: Self::start_offset
        /// [FRAME_RATE]: crate::FRAME_RATE
        /// [実行]: Self::perform
        pub fn enable_interrogative_upspeak(mut self, enable_interrogative_upspeak: bool) -> Self {
            self.options.synthesis.enable_interrogative_upspeak = enable_interrogative_upspeak;
            self
        }

        /// 音声の開始位置。単位は秒。
        ///
        /// <code>[start_offset] * [FRAME_RATE]</code>が`0.0`以上[総フレーム数]以下でなければ[実行]時にパニックする。総フレーム数は[`enable_interrogative_upspeak`]により変わることに注意。
        ///
        /// [start_offset]: Self::start_offset
        /// [FRAME_RATE]: crate::FRAME_RATE
        /// [総フレーム数]: AudioQuery::frame_length
        /// [実行]: Self::perform
        /// [`enable_interrogative_upspeak`]: Self::enable_interrogative_upspeak
        pub fn start_offset(mut self, start_offset: f64) -> Self {
            self.options.segmentation.start_offset_in_secs = start_offset;
            self
        }

        /// 一度に合成する音声の長さ。単位は秒。
        ///
        /// <code>[segment_length] * [FRAME_RATE]</code>が`0.5`を超えていなければ[実行]時にパニックする。
        ///
        /// [FRAME_RATE]: crate::FRAME_RATE
        /// [segment_length]: Self::segment_length
        /// [実行]: Self::perform
        pub fn segment_length(mut self, segment_length: f64) -> Self {
            self.options.segmentation.segment_length_in_secs = segment_length;
            self
        }

        /// 最初の区間だけの長さ。単位は秒。指定しなければ[segment_length]と同じ。
        ///
        /// <code>first_segment_length * [FRAME_RATE]</code>が`0.5`を超えていなければ[実行]時にパニックする。
        ///
        /// [FRAME_RATE]: crate::FRAME_RATE
        /// [segment_length]: Self::segment_length
        /// [実行]: Self::perform
        pub fn first_segment_length(mut self, first_segment_length: f64) -> Self {
            self.options.segmentation.first_segment_length_in_secs = Some(first_segment_length);
            self
        }

        /// 区間をだんだん大きくする。単位は秒（上限）。
        ///
        /// 区間の長さは「[first_segment_length] → [first_segment_length] → [segment_length] → その2倍 → …」となり、
        /// `max_segment_length`で頭打ちになる。2番目の区間の音が出るまでの余裕が増え、途切れにくくなる。
        /// 指定しなければ従来どおり2番目以降は[segment_length]で一定。
        ///
        /// `max_segment_length`が[segment_length]より短ければ[実行]時にパニックする。
        ///
        /// [first_segment_length]: Self::first_segment_length
        /// [segment_length]: Self::segment_length
        /// [実行]: Self::perform
        pub fn growing_segments(mut self, max_segment_length: f64) -> Self {
            self.options.segmentation.max_segment_length_in_secs = Some(max_segment_length);
            self
        }

        /// 実行する。
        ///
        /// 詳細は[`Synthesizer::streaming_synthesis`]を参照。
        ///
        /// # Panics
        ///
        /// - <code>[start_offset] * [FRAME_RATE]</code>が`0.0`以上[総フレーム数]以下でなければパニックする。
        /// - <code>[segment_length] * [FRAME_RATE]</code>が`0.5`を超えていなければパニックする。
        ///
        /// 総フレーム数は[`enable_interrogative_upspeak`]により変わることに注意。
        ///
        /// [start_offset]: Self::start_offset
        /// [FRAME_RATE]: crate::FRAME_RATE
        /// [総フレーム数]: AudioQuery::frame_length
        /// [segment_length]: Self::segment_length
        /// [`enable_interrogative_upspeak`]: Self::enable_interrogative_upspeak
        pub async fn perform(self) -> crate::Result<SynthesisStream<'synthesizer>> {
            SynthesisStreamInner::new(
                self.synthesizer,
                self.audio_query,
                self.style_id,
                self.options,
            )
            .await
            .map(SynthesisStream)
        }
    }

    /// 方式B（単位ごとのストリーミング合成）のビルダー。
    ///
    /// [`Synthesizer::unit_streaming_synthesis`]により作られる。
    #[must_use = "this is a builder. it does nothing until `perform`ed"]
    #[derive(Debug)]
    pub struct UnitStreamingSynthesis<'synthesizer, 'audio_query> {
        synthesizer: InnerRefWithoutTextAnalyzer<'synthesizer, BlockingThreadPool>,
        audio_query: &'audio_query AudioQuery,
        style_id: StyleId,
        options: UnitStreamingSynthesisOptions<BlockingThreadPool>,
    }

    impl<'synthesizer> UnitStreamingSynthesis<'synthesizer, '_> {
        /// 疑問文の調整を有効にするかどうか。[`StreamingSynthesis::enable_interrogative_upspeak`]と同じ。
        pub fn enable_interrogative_upspeak(mut self, enable_interrogative_upspeak: bool) -> Self {
            self.options.synthesis.enable_interrogative_upspeak = enable_interrogative_upspeak;
            self
        }

        /// 音声の開始位置。単位は秒。[`StreamingSynthesis::start_offset`]と同じ。
        pub fn start_offset(mut self, start_offset: f64) -> Self {
            self.options.segmentation.start_offset_in_secs = start_offset;
            self
        }

        /// 一度に合成する音声の長さ（3番目の区間）。単位は秒。既定は`0.3`。
        pub fn segment_length(mut self, segment_length: f64) -> Self {
            self.options.segmentation.segment_length_in_secs = segment_length;
            self
        }

        /// 2 番目の区間の長さ（秒）。2 番目だけ短くして初回再生中の余裕を確保する。
        pub fn second_segment_length(mut self, secs: f64) -> Self {
            let frames = (secs * crate::FRAME_RATE).round_ties_even() as usize;
            self.options.plan.second_segment_frames = (frames > 0).then_some(frames);
            self
        }

        /// P8: 3 番目の区間の長さ（秒）。0 以下で既定（`segment_length`）に戻す。
        pub fn third_segment_length(mut self, secs: f64) -> Self {
            let frames = (secs * crate::FRAME_RATE).round_ties_even() as usize;
            self.options.plan.third_segment_frames = (secs > 0.0 && frames > 0).then_some(frames);
            self
        }

        /// P8: 2 番目の区間だけに適用する左右マージン（フレーム数）。0 で無効。
        pub fn second_margin_frames(mut self, margin_frames: usize) -> Self {
            self.options.plan.second_margin_frames = (margin_frames > 0).then_some(margin_frames);
            self
        }

        /// P8: 初回デコード前に読み飛ばす有音オンセット前フレーム数。0 で無効。
        pub fn first_onset_skip_frames(mut self, frames: usize) -> Self {
            self.options.plan.first_onset_skip_frames = (frames > 0).then_some(OnsetSkip::Fixed(frames));
            self
        }

        /// P8: 初回デコード前のオンセット読み飛ばしを音素列から自動推定する。
        pub fn first_onset_skip_auto(mut self) -> Self {
            self.options.plan.first_onset_skip_frames = Some(OnsetSkip::Auto);
            self
        }

        /// P8: 先頭単位の gfi を局所化するときの右文脈フレーム数。0 で無効。
        pub fn first_spec_right_context_frames(mut self, frames: usize) -> Self {
            self.options.plan.first_spec_right_context_frames = (frames > 0).then_some(frames);
            self
        }

        /// P8: 先頭単位の gfi 局所化で初回区間の必要フレームに足す先読みフレーム数。
        pub fn first_spec_lookahead_frames(mut self, frames: usize) -> Self {
            self.options.plan.first_spec_lookahead_frames = frames;
            self
        }

        /// 最初の区間の長さ。単位は秒。既定は`0.15`。
        pub fn first_segment_length(mut self, first_segment_length: f64) -> Self {
            self.options.segmentation.first_segment_length_in_secs = Some(first_segment_length);
            self
        }

        /// 区間をだんだん大きくするときの上限。単位は秒。既定は`1.2`。
        ///
        /// [`StreamingSynthesis::growing_segments`]と同じ。
        pub fn growing_segments(mut self, max_segment_length: f64) -> Self {
            self.options.segmentation.max_segment_length_in_secs = Some(max_segment_length);
            self
        }

        /// 区間を大きくしていかない（2番目以降は[`segment_length`](Self::segment_length)で一定）。
        pub fn constant_segments(mut self) -> Self {
            self.options.segmentation.max_segment_length_in_secs = None;
            self
        }

        /// 単位のスペクトログラムを作るときに前に付ける文脈のフレーム数。
        pub fn left_context_frames(mut self, frames: usize) -> Self {
            self.options.plan.left_context_frames = frames;
            self
        }

        /// 単位のスペクトログラムを作るときに後ろに付ける文脈のフレーム数。
        pub fn right_context_frames(mut self, frames: usize) -> Self {
            self.options.plan.right_context_frames = frames;
            self
        }

        /// 単位のスペクトログラムを作るときに前後に付ける文脈のフレーム数（左右同値）。
        pub fn context_frames(mut self, context_frames: usize) -> Self {
            self.options.plan.left_context_frames = context_frames;
            self.options.plan.right_context_frames = context_frames;
            self
        }

        /// 単位境界で前後の単位のスペクトログラムを重ねて混ぜる幅（フレーム数）。`0`なら混ぜない。
        pub fn blend_frames(mut self, blend_frames: usize) -> Self {
            self.options.plan.blend_frames = blend_frames;
            self
        }

        /// 単位境界のブレンドの重みを対称シグモイド（`1 - sigma`, `sigma`）にする。
        pub fn blend_sigmoid(mut self) -> Self {
            self.options.plan.blend_curve = super::BlendCurve::Sigmoid;
            self
        }

        /// 単位境界のブレンドの重みを線形補間にする。
        pub fn blend_linear(mut self) -> Self {
            self.options.plan.blend_curve = super::BlendCurve::Linear;
            self
        }

        /// 単位の大きさ（モーラ数）。既定は最初`8`、以降`16`。区切りはアクセント句の境目にしか置かない。
        pub fn unit_moras(mut self, first: usize, rest: usize) -> Self {
            self.options.plan.first_unit_moras = first;
            self.options.plan.unit_moras = rest;
            self
        }

        /// ボコーダ（decode）の前後に確保するマージンのフレーム数。既定は`14`（`1..=14`）。
        pub fn margin_frames(mut self, margin_frames: usize) -> Self {
            self.options.plan.margin_frames = margin_frames;
            self
        }

        /// 初回区間の先頭（左）だけに適用するマージンのフレーム数。既定は`margin_frames`と同じ（`0..=14`）。
        pub fn first_left_margin_frames(mut self, margin_frames: usize) -> Self {
            self.options.plan.first_left_margin_frames = Some(margin_frames);
            self
        }

        /// 初回区間の末尾（右）だけに適用するマージンのフレーム数。既定は`margin_frames`と同じ（`0..=14`）。
        pub fn first_right_margin_frames(mut self, margin_frames: usize) -> Self {
            self.options.plan.first_right_margin_frames = Some(margin_frames);
            self
        }

        /// 初回区間の先頭で、デコードせずに PCM ゼロを出力するフレーム数。
        /// 既定は先頭無音フレームの自動検出（`0`で無効）。
        pub fn first_skip_frames(mut self, skip_frames: usize) -> Self {
            self.options.plan.first_skip_frames = Some(skip_frames);
            self
        }

        /// 先頭無音を独立した PCM ゼロのチャンクとして最初に出力するか。既定は `false`。
        pub fn separate_first_silence(mut self, separate: bool) -> Self {
            self.options.plan.separate_first_silence = separate;
            self
        }

        /// 先頭無音フレームを出力から削り、有音オンセットから始めるか（P5 既定: `true`）。
        pub fn cut_leading_silence(mut self, cut: bool) -> Self {
            self.options.plan.cut_leading_silence = cut;
            self
        }

        /// 先頭無音のうち出力に残すフレーム数（`cut_leading_silence`有効時のみ）。
        /// `trim_to_audible`有効時は最初の有音サンプルの手前に残すフレーム数。
        pub fn retain_leading_silence_frames(mut self, frames: usize) -> Self {
            self.options.plan.retain_leading_silence_frames = frames;
            self
        }

        /// 最初の有音サンプル（`audible_threshold_lsb`以上）までの微小音も出力から削るか（P5 既定: `true`）。
        pub fn trim_to_audible(mut self, trim: bool) -> Self {
            self.options.plan.trim_to_audible = trim;
            self
        }

        /// 有音オンセット判定の |sample| 閾値（LSB）。既定は `200`（約 -44 dBFS）。
        pub fn audible_threshold_lsb(mut self, threshold: i32) -> Self {
            self.options.plan.audible_threshold_lsb = threshold;
            self
        }

        /// 初回有音チャンクの先頭に掛けるフェードインの時間（ミリ秒）。`0`で無効。
        pub fn fade_in_ms(mut self, ms: f64) -> Self {
            self.options.plan.fade_in_samples = if ms > 0.0 {
                (ms * 24.0).round() as usize
            } else {
                0
            };
            self
        }

        /// P9: オンセット・レベル補正（初回チャンクから求めた発話一貫ゲイン＋ソフトリミッタ）を
        /// 有効/無効にする。既定は環境変数（`VV_TTFA_P9` / `VV_TTFA_POLISH_LEVEL`）に従う。
        pub fn polish_level(mut self, enabled: bool) -> Self {
            self.options.plan.level_polish.enabled = enabled;
            self
        }

        /// P9: レベル補正の目標アクティブ RMS（i16 LSB 基準）。
        pub fn polish_level_target_rms_lsb(mut self, rms_lsb: f32) -> Self {
            self.options.plan.level_polish.target_rms_lsb = rms_lsb;
            self
        }

        /// P9: レベル補正ゲインの下限・上限（リニア倍率）。
        pub fn polish_level_gain_bounds(mut self, min_gain: f32, max_gain: f32) -> Self {
            self.options.plan.level_polish.min_gain = min_gain;
            self.options.plan.level_polish.max_gain = max_gain;
            self
        }

        /// P9: ソフトリミッタの天井（i16 LSB）。0 以下で無効。
        pub fn polish_level_soft_limit_lsb(mut self, limit_lsb: f32) -> Self {
            self.options.plan.level_polish.soft_limit_lsb = limit_lsb;
            self
        }

        /// P9: 初回有音チャンクのオンセット直後からゲインを目標へ寄せるランプ長（ms）。
        pub fn polish_onset_ramp_ms(mut self, ms: f64) -> Self {
            self.options.plan.level_polish.onset_ramp_ms = ms.clamp(0.0, 50.0) as f32;
            self
        }

        /// P9: 破裂音/母音でサブ閾値の先頭フェードを微調整するか。
        pub fn polish_adaptive_onset_fade(mut self, enabled: bool) -> Self {
            self.options.plan.level_polish.adaptive_onset_fade = enabled;
            self
        }

        /// 実行する。重い推論は、最初の区間が求められたときに始まる。
        ///
        /// # Panics
        ///
        /// [`StreamingSynthesis::perform`]と同じ。
        pub async fn perform(self) -> crate::Result<UnitSynthesisStream<'synthesizer>> {
            UnitSynthesisStreamInner::new(
                self.synthesizer,
                self.audio_query,
                self.style_id,
                self.options,
            )
            .map(UnitSynthesisStream)
        }
    }

    #[must_use = "this is a builder. it does nothing until `perform`ed"]
    #[derive(Debug)]
    pub struct TtsFromKana<'a> {
        synthesizer: InnerRefWithoutTextAnalyzer<'a, BlockingThreadPool>,
        kana: &'a str,
        style_id: StyleId,
        options: TtsOptions<BlockingThreadPool>,
    }

    impl TtsFromKana<'_> {
        pub fn enable_interrogative_upspeak(mut self, enable_interrogative_upspeak: bool) -> Self {
            self.options.synthesis.enable_interrogative_upspeak = enable_interrogative_upspeak;
            self
        }

        /// 音声モデルの実行をキャンセル可能にするかどうか。
        ///
        /// このオプションを有効にすると、負荷がかかっている状況下でハングする可能性がある。そのためデフォルトでは無効化されている。[VOICEVOX/voicevox_core#968]を参照。
        ///
        /// [VOICEVOX/voicevox_core#968]: https://github.com/VOICEVOX/voicevox_core/issues/968
        pub fn cancellable(mut self, cancellable: bool) -> Self {
            self.options.synthesis.cancellable = cancellable;
            self
        }

        /// 実行する。
        pub async fn perform(self) -> crate::Result<Vec<u8>> {
            self.synthesizer
                .tts_from_kana(self.kana, self.style_id, &self.options)
                .await
        }
    }

    #[must_use = "this is a builder. it does nothing until `perform`ed"]
    #[derive(Debug)]
    pub struct FrameSynthesis<'a> {
        synthesizer: InnerRefWithoutTextAnalyzer<'a, BlockingThreadPool>,
        frame_audio_query: &'a FrameAudioQuery,
        style_id: StyleId,
        options: FrameSynthesisOptions<BlockingThreadPool>,
    }

    impl FrameSynthesis<'_> {
        /// 音声モデルの実行をキャンセル可能にするかどうか。
        ///
        /// このオプションを有効にすると、負荷がかかっている状況下でハングする可能性がある。そのためデフォルトでは無効化されている。[VOICEVOX/voicevox_core#968]を参照。
        ///
        /// [VOICEVOX/voicevox_core#968]: https://github.com/VOICEVOX/voicevox_core/issues/968
        pub fn cancellable(mut self, cancellable: bool) -> Self {
            self.options.cancellable = cancellable;
            self
        }

        /// 実行する。
        pub async fn perform(self) -> crate::Result<Vec<u8>> {
            self.synthesizer
                .frame_synthesis(self.frame_audio_query, self.style_id, &Default::default())
                .await
        }
    }

    #[must_use = "this is a builder. it does nothing until `perform`ed"]
    #[derive(Debug)]
    pub struct Tts<'a, T> {
        synthesizer: &'a Inner<T, BlockingThreadPool>,
        text: &'a str,
        style_id: StyleId,
        options: TtsOptions<BlockingThreadPool>,
    }

    impl<T: crate::nonblocking::TextAnalyzer> Tts<'_, T> {
        pub fn enable_interrogative_upspeak(mut self, enable_interrogative_upspeak: bool) -> Self {
            self.options.synthesis.enable_interrogative_upspeak = enable_interrogative_upspeak;
            self
        }

        /// 音声モデルの実行をキャンセル可能にするかどうか。
        ///
        /// このオプションを有効にすると、負荷がかかっている状況下でハングする可能性がある。そのためデフォルトでは無効化されている。[VOICEVOX/voicevox_core#968]を参照。
        ///
        /// [VOICEVOX/voicevox_core#968]: https://github.com/VOICEVOX/voicevox_core/issues/968
        pub fn cancellable(mut self, cancellable: bool) -> Self {
            self.options.synthesis.cancellable = cancellable;
            self
        }

        /// 実行する。
        pub async fn perform(self) -> crate::Result<Vec<u8>> {
            self.synthesizer
                .tts(self.text, self.style_id, &self.options)
                .await
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{io::Cursor, mem, num::NonZero, sync::Arc};

    use super::{AccelerationMode, AsInner as _, DEFAULT_HEAVY_INFERENCE_CANCELLABLE};
    use crate::{
        AccentPhrase, FramePhoneme, Note, NoteId, Result, Score, StyleId,
        asyncs::BlockingThreadPool,
        engine::{WAV_PREFIX_LEN, talk::Mora},
        frame::WAVE_SAMPLES_PER_FRAME,
        macros::tests::assert_debug_fmt_eq,
        numerics::non_zero,
        wav_from_s16le,
    };
    use ::test_util::OPEN_JTALK_DIC_DIR;
    use futures_core::Stream;
    use futures_lite::StreamExt;
    use itertools::Itertools as _;
    use rstest::rstest;
    use typed_floats::tf32;
    use waveadapter::header::{FmtChunk, WavParams};

    #[rstest]
    #[case(Ok(()))]
    #[tokio::test]
    async fn load_model_works(#[case] expected_result_at_initialized: Result<()>) {
        let syntesizer = super::nonblocking::Synthesizer::builder(
            crate::nonblocking::Onnxruntime::from_test_util_data()
                .await
                .unwrap(),
        )
        .acceleration_mode(AccelerationMode::Cpu)
        .build()
        .unwrap();

        let result = syntesizer
            .load_voice_model(&crate::nonblocking::VoiceModelFile::sample().await.unwrap())
            .perform()
            .await;

        assert_debug_fmt_eq!(
            expected_result_at_initialized,
            result,
            "got load_model result",
        );
    }

    #[rstest]
    #[tokio::test]
    async fn is_use_gpu_works() {
        let syntesizer = super::nonblocking::Synthesizer::builder(
            crate::nonblocking::Onnxruntime::from_test_util_data()
                .await
                .unwrap(),
        )
        .acceleration_mode(AccelerationMode::Cpu)
        .build()
        .unwrap();
        assert!(!syntesizer.is_gpu_mode());
    }

    #[rstest]
    #[case(1, true)]
    #[tokio::test]
    async fn is_loaded_model_by_style_id_works(#[case] style_id: u32, #[case] expected: bool) {
        let style_id = StyleId::new(style_id);
        let syntesizer = super::nonblocking::Synthesizer::builder(
            crate::nonblocking::Onnxruntime::from_test_util_data()
                .await
                .unwrap(),
        )
        .acceleration_mode(AccelerationMode::Cpu)
        .build()
        .unwrap();
        assert!(
            !syntesizer.is_loaded_model_by_style_id(style_id),
            "expected is_model_loaded to return false, but got true",
        );
        syntesizer
            .load_voice_model(&crate::nonblocking::VoiceModelFile::sample().await.unwrap())
            .perform()
            .await
            .unwrap();

        assert_eq!(
            syntesizer.is_loaded_model_by_style_id(style_id),
            expected,
            "expected is_model_loaded return value against style_id `{style_id}` is `{expected}`, but got `{}`",
            !expected
        );
    }

    #[rstest]
    #[tokio::test]
    async fn predict_duration_works() {
        let syntesizer = super::nonblocking::Synthesizer::builder(
            crate::nonblocking::Onnxruntime::from_test_util_data()
                .await
                .unwrap(),
        )
        .acceleration_mode(AccelerationMode::Cpu)
        .build()
        .unwrap();

        syntesizer
            .load_voice_model(&crate::nonblocking::VoiceModelFile::sample().await.unwrap())
            .perform()
            .await
            .unwrap();

        // 「こんにちは、音声合成の世界へようこそ」という文章を変換して得た phoneme_vector
        let phoneme_vector = [
            0, 23, 30, 4, 28, 21, 10, 21, 42, 7, 0, 30, 4, 35, 14, 14, 16, 30, 30, 35, 14, 14, 28,
            30, 35, 14, 23, 7, 21, 14, 43, 30, 30, 23, 30, 35, 30, 0,
        ];

        let result = syntesizer
            .0
            .predict_duration(&phoneme_vector, StyleId::new(1))
            .await;

        assert!(result.is_ok(), "{result:?}");
        assert_eq!(result.unwrap().len(), phoneme_vector.len());
    }

    #[rstest]
    #[tokio::test]
    async fn predict_intonation_works() {
        let syntesizer = super::nonblocking::Synthesizer::builder(
            crate::nonblocking::Onnxruntime::from_test_util_data()
                .await
                .unwrap(),
        )
        .acceleration_mode(AccelerationMode::Cpu)
        .build()
        .unwrap();
        syntesizer
            .load_voice_model(&crate::nonblocking::VoiceModelFile::sample().await.unwrap())
            .perform()
            .await
            .unwrap();

        // 「テスト」という文章に対応する入力
        let vowel_phoneme_vector = [0, 14, 6, 30, 0];
        let consonant_phoneme_vector = [-1, 37, 35, 37, -1];
        let start_accent_vector = [0, 1, 0, 0, 0];
        let end_accent_vector = [0, 1, 0, 0, 0];
        let start_accent_phrase_vector = [0, 1, 0, 0, 0];
        let end_accent_phrase_vector = [0, 0, 0, 1, 0];

        let result = syntesizer
            .0
            .predict_intonation(
                vowel_phoneme_vector.len(),
                &vowel_phoneme_vector,
                &consonant_phoneme_vector,
                &start_accent_vector,
                &end_accent_vector,
                &start_accent_phrase_vector,
                &end_accent_phrase_vector,
                StyleId::new(1),
            )
            .await;

        assert!(result.is_ok(), "{result:?}");
        assert_eq!(result.unwrap().len(), vowel_phoneme_vector.len());
    }

    #[rstest]
    #[tokio::test]
    async fn decode_works() {
        let syntesizer = super::nonblocking::Synthesizer::builder(
            crate::nonblocking::Onnxruntime::from_test_util_data()
                .await
                .unwrap(),
        )
        .acceleration_mode(AccelerationMode::Cpu)
        .build()
        .unwrap();
        syntesizer
            .load_voice_model(&crate::nonblocking::VoiceModelFile::sample().await.unwrap())
            .perform()
            .await
            .unwrap();

        // 「テスト」という文章に対応する入力
        const F0_LENGTH: usize = 69;
        let mut f0 = [0.; F0_LENGTH];
        f0[9..24].fill(5.905218);
        f0[37..60].fill(5.565851);

        const PHONEME_SIZE: usize = 45;
        let mut phoneme = [0.; PHONEME_SIZE * F0_LENGTH];
        let mut set_one = |index, range| {
            for i in range {
                phoneme[i * PHONEME_SIZE + index] = 1.;
            }
        };
        set_one(0, 0..9);
        set_one(37, 9..13);
        set_one(14, 13..24);
        set_one(35, 24..30);
        set_one(6, 30..37);
        set_one(37, 37..45);
        set_one(30, 45..60);
        set_one(0, 60..69);

        let result = syntesizer
            .0
            .decode(
                F0_LENGTH,
                PHONEME_SIZE,
                &f0,
                &phoneme,
                StyleId::new(1),
                DEFAULT_HEAVY_INFERENCE_CANCELLABLE,
            )
            .await;

        assert!(result.is_ok(), "{result:?}");
        assert_eq!(result.unwrap().len(), F0_LENGTH * WAVE_SAMPLES_PER_FRAME);
    }

    #[rstest]
    #[tokio::test]
    async fn predict_sing_f0_works() {
        let syntesizer = super::nonblocking::Synthesizer::builder(
            crate::nonblocking::Onnxruntime::from_test_util_data()
                .await
                .unwrap(),
        )
        .acceleration_mode(AccelerationMode::Cpu)
        .build()
        .unwrap();
        syntesizer
            .load_voice_model(&crate::nonblocking::VoiceModelFile::sample().await.unwrap())
            .perform()
            .await
            .unwrap();

        // 「テスト」という文章に対応する入力
        let phoneme_vector = ndarray::array![0, 37, 14, 35, 6, 37, 30, 0];
        let note_vector = ndarray::array![0, 30, 30, 40, 40, 50, 50, 0];

        let sing_teacher_style_id = StyleId::new(6000);
        let result = syntesizer
            .0
            .status
            .predict_sing_f0::<BlockingThreadPool>(
                phoneme_vector.clone(),
                note_vector,
                sing_teacher_style_id,
            )
            .await;

        assert!(result.is_ok(), "{result:?}");
        assert_eq!(result.unwrap().len(), phoneme_vector.len());
    }

    #[rstest]
    #[tokio::test]
    async fn predict_sing_volume_works() {
        let syntesizer = super::nonblocking::Synthesizer::builder(
            crate::nonblocking::Onnxruntime::from_test_util_data()
                .await
                .unwrap(),
        )
        .acceleration_mode(AccelerationMode::Cpu)
        .build()
        .unwrap();
        syntesizer
            .load_voice_model(&crate::nonblocking::VoiceModelFile::sample().await.unwrap())
            .perform()
            .await
            .unwrap();

        // 「テスト」という文章に対応する入力
        let phoneme_vector = ndarray::array![0, 37, 14, 35, 6, 37, 30, 0];
        let note_vector = ndarray::array![0, 30, 30, 40, 40, 50, 50, 0];
        let f0_vector = ndarray::array![0., 5.905218, 5.905218, 0., 0., 5.565851, 5.565851, 0.];

        let sing_teacher_style_id = StyleId::new(6000);
        let result = syntesizer
            .0
            .status
            .predict_sing_volume::<BlockingThreadPool>(
                phoneme_vector.clone(),
                note_vector,
                f0_vector,
                sing_teacher_style_id,
            )
            .await;

        assert!(result.is_ok(), "{result:?}");
        assert_eq!(result.unwrap().len(), phoneme_vector.len());
    }

    #[rstest]
    #[tokio::test]
    async fn sf_decode_works() {
        let syntesizer = super::nonblocking::Synthesizer::builder(
            crate::nonblocking::Onnxruntime::from_test_util_data()
                .await
                .unwrap(),
        )
        .acceleration_mode(AccelerationMode::Cpu)
        .build()
        .unwrap();
        syntesizer
            .load_voice_model(&crate::nonblocking::VoiceModelFile::sample().await.unwrap())
            .perform()
            .await
            .unwrap();

        // 「テスト」という文章に対応する入力
        const F0_LENGTH: usize = 69;
        let mut f0 = [0.; F0_LENGTH];
        f0[9..24].fill(5.905218);
        f0[37..60].fill(5.565851);

        let mut volume = [0.; F0_LENGTH];
        volume[9..24].fill(0.5);
        volume[24..37].fill(0.2);
        volume[37..60].fill(1.0);

        let mut phoneme = [0; F0_LENGTH];
        let mut set_one = |index, range| {
            for i in range {
                phoneme[i] = index;
            }
        };
        set_one(0, 0..9);
        set_one(37, 9..13);
        set_one(14, 13..24);
        set_one(35, 24..30);
        set_one(6, 30..37);
        set_one(37, 37..45);
        set_one(30, 45..60);
        set_one(0, 60..69);

        let sf_decode_style_id = StyleId::new(3000);
        let result = syntesizer
            .0
            .status
            .sf_decode::<BlockingThreadPool>(
                ndarray::arr1(&phoneme),
                ndarray::arr1(&f0),
                ndarray::arr1(&volume),
                sf_decode_style_id,
                DEFAULT_HEAVY_INFERENCE_CANCELLABLE,
            )
            .await;

        assert!(result.is_ok(), "{result:?}");
        assert_eq!(result.unwrap().len(), F0_LENGTH * WAVE_SAMPLES_PER_FRAME);
    }

    type TextConsonantVowelData = [(
        &'static [(&'static str, &'static str, &'static str)],
        NonZero<usize>,
    )];

    // [([(テキスト, 母音, 子音), ...], アクセントの位置), ...] の形式
    const TEXT_CONSONANT_VOWEL_DATA1: &TextConsonantVowelData = &[
        (
            &[("コ", "k", "o"), ("レ", "r", "e"), ("ワ", "w", "a")],
            non_zero!(3usize),
        ),
        (
            &[
                ("テ", "t", "e"),
                ("ス", "s", "U"),
                ("ト", "t", "o"),
                ("デ", "d", "e"),
                ("ス", "s", "U"),
            ],
            non_zero!(1usize),
        ),
    ];

    const TEXT_CONSONANT_VOWEL_DATA2: &TextConsonantVowelData = &[
        (
            &[("コ", "k", "o"), ("レ", "r", "e"), ("ワ", "w", "a")],
            non_zero!(1usize),
        ),
        (
            &[
                ("テ", "t", "e"),
                ("ス", "s", "U"),
                ("ト", "t", "o"),
                ("デ", "d", "e"),
                ("ス", "s", "U"),
            ],
            non_zero!(3usize),
        ),
    ];

    #[rstest]
    #[case(
        Input::Japanese("これはテストです"),
        TEXT_CONSONANT_VOWEL_DATA1,
        "コレワ'/テ'_ストデ_ス"
    )]
    #[case(
        Input::Kana("コ'レワ/テ_スト'デ_ス"),
        TEXT_CONSONANT_VOWEL_DATA2,
        "コ'レワ/テ_スト'デ_ス"
    )]
    #[tokio::test]
    async fn create_audio_query_works(
        #[case] input: Input,
        #[case] expected_text_consonant_vowel_data: &TextConsonantVowelData,
        #[case] expected_kana_text: &str,
    ) {
        let syntesizer = super::nonblocking::Synthesizer::builder(
            crate::nonblocking::Onnxruntime::from_test_util_data()
                .await
                .unwrap(),
        )
        .text_analyzer(
            crate::nonblocking::OpenJtalk::new(OPEN_JTALK_DIC_DIR)
                .await
                .unwrap(),
        )
        .acceleration_mode(AccelerationMode::Cpu)
        .build()
        .unwrap();

        let model = &crate::nonblocking::VoiceModelFile::sample().await.unwrap();
        syntesizer.load_voice_model(model).perform().await.unwrap();

        let query = match input {
            Input::Kana(input) => {
                syntesizer
                    .create_audio_query_from_kana(input, StyleId::new(0))
                    .await
            }
            Input::Japanese(input) => syntesizer.create_audio_query(input, StyleId::new(0)).await,
        }
        .unwrap();

        assert_eq!(
            query.accent_phrases.len(),
            expected_text_consonant_vowel_data.len()
        );

        for (accent_phrase, (text_consonant_vowel_slice, accent_pos)) in std::iter::zip(
            query.accent_phrases,
            expected_text_consonant_vowel_data.iter().copied(),
        ) {
            assert_eq!(accent_phrase.moras.len(), text_consonant_vowel_slice.len());
            assert_eq!(accent_phrase.accent, accent_pos);

            for (mora, (text, consonant, vowel)) in std::iter::zip(
                accent_phrase.moras,
                text_consonant_vowel_slice.iter().copied(),
            ) {
                assert_eq!(mora.text, text);
                // NOTE: 子音の長さが必ず非ゼロになるテストケースを想定している
                assert_ne!(
                    mora.consonant_length,
                    Some(tf32::ZERO),
                    "expected mora.consonant_length is not Some(0.0), but got Some(0.0)."
                );
                assert_eq!(mora.consonant, Some(consonant.parse().unwrap()));
                assert_eq!(mora.vowel, vowel.parse().unwrap());
                // NOTE: 母音の長さが必ず非ゼロになるテストケースを想定している
                assert_ne!(
                    mora.vowel_length, 0.,
                    "expected mora.vowel_length is not 0.0, but got 0.0."
                );
            }
        }

        assert_eq!(query.kana.as_deref(), Some(expected_kana_text));
    }

    #[rstest]
    #[case(Input::Japanese("これはテストです"), TEXT_CONSONANT_VOWEL_DATA1)]
    #[case(Input::Kana("コ'レワ/テ_スト'デ_ス"), TEXT_CONSONANT_VOWEL_DATA2)]
    #[tokio::test]
    async fn crate_accent_phrases_works(
        #[case] input: Input,
        #[case] expected_text_consonant_vowel_data: &TextConsonantVowelData,
    ) {
        let syntesizer = super::nonblocking::Synthesizer::builder(
            crate::nonblocking::Onnxruntime::from_test_util_data()
                .await
                .unwrap(),
        )
        .text_analyzer(
            crate::nonblocking::OpenJtalk::new(OPEN_JTALK_DIC_DIR)
                .await
                .unwrap(),
        )
        .acceleration_mode(AccelerationMode::Cpu)
        .build()
        .unwrap();

        let model = &crate::nonblocking::VoiceModelFile::sample().await.unwrap();
        syntesizer.load_voice_model(model).perform().await.unwrap();

        let accent_phrases = match input {
            Input::Kana(input) => {
                syntesizer
                    .create_accent_phrases_from_kana(input, StyleId::new(0))
                    .await
            }
            Input::Japanese(input) => {
                syntesizer
                    .create_accent_phrases(input, StyleId::new(0))
                    .await
            }
        }
        .unwrap();

        assert_eq!(
            accent_phrases.len(),
            expected_text_consonant_vowel_data.len()
        );

        for (accent_phrase, (text_consonant_vowel_slice, accent_pos)) in std::iter::zip(
            accent_phrases,
            expected_text_consonant_vowel_data.iter().copied(),
        ) {
            assert_eq!(accent_phrase.moras.len(), text_consonant_vowel_slice.len());
            assert_eq!(accent_phrase.accent, accent_pos);

            for (mora, (text, consonant, vowel)) in std::iter::zip(
                accent_phrase.moras,
                text_consonant_vowel_slice.iter().copied(),
            ) {
                assert_eq!(mora.text, text);
                // NOTE: 子音の長さが必ず非ゼロになるテストケースを想定している
                assert_ne!(
                    mora.consonant_length,
                    Some(tf32::ZERO),
                    "expected mora.consonant_length is not Some(0.0), but got Some(0.0)."
                );
                assert_eq!(mora.consonant, Some(consonant.parse().unwrap()));
                assert_eq!(mora.vowel, vowel.parse().unwrap());
                // NOTE: 母音の長さが必ず非ゼロになるテストケースを想定している
                assert_ne!(
                    mora.vowel_length, 0.,
                    "expected mora.vowel_length is not 0.0, but got 0.0."
                );
            }
        }
    }

    #[rstest]
    #[tokio::test]
    async fn create_accent_phrases_works_for_japanese_commas_and_periods() {
        let syntesizer = super::nonblocking::Synthesizer::builder(
            crate::nonblocking::Onnxruntime::from_test_util_data()
                .await
                .unwrap(),
        )
        .text_analyzer(
            crate::nonblocking::OpenJtalk::new(OPEN_JTALK_DIC_DIR)
                .await
                .unwrap(),
        )
        .acceleration_mode(AccelerationMode::Cpu)
        .build()
        .unwrap();

        let model = &crate::nonblocking::VoiceModelFile::sample().await.unwrap();
        syntesizer.load_voice_model(model).perform().await.unwrap();

        let accent_phrases = syntesizer
            .create_accent_phrases("同じ、文章、です。完全に、同一です。", StyleId::new(1))
            .await
            .unwrap();
        assert_eq!(accent_phrases.len(), 5);

        // 入力テキストに「、」や「。」などの句読点が含まれていたときに
        // AccentPhraseの pause_mora に期待する値をテスト

        assert!(
            accent_phrases[0].pause_mora.is_some(),
            "accent_phrases[0].pause_mora is None"
        );
        assert!(
            accent_phrases[1].pause_mora.is_some(),
            "accent_phrases[1].pause_mora is None"
        );
        assert!(
            accent_phrases[2].pause_mora.is_some(),
            "accent_phrases[2].pause_mora is None"
        );
        assert!(
            accent_phrases[3].pause_mora.is_some(),
            "accent_phrases[3].pause_mora is None"
        );
        assert!(
            accent_phrases[4].pause_mora.is_none(), // 文末の句読点は削除される
            "accent_phrases[4].pause_mora is not None"
        );

        for accent_phrase in accent_phrases.iter().take(4) {
            let pause_mora = accent_phrase.pause_mora.clone().unwrap();
            assert_eq!(pause_mora.text, "、");
            assert_eq!(pause_mora.consonant, None);
            assert_eq!(pause_mora.consonant_length, None);
            assert_eq!(pause_mora.vowel, "pau".parse().unwrap());
            assert_ne!(
                pause_mora.vowel_length, 0.0,
                "pause_mora.vowel_length should not be 0.0",
            );
        }
    }

    #[rstest]
    #[tokio::test]
    async fn mora_length_works() {
        let syntesizer = super::nonblocking::Synthesizer::builder(
            crate::nonblocking::Onnxruntime::from_test_util_data()
                .await
                .unwrap(),
        )
        .text_analyzer(
            crate::nonblocking::OpenJtalk::new(OPEN_JTALK_DIC_DIR)
                .await
                .unwrap(),
        )
        .acceleration_mode(AccelerationMode::Cpu)
        .build()
        .unwrap();

        let model = &crate::nonblocking::VoiceModelFile::sample().await.unwrap();
        syntesizer.load_voice_model(model).perform().await.unwrap();

        let accent_phrases = syntesizer
            .create_accent_phrases("これはテストです", StyleId::new(0))
            .await
            .unwrap();

        let modified_accent_phrases = syntesizer
            .replace_phoneme_length(&accent_phrases, StyleId::new(1))
            .await
            .unwrap();

        // NOTE: 一つでも母音の長さが変わっていれば、動作しているとみなす
        assert!(
            any_mora_param_changed(
                &accent_phrases,
                &modified_accent_phrases,
                |Mora { vowel_length, .. }| vowel_length,
            ),
            "mora_length() does not work: mora.vowel_length is not changed.",
        );
    }

    #[rstest]
    #[tokio::test]
    async fn mora_pitch_works() {
        let syntesizer = super::nonblocking::Synthesizer::builder(
            crate::nonblocking::Onnxruntime::from_test_util_data()
                .await
                .unwrap(),
        )
        .text_analyzer(
            crate::nonblocking::OpenJtalk::new(OPEN_JTALK_DIC_DIR)
                .await
                .unwrap(),
        )
        .acceleration_mode(AccelerationMode::Cpu)
        .build()
        .unwrap();

        let model = &crate::nonblocking::VoiceModelFile::sample().await.unwrap();
        syntesizer.load_voice_model(model).perform().await.unwrap();

        let accent_phrases = syntesizer
            .create_accent_phrases("これはテストです", StyleId::new(0))
            .await
            .unwrap();

        let modified_accent_phrases = syntesizer
            .replace_mora_pitch(&accent_phrases, StyleId::new(1))
            .await
            .unwrap();

        // NOTE: 一つでも音高が変わっていれば、動作しているとみなす
        assert!(
            any_mora_param_changed(
                &accent_phrases,
                &modified_accent_phrases,
                |Mora { pitch, .. }| pitch
            ),
            "mora_pitch() does not work: mora.pitch is not changed.",
        );
    }

    #[rstest]
    #[tokio::test]
    async fn mora_data_works() {
        let syntesizer = super::nonblocking::Synthesizer::builder(
            crate::nonblocking::Onnxruntime::from_test_util_data()
                .await
                .unwrap(),
        )
        .text_analyzer(
            crate::nonblocking::OpenJtalk::new(OPEN_JTALK_DIC_DIR)
                .await
                .unwrap(),
        )
        .acceleration_mode(AccelerationMode::Cpu)
        .build()
        .unwrap();

        let model = &crate::nonblocking::VoiceModelFile::sample().await.unwrap();
        syntesizer.load_voice_model(model).perform().await.unwrap();

        let accent_phrases = syntesizer
            .create_accent_phrases("これはテストです", StyleId::new(0))
            .await
            .unwrap();

        let modified_accent_phrases = syntesizer
            .replace_mora_data(&accent_phrases, StyleId::new(1))
            .await
            .unwrap();

        // NOTE: 一つでも音高が変わっていれば、動作しているとみなす
        assert!(
            any_mora_param_changed(
                &accent_phrases,
                &modified_accent_phrases,
                |Mora { pitch, .. }| pitch,
            ),
            "mora_data() does not work: mora.pitch is not changed.",
        );
        // NOTE: 一つでも母音の長さが変わっていれば、動作しているとみなす
        assert!(
            any_mora_param_changed(
                &accent_phrases,
                &modified_accent_phrases,
                |Mora { vowel_length, .. }| vowel_length,
            ),
            "mora_data() does not work: mora.vowel_length is not changed.",
        );
    }

    fn any_mora_param_changed<T: PartialEq>(
        before: &[AccentPhrase],
        after: &[AccentPhrase],
        param: fn(&Mora) -> &T,
    ) -> bool {
        std::iter::zip(before, after)
            .flat_map(|(before, after)| std::iter::zip(&before.moras, &after.moras))
            .any(|(before, after)| param(before) != param(after))
    }

    enum Input {
        Japanese(&'static str),
        Kana(&'static str),
    }

    #[tokio::test]
    async fn create_sing_methods_works() {
        let synthesizer = super::nonblocking::Synthesizer::builder(
            crate::nonblocking::Onnxruntime::from_test_util_data()
                .await
                .unwrap(),
        )
        .acceleration_mode(AccelerationMode::Cpu)
        .build()
        .unwrap();

        let model = &crate::nonblocking::VoiceModelFile::sample().await.unwrap();
        synthesizer.load_voice_model(model).perform().await.unwrap();

        let score = &Score {
            notes: vec![
                note("①", None, 15, ""),
                note("②", Some(60), 45, "ド"),
                note("③", Some(62), 45, "レ"),
                note("④", Some(64), 45, "ミ"),
                note("⑤", None, 15, ""),
            ],
        };

        let num_total_frames = score
            .notes
            .iter()
            .map(|&Note { frame_length, .. }| typeshare::usize_from_u53_saturated(frame_length))
            .sum::<usize>();

        let frame_audio_query = synthesizer
            .create_sing_frame_audio_query(score, 6000.into())
            .await
            .unwrap();

        assert_eq!(24000, frame_audio_query.output_sampling_rate.get().get());
        assert!(!frame_audio_query.output_stereo);

        assert_eq!(
            ["pau", "d", "o", "r", "e", "m", "i", "pau"],
            *frame_audio_query
                .phonemes
                .iter()
                .map(|FramePhoneme { phoneme, .. }| phoneme.to_string())
                .collect::<Vec<_>>()
        );

        assert_eq!(
            ["①", "②", "②", "③", "③", "④", "④", "⑤"],
            *frame_audio_query
                .phonemes
                .iter()
                .map(|FramePhoneme { note_id, .. }| &*note_id.as_ref().unwrap().0)
                .collect::<Vec<_>>()
        );

        assert!(
            [
                num_total_frames,
                frame_audio_query
                    .phonemes
                    .iter()
                    .map(
                        |&FramePhoneme { frame_length, .. }| typeshare::usize_from_u53_saturated(
                            frame_length
                        )
                    )
                    .sum::<usize>(),
                frame_audio_query.f0.len(),
                frame_audio_query.volume.len(),
            ]
            .into_iter()
            .all_equal()
        );

        let f0s = synthesizer
            .create_sing_frame_f0(score, &frame_audio_query, 6000.into())
            .await
            .unwrap();

        assert_eq!(num_total_frames, f0s.len());

        let volumes = synthesizer
            .create_sing_frame_volume(score, &frame_audio_query, 6000.into())
            .await
            .unwrap();

        assert_eq!(num_total_frames, volumes.len());

        let wav = synthesizer
            .frame_synthesis(&frame_audio_query, 3000.into())
            .perform()
            .await
            .unwrap();

        let wav_params = waveadapter::header::read_wav_header(Cursor::new(&*wav)).unwrap();

        assert_eq!(
            WavParams {
                fmt: FmtChunk {
                    format_code: 1,
                    channels: 1,
                    sample_rate: 24000,
                    byte_rate: (24000 * mem::size_of::<i16>()) as _,
                    block_align: mem::align_of::<i16>() as _,
                    bits_per_sample: i16::BITS as _,
                    extension: None,
                },
                fact: None,
                ds64_sample_count: None,
                data_offset: WAV_PREFIX_LEN as _,
                data_length: (num_total_frames * WAVE_SAMPLES_PER_FRAME * mem::size_of::<i16>())
                    as _,
                chunks_before: vec![],
                chunks_after: vec![],
            },
            wav_params,
        );
        assert_eq!(
            wav_params.data_offset + wav_params.data_length,
            wav.len() as u64,
        );

        fn note(id: &str, key: Option<u8>, frame_length: u32, lyric: &str) -> Note {
            Note {
                id: Some(NoteId(id.into())),
                key: key.map(|key| key.try_into().unwrap()),
                frame_length: frame_length.into(),
                lyric: lyric.parse().unwrap(),
            }
        }
    }

    #[rstest]
    #[tokio::test]
    async fn nonblocking_render_equivalent() {
        let synthesizer = super::nonblocking::Synthesizer::builder(
            crate::nonblocking::Onnxruntime::from_test_util_data()
                .await
                .unwrap(),
        )
        .text_analyzer(
            crate::nonblocking::OpenJtalk::new(OPEN_JTALK_DIC_DIR)
                .await
                .unwrap(),
        )
        .acceleration_mode(AccelerationMode::Cpu)
        .build()
        .unwrap();
        let synthesizer = Arc::new(synthesizer);

        let model = &crate::nonblocking::VoiceModelFile::sample().await.unwrap();
        synthesizer.load_voice_model(model).perform().await.unwrap();

        let audio_query = synthesizer
            .create_audio_query("これはテストです", StyleId::new(302))
            .await
            .unwrap();

        let expected_wav = synthesizer
            .synthesis(&audio_query, StyleId::new(302))
            .perform()
            .await
            .unwrap();

        let feat = synthesizer
            .create_audio_feature(&audio_query, StyleId::new(302))
            .perform()
            .await
            .unwrap();
        let pcm = synthesizer.render(&feat).await.unwrap();
        let actual_wav = wav_from_s16le(
            &pcm,
            audio_query.output_sampling_rate.get().get(),
            audio_query.output_stereo,
        );

        assert_eq!(expected_wav, actual_wav);
    }

    #[rstest]
    #[tokio::test]
    async fn blocking_render_equivalent() {
        let synthesizer = super::blocking::Synthesizer::builder(
            crate::blocking::Onnxruntime::from_test_util_data().unwrap(),
        )
        .text_analyzer(crate::blocking::OpenJtalk::new(OPEN_JTALK_DIC_DIR).unwrap())
        .acceleration_mode(AccelerationMode::Cpu)
        .build()
        .unwrap();
        let synthesizer = Arc::new(synthesizer);

        let model = &crate::blocking::VoiceModelFile::sample().unwrap();
        synthesizer.load_voice_model(model).perform().unwrap();

        let audio_query = synthesizer
            .create_audio_query("これはテストです", StyleId::new(302))
            .unwrap();

        let expected_wav = synthesizer
            .synthesis(&audio_query, StyleId::new(302))
            .perform()
            .unwrap();

        let feat = synthesizer
            .create_audio_feature(&audio_query, StyleId::new(302))
            .perform()
            .unwrap();
        let pcm = synthesizer.render(&feat).unwrap();
        let actual_wav = wav_from_s16le(
            &pcm,
            audio_query.output_sampling_rate.get().get(),
            audio_query.output_stereo,
        );

        assert_eq!(expected_wav, actual_wav);
    }

    #[rstest]
    #[tokio::test]
    async fn nonblocking_streaming_synthesis_preserve_length() {
        let synthesizer = super::nonblocking::Synthesizer::builder(
            crate::nonblocking::Onnxruntime::from_test_util_data()
                .await
                .unwrap(),
        )
        .text_analyzer(
            crate::nonblocking::OpenJtalk::new(OPEN_JTALK_DIC_DIR)
                .await
                .unwrap(),
        )
        .acceleration_mode(AccelerationMode::Cpu)
        .build()
        .unwrap();
        let synthesizer = Arc::new(synthesizer);

        let model = &crate::nonblocking::VoiceModelFile::sample().await.unwrap();
        synthesizer.load_voice_model(model).perform().await.unwrap();

        let audio_query = synthesizer
            .create_audio_query("これはテストです", StyleId::new(302))
            .await
            .unwrap();

        let without_division = synthesizer
            .synthesis(&audio_query, StyleId::new(302))
            .perform()
            .await
            .unwrap();

        let with_division = synthesizer
            .streaming_synthesis(&audio_query, StyleId::new(302))
            .perform()
            .await
            .unwrap()
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .map(|chunk| chunk.unwrap())
            .collect::<Vec<_>>()
            .into_iter()
            .flatten()
            .collect::<Vec<_>>();

        assert_eq!(
            without_division[..WAV_PREFIX_LEN],
            with_division[..WAV_PREFIX_LEN],
        );
        assert_eq!(without_division.len(), with_division.len());
    }

    #[rstest]
    #[tokio::test]
    async fn blocking_streaming_synthesis_preserve_length() {
        let synthesizer = super::blocking::Synthesizer::builder(
            crate::blocking::Onnxruntime::from_test_util_data().unwrap(),
        )
        .text_analyzer(crate::blocking::OpenJtalk::new(OPEN_JTALK_DIC_DIR).unwrap())
        .acceleration_mode(AccelerationMode::Cpu)
        .build()
        .unwrap();
        let synthesizer = Arc::new(synthesizer);

        let model = &crate::blocking::VoiceModelFile::sample().unwrap();
        synthesizer.load_voice_model(model).perform().unwrap();

        let audio_query = synthesizer
            .create_audio_query("これはテストです", StyleId::new(302))
            .unwrap();

        let without_division = synthesizer
            .synthesis(&audio_query, StyleId::new(302))
            .perform()
            .unwrap();

        let with_division = synthesizer
            .streaming_synthesis(&audio_query, StyleId::new(302))
            .perform()
            .unwrap()
            .collect::<Vec<_>>()
            .into_iter()
            .map(|chunk| chunk.unwrap())
            .collect::<Vec<_>>()
            .into_iter()
            .flatten()
            .collect::<Vec<_>>();

        assert_eq!(
            without_division[..WAV_PREFIX_LEN],
            with_division[..WAV_PREFIX_LEN],
        );
        assert_eq!(without_division.len(), with_division.len());
    }

    #[rstest]
    #[tokio::test]
    async fn nonblocking_streaming_synthesis_correct_hint() {
        let synthesizer = super::nonblocking::Synthesizer::builder(
            crate::nonblocking::Onnxruntime::from_test_util_data()
                .await
                .unwrap(),
        )
        .text_analyzer(
            crate::nonblocking::OpenJtalk::new(OPEN_JTALK_DIC_DIR)
                .await
                .unwrap(),
        )
        .acceleration_mode(AccelerationMode::Cpu)
        .build()
        .unwrap();
        let synthesizer = Arc::new(synthesizer);

        let model = &crate::nonblocking::VoiceModelFile::sample().await.unwrap();
        synthesizer.load_voice_model(model).perform().await.unwrap();

        let audio_query = synthesizer
            .create_audio_query("これはテストです", StyleId::new(302))
            .await
            .unwrap();

        let mut wav_stream = synthesizer
            .streaming_synthesis(&audio_query, StyleId::new(302))
            .perform()
            .await
            .unwrap();

        let size_hint = wav_stream.size_hint();

        let mut expected_count = size_hint.0 as i32;
        while let Some(Ok(_)) = wav_stream.next().await {
            expected_count -= 1;
            assert_eq!(expected_count, wav_stream.size_hint().0 as i32);
        }
        assert_eq!(expected_count, 0);
    }

    #[rstest]
    #[tokio::test]
    async fn blocking_streaming_synthesis_correct_hint() {
        let synthesizer = super::blocking::Synthesizer::builder(
            crate::blocking::Onnxruntime::from_test_util_data().unwrap(),
        )
        .text_analyzer(crate::blocking::OpenJtalk::new(OPEN_JTALK_DIC_DIR).unwrap())
        .acceleration_mode(AccelerationMode::Cpu)
        .build()
        .unwrap();

        let synthesizer = Arc::new(synthesizer);

        let model = &crate::blocking::VoiceModelFile::sample().unwrap();
        synthesizer.load_voice_model(model).perform().unwrap();

        let audio_query = synthesizer
            .create_audio_query("これはテストです", StyleId::new(302))
            .unwrap();

        let mut wav_stream = synthesizer
            .streaming_synthesis(&audio_query, StyleId::new(302))
            .perform()
            .unwrap();

        let size_hint = wav_stream.size_hint();

        let mut expected_count = size_hint.0 as i32;
        while let Some(Ok(_)) = wav_stream.next() {
            expected_count -= 1;
            assert_eq!(expected_count, wav_stream.size_hint().0 as i32);
        }
        assert_eq!(expected_count, 0);
    }
}
