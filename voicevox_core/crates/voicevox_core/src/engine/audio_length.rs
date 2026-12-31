use std::{fmt::Display, num::NonZero};

use crate::FRAME_RATE;

#[derive(Clone, Copy, Debug)]
pub struct AudioSegmentation {
    pub start_offset_in_secs: f64,
    pub segment_length_in_secs: f64,
    /// 最初の区間だけの長さ（秒）。`None`なら`segment_length_in_secs`と同じ。
    pub first_segment_length_in_secs: Option<f64>,
    /// `Some`なら、区間を「最初の長さ → 最初の長さ → `segment_length_in_secs` → その2倍 → …」と大きくしていき、
    /// この長さ（秒）で頭打ちにする。`None`なら従来どおり2番目以降は`segment_length_in_secs`で一定。
    pub max_segment_length_in_secs: Option<f64>,
}

// FIXME: 受理する範囲についてテストを書く
impl AudioSegmentation {
    /// `start_offset_in_secs`と`segment_length_in_secs`が`frame_length`に対して受理してよければそれぞれをフレーム数に変換し、そうでなければパニックする。
    ///
    /// # Panics
    ///
    /// - [`Self::try_to_frames`]が失敗したらパニックする。
    #[track_caller]
    pub(crate) fn to_frames(self, frame_length: usize) -> (usize, NonZero<usize>) {
        match self.try_to_frames(frame_length) {
            Ok(frames) => frames,
            Err(err) => panic!("{err}"),
        }
    }

    /// `start_offset_in_secs`と`segment_length_in_secs`が`frame_length`に対して受理してよければそれぞれをフレーム数に変換し、そうでなければエラーを返す。
    ///
    /// # Errors
    ///
    /// - <code>[start_offset_in_secs] * [FRAME_RATE]</code>が`0.0`以上`frame_length`以下でなければ[`InvalidAudioSegmentationError::StartOffsetOutOfBounds`]。
    /// - <code>[segment_length_in_secs] * [FRAME_RATE]</code>が`0.5`を超えていなければ[`InvalidAudioSegmentationError::SegmentLengthTooShort`]。
    ///
    /// [start_offset_in_secs]: Self::start_offset_in_secs
    /// [segment_length_in_secs]: Self::segment_length_in_secs
    fn try_to_frames(
        self,
        frame_length: usize,
    ) -> Result<(usize, NonZero<usize>), InvalidAudioSegmentationError> {
        let start_offset_in_frames = to_frame_length(self.start_offset_in_secs);
        let start_offset_in_frames = if ((0.)..=frame_length as _).contains(&start_offset_in_frames)
        {
            start_offset_in_frames.round_ties_even() as _
        } else {
            return Err(InvalidAudioSegmentationError::StartOffsetOutOfBounds { frame_length });
        };

        #[expect(clippy::cast_nan_to_int)]
        const _: () = assert!(f64::NAN as usize == 0);
        const _: () = assert!(-1.0 as usize == 0);
        let Ok(segment_length_in_frame): Result<NonZero<usize>, _> =
            (to_frame_length(self.segment_length_in_secs).round_ties_even() as usize).try_into()
        else {
            return Err(InvalidAudioSegmentationError::SegmentLengthTooShort);
        };
        if let Some(first) = self.first_segment_length_in_secs
            && NonZero::<usize>::try_from(to_frame_length(first).round_ties_even() as usize).is_err()
        {
            return Err(InvalidAudioSegmentationError::SegmentLengthTooShort);
        }
        if let Some(max) = self.max_segment_length_in_secs
            && !(to_frame_length(max).round_ties_even() as usize >= segment_length_in_frame.get())
        {
            return Err(InvalidAudioSegmentationError::MaxSegmentLengthTooShort);
        }

        return Ok((start_offset_in_frames, segment_length_in_frame));

        const fn to_frame_length(secs: f64) -> f64 {
            secs * FRAME_RATE
        }
    }

    /// 最初の区間のフレーム数。`first_segment_length_in_secs`が`None`なら`segment_frames`を返す。
    ///
    /// # Panics
    ///
    /// <code>first_segment_length_in_secs * [FRAME_RATE]</code>が`0.5`を超えていなければパニックする。
    #[track_caller]
    pub(crate) fn first_segment_frames(self, segment_frames: NonZero<usize>) -> NonZero<usize> {
        match self.first_segment_length_in_secs {
            None => segment_frames,
            Some(secs) => NonZero::try_from((secs * FRAME_RATE).round_ties_even() as usize)
                .unwrap_or_else(|_| panic!("{}", InvalidAudioSegmentationError::SegmentLengthTooShort)),
        }
    }

    /// 区間を大きくしていくときの上限のフレーム数。`max_segment_length_in_secs`が`None`なら`None`。
    ///
    /// 受理されるかは[`Self::try_to_frames`]で確かめておくこと。
    pub(crate) fn max_segment_frames(self) -> Option<usize> {
        self.max_segment_length_in_secs
            .map(|secs| (secs * FRAME_RATE).round_ties_even() as usize)
    }

    pub fn validate(self, frame_length: usize) -> Result<(), impl Display> {
        self.try_to_frames(frame_length).map(|_| ())
    }
}

impl Default for AudioSegmentation {
    fn default() -> Self {
        Self {
            start_offset_in_secs: 0.0,
            segment_length_in_secs: 0.3,
            first_segment_length_in_secs: None,
            max_segment_length_in_secs: None,
        }
    }
}

#[derive(derive_more::Display)]
enum InvalidAudioSegmentationError {
    #[display(
        "`start_offset` in frames must be positive and must not exceed the length of the audio \
         ({frame_length} frames; approx. {approx_secs} seconds)",
        approx_secs = (*frame_length as f64 / FRAME_RATE) as f32,
    )]
    StartOffsetOutOfBounds { frame_length: usize },

    #[display("`segment_length * {FRAME_RATE}` must be greater than `0.5`")]
    SegmentLengthTooShort,

    #[display("`max_segment_length` must not be shorter than `segment_length`")]
    MaxSegmentLengthTooShort,
}
