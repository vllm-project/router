//! Media content parts of an OpenAI chat message. Each transport decides
//! which kinds it accepts; the names are parsed here only.

use serde_json::Value;

/// What kind of input a media part carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MediaModality {
    Image,
    Audio,
    Video,
}

/// A chat content part's `type`, for the media types the router handles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MediaPartKind {
    ImageUrl,
    VideoUrl,
    AudioUrl,
    InputAudio,
    ImageEmbeds,
    VideoEmbeds,
    AudioEmbeds,
}

impl MediaPartKind {
    /// The part's `type` string.
    pub fn type_name(self) -> &'static str {
        match self {
            Self::ImageUrl => "image_url",
            Self::VideoUrl => "video_url",
            Self::AudioUrl => "audio_url",
            Self::InputAudio => "input_audio",
            Self::ImageEmbeds => "image_embeds",
            Self::VideoEmbeds => "video_embeds",
            Self::AudioEmbeds => "audio_embeds",
        }
    }

    pub fn modality(self) -> MediaModality {
        match self {
            Self::ImageUrl | Self::ImageEmbeds => MediaModality::Image,
            Self::VideoUrl | Self::VideoEmbeds => MediaModality::Video,
            Self::AudioUrl | Self::InputAudio | Self::AudioEmbeds => MediaModality::Audio,
        }
    }

    /// Precomputed embeddings rather than media the worker preprocesses.
    pub fn is_embeds(self) -> bool {
        matches!(
            self,
            Self::ImageEmbeds | Self::VideoEmbeds | Self::AudioEmbeds
        )
    }

    /// The embeds part that replaces this media once it is encoded.
    pub fn embeds(self) -> Self {
        match self.modality() {
            MediaModality::Image => Self::ImageEmbeds,
            MediaModality::Video => Self::VideoEmbeds,
            MediaModality::Audio => Self::AudioEmbeds,
        }
    }
}

/// The media kind of a content part; `None` for text and unknown types.
pub fn media_part_kind(part: &Value) -> Option<MediaPartKind> {
    Some(match part.get("type")?.as_str()? {
        "image_url" => MediaPartKind::ImageUrl,
        "video_url" => MediaPartKind::VideoUrl,
        "audio_url" => MediaPartKind::AudioUrl,
        "input_audio" => MediaPartKind::InputAudio,
        "image_embeds" => MediaPartKind::ImageEmbeds,
        "video_embeds" => MediaPartKind::VideoEmbeds,
        "audio_embeds" => MediaPartKind::AudioEmbeds,
        _ => return None,
    })
}

#[cfg(all(test, feature = "cpu", feature = "ready"))]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn kinds_round_trip_their_type_names() {
        for kind in [
            MediaPartKind::ImageUrl,
            MediaPartKind::VideoUrl,
            MediaPartKind::AudioUrl,
            MediaPartKind::InputAudio,
            MediaPartKind::ImageEmbeds,
            MediaPartKind::VideoEmbeds,
            MediaPartKind::AudioEmbeds,
        ] {
            assert_eq!(
                media_part_kind(&json!({"type": kind.type_name()})),
                Some(kind)
            );
            assert_eq!(kind.embeds().modality(), kind.modality());
            assert!(kind.embeds().is_embeds());
        }
        assert_eq!(media_part_kind(&json!({"type": "text"})), None);
        assert_eq!(media_part_kind(&json!({"type": 1})), None);
        assert_eq!(media_part_kind(&json!({})), None);
        assert_eq!(
            MediaPartKind::InputAudio.embeds(),
            MediaPartKind::AudioEmbeds
        );
    }
}
