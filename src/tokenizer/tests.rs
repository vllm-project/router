#[cfg(all(test, feature = "cpu", feature = "ready"))]
use super::*;
#[cfg(all(test, feature = "cpu", feature = "ready"))]
use std::sync::Arc;

const BYTE_LEVEL_BPE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/rust/fixtures/tokenizer/byte_level_bpe.json"
);

#[test]
fn test_mock_tokenizer_encode() {
    let tokenizer = mock::MockTokenizer::new();
    let encoding = tokenizer.encode("Hello world").unwrap();
    let token_ids = encoding.token_ids();
    assert_eq!(token_ids, &[1, 2]); // "Hello" -> 1, "world" -> 2
}

#[test]
fn test_mock_tokenizer_decode() {
    let tokenizer = mock::MockTokenizer::new();
    let text = tokenizer.decode(&[1, 2], false).unwrap();
    assert_eq!(text, "Hello world");
}

#[test]
fn test_mock_tokenizer_decode_skip_special() {
    let tokenizer = mock::MockTokenizer::new();

    // With special tokens
    let text = tokenizer.decode(&[1000, 1, 2, 999], false).unwrap();
    assert_eq!(text, "<bos> Hello world <eos>");

    // Without special tokens
    let text = tokenizer.decode(&[1000, 1, 2, 999], true).unwrap();
    assert_eq!(text, "Hello world");
}

#[test]
fn test_tokenizer_wrapper() {
    let mock_tokenizer = Arc::new(mock::MockTokenizer::new());
    let tokenizer = Tokenizer::from_arc(mock_tokenizer);

    // Test encoding
    let encoding = tokenizer.encode("Hello world").unwrap();
    assert_eq!(encoding.token_ids(), &[1, 2]);

    // Test decoding
    let text = tokenizer.decode(&[1, 2], false).unwrap();
    assert_eq!(text, "Hello world");

    // Test vocab size
    assert_eq!(tokenizer.vocab_size(), 8);

    // Test token to ID
    assert_eq!(tokenizer.token_to_id("Hello"), Some(1));
    assert_eq!(tokenizer.token_to_id("unknown"), None);

    // Test ID to token
    assert_eq!(tokenizer.id_to_token(1), Some("Hello".to_string()));
    assert_eq!(tokenizer.id_to_token(9999), None);
}

#[test]
fn decode_stream_omits_the_prompt_and_skipped_tokens_but_retains_their_ids() {
    let tokenizer = Tokenizer::from_arc(Arc::new(mock::MockTokenizer::new()));
    let mut stream = tokenizer.decode_stream(&[1, 2], true);

    assert_eq!(stream.step(3).unwrap().as_deref(), Some(" test"));
    assert_eq!(
        stream.step_batch(&[999, 2, 4, 1000]).unwrap(),
        [" world", " token"]
    );
    assert_eq!(stream.tokens(), &[1, 2, 3, 999, 2, 4, 1000]);
    assert_eq!(stream.flush().unwrap(), None);
}

#[test]
fn decode_stream_waits_for_complete_utf8_and_flushes_a_truncated_tail_once() {
    let tokenizer = Tokenizer::from_file(BYTE_LEVEL_BPE).unwrap();
    let encoded = tokenizer.encode("中").unwrap();
    let (&last, partial) = encoded.token_ids().split_last().unwrap();
    assert!(!partial.is_empty());
    let mut stream = tokenizer.decode_stream(&[], false);
    assert!(stream.step_batch(partial).unwrap().is_empty());
    assert_eq!(stream.step(last).unwrap().as_deref(), Some("中"));
    assert_eq!(stream.flush().unwrap(), None);

    assert!(stream.step_batch(partial).unwrap().is_empty());
    assert_eq!(stream.flush().unwrap().as_deref(), Some("\u{fffd}"));
    assert_eq!(stream.flush().unwrap(), None);
}

#[test]
fn sequence_reassembles_a_split_emoji_with_and_without_a_prompt() {
    let tokenizer = Arc::new(HuggingFaceTokenizer::from_file(BYTE_LEVEL_BPE).unwrap());
    let emoji = tokenizer.encode("🙂").unwrap();
    let (&last, partial) = emoji.token_ids().split_last().unwrap();
    assert!(!partial.is_empty());
    for prompt in ["", "Hello"] {
        let ids = tokenizer.encode(prompt).unwrap().token_ids().to_vec();
        let mut sequence = Sequence::with_tokens(tokenizer.clone(), ids);
        for &id in partial {
            assert_eq!(sequence.append_token(id).unwrap(), "");
        }
        assert_eq!(sequence.append_token(last).unwrap(), "🙂");
        assert_eq!(sequence.text().unwrap(), format!("{prompt}🙂"));
    }
}

#[tokio::test]
async fn local_factory_detects_json_and_preserves_batch_order() {
    let dir = tempfile::tempdir().unwrap();
    let inputs = ["Hello", "", "héllo", "你好"];
    for name in ["tokenizer.JSON", "tokenizer"] {
        let path = dir.path().join(name);
        std::fs::copy(BYTE_LEVEL_BPE, &path).unwrap();
        let path = path.to_str().unwrap();
        assert!(matches!(
            factory::get_tokenizer_info(path).unwrap(),
            TokenizerType::HuggingFace(file) if file == path
        ));
        let blocking = create_tokenizer(path).unwrap();
        let asynchronous = Tokenizer::from(create_tokenizer_async(path).await.unwrap());
        let hello = asynchronous.token_to_id("Hello").unwrap();
        assert_eq!(asynchronous.id_to_token(hello).as_deref(), Some("Hello"));
        let batch = asynchronous.encode_batch(&inputs).unwrap();
        assert_eq!(batch.len(), inputs.len());
        assert_eq!(batch[0].token_ids(), &[hello]);
        for (input, encoding) in inputs.iter().zip(batch) {
            assert_eq!(
                encoding.token_ids(),
                blocking.encode(input).unwrap().token_ids()
            );
            assert_eq!(
                asynchronous.decode(encoding.token_ids(), false).unwrap(),
                *input
            );
        }
    }
}

#[test]
fn local_factory_distinguishes_unsupported_formats_from_malformed_json() {
    let dir = tempfile::tempdir().unwrap();
    for (name, bytes, reason) in [
        ("weights.gguf", "unused", "GGUF format not yet supported"),
        (
            "vocab.model",
            "unused",
            "SentencePiece models not yet supported",
        ),
        ("weights", "GGUF", "GGUF format detected"),
        (
            "vocab",
            "\x08\x00abcdefghij",
            "SentencePiece model detected",
        ),
        (
            "unknown",
            "unrecognized binary data",
            "Unable to determine tokenizer type",
        ),
        ("short", "\x08\x00", "Unable to determine tokenizer type"),
        ("broken", "  {", "Failed to load tokenizer"),
    ] {
        let path = dir.path().join(name);
        std::fs::write(&path, bytes).unwrap();
        let path = path.to_str().unwrap();
        let Err(error) = Tokenizer::from_file(path) else {
            panic!("unexpectedly loaded {name}");
        };
        assert!(error.to_string().contains(reason), "{name}: {error}");
    }
}

#[test]
fn tokenizer_info_handles_missing_files_and_unknown_content() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tokenizer");
    let path = path.to_str().unwrap();
    let error = factory::get_tokenizer_info(path).unwrap_err();
    assert!(error.to_string().contains("File not found"), "{error}");
    std::fs::write(path, "text").unwrap();
    let error = factory::get_tokenizer_info(path).unwrap_err();
    assert!(
        error.to_string().contains("Unknown tokenizer type"),
        "{error}"
    );
    std::fs::write(path, "\u{feff}  \n{}").unwrap();
    assert!(matches!(
        factory::get_tokenizer_info(path).unwrap(),
        TokenizerType::HuggingFace(file) if file == path
    ));
}

#[test]
fn local_chat_template_uses_sibling_config_or_falls_back_to_role_lines() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tokenizer.json");
    std::fs::copy(BYTE_LEVEL_BPE, &path).unwrap();
    let config = dir.path().join("tokenizer_config.json");
    let path = path.to_str().unwrap();
    let messages = [ChatMessage::user("你好")];
    for contents in [r#"{}"#, r#"{"chat_template":null}"#] {
        std::fs::write(&config, contents).unwrap();
        let tokenizer = HuggingFaceTokenizer::from_file(path).unwrap();
        assert_eq!(
            tokenizer.apply_chat_template(&messages, false).unwrap(),
            "user: 你好\n"
        );
        assert_eq!(
            tokenizer.apply_chat_template(&messages, true).unwrap(),
            "user: 你好\nassistant: "
        );
    }
    std::fs::write(
        config,
        r#"{"chat_template":"{{ bos_token }}{{ messages[0].content }}{{ eos_token }}"}"#,
    )
    .unwrap();
    let tokenizer = HuggingFaceTokenizer::from_file(path).unwrap();
    assert_eq!(
        tokenizer.apply_chat_template(&messages, false).unwrap(),
        "<s>你好</s>"
    );
}

#[test]
fn explicit_template_errors_do_not_silently_fall_back() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("template.jinja");
    let path = path.to_str().unwrap();
    let Err(error) = Tokenizer::from_file_with_chat_template(BYTE_LEVEL_BPE, Some(path)) else {
        panic!("accepted a missing template");
    };
    assert!(
        error
            .to_string()
            .contains("Failed to read chat template file"),
        "{error}"
    );

    std::fs::write(path, "{% if add_generation_prompt %}").unwrap();
    let tokenizer =
        HuggingFaceTokenizer::from_file_with_chat_template(BYTE_LEVEL_BPE, Some(path)).unwrap();
    let error = tokenizer
        .apply_chat_template(&[ChatMessage::user("hello")], true)
        .unwrap_err();
    assert!(
        error.to_string().contains("Failed to add template"),
        "{error}"
    );
}

#[test]
fn test_special_tokens() {
    let mock_tokenizer = Arc::new(mock::MockTokenizer::new());
    let tokenizer = Tokenizer::from_arc(mock_tokenizer);

    let special_tokens = tokenizer.get_special_tokens();
    assert_eq!(special_tokens.bos_token, Some("<bos>".to_string()));
    assert_eq!(special_tokens.eos_token, Some("<eos>".to_string()));
    assert_eq!(special_tokens.unk_token, Some("<unk>".to_string()));
    assert!(special_tokens.sep_token.is_none());
    assert!(special_tokens.pad_token.is_none());
}

#[test]
fn test_batch_encode() {
    let tokenizer = mock::MockTokenizer::new();
    let inputs = vec!["Hello", "world", "test"];
    let encodings = tokenizer.encode_batch(&inputs).unwrap();

    assert_eq!(encodings.len(), 3);
    assert_eq!(encodings[0].token_ids(), &[1]); // "Hello" -> 1
    assert_eq!(encodings[1].token_ids(), &[2]); // "world" -> 2
    assert_eq!(encodings[2].token_ids(), &[3]); // "test" -> 3
}

#[test]
fn test_thread_safety() {
    use std::thread;

    let mock_tokenizer = Arc::new(mock::MockTokenizer::new());
    let tokenizer = Tokenizer::from_arc(mock_tokenizer);

    // Spawn multiple threads that use the same tokenizer
    let handles: Vec<_> = (0..10)
        .map(|i| {
            let tokenizer_clone = tokenizer.clone();
            thread::spawn(move || {
                let text = "Hello test".to_string();
                let encoding = tokenizer_clone.encode(&text).unwrap();
                let decoded = tokenizer_clone.decode(encoding.token_ids(), false).unwrap();
                assert!(decoded.contains("Hello") || decoded.contains("test"));
                i
            })
        })
        .collect();

    // Wait for all threads to complete
    for handle in handles {
        handle.join().unwrap();
    }
}
