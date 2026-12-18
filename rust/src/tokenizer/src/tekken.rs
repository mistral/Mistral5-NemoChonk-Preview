// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::io::Write;
use std::path::Path;

use serde_json::Value;
use tekken::Tekkenizer;
use tracing::info;

use crate::{AddedTokens, Result, Tokenizer};

#[derive(Debug, Clone)]
struct SpecialToken {
    text: String,
    id: u32,
    is_control: bool,
}

/// Mistral Tekken tokenizer from a `tekken.json` file.
pub struct TekkenTokenizer {
    inner: Tekkenizer,
    special_tokens: Vec<SpecialToken>,
}

fn parse_special_tokens(data: &Value) -> Vec<SpecialToken> {
    let mut tokens = Vec::new();
    let Some(entries) = data.get("special_tokens").and_then(Value::as_array) else {
        return tokens;
    };
    for entry in entries {
        let Some(text) = entry.get("token_str").and_then(Value::as_str) else {
            continue;
        };
        let Some(id) =
            entry.get("rank").and_then(Value::as_u64).and_then(|id| u32::try_from(id).ok())
        else {
            continue;
        };
        if text.is_empty() {
            continue;
        }
        let is_control = entry.get("is_control").and_then(Value::as_bool).unwrap_or(false);
        tokens.push(SpecialToken {
            text: text.to_string(),
            id,
            is_control,
        });
    }
    // Match the longest token first so overlapping spellings prefer the longer one.
    tokens.sort_by(|a, b| b.text.len().cmp(&a.text.len()).then_with(|| a.text.cmp(&b.text)));
    tokens
}

/// Strip model-settings entries the tekken 0.2 parser does not understand.
///
/// Newer Mistral tokenizers use reasoning_effort values and json_schema in
/// model_settings_builder. The tokenizer wrapper only needs the vocabulary and
/// special tokens, so keep the legacy subset the crate parses.
fn normalize_model_settings(data: &mut Value) {
    let Some(builder) = data.get_mut("model_settings_builder").and_then(Value::as_object_mut)
    else {
        return;
    };
    let effort = builder.get("reasoning_effort").and_then(Value::as_object);
    let values = effort
        .and_then(|value| value.get("values"))
        .and_then(Value::as_array)
        .map(|values| {
            values
                .iter()
                .filter_map(Value::as_str)
                .filter(|value| matches!(*value, "none" | "high"))
                .map(str::to_string)
                .collect::<Vec<_>>()
        })
        .filter(|values| !values.is_empty())
        .unwrap_or_else(|| vec!["high".to_string()]);
    let default = effort
        .and_then(|value| value.get("default"))
        .and_then(Value::as_str)
        .filter(|default| values.iter().any(|value| value == default))
        .map(str::to_string)
        .unwrap_or_else(|| values[0].clone());
    let accepts_none = effort
        .and_then(|value| value.get("accepts_none"))
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let normalized = effort.map(|_| {
        serde_json::json!({
            "type": "enum",
            "accepts_none": accepts_none,
            "default": default,
            "values": values,
        })
    });
    builder.clear();
    if let Some(normalized) = normalized {
        builder.insert("reasoning_effort".to_string(), normalized);
    }
}

impl TekkenTokenizer {
    /// Load a Mistral Tekken tokenizer from a `tekken.json` file.
    pub fn new(path: &Path) -> Result<Self> {
        info!(path = %path.display(), "loading tokenizer with Mistral Tekken");

        let content = std::fs::read_to_string(path)
            .map_err(|error| backend!("failed to read {}: {error}", path.display()))?;
        let mut data: Value = serde_json::from_str(&content)
            .map_err(|error| backend!("failed to parse {}: {error}", path.display()))?;
        let special_tokens = parse_special_tokens(&data);
        normalize_model_settings(&mut data);
        let mut temp = tempfile::NamedTempFile::new()
            .map_err(|error| backend!("failed to create temp tekken file: {error}"))?;
        temp.write_all(
            serde_json::to_string(&data)
                .map_err(|error| backend!("failed to serialize tekken data: {error}"))?
                .as_bytes(),
        )
        .map_err(|error| backend!("failed to write temp tekken file: {error}"))?;

        let inner = Tekkenizer::from_file(temp.path()).map_err(|error| {
            backend!(
                "failed to load tekken tokenizer from {}: {error}",
                path.display()
            )
        })?;
        Ok(Self {
            inner,
            special_tokens,
        })
    }

    fn matches_added_token(&self, token: &SpecialToken, added_tokens: AddedTokens) -> bool {
        match added_tokens {
            AddedTokens::All => true,
            AddedTokens::NonSpecial => !token.is_control,
            AddedTokens::None => false,
        }
    }

    fn encode_text(&self, text: &str, added_tokens: AddedTokens) -> Result<Vec<u32>> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        if matches!(added_tokens, AddedTokens::None) || self.special_tokens.is_empty() {
            return self
                .inner
                .encode(text, false, false)
                .map_err(|error| backend!("encoding failed: {error}"));
        }
        let mut ids = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            if let Some(token) = self.special_tokens.iter().find(|token| {
                self.matches_added_token(token, added_tokens)
                    && rest.starts_with(token.text.as_str())
            }) {
                ids.push(token.id);
                rest = &rest[token.text.len()..];
                continue;
            }
            let next = self
                .special_tokens
                .iter()
                .filter(|token| self.matches_added_token(token, added_tokens))
                .filter_map(|token| rest.find(&token.text))
                .min()
                .unwrap_or(rest.len());
            let (chunk, tail) = rest.split_at(next);
            if !chunk.is_empty() {
                ids.extend(
                    self.inner
                        .encode(chunk, false, false)
                        .map_err(|error| backend!("encoding failed: {error}"))?,
                );
            }
            rest = tail;
        }
        Ok(ids)
    }
}

impl Tokenizer for TekkenTokenizer {
    fn encode_with(
        &self,
        text: &str,
        add_special_tokens: bool,
        added_tokens: AddedTokens,
    ) -> Result<Vec<u32>> {
        let mut ids = self.encode_text(text, added_tokens)?;
        if add_special_tokens {
            let bos_id = self
                .inner
                .bos_id()
                .map_err(|error| backend!("failed to get BOS token: {error}"))?;
            ids.insert(0, bos_id);
        }
        Ok(ids)
    }

    fn decode(&self, token_ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        let policy = if skip_special_tokens {
            tekken::SpecialTokenPolicy::Ignore
        } else {
            tekken::SpecialTokenPolicy::Keep
        };
        self.inner
            .decode(token_ids, policy)
            .map_err(|error| backend!("decoding failed: {error}"))
    }

    fn token_to_id(&self, token: &str) -> Option<u32> {
        if let Some(entry) = self.special_tokens.iter().find(|entry| entry.text == token) {
            return Some(entry.id);
        }
        // tekken-rs exposes `get_control_token` for special tokens. Try that first,
        // then fall back to encoding.
        self.inner.get_control_token(token).ok().or_else(|| {
            let ids = self.encode_ordinary(token).ok()?;
            if ids.len() == 1 { Some(ids[0]) } else { None }
        })
    }

    fn id_to_token(&self, id: u32) -> Option<String> {
        self.inner.id_to_piece(id).ok()
    }

    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    fn is_special_id(&self, token_id: u32) -> bool {
        self.inner.is_special_token(token_id)
    }
}

#[cfg(test)]
mod tests {
    use base64::Engine as _;
    use tekken::config::TokenizerVersion;
    use tekken::{SpecialTokenInfo, TokenInfo};

    use super::*;

    fn test_tokenizer() -> TekkenTokenizer {
        let vocab = (0_u8..=255)
            .map(|byte| TokenInfo {
                rank: byte as usize,
                token_bytes: base64::engine::general_purpose::STANDARD.encode([byte]),
                token_str: None,
            })
            .collect();
        let special_tokens = vec![SpecialTokenInfo {
            rank: 0,
            token_str: "<control>".to_string(),
            is_control: true,
        }];
        let inner = Tekkenizer::new(
            vocab,
            &special_tokens,
            r"(?s).",
            257,
            1,
            TokenizerVersion::V3,
            None,
        )
        .expect("build Tekken tokenizer");
        TekkenTokenizer {
            inner,
            special_tokens: vec![SpecialToken {
                text: "<control>".to_string(),
                id: 0,
                is_control: true,
            }],
        }
    }

    #[test]
    fn ordinary_ignores_special_spellings() {
        let tokenizer = test_tokenizer();
        let text = "user <control> text";
        let control_id = tokenizer.token_to_id("<control>").unwrap();
        let ordinary_ids = tokenizer.encode_ordinary(text).unwrap();

        assert_eq!(control_id, 0);
        assert!(!ordinary_ids.contains(&control_id));
        assert!(tokenizer.encode(text, false).unwrap().contains(&control_id));
        assert_eq!(tokenizer.decode(&ordinary_ids, false).unwrap(), text);
    }
}
