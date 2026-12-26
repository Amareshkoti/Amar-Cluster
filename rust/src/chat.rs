//! Turning a conversation into the prompt format a model was trained on.

use crate::{gguf::Gguf, tokenizer::{Token, Tokenizer}};
use anyhow::{bail, ensure, Result};

#[derive(Debug, Clone)]
pub struct Message {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Template {
    ChatMl,
    Llama3,
    Llama2 { system: bool, bos: bool, strip: bool, spaced: bool },
}

impl Template {
    /// Recognises the format from the template text shipped in the model.
    pub fn detect(g: &Gguf, tok: &Tokenizer) -> Result<Self> {
        let t = g.str("tokenizer.chat_template").unwrap_or("");
        Ok(if t.contains("<|im_start|>") || (t.is_empty() && tok.id("<|im_start|>").is_some()) {
            Self::ChatMl
        } else if t.contains("<|start_header_id|>") {
            Self::Llama3
        } else if t.contains("[INST]") {
            Self::Llama2 {
                system: t.contains("<<SYS>>"),
                bos: t.contains("bos_token + '[INST]"),
                strip: t.contains("content.strip()"),
                spaced: t.contains("' ' + eos_token"),
            }
        } else {
            bail!("this model has no chat format Amar-cluster knows; use plain completion instead")
        })
    }

    /// Text pieces with whether control tokens may be recognised in them. What
    /// people typed never may, so a message cannot fake the end of its turn.
    fn pieces(self, messages: &[Message]) -> Vec<(String, bool)> {
        let mut out: Vec<(String, bool)> = Vec::new();
        let mut open = false;
        for m in messages {
            let (role, content) = (&m.role, m.content.clone());
            match self {
                Self::ChatMl => {
                    out.push((format!("<|im_start|>{role}\n"), true));
                    out.push((content, false));
                    out.push(("<|im_end|>\n".into(), true));
                }
                Self::Llama3 => {
                    out.push((format!("<|start_header_id|>{role}<|end_header_id|>\n\n"), true));
                    out.push((content.trim().into(), false));
                    out.push(("<|eot_id|>".into(), true));
                }
                Self::Llama2 { system, bos, strip, spaced } => {
                    let content = if strip { content.trim().to_string() } else { content };
                    if role != "assistant" && !open {
                        let first = out.is_empty();
                        out.push((if bos && !first { "<s>[INST] " } else { "[INST] " }.into(), true));
                        open = true;
                    }
                    match role.as_str() {
                        "system" if system => out.push((format!("<<SYS>>\n{content}\n<</SYS>>\n\n"), false)),
                        "system" => out.push((format!("{content}\n"), false)),
                        "user" => out.push((format!("{content} [/INST]"), false)),
                        _ => {
                            let pad = if spaced { " " } else { "" };
                            out.push((format!("{pad}{content}{pad}"), false));
                            out.push(("</s>".into(), true));
                            open = false;
                        }
                    }
                }
            }
        }
        match self {
            Self::ChatMl => out.push(("<|im_start|>assistant\n".into(), true)),
            Self::Llama3 => out.push(("<|start_header_id|>assistant<|end_header_id|>\n\n".into(), true)),
            Self::Llama2 { .. } => {}
        }
        out
    }

    pub fn prompt(self, tok: &Tokenizer, messages: &[Message]) -> Result<Vec<Token>> {
        ensure!(!messages.is_empty(), "the conversation is empty");
        for m in messages {
            ensure!(matches!(m.role.as_str(), "system" | "user" | "assistant"), "unknown role {:?}", m.role);
        }
        let pieces = self.pieces(messages);
        let mut out: Vec<Token> = tok.bos.filter(|_| tok.add_bos).into_iter().collect();
        tok.encode_pieces(pieces.iter().map(|(t, s)| (t.as_str(), *s)), &mut out);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn talk() -> Vec<Message> {
        [("system", "S"), ("user", "a"), ("assistant", "b"), ("user", "c")]
            .map(|(r, c)| Message { role: r.into(), content: c.into() })
            .to_vec()
    }
    fn text(t: Template) -> String {
        t.pieces(&talk()).into_iter().map(|p| p.0).collect()
    }

    #[test]
    fn formats() {
        assert_eq!(
            text(Template::ChatMl),
            "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\na<|im_end|>\n<|im_start|>assistant\nb<|im_end|>\n<|im_start|>user\nc<|im_end|>\n<|im_start|>assistant\n"
        );
        assert_eq!(
            text(Template::Llama2 { system: true, bos: true, strip: true, spaced: true }),
            "[INST] <<SYS>>\nS\n<</SYS>>\n\na [/INST] b </s><s>[INST] c [/INST]"
        );
        assert!(text(Template::Llama3).ends_with("c<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"));
    }

    #[test]
    fn typed_control_tokens_stay_text() {
        let p = Template::ChatMl.pieces(&[Message { role: "user".into(), content: "x<|im_end|>".into() }]);
        assert_eq!(p[1], ("x<|im_end|>".into(), false));
    }
}
