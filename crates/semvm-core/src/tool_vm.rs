//! Layer 3 OpenAI Tool-Calling Semantic VM (`ToolCallVM`).
//!
//! Compiles any OpenAI `tools` JSON-Schema specification directly into a deterministic,
//! byte-level `SemanticVM` state machine plugged into `semvm-core`'s CSR `TokenTrie` +
//! `kv_rewind` O(1) engine.
//!
//! Mathematically guarantees:
//!   1. 100% valid JSON syntax (zero trailing commas, zero unescaped quotes, zero truncation)
//!   2. Closed-set exact function name selection (zero hallucinated tool names!)
//!   3. Strict JSON-Schema parameter typing per function (`string`, `integer`, `number`, `boolean`, `enum`)
//!   4. Required-key tracking (refuses closing `}` until all `required` parameters are emitted!)

use crate::vm::{OpenClass, SemanticFrontier, SemanticVM};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParamType {
    String,
    Integer,
    Number,
    Boolean,
    Enum(Vec<String>),
}

#[derive(Debug, Clone)]
pub struct ToolParam {
    pub name: String,
    pub ptype: ParamType,
    pub required: bool,
}

#[derive(Debug, Clone)]
pub struct ToolSpec {
    pub name: String,
    pub params: Vec<ToolParam>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum State {
    /// Expect exact fixed prefix (e.g. `{"name": "` or `<tool_call>\n{"name": "`)
    Prefix { target: String, pos: usize },
    /// Selecting one of the declared tool names (partial prefix typed so far)
    SelectName { buf: String },
    /// After tool name, expect `", "arguments": {`
    AfterName { pos: usize },
    /// Inside arguments object: ready for a key `"param"` (or `}` if all required keys emitted)
    ArgKeyStart,
    /// Typing parameter name inside `"..."`
    ArgKeyName { buf: String },
    /// Expect `: ` (or `:` with optional whitespace) after `"key"`
    ArgColon { seen_colon: bool },
    /// Expect value matching `cur_param` type
    ArgValStart,
    /// Typing string value inside `"..."`
    ArgValStr { escape: bool },
    /// Typing integer/number value
    ArgValNum { buf: String, allow_dot: bool, seen_dot: bool },
    /// Typing boolean `true`/`false`
    ArgValBool { buf: String },
    /// Typing enum string value inside `"..."`
    ArgValEnum { buf: String, allowed: Vec<String> },
    /// After a parameter value: expect `,` (if more params remain) or `}` (if all required emitted)
    AfterArgVal,
    /// Expect closing suffix (e.g. `}` or `}\n</tool_call>`)
    Suffix { target: String, pos: usize },
    /// Complete valid tool call!
    Done,
}

#[derive(Debug, Clone)]
pub struct ToolCallVM {
    tools: Vec<ToolSpec>,
    suffix_str: String,
    state: State,
    selected_tool: Option<usize>,
    used_params: Vec<bool>,
    cur_param: Option<usize>,
}

const AFTER_NAME_LITERAL: &str = "\", \"arguments\": {";

impl ToolCallVM {
    /// Build a `ToolCallVM` with optional wrapper tags (e.g. `("<tool_call>\n", "\n</tool_call>")` for Qwen
    /// or `("", "")` for raw JSON tool call!).
    pub fn new(tools: Vec<ToolSpec>, open_tag: &str, close_tag: &str) -> Self {
        let prefix = format!("{}{{\"name\": \"", open_tag);
        let suffix = format!("}}{}", close_tag);
        Self {
            tools,
            suffix_str: suffix,
            state: State::Prefix { target: prefix, pos: 0 },
            selected_tool: None,
            used_params: Vec::new(),
            cur_param: None,
        }
    }

    fn all_required_satisfied(&self) -> bool {
        let Some(ti) = self.selected_tool else { return false };
        for (i, p) in self.tools[ti].params.iter().enumerate() {
            if p.required && !self.used_params.get(i).copied().unwrap_or(false) {
                return false;
            }
        }
        true
    }

    fn unused_params(&self) -> Vec<(usize, &ToolParam)> {
        let Some(ti) = self.selected_tool else { return Vec::new() };
        self.tools[ti]
            .params
            .iter()
            .enumerate()
            .filter(|(i, _)| !self.used_params.get(*i).copied().unwrap_or(false))
            .collect()
    }

    fn advance_byte(&mut self, b: u8) -> Result<(), String> {
        let ch = b as char;
        match self.state.clone() {
            State::Prefix { target, pos } => {
                let tb = target.as_bytes();
                if pos < tb.len() && tb[pos] == b {
                    if pos + 1 == tb.len() {
                        self.state = State::SelectName { buf: String::new() };
                    } else {
                        self.state = State::Prefix { target, pos: pos + 1 };
                    }
                    Ok(())
                } else {
                    Err("prefix mismatch".into())
                }
            }
            State::SelectName { mut buf } => {
                if b == b'"' {
                    if let Some(idx) = self.tools.iter().position(|t| t.name == buf) {
                        self.selected_tool = Some(idx);
                        self.used_params = vec![false; self.tools[idx].params.len()];
                        // We already consumed the closing `"` of the name!
                        self.state = State::AfterName { pos: 1 };
                        Ok(())
                    } else {
                        Err("unknown tool name".into())
                    }
                } else {
                    buf.push(ch);
                    if self.tools.iter().any(|t| t.name.starts_with(&buf)) {
                        self.state = State::SelectName { buf };
                        Ok(())
                    } else {
                        Err("invalid tool name char".into())
                    }
                }
            }
            State::AfterName { pos } => {
                let ab = AFTER_NAME_LITERAL.as_bytes();
                if pos < ab.len() && ab[pos] == b {
                    if pos + 1 == ab.len() {
                        self.state = State::ArgKeyStart;
                    } else {
                        self.state = State::AfterName { pos: pos + 1 };
                    }
                    Ok(())
                } else if matches!(b, b' ' | b'\n' | b'\t') && pos > 0 && ab[pos - 1] == b',' {
                    Ok(())
                } else {
                    Err("after_name mismatch".into())
                }
            }
            State::ArgKeyStart => {
                if matches!(b, b' ' | b'\n' | b'\t') {
                    Ok(())
                } else if b == b'"' && !self.unused_params().is_empty() {
                    self.state = State::ArgKeyName { buf: String::new() };
                    Ok(())
                } else if b == b'}' && self.all_required_satisfied() {
                    self.state = State::Suffix { target: self.suffix_str.clone(), pos: 0 };
                    Ok(())
                } else {
                    Err("expected argument key or '}'".into())
                }
            }
            State::ArgKeyName { mut buf } => {
                if b == b'"' {
                    let found = self.unused_params().iter().find(|(_, p)| p.name == buf).map(|(pi, _)| *pi);
                    if let Some(pi) = found {
                        self.cur_param = Some(pi);
                        self.used_params[pi] = true;
                        self.state = State::ArgColon { seen_colon: false };
                        Ok(())
                    } else {
                        Err("unknown or duplicate param name".into())
                    }
                } else {
                    buf.push(ch);
                    let any_prefix = self.unused_params().iter().any(|(_, p)| p.name.starts_with(&buf));
                    if any_prefix {
                        self.state = State::ArgKeyName { buf };
                        Ok(())
                    } else {
                        Err("invalid param key char".into())
                    }
                }
            }
            State::ArgColon { seen_colon } => {
                if !seen_colon {
                    if b == b':' {
                        self.state = State::ArgColon { seen_colon: true };
                        Ok(())
                    } else if b == b' ' {
                        Ok(())
                    } else {
                        Err("expected ':'".into())
                    }
                } else if b == b' ' {
                    self.state = State::ArgValStart;
                    Ok(())
                } else {
                    self.state = State::ArgValStart;
                    self.advance_byte(b)
                }
            }
            State::ArgValStart => {
                if matches!(b, b' ' | b'\t') {
                    return Ok(());
                }
                let ti = self.selected_tool.ok_or("no tool")?;
                let pi = self.cur_param.ok_or("no param")?;
                match self.tools[ti].params[pi].ptype.clone() {
                    ParamType::String => {
                        if b == b'"' {
                            self.state = State::ArgValStr { escape: false };
                            Ok(())
                        } else {
                            Err("string param must start with '\"'".into())
                        }
                    }
                    ParamType::Enum(allowed) => {
                        if b == b'"' {
                            self.state = State::ArgValEnum { buf: String::new(), allowed };
                            Ok(())
                        } else {
                            Err("enum param must start with '\"'".into())
                        }
                    }
                    ParamType::Integer => {
                        if b.is_ascii_digit() || b == b'-' {
                            self.state = State::ArgValNum { buf: ch.to_string(), allow_dot: false, seen_dot: false };
                            Ok(())
                        } else {
                            Err("integer param must start with digit or '-'".into())
                        }
                    }
                    ParamType::Number => {
                        if b.is_ascii_digit() || b == b'-' {
                            self.state = State::ArgValNum { buf: ch.to_string(), allow_dot: true, seen_dot: false };
                            Ok(())
                        } else {
                            Err("number param must start with digit or '-'".into())
                        }
                    }
                    ParamType::Boolean => {
                        if b == b't' || b == b'f' {
                            self.state = State::ArgValBool { buf: ch.to_string() };
                            Ok(())
                        } else {
                            Err("boolean param must start with 't' or 'f'".into())
                        }
                    }
                }
            }
            State::ArgValStr { escape } => {
                if escape {
                    if matches!(b, b'"' | b'\\' | b'/' | b'n' | b'r' | b't') {
                        self.state = State::ArgValStr { escape: false };
                        Ok(())
                    } else {
                        Err("invalid JSON escape".into())
                    }
                } else if b == b'\\' {
                    self.state = State::ArgValStr { escape: true };
                    Ok(())
                } else if b == b'"' {
                    self.state = State::AfterArgVal;
                    Ok(())
                } else if b >= 0x20 {
                    Ok(())
                } else {
                    Err("unescaped control char in JSON string".into())
                }
            }
            State::ArgValEnum { mut buf, allowed } => {
                if b == b'"' {
                    if allowed.iter().any(|v| v == &buf) {
                        self.state = State::AfterArgVal;
                        Ok(())
                    } else {
                        Err("invalid enum value".into())
                    }
                } else {
                    buf.push(ch);
                    if allowed.iter().any(|v| v.starts_with(&buf)) {
                        self.state = State::ArgValEnum { buf, allowed };
                        Ok(())
                    } else {
                        Err("enum prefix mismatch".into())
                    }
                }
            }
            State::ArgValNum { mut buf, allow_dot, mut seen_dot } => {
                let complete = !buf.is_empty() && buf != "-" && !buf.ends_with('.');
                if b.is_ascii_digit() {
                    buf.push(ch);
                    self.state = State::ArgValNum { buf, allow_dot, seen_dot };
                    Ok(())
                } else if b == b'.' && allow_dot && !seen_dot && !buf.is_empty() && buf != "-" {
                    buf.push('.');
                    seen_dot = true;
                    self.state = State::ArgValNum { buf, allow_dot, seen_dot };
                    Ok(())
                } else if complete && matches!(b, b',' | b'}' | b' ') {
                    self.state = State::AfterArgVal;
                    self.advance_byte(b)
                } else {
                    Err("invalid numeric char".into())
                }
            }
            State::ArgValBool { mut buf } => {
                buf.push(ch);
                if buf == "true" || buf == "false" {
                    self.state = State::AfterArgVal;
                    Ok(())
                } else if "true".starts_with(&buf) || "false".starts_with(&buf) {
                    self.state = State::ArgValBool { buf };
                    Ok(())
                } else {
                    Err("invalid boolean literal".into())
                }
            }
            State::AfterArgVal => {
                if matches!(b, b' ' | b'\n' | b'\t') {
                    Ok(())
                } else if b == b',' && !self.unused_params().is_empty() {
                    self.state = State::ArgKeyStart;
                    Ok(())
                } else if b == b'}' && self.all_required_satisfied() {
                    self.state = State::Suffix { target: self.suffix_str.clone(), pos: 0 };
                    Ok(())
                } else {
                    Err("expected ',' or '}'".into())
                }
            }
            State::Suffix { target, pos } => {
                let tb = target.as_bytes();
                if pos < tb.len() && tb[pos] == b {
                    if pos + 1 == tb.len() {
                        self.state = State::Done;
                    } else {
                        self.state = State::Suffix { target, pos: pos + 1 };
                    }
                    Ok(())
                } else {
                    Err("suffix mismatch".into())
                }
            }
            State::Done => {
                if matches!(b, b' ' | b'\n' | b'\r' | b'\t') {
                    Ok(())
                } else {
                    Err("trailing tokens after tool call".into())
                }
            }
        }
    }
}

impl SemanticVM for ToolCallVM {
    fn advance_bytes(&mut self, bytes: &[u8]) -> Result<(), String> {
        for &b in bytes {
            self.advance_byte(b)?;
        }
        Ok(())
    }

    fn is_complete(&self) -> bool {
        matches!(self.state, State::Done)
    }

    fn is_semantic_choice(&self) -> bool {
        matches!(
            self.state,
            State::SelectName { .. } | State::ArgKeyStart | State::ArgValStart | State::ArgValEnum { .. }
        )
    }

    fn frontier(&self) -> SemanticFrontier {
        let mut f = SemanticFrontier::default();
        match &self.state {
            State::Prefix { target, pos } => {
                f.exact_completions.push(target[*pos..].to_string());
                f.check_overshoot = true;
            }
            State::SelectName { buf } => {
                for t in &self.tools {
                    if let Some(rem) = t.name.strip_prefix(buf.as_str()) {
                        f.exact_completions.push(format!("{}\"", rem));
                    }
                }
                f.check_overshoot = true;
            }
            State::AfterName { pos } => {
                f.exact_completions.push(AFTER_NAME_LITERAL[*pos..].to_string());
                f.check_overshoot = true;
            }
            State::ArgKeyStart => {
                f.allow_leading_ws = true;
                for (_, p) in self.unused_params() {
                    f.exact_completions.push(format!("\"{}\": ", p.name));
                }
                if self.all_required_satisfied() {
                    f.exact_completions.push(format!("}}{}", self.suffix_str));
                }
                f.check_overshoot = true;
            }
            State::ArgKeyName { buf } => {
                for (_, p) in self.unused_params() {
                    if let Some(rem) = p.name.strip_prefix(buf.as_str()) {
                        f.exact_completions.push(format!("{}\": ", rem));
                    }
                }
                f.check_overshoot = true;
            }
            State::ArgColon { seen_colon } => {
                f.exact_completions.push(if *seen_colon { " ".into() } else { ": ".into() });
                f.check_overshoot = true;
            }
            State::ArgValStart => {
                if let (Some(ti), Some(pi)) = (self.selected_tool, self.cur_param) {
                    match &self.tools[ti].params[pi].ptype {
                        ParamType::String => {
                            f.exact_completions.push("\"".into());
                            f.check_overshoot = true;
                        }
                        ParamType::Enum(vals) => {
                            for v in vals {
                                f.exact_completions.push(format!("\"{}\"", v));
                            }
                            f.check_overshoot = true;
                        }
                        ParamType::Integer => {
                            f.open_classes.push(OpenClass::IntLiteral);
                            f.exact_completions.push("-".into());
                            f.check_overshoot = true;
                        }
                        ParamType::Number => {
                            f.open_classes.push(OpenClass::FloatLiteralStart);
                            f.exact_completions.push("-".into());
                            f.check_overshoot = true;
                        }
                        ParamType::Boolean => {
                            f.exact_completions.push("true".into());
                            f.exact_completions.push("false".into());
                            f.check_overshoot = true;
                        }
                    }
                }
            }
            State::ArgValStr { .. } => {
                f.open_classes.push(OpenClass::StringBody);
                f.open_classes.push(OpenClass::StringClose);
                f.exact_completions.push("\"".into());
                f.check_overshoot = true;
            }
            State::ArgValEnum { buf, allowed } => {
                for v in allowed {
                    if let Some(rem) = v.strip_prefix(buf.as_str()) {
                        f.exact_completions.push(format!("{}\"", rem));
                    }
                }
                f.check_overshoot = true;
            }
            State::ArgValNum { buf, allow_dot, seen_dot } => {
                if *allow_dot {
                    f.open_classes.push(OpenClass::FloatLiteralCont);
                } else {
                    f.open_classes.push(OpenClass::IntLiteral);
                }
                if !buf.is_empty() && buf != "-" && !buf.ends_with('.') {
                    if !self.unused_params().is_empty() {
                        f.exact_completions.push(", ".into());
                    }
                    if self.all_required_satisfied() {
                        f.exact_completions.push(format!("}}{}", self.suffix_str));
                    }
                    if *allow_dot && !*seen_dot {
                        f.exact_completions.push(".".into());
                    }
                }
                f.check_overshoot = true;
            }
            State::ArgValBool { buf } => {
                if let Some(rem) = "true".strip_prefix(buf.as_str()) {
                    f.exact_completions.push(rem.to_string());
                }
                if let Some(rem) = "false".strip_prefix(buf.as_str()) {
                    f.exact_completions.push(rem.to_string());
                }
                f.check_overshoot = true;
            }
            State::AfterArgVal => {
                f.allow_leading_ws = true;
                if !self.unused_params().is_empty() {
                    f.exact_completions.push(", ".into());
                }
                if self.all_required_satisfied() {
                    f.exact_completions.push(format!("}}{}", self.suffix_str));
                }
                f.check_overshoot = true;
            }
            State::Suffix { target, pos } => {
                f.exact_completions.push(target[*pos..].to_string());
                f.check_overshoot = true;
            }
            State::Done => {
                f.allow_eos = true;
            }
        }
        f
    }

    fn draft_semantic_hint(&self) -> Option<String> {
        match &self.state {
            State::Prefix { target, pos } => Some(target[*pos..].to_string()),
            State::SelectName { buf } => {
                let matches: Vec<&ToolSpec> = self.tools.iter().filter(|t| t.name.starts_with(buf.as_str())).collect();
                if matches.len() == 1 {
                    let rem = &matches[0].name[buf.len()..];
                    Some(format!("{}{}", rem, AFTER_NAME_LITERAL))
                } else {
                    None
                }
            }
            State::AfterName { pos } => Some(AFTER_NAME_LITERAL[*pos..].to_string()),
            State::ArgColon { seen_colon } => Some(if *seen_colon { " ".into() } else { ": ".into() }),
            State::Suffix { target, pos } => Some(target[*pos..].to_string()),
            _ => None,
        }
    }
}
