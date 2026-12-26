//! Layer 3 OpenAI Tool-Calling Semantic VM (`ToolCallVM`).
//!
//! Compiles any OpenAI `tools` JSON-Schema specification directly into a deterministic,
//! byte-level `SemanticVM` state machine plugged into `semvm-core`'s CSR `TokenTrie` +
//! `kv_rewind` O(1) engine.
//!
//! Mathematically guarantees:
//!   1. 100% RFC 8259 valid JSON syntax (zero trailing commas, zero leading-zero numbers,
//!      proper `\uXXXX` / `\b` / `\f` escapes, full multibyte UTF-8 support, zero truncation)
//!   2. Closed-set exact function name selection (zero hallucinated tool names!)
//!   3. Strict JSON-Schema parameter typing per function (`string`, `integer`, `number`, `boolean`, `enum`)
//!   4. Required-key tracking (refuses closing `}` until all `required` parameters are emitted!)

use crate::effects::{CapabilityPolicy, EffectSet, ParamRefinement};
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
    pub refinement: ParamRefinement,
}

impl ToolParam {
    pub fn simple(name: impl Into<String>, ptype: ParamType, required: bool) -> Self {
        Self {
            name: name.into(),
            ptype,
            required,
            refinement: ParamRefinement::None,
        }
    }

    pub fn with_refinement(mut self, refinement: ParamRefinement) -> Self {
        self.refinement = refinement;
        self
    }
}

#[derive(Debug, Clone)]
pub struct ToolSpec {
    pub name: String,
    pub params: Vec<ToolParam>,
    /// Blood-inspired typed algebraic effects required by this tool (`needs`).
    pub effects: EffectSet,
    /// Declared typed error variants this tool may return (`fails`).
    pub fails: Vec<String>,
}

impl ToolSpec {
    pub fn pure(name: impl Into<String>, params: Vec<ToolParam>) -> Self {
        Self {
            name: name.into(),
            params,
            effects: EffectSet::PURE,
            fails: Vec::new(),
        }
    }

    pub fn with_effects(mut self, effects: EffectSet) -> Self {
        self.effects = effects;
        self
    }

    pub fn with_fails(mut self, fails: Vec<String>) -> Self {
        self.fails = fails;
        self
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StrEscape {
    None,
    Slash,
    UnicodeHex { rem: u8, acc: u16 }, // remaining hex digits (1..=4) + accumulated UTF-16 code unit
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NumPhase {
    AfterMinus,
    LeadingZero,
    IntDigits,
    AfterDot,
    FracDigits,
    AfterExp,
    AfterExpSign,
    ExpDigits,
}

impl NumPhase {
    fn is_complete(self) -> bool {
        matches!(
            self,
            Self::LeadingZero | Self::IntDigits | Self::FracDigits | Self::ExpDigits
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum State {
    /// Expect exact fixed prefix (e.g. `{"name": "` or `<tool_call>\n{"name": "`)
    Prefix { target: String, pos: usize },
    /// Selecting one of the declared tool names (partial UTF-8 byte prefix typed so far)
    SelectName { buf: Vec<u8> },
    /// After tool name, expect `", "arguments": {`
    AfterName { pos: usize },
    /// Inside arguments object: ready for a key `"param"` (or `}` ONLY if `allow_close && all_required_satisfied`)
    ArgKeyStart { allow_close: bool },
    /// Typing parameter name inside `"..."` (UTF-8 byte prefix)
    ArgKeyName { buf: Vec<u8> },
    /// Expect `: ` (or `:` with optional whitespace) after `"key"`
    ArgColon { seen_colon: bool },
    /// Expect value matching `cur_param` type
    ArgValStart,
    /// Typing RFC 8259 string value inside `"..."` with escape, UTF-8, and byte-level refinement tracking
    ArgValStr { escape: StrEscape, utf8_rem: u8, decoded: Vec<u8> },
    /// Typing RFC 8259 integer/number value with optional `IntRange` prefix-interval enforcement
    ArgValNum { phase: NumPhase, allow_float: bool, buf: Vec<u8> },
    /// Typing boolean `true`/`false`
    ArgValBool { buf: Vec<u8> },
    /// Typing enum string value inside `"..."` (UTF-8 byte prefix)
    ArgValEnum { buf: Vec<u8>, allowed: Vec<String> },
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

/// Canonical RFC 8259 JSON string body escaping for closed-set identifiers & enums (TOOL-02).
fn json_escape_body(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

#[inline]
fn is_escaped_quote(buf: &[u8]) -> bool {
    let mut bs = 0usize;
    for &b in buf.iter().rev() {
        if b == b'\\' {
            bs += 1;
        } else {
            break;
        }
    }
    bs % 2 == 1
}

impl ToolCallVM {
    /// Build a `ToolCallVM` with optional wrapper tags (e.g. `("<tool_call>\n", "\n</tool_call>")` for Qwen
    /// or `("", "")` for raw JSON tool call!).
    pub fn new(tools: Vec<ToolSpec>, open_tag: &str, close_tag: &str) -> Self {
        let escaped_tools: Vec<ToolSpec> = tools
            .into_iter()
            .map(|t| ToolSpec {
                name: json_escape_body(&t.name),
                params: t
                    .params
                    .into_iter()
                    .map(|p| ToolParam {
                        name: json_escape_body(&p.name),
                        ptype: match p.ptype {
                            ParamType::Enum(vals) => {
                                ParamType::Enum(vals.into_iter().map(|v| json_escape_body(&v)).collect())
                            }
                            other => other,
                        },
                        required: p.required,
                        refinement: p.refinement,
                    })
                    .collect(),
                effects: t.effects,
                fails: t.fails,
            })
            .collect();
        let prefix = format!("{}{{\"name\": \"", open_tag);
        let suffix = format!("}}{}", close_tag);
        Self {
            tools: escaped_tools,
            suffix_str: suffix,
            state: State::Prefix { target: prefix, pos: 0 },
            selected_tool: None,
            used_params: Vec::new(),
            cur_param: None,
        }
    }

    /// Blood-inspired Capability-Enforced Constructor: structurally prunes any tool whose
    /// declared `effects` are not a subset of `policy.granted` (or explicitly denied) BEFORE
    /// compiling the DFA frontier — making unauthorized effects mathematically unreachable!
    pub fn with_policy(
        tools: Vec<ToolSpec>,
        policy: &CapabilityPolicy,
        open_tag: &str,
        close_tag: &str,
    ) -> Result<Self, String> {
        let mut allowed = Vec::new();
        let mut denied_reasons = Vec::new();
        for t in tools {
            if policy.allows_tool(&t.name, t.effects) {
                allowed.push(t);
            } else {
                let missing = t.effects.missing_from(policy.granted).to_names().join(",");
                denied_reasons.push(format!("{} (needs: {})", t.name, missing));
            }
        }
        if allowed.is_empty() {
            return Err(format!(
                "capability policy denied all candidate tools [granted={}]: {}",
                policy.granted.to_names().join(","),
                denied_reasons.join("; ")
            ));
        }
        Ok(Self::new(allowed, open_tag, close_tag))
    }

    /// Names of tools currently reachable under this VM's active capability policy.
    pub fn allowed_tool_names(&self) -> Vec<&str> {
        self.tools.iter().map(|t| t.name.as_str()).collect()
    }

    fn current_refinement(&self) -> &ParamRefinement {
        if let (Some(ti), Some(pi)) = (self.selected_tool, self.cur_param) {
            &self.tools[ti].params[pi].refinement
        } else {
            &ParamRefinement::None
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
        match self.state.clone() {
            State::Prefix { target, pos } => {
                let tb = target.as_bytes();
                if pos < tb.len() && tb[pos] == b {
                    if pos + 1 == tb.len() {
                        self.state = State::SelectName { buf: Vec::new() };
                    } else {
                        self.state = State::Prefix { target, pos: pos + 1 };
                    }
                    Ok(())
                } else {
                    Err("prefix mismatch".into())
                }
            }
            State::SelectName { mut buf } => {
                if b == b'"' && !is_escaped_quote(&buf) {
                    if let Some(idx) = self.tools.iter().position(|t| t.name.as_bytes() == buf.as_slice()) {
                        self.selected_tool = Some(idx);
                        self.used_params = vec![false; self.tools[idx].params.len()];
                        // We already consumed the closing `"` of the name!
                        self.state = State::AfterName { pos: 1 };
                        Ok(())
                    } else {
                        Err("unknown tool name".into())
                    }
                } else {
                    buf.push(b);
                    if self.tools.iter().any(|t| t.name.as_bytes().starts_with(&buf)) {
                        self.state = State::SelectName { buf };
                        Ok(())
                    } else {
                        Err("invalid tool name byte".into())
                    }
                }
            }
            State::AfterName { pos } => {
                let ab = AFTER_NAME_LITERAL.as_bytes();
                if pos < ab.len() && ab[pos] == b {
                    if pos + 1 == ab.len() {
                        self.state = State::ArgKeyStart { allow_close: true };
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
            State::ArgKeyStart { allow_close } => {
                if matches!(b, b' ' | b'\n' | b'\t') {
                    Ok(())
                } else if b == b'"' && !self.unused_params().is_empty() {
                    self.state = State::ArgKeyName { buf: Vec::new() };
                    Ok(())
                } else if b == b'}' && allow_close && self.all_required_satisfied() {
                    self.state = State::Suffix { target: self.suffix_str.clone(), pos: 0 };
                    Ok(())
                } else {
                    Err("expected argument key or '}'".into())
                }
            }
            State::ArgKeyName { mut buf } => {
                if b == b'"' && !is_escaped_quote(&buf) {
                    let found = self
                        .unused_params()
                        .iter()
                        .find(|(_, p)| p.name.as_bytes() == buf.as_slice())
                        .map(|(pi, _)| *pi);
                    if let Some(pi) = found {
                        self.cur_param = Some(pi);
                        self.used_params[pi] = true;
                        self.state = State::ArgColon { seen_colon: false };
                        Ok(())
                    } else {
                        Err("unknown or duplicate param name".into())
                    }
                } else {
                    buf.push(b);
                    let any_prefix = self
                        .unused_params()
                        .iter()
                        .any(|(_, p)| p.name.as_bytes().starts_with(&buf));
                    if any_prefix {
                        self.state = State::ArgKeyName { buf };
                        Ok(())
                    } else {
                        Err("invalid param key byte".into())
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
                            self.state = State::ArgValStr {
                                escape: StrEscape::None,
                                utf8_rem: 0,
                                decoded: Vec::new(),
                            };
                            Ok(())
                        } else {
                            Err("string param must start with '\"'".into())
                        }
                    }
                    ParamType::Enum(allowed) => {
                        if b == b'"' {
                            self.state = State::ArgValEnum { buf: Vec::new(), allowed };
                            Ok(())
                        } else {
                            Err("enum param must start with '\"'".into())
                        }
                    }
                    ParamType::Integer => {
                        let phase = if b == b'-' {
                            NumPhase::AfterMinus
                        } else if b == b'0' {
                            NumPhase::LeadingZero
                        } else if (b'1'..=b'9').contains(&b) {
                            NumPhase::IntDigits
                        } else {
                            return Err("integer param must start with digit or '-'".into());
                        };
                        let buf = vec![b];
                        if let ParamRefinement::IntRange { min, max } = self.current_refinement() {
                            let s = std::str::from_utf8(&buf).unwrap_or("");
                            if !ParamRefinement::int_prefix_can_reach(s, *min, *max) {
                                return Err("integer prefix cannot reach declared [min, max] range".into());
                            }
                        }
                        self.state = State::ArgValNum {
                            phase,
                            allow_float: false,
                            buf,
                        };
                        Ok(())
                    }
                    ParamType::Number => {
                        let phase = if b == b'-' {
                            NumPhase::AfterMinus
                        } else if b == b'0' {
                            NumPhase::LeadingZero
                        } else if (b'1'..=b'9').contains(&b) {
                            NumPhase::IntDigits
                        } else {
                            return Err("number param must start with digit or '-'".into());
                        };
                        self.state = State::ArgValNum {
                            phase,
                            allow_float: true,
                            buf: vec![b],
                        };
                        Ok(())
                    }
                    ParamType::Boolean => {
                        if b == b't' || b == b'f' {
                            self.state = State::ArgValBool { buf: vec![b] };
                            Ok(())
                        } else {
                            Err("boolean param must start with 't' or 'f'".into())
                        }
                    }
                }
            }
            State::ArgValStr { escape, utf8_rem, mut decoded } => {
                let check_str_prefix = |buf: &[u8], refine: &ParamRefinement| -> Result<(), String> {
                    if let ParamRefinement::StringConstraint {
                        prefix,
                        no_path_traversal,
                        max_len,
                    } = refine
                    {
                        if !ParamRefinement::string_prefix_valid(
                            buf,
                            prefix.as_deref(),
                            *no_path_traversal,
                            *max_len,
                        ) {
                            return Err("string refinement violated (prefix/path-traversal/max_len)".into());
                        }
                    }
                    Ok(())
                };

                if utf8_rem > 0 {
                    if (b & 0xC0) == 0x80 {
                        decoded.push(b);
                        check_str_prefix(&decoded, self.current_refinement())?;
                        self.state = State::ArgValStr {
                            escape: StrEscape::None,
                            utf8_rem: utf8_rem - 1,
                            decoded,
                        };
                        return Ok(());
                    } else {
                        return Err("invalid UTF-8 continuation byte in JSON string".into());
                    }
                }
                match escape {
                    StrEscape::UnicodeHex { rem, acc } => {
                        let hex_val = match b {
                            b'0'..=b'9' => (b - b'0') as u16,
                            b'a'..=b'f' => (b - b'a' + 10) as u16,
                            b'A'..=b'F' => (b - b'A' + 10) as u16,
                            _ => return Err("invalid hex digit in \\uXXXX escape".into()),
                        };
                        let next_acc = (acc << 4) | hex_val;
                        let next_esc = if rem <= 1 {
                            if next_acc == 0 {
                                decoded.push(0u8);
                            } else if let Some(ch) = char::from_u32(next_acc as u32) {
                                let mut tmp = [0u8; 4];
                                decoded.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                            } else {
                                decoded.push(b'?');
                            }
                            check_str_prefix(&decoded, self.current_refinement())?;
                            StrEscape::None
                        } else {
                            StrEscape::UnicodeHex { rem: rem - 1, acc: next_acc }
                        };
                        self.state = State::ArgValStr {
                            escape: next_esc,
                            utf8_rem: 0,
                            decoded,
                        };
                        Ok(())
                    }
                    StrEscape::Slash => {
                        if b == b'u' {
                            self.state = State::ArgValStr {
                                escape: StrEscape::UnicodeHex { rem: 4, acc: 0 },
                                utf8_rem: 0,
                                decoded,
                            };
                            Ok(())
                        } else {
                            let unesc = match b {
                                b'"' => b'"',
                                b'\\' => b'\\',
                                b'/' => b'/',
                                b'b' => 0x08,
                                b'f' => 0x0C,
                                b'n' => b'\n',
                                b'r' => b'\r',
                                b't' => b'\t',
                                _ => return Err("invalid JSON escape".into()),
                            };
                            decoded.push(unesc);
                            check_str_prefix(&decoded, self.current_refinement())?;
                            self.state = State::ArgValStr {
                                escape: StrEscape::None,
                                utf8_rem: 0,
                                decoded,
                            };
                            Ok(())
                        }
                    }
                    StrEscape::None => {
                        if b == b'\\' {
                            self.state = State::ArgValStr {
                                escape: StrEscape::Slash,
                                utf8_rem: 0,
                                decoded,
                            };
                            Ok(())
                        } else if b == b'"' {
                            if let ParamRefinement::StringConstraint {
                                prefix,
                                no_path_traversal,
                                max_len,
                            } = self.current_refinement()
                            {
                                if !ParamRefinement::string_complete_valid(
                                    &decoded,
                                    prefix.as_deref(),
                                    *no_path_traversal,
                                    *max_len,
                                ) {
                                    return Err("cannot close string before satisfying refinement".into());
                                }
                            }
                            self.state = State::AfterArgVal;
                            Ok(())
                        } else if (0x20..=0x7F).contains(&b) {
                            decoded.push(b);
                            check_str_prefix(&decoded, self.current_refinement())?;
                            self.state = State::ArgValStr {
                                escape: StrEscape::None,
                                utf8_rem: 0,
                                decoded,
                            };
                            Ok(())
                        } else if (0xC2..=0xDF).contains(&b) {
                            decoded.push(b);
                            check_str_prefix(&decoded, self.current_refinement())?;
                            self.state = State::ArgValStr {
                                escape: StrEscape::None,
                                utf8_rem: 1,
                                decoded,
                            };
                            Ok(())
                        } else if (0xE0..=0xEF).contains(&b) {
                            decoded.push(b);
                            check_str_prefix(&decoded, self.current_refinement())?;
                            self.state = State::ArgValStr {
                                escape: StrEscape::None,
                                utf8_rem: 2,
                                decoded,
                            };
                            Ok(())
                        } else if (0xF0..=0xF4).contains(&b) {
                            decoded.push(b);
                            check_str_prefix(&decoded, self.current_refinement())?;
                            self.state = State::ArgValStr {
                                escape: StrEscape::None,
                                utf8_rem: 3,
                                decoded,
                            };
                            Ok(())
                        } else {
                            Err("unescaped control char or invalid UTF-8 lead byte in JSON string".into())
                        }
                    }
                }
            }
            State::ArgValEnum { mut buf, allowed } => {
                if b == b'"' && !is_escaped_quote(&buf) {
                    if allowed.iter().any(|v| v.as_bytes() == buf.as_slice()) {
                        self.state = State::AfterArgVal;
                        Ok(())
                    } else {
                        Err("invalid enum value".into())
                    }
                } else {
                    buf.push(b);
                    if allowed.iter().any(|v| v.as_bytes().starts_with(&buf)) {
                        self.state = State::ArgValEnum { buf, allowed };
                        Ok(())
                    } else {
                        Err("enum prefix mismatch".into())
                    }
                }
            }
            State::ArgValNum { phase, allow_float, mut buf } => {
                let next_phase = match phase {
                    NumPhase::AfterMinus => {
                        if b == b'0' {
                            Some(NumPhase::LeadingZero)
                        } else if (b'1'..=b'9').contains(&b) {
                            Some(NumPhase::IntDigits)
                        } else {
                            None
                        }
                    }
                    NumPhase::LeadingZero => {
                        // RFC 8259 forbids digits immediately after leading '0' (e.g. `01`, `-01`)!
                        if b == b'.' && allow_float {
                            Some(NumPhase::AfterDot)
                        } else if matches!(b, b'e' | b'E') && allow_float {
                            Some(NumPhase::AfterExp)
                        } else {
                            None
                        }
                    }
                    NumPhase::IntDigits => {
                        if b.is_ascii_digit() {
                            Some(NumPhase::IntDigits)
                        } else if b == b'.' && allow_float {
                            Some(NumPhase::AfterDot)
                        } else if matches!(b, b'e' | b'E') && allow_float {
                            Some(NumPhase::AfterExp)
                        } else {
                            None
                        }
                    }
                    NumPhase::AfterDot => {
                        if b.is_ascii_digit() {
                            Some(NumPhase::FracDigits)
                        } else {
                            None
                        }
                    }
                    NumPhase::FracDigits => {
                        if b.is_ascii_digit() {
                            Some(NumPhase::FracDigits)
                        } else if matches!(b, b'e' | b'E') && allow_float {
                            Some(NumPhase::AfterExp)
                        } else {
                            None
                        }
                    }
                    NumPhase::AfterExp => {
                        if matches!(b, b'+' | b'-') {
                            Some(NumPhase::AfterExpSign)
                        } else if b.is_ascii_digit() {
                            Some(NumPhase::ExpDigits)
                        } else {
                            None
                        }
                    }
                    NumPhase::AfterExpSign => {
                        if b.is_ascii_digit() {
                            Some(NumPhase::ExpDigits)
                        } else {
                            None
                        }
                    }
                    NumPhase::ExpDigits => {
                        if b.is_ascii_digit() {
                            Some(NumPhase::ExpDigits)
                        } else {
                            None
                        }
                    }
                };
                if let Some(np) = next_phase {
                    buf.push(b);
                    if !allow_float {
                        if let ParamRefinement::IntRange { min, max } = self.current_refinement() {
                            let s = std::str::from_utf8(&buf).unwrap_or("");
                            if !ParamRefinement::int_prefix_can_reach(s, *min, *max) {
                                return Err("integer prefix outside declared [min, max] range".into());
                            }
                        }
                    }
                    self.state = State::ArgValNum {
                        phase: np,
                        allow_float,
                        buf,
                    };
                    Ok(())
                } else if phase.is_complete() && matches!(b, b',' | b'}' | b' ' | b'\n' | b'\t') {
                    if !allow_float {
                        if let ParamRefinement::IntRange { min, max } = self.current_refinement() {
                            let s = std::str::from_utf8(&buf).unwrap_or("");
                            if !ParamRefinement::int_value_satisfies(s, *min, *max) {
                                return Err("integer value outside declared [min, max] range".into());
                            }
                        }
                    }
                    self.state = State::AfterArgVal;
                    self.advance_byte(b)
                } else {
                    Err("invalid RFC 8259 numeric char".into())
                }
            }
            State::ArgValBool { mut buf } => {
                buf.push(b);
                if buf.as_slice() == b"true" || buf.as_slice() == b"false" {
                    self.state = State::AfterArgVal;
                    Ok(())
                } else if b"true".starts_with(&buf) || b"false".starts_with(&buf) {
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
                    // After a comma, a key is REQUIRED — closing `}` is forbidden (no trailing commas)!
                    self.state = State::ArgKeyStart { allow_close: false };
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
        // Atomic: a mid-buffer error must leave the VM unchanged (the
        // SemanticVM contract; can_accept_bytes and backtracking rely on
        // failed probes not corrupting state).
        let mut probe = self.clone();
        for &b in bytes {
            probe.advance_byte(b)?;
        }
        *self = probe;
        Ok(())
    }

    fn is_complete(&self) -> bool {
        matches!(self.state, State::Done)
    }

    fn is_semantic_choice(&self) -> bool {
        matches!(
            self.state,
            State::SelectName { .. }
                | State::ArgKeyStart { .. }
                | State::ArgValStart
                | State::ArgValEnum { .. }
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
                    if let Some(rem) = t.name.as_bytes().strip_prefix(buf.as_slice()) {
                        if let Ok(rem_s) = std::str::from_utf8(rem) {
                            f.exact_completions.push(format!("{}\"", rem_s));
                        }
                    }
                }
                f.check_overshoot = true;
            }
            State::AfterName { pos } => {
                f.exact_completions.push(AFTER_NAME_LITERAL[*pos..].to_string());
                f.check_overshoot = true;
            }
            State::ArgKeyStart { allow_close } => {
                f.allow_leading_ws = true;
                for (_, p) in self.unused_params() {
                    f.exact_completions.push(format!("\"{}\": ", p.name));
                }
                if *allow_close && self.all_required_satisfied() {
                    f.exact_completions.push(format!("}}{}", self.suffix_str));
                }
                f.check_overshoot = true;
            }
            State::ArgKeyName { buf } => {
                for (_, p) in self.unused_params() {
                    if let Some(rem) = p.name.as_bytes().strip_prefix(buf.as_slice()) {
                        if let Ok(rem_s) = std::str::from_utf8(rem) {
                            f.exact_completions.push(format!("{}\": ", rem_s));
                        }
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
                            if let ParamRefinement::StringConstraint { prefix: Some(req), .. } =
                                &self.tools[ti].params[pi].refinement
                            {
                                f.exact_completions.push(format!("\"{}", json_escape_body(req)));
                            } else {
                                f.exact_completions.push("\"".into());
                            }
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
                            let allow_neg = match &self.tools[ti].params[pi].refinement {
                                ParamRefinement::IntRange { min: Some(lo), .. } => *lo < 0,
                                _ => true,
                            };
                            if allow_neg {
                                f.exact_completions.push("-".into());
                            }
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
            State::ArgValStr { decoded, .. } => {
                if let ParamRefinement::StringConstraint { prefix: Some(req), .. } = self.current_refinement() {
                    if decoded.len() < req.len() {
                        if let Some(rem) = req.as_bytes().strip_prefix(decoded.as_slice()) {
                            match std::str::from_utf8(rem) {
                                Ok(rem_s) => {
                                    f.exact_completions.push(json_escape_body(rem_s));
                                    f.check_overshoot = true;
                                    return f;
                                }
                                Err(_) => {
                                    // Remainder splits a multibyte char of the
                                    // required prefix: closing now would violate
                                    // the prefix constraint, so offer only the
                                    // string body (continuation bytes via overshoot).
                                    f.open_classes.push(OpenClass::StringBody);
                                    f.check_overshoot = true;
                                    return f;
                                }
                            }
                        }
                    }
                }
                f.open_classes.push(OpenClass::StringBody);
                f.open_classes.push(OpenClass::StringClose);
                f.exact_completions.push("\"".into());
                f.check_overshoot = true;
            }
            State::ArgValEnum { buf, allowed } => {
                for v in allowed {
                    if let Some(rem) = v.as_bytes().strip_prefix(buf.as_slice()) {
                        if let Ok(rem_s) = std::str::from_utf8(rem) {
                            f.exact_completions.push(format!("{}\"", rem_s));
                        }
                    }
                }
                f.check_overshoot = true;
            }
            State::ArgValNum { phase, allow_float, buf } => {
                if *allow_float {
                    f.open_classes.push(OpenClass::FloatLiteralCont);
                } else {
                    f.open_classes.push(OpenClass::IntLiteral);
                }
                if *phase == NumPhase::AfterExp {
                    f.exact_completions.push("+".into());
                    f.exact_completions.push("-".into());
                }
                let range_satisfied = if !*allow_float {
                    if let ParamRefinement::IntRange { min, max } = self.current_refinement() {
                        ParamRefinement::int_value_satisfies(
                            std::str::from_utf8(buf).unwrap_or(""),
                            *min,
                            *max,
                        )
                    } else {
                        true
                    }
                } else {
                    true
                };
                if phase.is_complete() && range_satisfied {
                    if !self.unused_params().is_empty() {
                        f.exact_completions.push(", ".into());
                    }
                    if self.all_required_satisfied() {
                        f.exact_completions.push(format!("}}{}", self.suffix_str));
                    }
                    if *allow_float && matches!(phase, NumPhase::LeadingZero | NumPhase::IntDigits) {
                        f.exact_completions.push(".".into());
                    }
                    if *allow_float
                        && matches!(
                            phase,
                            NumPhase::LeadingZero | NumPhase::IntDigits | NumPhase::FracDigits
                        )
                    {
                        f.exact_completions.push("e".into());
                        f.exact_completions.push("E".into());
                    }
                }
                f.check_overshoot = true;
            }
            State::ArgValBool { buf } => {
                if let Some(rem) = b"true".strip_prefix(buf.as_slice()) {
                    if let Ok(s) = std::str::from_utf8(rem) {
                        f.exact_completions.push(s.to_string());
                    }
                }
                if let Some(rem) = b"false".strip_prefix(buf.as_slice()) {
                    if let Ok(s) = std::str::from_utf8(rem) {
                        f.exact_completions.push(s.to_string());
                    }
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
                let matches: Vec<&ToolSpec> = self
                    .tools
                    .iter()
                    .filter(|t| t.name.as_bytes().starts_with(buf.as_slice()))
                    .collect();
                if matches.len() == 1 {
                    let rem = std::str::from_utf8(&matches[0].name.as_bytes()[buf.len()..]).ok()?;
                    Some(format!("{}{}", rem, AFTER_NAME_LITERAL))
                } else {
                    None
                }
            }
            State::AfterName { pos } => Some(AFTER_NAME_LITERAL[*pos..].to_string()),
            State::ArgColon { seen_colon } => Some(if *seen_colon { " ".into() } else { ": ".into() }),
            State::ArgValStart => {
                if let (Some(ti), Some(pi)) = (self.selected_tool, self.cur_param) {
                    if let ParamRefinement::StringConstraint { prefix: Some(req), .. } =
                        &self.tools[ti].params[pi].refinement
                    {
                        return Some(format!("\"{}", json_escape_body(req)));
                    }
                }
                None
            }
            State::ArgValStr { decoded, escape: StrEscape::None, utf8_rem: 0 } => {
                if let ParamRefinement::StringConstraint { prefix: Some(req), .. } = self.current_refinement() {
                    if decoded.len() < req.len() {
                        if let Some(rem) = req.as_bytes().strip_prefix(decoded.as_slice()) {
                            return std::str::from_utf8(rem).ok().map(json_escape_body);
                        }
                    }
                }
                None
            }
            State::Suffix { target, pos } => Some(target[*pos..].to_string()),
            _ => None,
        }
    }
}
