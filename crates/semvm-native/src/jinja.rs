//! Zero-Dependency Pure-Rust Jinja2 AST Compiler & Evaluator for HuggingFace / GGUF Chat Templates.
//!
//! Supports the full subset used by 2025/2026 frontier models (`Qwen2.5`, `Qwen3`, `Qwen3.5`,
//! `Meta Muse-Glimmer / Llama-4`, `Gemma-3`, `Mistral`, `DeepSeek`):
//!   - Whitespace control (`{{-`, `-}}`, `{%-`, `-%}`, `{#- ... -#}`)
//!   - `if / elif / else / endif`, `for ... in ... / endfor` (incl. `for k, v in d.items()`, `loop.*`)
//!   - `set var = expr`, mutable `namespace(...)` (`set ns.field = expr`)
//!   - `macro name(args) ... endmacro`
//!   - `generation / endgeneration` (HF training marker passthrough)
//!   - Expressions: arithmetic, `~` concat, comparisons, `in`/`not in`, `and`/`or`/`not`,
//!     ternary `a if cond else b`, `is [not] defined|none|string|mapping|boolean|iterable|number|sameas`,
//!     indexing, negative indexing, slicing `a[1:]` / `a[:-1]`
//!   - Filters: `default`, `tojson`, `trim`, `lower`, `upper`, `string`, `length`, `replace`,
//!     `join`, `unique`, `sort`, `list`, `first`, `last`
//!   - Methods: `.get()`, `.items()`, `.keys()`, `.values()`, `.strip()`, `.startswith()`,
//!     `.endswith()`, `.split()`, `.replace()`, `.lower()`, `.upper()`

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::json::{Json, OrderedMap};

#[derive(Debug, Clone)]
pub enum Val {
    Undefined,
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    RawNum(String),
    Str(String),
    List(Vec<Val>),
    Map(OrderedMap<Val>),
    Namespace(Rc<RefCell<OrderedMap<Val>>>),
}

impl Val {
    pub fn from_json(j: &Json) -> Self {
        match j {
            Json::Null => Val::None,
            Json::Bool(b) => Val::Bool(*b),
            Json::Int(i) => Val::Int(*i),
            Json::BigNum(s) => Val::RawNum(s.clone()),
            Json::Num(n) => {
                if n.is_finite() && n.fract() == 0.0 && n.abs() < 9_007_199_254_740_992.0 {
                    Val::Int(*n as i64)
                } else {
                    Val::Float(*n)
                }
            }
            Json::Str(s) => Val::Str(s.clone()),
            Json::Arr(a) => Val::List(a.iter().map(Val::from_json).collect()),
            Json::Obj(m) => {
                let mut out = OrderedMap::new();
                for (k, v) in m {
                    out.insert(k.clone(), Val::from_json(v));
                }
                Val::Map(out)
            }
        }
    }

    pub fn is_truthy(&self) -> bool {
        match self {
            Val::Undefined | Val::None => false,
            Val::Bool(b) => *b,
            Val::Int(i) => *i != 0,
            Val::Float(f) => *f != 0.0 && !f.is_nan(),
            Val::RawNum(s) => s != "0" && s != "-0",
            Val::Str(s) => !s.is_empty(),
            Val::List(v) => !v.is_empty(),
            Val::Map(m) => !m.is_empty(),
            Val::Namespace(_) => true,
        }
    }

    pub fn is_defined(&self) -> bool {
        !matches!(self, Val::Undefined)
    }

    pub fn to_render_string(&self) -> String {
        match self {
            Val::Undefined | Val::None => String::new(),
            Val::Bool(b) => if *b { "True" } else { "False" }.into(),
            Val::Int(i) => i.to_string(),
            Val::Float(f) => format!("{}", f),
            Val::RawNum(s) => s.clone(),
            Val::Str(s) => s.clone(),
            Val::List(_) | Val::Map(_) | Val::Namespace(_) => self.to_json_string(),
        }
    }

    pub fn to_json_string(&self) -> String {
        match self {
            Val::Undefined | Val::None => "null".into(),
            Val::Bool(b) => if *b { "true" } else { "false" }.into(),
            Val::Int(i) => i.to_string(),
            Val::RawNum(s) => s.clone(),
            Val::Float(f) => {
                if f.is_finite() {
                    format!("{}", f)
                } else {
                    "null".into()
                }
            }
            Val::Str(s) => {
                let mut out = String::with_capacity(s.len() + 2);
                out.push('"');
                for ch in s.chars() {
                    match ch {
                        '"' => out.push_str("\\\""),
                        '\\' => out.push_str("\\\\"),
                        '\n' => out.push_str("\\n"),
                        '\r' => out.push_str("\\r"),
                        '\t' => out.push_str("\\t"),
                        c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
                        c => out.push(c),
                    }
                }
                out.push('"');
                out
            }
            Val::List(items) => {
                let parts: Vec<String> = items.iter().map(|v| v.to_json_string()).collect();
                format!("[{}]", parts.join(", "))
            }
            Val::Map(map) => {
                let parts: Vec<String> = map
                    .iter()
                    .map(|(k, v)| format!("{}: {}", Val::Str(k.clone()).to_json_string(), v.to_json_string()))
                    .collect();
                format!("{{{}}}", parts.join(", "))
            }
            Val::Namespace(ns) => {
                let b = ns.borrow();
                let parts: Vec<String> = b
                    .iter()
                    .map(|(k, v)| format!("{}: {}", Val::Str(k.clone()).to_json_string(), v.to_json_string()))
                    .collect();
                format!("{{{}}}", parts.join(", "))
            }
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            Val::Int(i) => Some(*i as f64),
            Val::Float(f) => Some(*f),
            Val::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
            _ => None,
        }
    }

    fn eq_val(&self, other: &Val) -> bool {
        match (self, other) {
            (Val::None, Val::None) | (Val::Undefined, Val::Undefined) => true,
            (Val::Bool(a), Val::Bool(b)) => a == b,
            (Val::Int(a), Val::Int(b)) => a == b,
            (Val::Float(a), Val::Float(b)) => (a - b).abs() < 1e-12,
            (Val::Int(a), Val::Float(b)) | (Val::Float(b), Val::Int(a)) => ((*a as f64) - b).abs() < 1e-12,
            (Val::Str(a), Val::Str(b)) => a == b,
            (Val::List(a), Val::List(b)) => a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.eq_val(y)),
            _ => false,
        }
    }

    fn get_attr(&self, key: &str) -> Val {
        match self {
            Val::Map(m) => m.get(key).cloned().unwrap_or(Val::Undefined),
            Val::Namespace(ns) => ns.borrow().get(key).cloned().unwrap_or(Val::Undefined),
            _ => Val::Undefined,
        }
    }

    fn get_index(&self, idx: &Val) -> Val {
        match (self, idx) {
            (Val::List(v), Val::Int(i)) => {
                let len = v.len() as i64;
                let ii = if *i < 0 { len + *i } else { *i };
                if ii >= 0 && (ii as usize) < v.len() {
                    v[ii as usize].clone()
                } else {
                    Val::Undefined
                }
            }
            (Val::Str(s), Val::Int(i)) => {
                let chars: Vec<char> = s.chars().collect();
                let len = chars.len() as i64;
                let ii = if *i < 0 { len + *i } else { *i };
                if ii >= 0 && (ii as usize) < chars.len() {
                    Val::Str(chars[ii as usize].to_string())
                } else {
                    Val::Undefined
                }
            }
            (Val::Map(m), Val::Str(k)) => m.get(k).cloned().unwrap_or(Val::Undefined),
            (Val::Namespace(ns), Val::Str(k)) => ns.borrow().get(k).cloned().unwrap_or(Val::Undefined),
            _ => Val::Undefined,
        }
    }

    fn slice(&self, start: Option<i64>, end: Option<i64>, step: Option<i64>) -> Val {
        let st = step.unwrap_or(1);
        if st == 0 {
            return Val::Undefined;
        }
        let indices = |len: i64| -> Vec<usize> {
            let mut out = Vec::new();
            if st > 0 {
                let mut s = start.unwrap_or(0);
                let mut e = end.unwrap_or(len);
                if s < 0 { s += len; }
                if e < 0 { e += len; }
                s = s.clamp(0, len);
                e = e.clamp(0, len);
                let mut i = s;
                while i < e {
                    out.push(i as usize);
                    i += st;
                }
            } else {
                let mut s = start.unwrap_or(len - 1);
                let mut e = end.unwrap_or(-len - 1);
                if s < 0 { s += len; }
                if e < 0 { e += len; }
                s = s.clamp(-1, len - 1);
                e = e.clamp(-1, len - 1);
                let mut i = s;
                while i > e {
                    if i >= 0 && i < len {
                        out.push(i as usize);
                    }
                    i += st;
                }
            }
            out
        };
        match self {
            Val::List(v) => {
                let idxs = indices(v.len() as i64);
                Val::List(idxs.into_iter().map(|i| v[i].clone()).collect())
            }
            Val::Str(s_val) => {
                let chars: Vec<char> = s_val.chars().collect();
                let idxs = indices(chars.len() as i64);
                Val::Str(idxs.into_iter().map(|i| chars[i]).collect())
            }
            _ => Val::Undefined,
        }
    }
}

// ============================================================================
// Template Lexer (Splits raw text, `{{ ... }}`, `{% ... %}`, `{# ... #}`)
// ============================================================================
#[derive(Debug, Clone)]
enum Chunk {
    Text(String),
    Expr(String),
    Stmt(String),
}

fn tokenize_template(src: &str) -> Result<Vec<Chunk>, String> {
    // Match Python Jinja2 default `Environment(keep_trailing_newline=False)`:
    // strip a single trailing newline (`\r\n` or `\n`) from the template source (JIN-01).
    let src = if let Some(s) = src.strip_suffix("\r\n") {
        s
    } else if let Some(s) = src.strip_suffix('\n') {
        s
    } else {
        src
    };
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    let mut raw_tokens: Vec<(bool, bool, Chunk)> = Vec::new(); // (trim_left, trim_right, chunk)

    let mut text_buf = String::new();
    while i < n {
        if i + 1 < n && bytes[i] == b'{' && matches!(bytes[i + 1], b'{' | b'%' | b'#') {
            let open = bytes[i + 1];
            let close_byte = match open {
                b'{' => b'}',
                b'%' => b'%',
                _ => b'#',
            };
            if !text_buf.is_empty() {
                raw_tokens.push((false, false, Chunk::Text(std::mem::take(&mut text_buf))));
            }
            i += 2;
            let trim_left = i < n && bytes[i] == b'-';
            if trim_left {
                i += 1;
            }
            let start = i;
            let mut in_str: Option<u8> = None;
            let mut end_pos = None;
            while i + 1 < n {
                if let Some(q) = in_str {
                    if bytes[i] == b'\\' && i + 1 < n {
                        i += 2;
                        continue;
                    }
                    if bytes[i] == q {
                        in_str = None;
                    }
                    i += 1;
                    continue;
                }
                if open != b'#' && (bytes[i] == b'\'' || bytes[i] == b'"') {
                    in_str = Some(bytes[i]);
                    i += 1;
                    continue;
                }
                if bytes[i] == close_byte && bytes[i + 1] == b'}' {
                    end_pos = Some(i);
                    break;
                }
                i += 1;
            }
            let Some(ep) = end_pos else {
                return Err("unclosed Jinja2 tag".into());
            };
            let mut inner_end = ep;
            let mut trim_right = false;
            if inner_end > start && bytes[inner_end - 1] == b'-' {
                trim_right = true;
                inner_end -= 1;
            }
            let body = src[start..inner_end].trim().to_string();
            i = ep + 2;
            if open == b'#' {
                raw_tokens.push((trim_left, trim_right, Chunk::Text(String::new())));
            } else if open == b'{' {
                raw_tokens.push((trim_left, trim_right, Chunk::Expr(body)));
            } else {
                raw_tokens.push((trim_left, trim_right, Chunk::Stmt(body)));
            }
        } else {
            let ch = src[i..].chars().next().unwrap();
            text_buf.push(ch);
            i += ch.len_utf8();
        }
    }
    if !text_buf.is_empty() {
        raw_tokens.push((false, false, Chunk::Text(text_buf)));
    }

    // Apply whitespace trimming (`-`) cleanly to adjacent Text chunks
    let len = raw_tokens.len();
    for idx in 0..len {
        let (tl, tr, _) = (raw_tokens[idx].0, raw_tokens[idx].1, ());
        if tl && idx > 0 {
            if let Chunk::Text(ref mut s) = raw_tokens[idx - 1].2 {
                let trimmed = s.trim_end().to_string();
                *s = trimmed;
            }
        }
        if tr && idx + 1 < len {
            if let Chunk::Text(ref mut s) = raw_tokens[idx + 1].2 {
                let trimmed = s.trim_start().to_string();
                *s = trimmed;
            }
        }
    }

    Ok(raw_tokens
        .into_iter()
        .filter_map(|(_, _, c)| match c {
            Chunk::Text(ref s) if s.is_empty() => None,
            other => Some(other),
        })
        .collect())
}

// ============================================================================
// Expression Lexer & Recursive-Descent Parser
// ============================================================================
#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Ident(String),
    Str(String),
    Int(i64),
    Float(f64),
    LParen,
    RParen,
    LBrack,
    RBrack,
    LBrace,
    RBrace,
    Dot,
    Comma,
    Colon,
    Pipe,
    Tilde,
    Plus,
    Minus,
    Star,
    StarStar,
    Slash,
    SlashSlash,
    Percent,
    Eq,
    EqEq,
    Neq,
    Lt,
    Le,
    Gt,
    Ge,
    Eof,
}

fn lex_expr(s: &str) -> Result<Vec<Tok>, String> {
    let b = s.as_bytes();
    let n = b.len();
    let mut i = 0usize;
    let mut out = Vec::new();
    while i < n {
        let c = b[i];
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if c == b'\'' || c == b'"' {
            let q = c;
            i += 1;
            let mut val = String::new();
            while i < n && b[i] != q {
                if b[i] == b'\\' && i + 1 < n {
                    i += 1;
                    match b[i] {
                        b'n' => val.push('\n'),
                        b'r' => val.push('\r'),
                        b't' => val.push('\t'),
                        b'\\' => val.push('\\'),
                        b'\'' => val.push('\''),
                        b'"' => val.push('"'),
                        other => val.push(other as char),
                    }
                    i += 1;
                } else {
                    let ch = s[i..].chars().next().unwrap();
                    val.push(ch);
                    i += ch.len_utf8();
                }
            }
            if i < n {
                i += 1;
            }
            out.push(Tok::Str(val));
            continue;
        }
        if c.is_ascii_digit() {
            let start = i;
            let mut is_float = false;
            while i < n && b[i].is_ascii_digit() {
                i += 1;
            }
            if i + 1 < n && b[i] == b'.' && b[i + 1].is_ascii_digit() {
                is_float = true;
                i += 1;
                while i < n && b[i].is_ascii_digit() {
                    i += 1;
                }
            }
            let num_s = &s[start..i];
            if is_float {
                out.push(Tok::Float(num_s.parse().map_err(|_| format!("bad float {}", num_s))?));
            } else {
                out.push(Tok::Int(num_s.parse().map_err(|_| format!("bad int {}", num_s))?));
            }
            continue;
        }
        if c.is_ascii_alphabetic() || c == b'_' {
            let start = i;
            while i < n && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            out.push(Tok::Ident(s[start..i].to_string()));
            continue;
        }
        let two = if i + 1 < n { &s[i..i + 2] } else { "" };
        match two {
            "==" => { out.push(Tok::EqEq); i += 2; continue; }
            "!=" => { out.push(Tok::Neq); i += 2; continue; }
            "<=" => { out.push(Tok::Le); i += 2; continue; }
            ">=" => { out.push(Tok::Ge); i += 2; continue; }
            "//" => { out.push(Tok::SlashSlash); i += 2; continue; }
            "**" => { out.push(Tok::StarStar); i += 2; continue; }
            _ => {}
        }
        match c {
            b'(' => out.push(Tok::LParen),
            b')' => out.push(Tok::RParen),
            b'[' => out.push(Tok::LBrack),
            b']' => out.push(Tok::RBrack),
            b'{' => out.push(Tok::LBrace),
            b'}' => out.push(Tok::RBrace),
            b'.' => out.push(Tok::Dot),
            b',' => out.push(Tok::Comma),
            b':' => out.push(Tok::Colon),
            b'|' => out.push(Tok::Pipe),
            b'~' => out.push(Tok::Tilde),
            b'+' => out.push(Tok::Plus),
            b'-' => out.push(Tok::Minus),
            b'*' => out.push(Tok::Star),
            b'/' => out.push(Tok::Slash),
            b'%' => out.push(Tok::Percent),
            b'=' => out.push(Tok::Eq),
            b'<' => out.push(Tok::Lt),
            b'>' => out.push(Tok::Gt),
            other => return Err(format!("unexpected char '{}' in Jinja expr '{}'", other as char, s)),
        }
        i += 1;
    }
    out.push(Tok::Eof);
    Ok(out)
}

#[derive(Debug, Clone)]
enum Expr {
    Lit(Val),
    Var(String),
    List(Vec<Expr>),
    Dict(Vec<(Expr, Expr)>),
    UnaryNeg(Box<Expr>),
    UnaryNot(Box<Expr>),
    Bin(BinOp, Box<Expr>, Box<Expr>),
    IsTest { expr: Box<Expr>, negated: bool, test: String, arg: Option<Box<Expr>> },
    Ternary { cond: Box<Expr>, then_e: Box<Expr>, else_e: Box<Expr> },
    Attr(Box<Expr>, String),
    Index(Box<Expr>, Box<Expr>),
    Slice(Box<Expr>, Option<Box<Expr>>, Option<Box<Expr>>, Option<Box<Expr>>),
    Call { callee: Box<Expr>, args: Vec<Expr>, kwargs: Vec<(String, Expr)> },
    Filter { expr: Box<Expr>, name: String, args: Vec<Expr>, kwargs: Vec<(String, Expr)> },
}

#[derive(Debug, Clone, Copy)]
enum BinOp {
    Or, And, Eq, Neq, Lt, Le, Gt, Ge, In, NotIn, Add, Sub, Concat, Mul, Div, FloorDiv, Mod, Pow,
}

struct ExprParser {
    toks: Vec<Tok>,
    pos: usize,
}

impl ExprParser {
    fn new(s: &str) -> Result<Self, String> {
        Ok(Self { toks: lex_expr(s)?, pos: 0 })
    }
    fn peek(&self) -> &Tok {
        self.toks.get(self.pos).unwrap_or(&Tok::Eof)
    }
    fn peek_next(&self) -> &Tok {
        self.toks.get(self.pos + 1).unwrap_or(&Tok::Eof)
    }
    fn next(&mut self) -> Tok {
        let t = self.peek().clone();
        if self.pos < self.toks.len() { self.pos += 1; }
        t
    }
    fn eat_kw(&mut self, kw: &str) -> bool {
        if matches!(self.peek(), Tok::Ident(s) if s == kw) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn parse_expr_full(&mut self) -> Result<Expr, String> {
        let e = self.parse_expr()?;
        if !matches!(self.peek(), Tok::Eof) {
            return Err(format!("unexpected trailing token {:?} in Jinja expression", self.peek()));
        }
        Ok(e)
    }

    fn parse_for_iter_and_filter(&mut self) -> Result<(Expr, Option<Expr>), String> {
        let mut iter = self.parse_or()?;
        let mut filter = None;
        if self.eat_kw("if") {
            let cond = self.parse_or()?;
            if self.eat_kw("else") {
                let else_e = self.parse_or()?;
                iter = Expr::Ternary {
                    cond: Box::new(cond),
                    then_e: Box::new(iter),
                    else_e: Box::new(else_e),
                };
                if self.eat_kw("if") {
                    filter = Some(self.parse_expr()?);
                }
            } else {
                filter = Some(cond);
            }
        }
        if !matches!(self.peek(), Tok::Eof) {
            return Err(format!(
                "unexpected trailing token {:?} in Jinja 'for' header",
                self.peek()
            ));
        }
        Ok((iter, filter))
    }

    fn parse_expr(&mut self) -> Result<Expr, String> {
        let e = self.parse_or()?;
        if self.eat_kw("if") {
            let cond = self.parse_or()?;
            let else_e = if self.eat_kw("else") {
                self.parse_expr()?
            } else {
                Expr::Lit(Val::Str(String::new()))
            };
            return Ok(Expr::Ternary {
                cond: Box::new(cond),
                then_e: Box::new(e),
                else_e: Box::new(else_e),
            });
        }
        Ok(e)
    }

    fn parse_or(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_and()?;
        while self.eat_kw("or") {
            let right = self.parse_and()?;
            left = Expr::Bin(BinOp::Or, Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    fn parse_and(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_not()?;
        while self.eat_kw("and") {
            let right = self.parse_not()?;
            left = Expr::Bin(BinOp::And, Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    fn parse_not(&mut self) -> Result<Expr, String> {
        if self.eat_kw("not") {
            let inner = self.parse_not()?;
            return Ok(Expr::UnaryNot(Box::new(inner)));
        }
        self.parse_cmp()
    }

    fn parse_cmp(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_concat()?;
        loop {
            if matches!(self.peek(), Tok::Ident(s) if s == "is") {
                self.next();
                let negated = self.eat_kw("not");
                let test = match self.next() {
                    Tok::Ident(name) => name,
                    other => return Err(format!("expected test name after 'is', got {:?}", other)),
                };
                let arg = if matches!(self.peek(), Tok::LParen) {
                    let (a, _) = self.parse_call_args()?;
                    a.into_iter().next().map(Box::new)
                } else if matches!(
                    test.as_str(),
                    "sameas" | "divisibleby" | "equalto" | "eq" | "ne" | "lt" | "lessthan" | "gt" | "greaterthan" | "le" | "ge" | "in"
                ) {
                    Some(Box::new(self.parse_concat()?))
                } else {
                    None
                };
                left = Expr::IsTest { expr: Box::new(left), negated, test, arg };
                continue;
            }
            let op = match self.peek() {
                Tok::EqEq => { self.next(); Some(BinOp::Eq) }
                Tok::Neq => { self.next(); Some(BinOp::Neq) }
                Tok::Lt => { self.next(); Some(BinOp::Lt) }
                Tok::Le => { self.next(); Some(BinOp::Le) }
                Tok::Gt => { self.next(); Some(BinOp::Gt) }
                Tok::Ge => { self.next(); Some(BinOp::Ge) }
                Tok::Ident(s) if s == "in" => { self.next(); Some(BinOp::In) }
                Tok::Ident(s) if s == "not" && matches!(self.peek_next(), Tok::Ident(s2) if s2 == "in") => {
                    self.next();
                    self.next();
                    Some(BinOp::NotIn)
                }
                _ => None,
            };
            if let Some(op) = op {
                let right = self.parse_concat()?;
                left = Expr::Bin(op, Box::new(left), Box::new(right));
            } else {
                break;
            }
        }
        Ok(left)
    }

    fn parse_concat(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_add()?;
        while matches!(self.peek(), Tok::Tilde) {
            self.next();
            let right = self.parse_add()?;
            left = Expr::Bin(BinOp::Concat, Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    fn parse_add(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_mul()?;
        loop {
            match self.peek() {
                Tok::Plus => { self.next(); let r = self.parse_mul()?; left = Expr::Bin(BinOp::Add, Box::new(left), Box::new(r)); }
                Tok::Minus => { self.next(); let r = self.parse_mul()?; left = Expr::Bin(BinOp::Sub, Box::new(left), Box::new(r)); }
                _ => break,
            }
        }
        Ok(left)
    }

    fn parse_mul(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_pow()?;
        loop {
            match self.peek() {
                Tok::Star => { self.next(); let r = self.parse_pow()?; left = Expr::Bin(BinOp::Mul, Box::new(left), Box::new(r)); }
                Tok::Slash => { self.next(); let r = self.parse_pow()?; left = Expr::Bin(BinOp::Div, Box::new(left), Box::new(r)); }
                Tok::SlashSlash => { self.next(); let r = self.parse_pow()?; left = Expr::Bin(BinOp::FloorDiv, Box::new(left), Box::new(r)); }
                Tok::Percent => { self.next(); let r = self.parse_pow()?; left = Expr::Bin(BinOp::Mod, Box::new(left), Box::new(r)); }
                _ => break,
            }
        }
        Ok(left)
    }

    fn parse_pow(&mut self) -> Result<Expr, String> {
        let left = self.parse_unary()?;
        if matches!(self.peek(), Tok::StarStar) {
            self.next();
            let right = self.parse_pow()?;
            return Ok(Expr::Bin(BinOp::Pow, Box::new(left), Box::new(right)));
        }
        Ok(left)
    }

    fn parse_unary(&mut self) -> Result<Expr, String> {
        if matches!(self.peek(), Tok::Minus) {
            self.next();
            return Ok(Expr::UnaryNeg(Box::new(self.parse_unary()?)));
        }
        self.parse_filter()
    }

    fn parse_filter(&mut self) -> Result<Expr, String> {
        let mut e = self.parse_postfix()?;
        while matches!(self.peek(), Tok::Pipe) {
            self.next();
            let name = match self.next() {
                Tok::Ident(s) => s,
                other => return Err(format!("expected filter name after '|', got {:?}", other)),
            };
            let (args, kwargs) = if matches!(self.peek(), Tok::LParen) {
                self.parse_call_args()?
            } else {
                (Vec::new(), Vec::new())
            };
            e = Expr::Filter { expr: Box::new(e), name, args, kwargs };
        }
        Ok(e)
    }

    fn parse_call_args(&mut self) -> Result<(Vec<Expr>, Vec<(String, Expr)>), String> {
        self.next(); // '('
        let mut args = Vec::new();
        let mut kwargs = Vec::new();
        while !matches!(self.peek(), Tok::RParen | Tok::Eof) {
            if let (Tok::Ident(k), Tok::Eq) = (self.peek().clone(), self.peek_next().clone()) {
                self.next();
                self.next();
                let v = self.parse_expr()?;
                kwargs.push((k, v));
            } else {
                args.push(self.parse_expr()?);
            }
            if matches!(self.peek(), Tok::Comma) {
                self.next();
            } else {
                break;
            }
        }
        if !matches!(self.peek(), Tok::RParen) {
            return Err(format!("expected ')' in call arguments, got {:?}", self.peek()));
        }
        self.next();
        Ok((args, kwargs))
    }

    fn parse_slice_tail(
        &mut self,
        start: Option<Box<Expr>>,
    ) -> Result<(Option<Box<Expr>>, Option<Box<Expr>>, Option<Box<Expr>>), String> {
        let end = if matches!(self.peek(), Tok::RBrack | Tok::Colon) {
            None
        } else {
            Some(Box::new(self.parse_expr()?))
        };
        let step = if matches!(self.peek(), Tok::Colon) {
            self.next();
            if matches!(self.peek(), Tok::RBrack) {
                None
            } else {
                Some(Box::new(self.parse_expr()?))
            }
        } else {
            None
        };
        if !matches!(self.peek(), Tok::RBrack) {
            return Err(format!("expected ']' in slice, got {:?}", self.peek()));
        }
        self.next();
        Ok((start, end, step))
    }

    fn parse_postfix(&mut self) -> Result<Expr, String> {
        let mut e = self.parse_primary()?;
        loop {
            match self.peek() {
                Tok::Dot => {
                    self.next();
                    let attr = match self.next() {
                        Tok::Ident(s) => s,
                        other => return Err(format!("expected attribute name, got {:?}", other)),
                    };
                    e = Expr::Attr(Box::new(e), attr);
                }
                Tok::LBrack => {
                    self.next();
                    if matches!(self.peek(), Tok::Colon) {
                        self.next();
                        let (s, en, st) = self.parse_slice_tail(None)?;
                        e = Expr::Slice(Box::new(e), s, en, st);
                    } else {
                        let first = self.parse_expr()?;
                        if matches!(self.peek(), Tok::Colon) {
                            self.next();
                            let (s, en, st) = self.parse_slice_tail(Some(Box::new(first)))?;
                            e = Expr::Slice(Box::new(e), s, en, st);
                        } else {
                            if !matches!(self.peek(), Tok::RBrack) {
                                return Err(format!("expected ']' in index, got {:?}", self.peek()));
                            }
                            self.next();
                            e = Expr::Index(Box::new(e), Box::new(first));
                        }
                    }
                }
                Tok::LParen => {
                    let (args, kwargs) = self.parse_call_args()?;
                    e = Expr::Call { callee: Box::new(e), args, kwargs };
                }
                _ => break,
            }
        }
        Ok(e)
    }

    fn parse_primary(&mut self) -> Result<Expr, String> {
        match self.next() {
            Tok::Str(s) => Ok(Expr::Lit(Val::Str(s))),
            Tok::Int(i) => Ok(Expr::Lit(Val::Int(i))),
            Tok::Float(f) => Ok(Expr::Lit(Val::Float(f))),
            Tok::Ident(s) => match s.as_str() {
                "true" | "True" => Ok(Expr::Lit(Val::Bool(true))),
                "false" | "False" => Ok(Expr::Lit(Val::Bool(false))),
                "none" | "None" => Ok(Expr::Lit(Val::None)),
                _ => Ok(Expr::Var(s)),
            },
            Tok::LParen => {
                if matches!(self.peek(), Tok::RParen) {
                    self.next();
                    return Ok(Expr::List(Vec::new()));
                }
                let first = self.parse_expr()?;
                if matches!(self.peek(), Tok::Comma) {
                    let mut items = vec![first];
                    while matches!(self.peek(), Tok::Comma) {
                        self.next();
                        if matches!(self.peek(), Tok::RParen | Tok::Eof) {
                            break;
                        }
                        items.push(self.parse_expr()?);
                    }
                    if !matches!(self.peek(), Tok::RParen) {
                        return Err(format!("expected ')' closing tuple, got {:?}", self.peek()));
                    }
                    self.next();
                    Ok(Expr::List(items))
                } else {
                    if !matches!(self.peek(), Tok::RParen) {
                        return Err(format!("expected ')', got {:?}", self.peek()));
                    }
                    self.next();
                    Ok(first)
                }
            }
            Tok::LBrack => {
                let mut items = Vec::new();
                while !matches!(self.peek(), Tok::RBrack | Tok::Eof) {
                    items.push(self.parse_expr()?);
                    if matches!(self.peek(), Tok::Comma) { self.next(); } else { break; }
                }
                if !matches!(self.peek(), Tok::RBrack) {
                    return Err(format!("expected ']', got {:?}", self.peek()));
                }
                self.next();
                Ok(Expr::List(items))
            }
            Tok::LBrace => {
                let mut pairs = Vec::new();
                while !matches!(self.peek(), Tok::RBrace | Tok::Eof) {
                    let k = self.parse_expr()?;
                    if !matches!(self.peek(), Tok::Colon) {
                        return Err(format!("expected ':' in dict literal, got {:?}", self.peek()));
                    }
                    self.next();
                    let v = self.parse_expr()?;
                    pairs.push((k, v));
                    if matches!(self.peek(), Tok::Comma) { self.next(); } else { break; }
                }
                if !matches!(self.peek(), Tok::RBrace) {
                    return Err(format!("expected '}}', got {:?}", self.peek()));
                }
                self.next();
                Ok(Expr::Dict(pairs))
            }
            other => Err(format!("unexpected token {:?} in Jinja expression", other)),
        }
    }
}

// ============================================================================
// Template AST & Statement Parser
// ============================================================================
#[derive(Debug, Clone)]
enum Node {
    Text(String),
    Print(Expr),
    If {
        branches: Vec<(Expr, Vec<Node>)>,
        else_body: Vec<Node>,
    },
    For {
        vars: Vec<String>,
        iter: Expr,
        filter: Option<Expr>,
        body: Vec<Node>,
        else_body: Vec<Node>,
    },
    SetVar {
        name: String,
        expr: Expr,
    },
    SetBlock {
        name: String,
        body: Vec<Node>,
    },
    SetAttr {
        target: String,
        attr: String,
        expr: Expr,
    },
    Macro {
        name: String,
        params: Vec<String>,
        body: Vec<Node>,
    },
    Break,
    Continue,
}

fn parse_nodes(chunks: &[Chunk], pos: &mut usize, stop_kws: &[&str]) -> Result<(Vec<Node>, Option<String>), String> {
    let mut nodes = Vec::new();
    while *pos < chunks.len() {
        match &chunks[*pos] {
            Chunk::Text(s) => {
                nodes.push(Node::Text(s.clone()));
                *pos += 1;
            }
            Chunk::Expr(e) => {
                let parsed = ExprParser::new(e)?.parse_expr_full()?;
                nodes.push(Node::Print(parsed));
                *pos += 1;
            }
            Chunk::Stmt(stmt) => {
                let kw = stmt.split_whitespace().next().unwrap_or("");
                if stop_kws.contains(&kw) {
                    return Ok((nodes, Some(stmt.clone())));
                }
                *pos += 1;
                match kw {
                    "if" => {
                        let cond_s = stmt[2..].trim();
                        let mut branches = Vec::new();
                        let cond = ExprParser::new(cond_s)?.parse_expr_full()?;
                        let (body, mut stopper) = parse_nodes(chunks, pos, &["elif", "else", "endif"])?;
                        branches.push((cond, body));
                        let mut else_body = Vec::new();
                        let mut closed = false;
                        while let Some(st) = stopper {
                            *pos += 1;
                            let skw = st.split_whitespace().next().unwrap_or("");
                            if skw == "elif" {
                                let c = ExprParser::new(st[4..].trim())?.parse_expr_full()?;
                                let (b, next_s) = parse_nodes(chunks, pos, &["elif", "else", "endif"])?;
                                branches.push((c, b));
                                stopper = next_s;
                            } else if skw == "else" {
                                let (b, next_s) = parse_nodes(chunks, pos, &["endif"])?;
                                else_body = b;
                                stopper = next_s;
                            } else {
                                closed = true;
                                break;
                            }
                        }
                        if !closed {
                            return Err("unclosed '{% if %}' block: missing '{% endif %}'".into());
                        }
                        nodes.push(Node::If { branches, else_body });
                    }
                    "for" => {
                        let rest = stmt[3..].trim();
                        let in_idx = rest
                            .find(" in ")
                            .ok_or_else(|| format!("malformed for loop: '{}'", stmt))?;
                        let vars: Vec<String> = rest[..in_idx]
                            .split(',')
                            .map(|s| s.trim().to_string())
                            .collect();
                        let (iter, filter) =
                            ExprParser::new(rest[in_idx + 4..].trim())?.parse_for_iter_and_filter()?;
                        let (body, stopper) = parse_nodes(chunks, pos, &["else", "endfor"])?;
                        let mut else_body = Vec::new();
                        match stopper {
                            Some(st) if st.split_whitespace().next() == Some("else") => {
                                *pos += 1;
                                let (eb, end_s) = parse_nodes(chunks, pos, &["endfor"])?;
                                if end_s.is_none() {
                                    return Err("unclosed '{% for %}' block: missing '{% endfor %}'".into());
                                }
                                *pos += 1;
                                else_body = eb;
                            }
                            Some(_) => {
                                *pos += 1;
                            }
                            None => {
                                return Err("unclosed '{% for %}' block: missing '{% endfor %}'".into());
                            }
                        }
                        nodes.push(Node::For { vars, iter, filter, body, else_body });
                    }
                    "break" => nodes.push(Node::Break),
                    "continue" => nodes.push(Node::Continue),
                    "set" => {
                        let rest = stmt[3..].trim();
                        if let Some(eq_idx) = rest.find('=') {
                            let lhs = rest[..eq_idx].trim();
                            let rhs = ExprParser::new(rest[eq_idx + 1..].trim())?.parse_expr_full()?;
                            if let Some((obj, attr)) = lhs.split_once('.') {
                                nodes.push(Node::SetAttr {
                                    target: obj.trim().to_string(),
                                    attr: attr.trim().to_string(),
                                    expr: rhs,
                                });
                            } else {
                                nodes.push(Node::SetVar {
                                    name: lhs.to_string(),
                                    expr: rhs,
                                });
                            }
                        } else {
                            let name = rest.to_string();
                            let (body, stopper) = parse_nodes(chunks, pos, &["endset"])?;
                            if stopper.is_none() {
                                return Err(format!("unclosed '{{% set {} %}}' block: missing '{{% endset %}}'", name));
                            }
                            *pos += 1;
                            nodes.push(Node::SetBlock { name, body });
                        }
                    }
                    "macro" => {
                        let rest = stmt[5..].trim();
                        let lp = rest.find('(').ok_or_else(|| format!("bad macro '{}'", stmt))?;
                        let rp = rest.rfind(')').ok_or_else(|| format!("bad macro '{}'", stmt))?;
                        let name = rest[..lp].trim().to_string();
                        let params: Vec<String> = rest[lp + 1..rp]
                            .split(',')
                            .map(|p| p.split('=').next().unwrap_or("").trim().to_string())
                            .filter(|p| !p.is_empty())
                            .collect();
                        let (body, stopper) = parse_nodes(chunks, pos, &["endmacro"])?;
                        if stopper.is_none() {
                            return Err(format!("unclosed '{{% macro {} %}}' block: missing '{{% endmacro %}}'", name));
                        }
                        *pos += 1;
                        nodes.push(Node::Macro { name, params, body });
                    }
                    "generation" => {
                        // HuggingFace training marker: simply render inner body transparently!
                        let (body, stopper) = parse_nodes(chunks, pos, &["endgeneration"])?;
                        if stopper.is_none() {
                            return Err("unclosed '{% generation %}' block: missing '{% endgeneration %}'".into());
                        }
                        *pos += 1;
                        nodes.extend(body);
                    }
                    "endif" | "endfor" | "else" | "elif" | "endmacro" | "endgeneration" | "endset" => {
                        return Err(format!("unexpected closing Jinja tag '{{% {} %}}'", kw));
                    }
                    other => {
                        return Err(format!("unknown Jinja statement tag '{{% {} %}}'", other));
                    }
                }
            }
        }
    }
    Ok((nodes, None))
}

// ============================================================================
// Runtime Evaluator
// ============================================================================
#[derive(Clone)]
struct MacroDef {
    params: Vec<String>,
    body: Vec<Node>,
}

struct Env {
    scopes: Vec<BTreeMap<String, Val>>,
    macros: BTreeMap<String, MacroDef>,
}

impl Env {
    fn new(globals: BTreeMap<String, Val>) -> Self {
        Self {
            scopes: vec![globals],
            macros: BTreeMap::new(),
        }
    }
    fn get(&self, name: &str) -> Val {
        for sc in self.scopes.iter().rev() {
            if let Some(v) = sc.get(name) {
                return v.clone();
            }
        }
        Val::Undefined
    }
    fn set(&mut self, name: String, val: Val) {
        if let Some(sc) = self.scopes.last_mut() {
            sc.insert(name, val);
        }
    }
    fn push_scope(&mut self) {
        self.scopes.push(BTreeMap::new());
    }
    fn pop_scope(&mut self) {
        self.scopes.pop();
    }
}

fn eval_expr(expr: &Expr, env: &mut Env) -> Result<Val, String> {
    match expr {
        Expr::Lit(v) => Ok(v.clone()),
        Expr::Var(name) => Ok(env.get(name)),
        Expr::List(items) => {
            let mut out = Vec::with_capacity(items.len());
            for it in items {
                out.push(eval_expr(it, env)?);
            }
            Ok(Val::List(out))
        }
        Expr::Dict(pairs) => {
            let mut m = OrderedMap::new();
            for (k, v) in pairs {
                let ks = eval_expr(k, env)?.to_render_string();
                let vv = eval_expr(v, env)?;
                m.insert(ks, vv);
            }
            Ok(Val::Map(m))
        }
        Expr::UnaryNeg(e) => match eval_expr(e, env)? {
            Val::Int(i) => Ok(Val::Int(-i)),
            Val::Float(f) => Ok(Val::Float(-f)),
            _ => Ok(Val::Int(0)),
        },
        Expr::UnaryNot(e) => Ok(Val::Bool(!eval_expr(e, env)?.is_truthy())),
        Expr::Ternary { cond, then_e, else_e } => {
            if eval_expr(cond, env)?.is_truthy() {
                eval_expr(then_e, env)
            } else {
                eval_expr(else_e, env)
            }
        }
        Expr::Bin(op, lhs, rhs) => {
            if matches!(op, BinOp::And) {
                let l = eval_expr(lhs, env)?;
                return if !l.is_truthy() { Ok(l) } else { eval_expr(rhs, env) };
            }
            if matches!(op, BinOp::Or) {
                let l = eval_expr(lhs, env)?;
                return if l.is_truthy() { Ok(l) } else { eval_expr(rhs, env) };
            }
            let l = eval_expr(lhs, env)?;
            let r = eval_expr(rhs, env)?;
            match op {
                BinOp::Eq => Ok(Val::Bool(l.eq_val(&r))),
                BinOp::Neq => Ok(Val::Bool(!l.eq_val(&r))),
                BinOp::Lt => Ok(Val::Bool(l.as_f64() < r.as_f64())),
                BinOp::Le => Ok(Val::Bool(l.as_f64() <= r.as_f64())),
                BinOp::Gt => Ok(Val::Bool(l.as_f64() > r.as_f64())),
                BinOp::Ge => Ok(Val::Bool(l.as_f64() >= r.as_f64())),
                BinOp::Concat => Ok(Val::Str(format!("{}{}", l.to_render_string(), r.to_render_string()))),
                BinOp::Add => match (l, r) {
                    (Val::Int(a), Val::Int(b)) => Ok(Val::Int(a + b)),
                    (Val::Str(a), Val::Str(b)) => Ok(Val::Str(a + &b)),
                    (Val::List(mut a), Val::List(b)) => { a.extend(b); Ok(Val::List(a)) }
                    (a, b) => {
                        if let (Some(fa), Some(fb)) = (a.as_f64(), b.as_f64()) {
                            Ok(Val::Float(fa + fb))
                        } else {
                            Ok(Val::Str(format!("{}{}", a.to_render_string(), b.to_render_string())))
                        }
                    }
                },
                BinOp::Sub => match (l, r) {
                    (Val::Int(a), Val::Int(b)) => Ok(Val::Int(a - b)),
                    (a, b) => Ok(Val::Float(a.as_f64().unwrap_or(0.0) - b.as_f64().unwrap_or(0.0))),
                },
                BinOp::Mul => match (l, r) {
                    (Val::Int(a), Val::Int(b)) => Ok(Val::Int(a * b)),
                    (Val::Str(s), Val::Int(n)) => Ok(Val::Str(s.repeat(n.max(0) as usize))),
                    (a, b) => Ok(Val::Float(a.as_f64().unwrap_or(0.0) * b.as_f64().unwrap_or(0.0))),
                },
                BinOp::Div => Ok(Val::Float(l.as_f64().unwrap_or(0.0) / r.as_f64().unwrap_or(1.0))),
                BinOp::FloorDiv => match (l, r) {
                    (Val::Int(a), Val::Int(b)) if b != 0 => Ok(Val::Int(a.div_euclid(b))),
                    (a, b) => {
                        let fb = b.as_f64().unwrap_or(1.0);
                        Ok(Val::Float(if fb != 0.0 { (a.as_f64().unwrap_or(0.0) / fb).floor() } else { 0.0 }))
                    }
                },
                BinOp::Mod => match (l, r) {
                    (Val::Int(a), Val::Int(b)) if b != 0 => Ok(Val::Int(a % b)),
                    _ => Ok(Val::Int(0)),
                },
                BinOp::Pow => match (l, r) {
                    (Val::Int(a), Val::Int(b)) if b >= 0 && b <= 63 => {
                        Ok(Val::Int(a.saturating_pow(b as u32)))
                    }
                    (a, b) => Ok(Val::Float(a.as_f64().unwrap_or(0.0).powf(b.as_f64().unwrap_or(0.0)))),
                },
                BinOp::In | BinOp::NotIn => {
                    let found = match (&l, &r) {
                        (Val::Str(needle), Val::Str(hay)) => hay.contains(needle.as_str()),
                        (v, Val::List(items)) => items.iter().any(|x| x.eq_val(v)),
                        (Val::Str(k), Val::Map(m)) => m.contains_key(k),
                        (Val::Str(k), Val::Namespace(ns)) => ns.borrow().contains_key(k),
                        _ => false,
                    };
                    Ok(Val::Bool(if matches!(op, BinOp::In) { found } else { !found }))
                }
                BinOp::And | BinOp::Or => unreachable!(),
            }
        }
        Expr::IsTest { expr, negated, test, arg } => {
            let v = eval_expr(expr, env)?;
            let av = if let Some(a) = arg { Some(eval_expr(a, env)?) } else { None };
            let res = eval_is_test(&v, test, av.as_ref());
            Ok(Val::Bool(if *negated { !res } else { res }))
        }
        Expr::Attr(obj, attr) => {
            let v = eval_expr(obj, env)?;
            Ok(v.get_attr(attr))
        }
        Expr::Index(obj, idx) => {
            let v = eval_expr(obj, env)?;
            let iv = eval_expr(idx, env)?;
            Ok(v.get_index(&iv))
        }
        Expr::Slice(obj, s, e, st) => {
            let v = eval_expr(obj, env)?;
            let si = match s {
                Some(se) => match eval_expr(se, env)? { Val::Int(i) => Some(i), _ => None },
                None => None,
            };
            let ei = match e {
                Some(ee) => match eval_expr(ee, env)? { Val::Int(i) => Some(i), _ => None },
                None => None,
            };
            let sti = match st {
                Some(ste) => match eval_expr(ste, env)? { Val::Int(i) => Some(i), _ => None },
                None => None,
            };
            Ok(v.slice(si, ei, sti))
        }
        Expr::Filter { expr, name, args, kwargs } => {
            let v = eval_expr(expr, env)?;
            let mut ev_args = Vec::with_capacity(args.len());
            for a in args { ev_args.push(eval_expr(a, env)?); }
            let mut ev_kw = OrderedMap::new();
            for (k, kv) in kwargs { ev_kw.insert(k.clone(), eval_expr(kv, env)?); }
            apply_filter(v, name, &ev_args, &ev_kw)
        }
        Expr::Call { callee, args, kwargs } => {
            // Check method call `obj.method(...)`
            if let Expr::Attr(obj_e, method) = callee.as_ref() {
                let obj = eval_expr(obj_e, env)?;
                let mut ev_args = Vec::with_capacity(args.len());
                for a in args { ev_args.push(eval_expr(a, env)?); }
                return Ok(eval_method(obj, method, &ev_args));
            }
            if let Expr::Var(fname) = callee.as_ref() {
                let mut ev_args = Vec::with_capacity(args.len());
                for a in args { ev_args.push(eval_expr(a, env)?); }
                let mut ev_kw = OrderedMap::new();
                for (k, kv) in kwargs { ev_kw.insert(k.clone(), eval_expr(kv, env)?); }
                if fname == "namespace" {
                    return Ok(Val::Namespace(Rc::new(RefCell::new(ev_kw))));
                }
                if fname == "raise_exception" {
                    let msg = ev_args.first().map(|v| v.to_render_string()).unwrap_or_default();
                    return Err(format!("Jinja template exception: {}", msg));
                }
                if fname == "strftime_now" {
                    let fmt = ev_args
                        .first()
                        .map(|v| v.to_render_string())
                        .unwrap_or_else(|| "%Y-%m-%d".into());
                    return Ok(Val::Str(format_utc_strftime(&fmt)));
                }
                if fname == "len" {
                    let n = match ev_args.first() {
                        Some(Val::List(v)) => v.len() as i64,
                        Some(Val::Str(s)) => s.chars().count() as i64,
                        Some(Val::Map(m)) => m.len() as i64,
                        _ => 0,
                    };
                    return Ok(Val::Int(n));
                }
                if fname == "range" {
                    let (start, stop, step) = match ev_args.len() {
                        1 => (0i64, ev_args[0].as_f64().unwrap_or(0.0) as i64, 1i64),
                        2 => (
                            ev_args[0].as_f64().unwrap_or(0.0) as i64,
                            ev_args[1].as_f64().unwrap_or(0.0) as i64,
                            1i64,
                        ),
                        3 => (
                            ev_args[0].as_f64().unwrap_or(0.0) as i64,
                            ev_args[1].as_f64().unwrap_or(0.0) as i64,
                            ev_args[2].as_f64().unwrap_or(1.0) as i64,
                        ),
                        _ => (0, 0, 1),
                    };
                    let mut out = Vec::new();
                    if step > 0 {
                        let mut i = start;
                        while i < stop && out.len() < 100_000 {
                            out.push(Val::Int(i));
                            i += step;
                        }
                    } else if step < 0 {
                        let mut i = start;
                        while i > stop && out.len() < 100_000 {
                            out.push(Val::Int(i));
                            i += step;
                        }
                    }
                    return Ok(Val::List(out));
                }
                if fname == "dict" {
                    return Ok(Val::Map(ev_kw));
                }
                if let Some(mdef) = env.macros.get(fname).cloned() {
                    env.push_scope();
                    for (idx, pname) in mdef.params.iter().enumerate() {
                        let v = ev_args
                            .get(idx)
                            .cloned()
                            .or_else(|| ev_kw.get(pname).cloned())
                            .unwrap_or(Val::Undefined);
                        env.set(pname.clone(), v);
                    }
                    let mut out = String::new();
                    let _ = eval_nodes(&mdef.body, env, &mut out)?;
                    env.pop_scope();
                    return Ok(Val::Str(out));
                }
                return Err(format!("unknown Jinja function '{}'", fname));
            }
            Err("attempted to call non-callable Jinja expression".into())
        }
    }
}

fn eval_is_test(v: &Val, test: &str, arg: Option<&Val>) -> bool {
    match test {
        "defined" => v.is_defined(),
        "undefined" => !v.is_defined(),
        "none" => matches!(v, Val::None),
        "string" => matches!(v, Val::Str(_)),
        "mapping" => matches!(v, Val::Map(_) | Val::Namespace(_)),
        "boolean" => matches!(v, Val::Bool(_)),
        "true" => matches!(v, Val::Bool(true)),
        "false" => matches!(v, Val::Bool(false)),
        "integer" => matches!(v, Val::Int(_)),
        "float" => matches!(v, Val::Float(_)),
        "number" => matches!(v, Val::Int(_) | Val::Float(_)),
        "iterable" | "sequence" => matches!(v, Val::List(_) | Val::Map(_) | Val::Str(_)),
        "odd" => matches!(v, Val::Int(i) if i.rem_euclid(2) == 1),
        "even" => matches!(v, Val::Int(i) if i.rem_euclid(2) == 0),
        "divisibleby" => match (v, arg) {
            (Val::Int(a), Some(Val::Int(b))) if *b != 0 => a % b == 0,
            _ => false,
        },
        "lower" => matches!(v, Val::Str(s) if !s.is_empty() && s.chars().all(|c| !c.is_uppercase())),
        "upper" => matches!(v, Val::Str(s) if !s.is_empty() && s.chars().all(|c| !c.is_lowercase())),
        "escaped" => true,
        "eq" | "equalto" => arg.map(|a| v.eq_val(a)).unwrap_or(false),
        "ne" => arg.map(|a| !v.eq_val(a)).unwrap_or(false),
        "lt" | "lessthan" => match (v.as_f64(), arg.and_then(|a| a.as_f64())) {
            (Some(a), Some(b)) => a < b,
            _ => false,
        },
        "le" => match (v.as_f64(), arg.and_then(|a| a.as_f64())) {
            (Some(a), Some(b)) => a <= b,
            _ => false,
        },
        "gt" | "greaterthan" => match (v.as_f64(), arg.and_then(|a| a.as_f64())) {
            (Some(a), Some(b)) => a > b,
            _ => false,
        },
        "ge" => match (v.as_f64(), arg.and_then(|a| a.as_f64())) {
            (Some(a), Some(b)) => a >= b,
            _ => false,
        },
        "in" => match (v, arg) {
            (Val::Str(needle), Some(Val::Str(hay))) => hay.contains(needle.as_str()),
            (val, Some(Val::List(items))) => items.iter().any(|x| x.eq_val(val)),
            (Val::Str(k), Some(Val::Map(m))) => m.contains_key(k),
            (Val::Str(k), Some(Val::Namespace(ns))) => ns.borrow().contains_key(k),
            _ => false,
        },
        "sameas" => match (v, arg) {
            (Val::Bool(a), Some(Val::Bool(b))) => a == b,
            (Val::None, Some(Val::None)) | (Val::None, None) => true,
            _ => false,
        },
        _ => false,
    }
}

fn eval_method(obj: Val, method: &str, args: &[Val]) -> Val {
    match (&obj, method) {
        (Val::Map(m), "get") => {
            let k = args.first().map(|v| v.to_render_string()).unwrap_or_default();
            m.get(&k).cloned().unwrap_or_else(|| args.get(1).cloned().unwrap_or(Val::None))
        }
        (Val::Map(m), "items") => {
            Val::List(m.iter().map(|(k, v)| Val::List(vec![Val::Str(k.clone()), v.clone()])).collect())
        }
        (Val::Map(m), "keys") => Val::List(m.keys().map(|k| Val::Str(k.clone())).collect()),
        (Val::Map(m), "values") => Val::List(m.values().cloned().collect()),
        (Val::Str(s), "strip") => {
            if let Some(chars) = args.first().map(|v| v.to_render_string()) {
                Val::Str(s.trim_matches(|c| chars.contains(c)).to_string())
            } else {
                Val::Str(s.trim().to_string())
            }
        }
        (Val::Str(s), "lstrip") => {
            if let Some(chars) = args.first().map(|v| v.to_render_string()) {
                Val::Str(s.trim_start_matches(|c| chars.contains(c)).to_string())
            } else {
                Val::Str(s.trim_start().to_string())
            }
        }
        (Val::Str(s), "rstrip") => {
            if let Some(chars) = args.first().map(|v| v.to_render_string()) {
                Val::Str(s.trim_end_matches(|c| chars.contains(c)).to_string())
            } else {
                Val::Str(s.trim_end().to_string())
            }
        }
        (Val::Str(s), "lower") => Val::Str(s.to_lowercase()),
        (Val::Str(s), "upper") => Val::Str(s.to_uppercase()),
        (Val::Str(s), "capitalize") => {
            let mut ch = s.chars();
            let out = match ch.next() {
                None => String::new(),
                Some(first) => first.to_uppercase().collect::<String>() + &ch.as_str().to_lowercase(),
            };
            Val::Str(out)
        }
        (Val::Str(s), "title") => Val::Str(to_title_case(s)),
        (Val::Str(s), "startswith") => {
            let p = args.first().map(|v| v.to_render_string()).unwrap_or_default();
            Val::Bool(s.starts_with(&p))
        }
        (Val::Str(s), "endswith") => {
            let p = args.first().map(|v| v.to_render_string()).unwrap_or_default();
            Val::Bool(s.ends_with(&p))
        }
        (Val::Str(s), "find") => {
            let sub = args.first().map(|v| v.to_render_string()).unwrap_or_default();
            Val::Int(s.find(&sub).map(|idx| s[..idx].chars().count() as i64).unwrap_or(-1))
        }
        (Val::Str(s), "count") => {
            let sub = args.first().map(|v| v.to_render_string()).unwrap_or_default();
            Val::Int(if sub.is_empty() { (s.chars().count() + 1) as i64 } else { s.matches(&sub).count() as i64 })
        }
        (Val::Str(s), "join") => {
            if let Some(Val::List(items)) = args.first() {
                let parts: Vec<String> = items.iter().map(|v| v.to_render_string()).collect();
                Val::Str(parts.join(s))
            } else {
                Val::Str(String::new())
            }
        }
        (Val::Str(s), "replace") => {
            let a = args.first().map(|v| v.to_render_string()).unwrap_or_default();
            let b = args.get(1).map(|v| v.to_render_string()).unwrap_or_default();
            Val::Str(s.replace(&a, &b))
        }
        (Val::Str(s), "split") => {
            if let Some(sep) = args.first().map(|v| v.to_render_string()) {
                Val::List(s.split(&sep).map(|p| Val::Str(p.to_string())).collect())
            } else {
                Val::List(s.split_whitespace().map(|p| Val::Str(p.to_string())).collect())
            }
        }
        _ => Val::Undefined,
    }
}

fn to_title_case(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut cap_next = true;
    for c in s.chars() {
        if c.is_alphanumeric() {
            if cap_next {
                for u in c.to_uppercase() { out.push(u); }
                cap_next = false;
            } else {
                for l in c.to_lowercase() { out.push(l); }
            }
        } else {
            out.push(c);
            cap_next = true;
        }
    }
    out
}

fn format_utc_strftime(fmt: &str) -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let days = secs.div_euclid(86400);
    let rem = secs.rem_euclid(86400);
    let hour = (rem / 3600) as u32;
    let min = ((rem % 3600) / 60) as u32;
    let sec = (rem % 60) as u32;
    let wday = (days + 4).rem_euclid(7) as usize; // 0=Sun..6=Sat

    // Howard Hinnant civil-from-days (exact UTC proleptic Gregorian)
    let z = days + 719468;
    let era = (if z >= 0 { z } else { z - 146096 }) / 146097;
    let doe = (z - era * 146097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let mut year = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = (if mp < 10 { mp + 3 } else { mp - 9 }) as u32;
    if month <= 2 {
        year += 1;
    }

    const MON_SHORT: [&str; 12] = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    const MON_LONG: [&str; 12] = [
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December",
    ];
    const DAY_SHORT: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
    const DAY_LONG: [&str; 7] = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];

    let mut out = String::with_capacity(fmt.len() + 16);
    let mut chars = fmt.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '%' {
            match chars.next() {
                Some('Y') => out.push_str(&format!("{:04}", year)),
                Some('y') => out.push_str(&format!("{:02}", year.rem_euclid(100))),
                Some('m') => out.push_str(&format!("{:02}", month)),
                Some('d') => out.push_str(&format!("{:02}", day)),
                Some('H') => out.push_str(&format!("{:02}", hour)),
                Some('M') => out.push_str(&format!("{:02}", min)),
                Some('S') => out.push_str(&format!("{:02}", sec)),
                Some('b') => out.push_str(MON_SHORT[(month - 1) as usize]),
                Some('B') => out.push_str(MON_LONG[(month - 1) as usize]),
                Some('a') => out.push_str(DAY_SHORT[wday]),
                Some('A') => out.push_str(DAY_LONG[wday]),
                Some('%') => out.push('%'),
                Some(other) => {
                    out.push('%');
                    out.push(other);
                }
                None => out.push('%'),
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn apply_filter(v: Val, name: &str, args: &[Val], kwargs: &OrderedMap<Val>) -> Result<Val, String> {
    match name {
        "default" | "d" => {
            let def = args.first().cloned().unwrap_or(Val::Str(String::new()));
            let boolean = args.get(1).map(|x| x.is_truthy()).unwrap_or(false);
            Ok(if !v.is_defined() || (boolean && !v.is_truthy()) { def } else { v })
        }
        "tojson" => Ok(Val::Str(v.to_json_string())),
        "string" => Ok(Val::Str(v.to_render_string())),
        "trim" => Ok(Val::Str(v.to_render_string().trim().to_string())),
        "lower" => Ok(Val::Str(v.to_render_string().to_lowercase())),
        "upper" => Ok(Val::Str(v.to_render_string().to_uppercase())),
        "length" | "count" => {
            let n = match &v {
                Val::List(a) => a.len() as i64,
                Val::Map(m) => m.len() as i64,
                Val::Str(s) => s.chars().count() as i64,
                _ => 0,
            };
            Ok(Val::Int(n))
        }
        "abs" => Ok(match v {
            Val::Int(i) => Val::Int(i.abs()),
            Val::Float(f) => Val::Float(f.abs()),
            other => other,
        }),
        "capitalize" => {
            let s = v.to_render_string();
            let mut ch = s.chars();
            let out = match ch.next() {
                None => String::new(),
                Some(first) => first.to_uppercase().collect::<String>() + &ch.as_str().to_lowercase(),
            };
            Ok(Val::Str(out))
        }
        "title" => Ok(Val::Str(to_title_case(&v.to_render_string()))),
        "indent" => {
            let width = args.first().and_then(|x| x.as_f64()).map(|f| f.max(0.0) as usize).unwrap_or(4);
            let first = args.get(1).or_else(|| kwargs.get("first")).map(|x| x.is_truthy()).unwrap_or(false);
            let pad = " ".repeat(width);
            let s = v.to_render_string();
            let out: Vec<String> = s
                .split('\n')
                .enumerate()
                .map(|(i, line)| {
                    if (i == 0 && !first) || line.is_empty() {
                        line.to_string()
                    } else {
                        format!("{}{}", pad, line)
                    }
                })
                .collect();
            Ok(Val::Str(out.join("\n")))
        }
        "truncate" => {
            let max_len = args.first().and_then(|x| x.as_f64()).map(|f| f.max(0.0) as usize).unwrap_or(255);
            let end = kwargs.get("end").map(|x| x.to_render_string()).unwrap_or_else(|| "...".into());
            let s = v.to_render_string();
            let chars: Vec<char> = s.chars().collect();
            if chars.len() <= max_len {
                Ok(Val::Str(s))
            } else {
                let keep = max_len.saturating_sub(end.chars().count());
                let mut out: String = chars[..keep].iter().collect();
                out.push_str(&end);
                Ok(Val::Str(out))
            }
        }
        "selectattr" | "rejectattr" => {
            let invert = name == "rejectattr";
            let attr = args.first().map(|x| x.to_render_string()).unwrap_or_default();
            let test = args.get(1).map(|x| x.to_render_string());
            let targ = args.get(2);
            if let Val::List(items) = v {
                let mut out = Vec::new();
                for it in items {
                    let av = it.get_attr(&attr);
                    let m = if let Some(ref t) = test {
                        eval_is_test(&av, t, targ)
                    } else {
                        av.is_truthy()
                    };
                    if m ^ invert {
                        out.push(it);
                    }
                }
                Ok(Val::List(out))
            } else {
                Ok(Val::List(Vec::new()))
            }
        }
        "select" | "reject" => {
            let invert = name == "reject";
            let test = args.first().map(|x| x.to_render_string());
            let targ = args.get(1);
            if let Val::List(items) = v {
                let mut out = Vec::new();
                for it in items {
                    let m = if let Some(ref t) = test {
                        eval_is_test(&it, t, targ)
                    } else {
                        it.is_truthy()
                    };
                    if m ^ invert {
                        out.push(it);
                    }
                }
                Ok(Val::List(out))
            } else {
                Ok(Val::List(Vec::new()))
            }
        }
        "map" => {
            if let Val::List(items) = v {
                if let Some(attr) = kwargs.get("attribute") {
                    let k = attr.to_render_string();
                    let def = kwargs.get("default").cloned();
                    let mut out = Vec::with_capacity(items.len());
                    for it in items {
                        let av = it.get_attr(&k);
                        out.push(if av.is_defined() { av } else { def.clone().unwrap_or(Val::Undefined) });
                    }
                    Ok(Val::List(out))
                } else if let Some(fname) = args.first() {
                    let fn_s = fname.to_render_string();
                    let fargs = if args.len() > 1 { &args[1..] } else { &[] };
                    let mut out = Vec::with_capacity(items.len());
                    for it in items {
                        out.push(apply_filter(it, &fn_s, fargs, kwargs)?);
                    }
                    Ok(Val::List(out))
                } else {
                    Ok(Val::List(items))
                }
            } else {
                Ok(Val::List(Vec::new()))
            }
        }
        "dictsort" => {
            if let Val::Map(m) = v {
                let mut pairs: Vec<(String, Val)> = m.iter().map(|(k, vv)| (k.clone(), vv.clone())).collect();
                let cs = kwargs.get("case_sensitive").map(|x| x.is_truthy()).unwrap_or(false);
                pairs.sort_by(|a, b| if cs { a.0.cmp(&b.0) } else { a.0.to_lowercase().cmp(&b.0.to_lowercase()) });
                Ok(Val::List(pairs.into_iter().map(|(k, vv)| Val::List(vec![Val::Str(k), vv])).collect()))
            } else {
                Ok(Val::List(Vec::new()))
            }
        }
        "e" | "escape" => {
            let s = v.to_render_string()
                .replace('&', "&amp;")
                .replace('<', "&lt;")
                .replace('>', "&gt;")
                .replace('"', "&quot;")
                .replace('\'', "&#39;");
            Ok(Val::Str(s))
        }
        "replace" => {
            let a = args.first().map(|x| x.to_render_string()).unwrap_or_default();
            let b = args.get(1).map(|x| x.to_render_string()).unwrap_or_default();
            Ok(Val::Str(v.to_render_string().replace(&a, &b)))
        }
        "join" => {
            let sep = args.first().map(|x| x.to_render_string()).unwrap_or_default();
            if let Val::List(items) = v {
                let ss: Vec<String> = items.iter().map(|x| x.to_render_string()).collect();
                Ok(Val::Str(ss.join(&sep)))
            } else {
                Ok(Val::Str(v.to_render_string()))
            }
        }
        "reverse" => match v {
            Val::Str(s) => Ok(Val::Str(s.chars().rev().collect())),
            Val::List(mut items) => {
                items.reverse();
                Ok(Val::List(items))
            }
            other => Ok(other),
        },
        "unique" => {
            let cs = kwargs.get("case_sensitive").map(|x| x.is_truthy()).unwrap_or(false);
            if let Val::List(items) = v {
                let mut out: Vec<Val> = Vec::new();
                for it in items {
                    let s = it.to_render_string();
                    let dup = out.iter().any(|x| {
                        if cs { x.to_render_string() == s } else { x.to_render_string().eq_ignore_ascii_case(&s) }
                    });
                    if !dup { out.push(it); }
                }
                Ok(Val::List(out))
            } else {
                Ok(v)
            }
        }
        "sort" => {
            let cs = kwargs.get("case_sensitive").map(|x| x.is_truthy()).unwrap_or(false);
            let attr = kwargs.get("attribute").map(|x| x.to_render_string());
            if let Val::List(mut items) = v {
                items.sort_by(|a, b| {
                    let va = if let Some(ref k) = attr { a.get_attr(k) } else { a.clone() };
                    let vb = if let Some(ref k) = attr { b.get_attr(k) } else { b.clone() };
                    if let (Some(fa), Some(fb)) = (va.as_f64(), vb.as_f64()) {
                        fa.total_cmp(&fb)
                    } else {
                        let sa = va.to_render_string();
                        let sb = vb.to_render_string();
                        if cs { sa.cmp(&sb) } else { sa.to_lowercase().cmp(&sb.to_lowercase()) }
                    }
                });
                Ok(Val::List(items))
            } else {
                Ok(v)
            }
        }
        "first" => match v {
            Val::List(a) => Ok(a.into_iter().next().unwrap_or(Val::Undefined)),
            _ => Ok(Val::Undefined),
        },
        "last" => match v {
            Val::List(a) => Ok(a.into_iter().last().unwrap_or(Val::Undefined)),
            _ => Ok(Val::Undefined),
        },
        "list" => match v {
            Val::List(a) => Ok(Val::List(a)),
            Val::Str(s) => Ok(Val::List(s.chars().map(|c| Val::Str(c.to_string())).collect())),
            Val::Map(m) => Ok(Val::List(m.keys().map(|k| Val::Str(k.clone())).collect())),
            _ => Ok(Val::List(Vec::new())),
        },
        "int" => Ok(Val::Int(match v {
            Val::Int(i) => i,
            Val::Float(f) => f as i64,
            Val::Bool(b) => if b { 1 } else { 0 },
            Val::Str(s) => s.trim().parse::<i64>().unwrap_or(0),
            _ => 0,
        })),
        "float" => Ok(Val::Float(match v {
            Val::Float(f) => f,
            Val::Int(i) => i as f64,
            Val::Str(s) => s.trim().parse::<f64>().unwrap_or(0.0),
            _ => 0.0,
        })),
        "safe" => Ok(v),
        "items" => match v {
            Val::Map(m) => Ok(Val::List(
                m.iter()
                    .map(|(k, vv)| Val::List(vec![Val::Str(k.clone()), vv.clone()]))
                    .collect(),
            )),
            _ => Ok(Val::List(Vec::new())),
        },
        other => Err(format!("unknown Jinja filter '{}'", other)),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LoopFlow {
    Normal,
    Break,
    Continue,
}

fn eval_nodes(nodes: &[Node], env: &mut Env, out: &mut String) -> Result<LoopFlow, String> {
    for node in nodes {
        match node {
            Node::Text(s) => out.push_str(s),
            Node::Print(e) => {
                let v = eval_expr(e, env)?;
                out.push_str(&v.to_render_string());
            }
            Node::Break => return Ok(LoopFlow::Break),
            Node::Continue => return Ok(LoopFlow::Continue),
            Node::If { branches, else_body } => {
                let mut matched = false;
                for (cond, body) in branches {
                    if eval_expr(cond, env)?.is_truthy() {
                        let flow = eval_nodes(body, env, out)?;
                        if flow != LoopFlow::Normal {
                            return Ok(flow);
                        }
                        matched = true;
                        break;
                    }
                }
                if !matched {
                    let flow = eval_nodes(else_body, env, out)?;
                    if flow != LoopFlow::Normal {
                        return Ok(flow);
                    }
                }
            }
            Node::For { vars, iter, filter, body, else_body } => {
                let seq = eval_expr(iter, env)?;
                let raw_items: Vec<Val> = match seq {
                    Val::List(a) => a,
                    Val::Map(m) => m.keys().map(|k| Val::Str(k.clone())).collect(),
                    Val::Str(s) => s.chars().map(|c| Val::Str(c.to_string())).collect(),
                    _ => Vec::new(),
                };
                let items: Vec<Val> = if let Some(fexpr) = filter {
                    let mut kept = Vec::with_capacity(raw_items.len());
                    for item in raw_items {
                        env.push_scope();
                        if vars.len() == 1 {
                            env.set(vars[0].clone(), item.clone());
                        } else if let Val::List(ref tuple) = item {
                            for (vi, vn) in vars.iter().enumerate() {
                                env.set(vn.clone(), tuple.get(vi).cloned().unwrap_or(Val::Undefined));
                            }
                        }
                        let pass = eval_expr(fexpr, env)?.is_truthy();
                        env.pop_scope();
                        if pass {
                            kept.push(item);
                        }
                    }
                    kept
                } else {
                    raw_items
                };
                let len = items.len();
                if len == 0 {
                    let flow = eval_nodes(else_body, env, out)?;
                    if flow != LoopFlow::Normal {
                        return Ok(flow);
                    }
                    continue;
                }
                for idx in 0..len {
                    let item = items[idx].clone();
                    env.push_scope();
                    let mut lp = OrderedMap::new();
                    lp.insert("index0".into(), Val::Int(idx as i64));
                    lp.insert("index".into(), Val::Int((idx + 1) as i64));
                    lp.insert("revindex0".into(), Val::Int((len - 1 - idx) as i64));
                    lp.insert("revindex".into(), Val::Int((len - idx) as i64));
                    lp.insert("first".into(), Val::Bool(idx == 0));
                    lp.insert("last".into(), Val::Bool(idx + 1 == len));
                    lp.insert("length".into(), Val::Int(len as i64));
                    lp.insert(
                        "previtem".into(),
                        if idx > 0 { items[idx - 1].clone() } else { Val::Undefined },
                    );
                    lp.insert(
                        "nextitem".into(),
                        if idx + 1 < len { items[idx + 1].clone() } else { Val::Undefined },
                    );
                    env.set("loop".into(), Val::Map(lp));
                    if vars.len() == 1 {
                        env.set(vars[0].clone(), item);
                    } else if let Val::List(tuple) = item {
                        for (vi, vn) in vars.iter().enumerate() {
                            env.set(vn.clone(), tuple.get(vi).cloned().unwrap_or(Val::Undefined));
                        }
                    }
                    let flow = eval_nodes(body, env, out)?;
                    env.pop_scope();
                    match flow {
                        LoopFlow::Normal | LoopFlow::Continue => {}
                        LoopFlow::Break => break,
                    }
                }
            }
            Node::SetVar { name, expr } => {
                let v = eval_expr(expr, env)?;
                env.set(name.clone(), v);
            }
            Node::SetBlock { name, body } => {
                let mut buf = String::new();
                let _ = eval_nodes(body, env, &mut buf)?;
                env.set(name.clone(), Val::Str(buf));
            }
            Node::SetAttr { target, attr, expr } => {
                let v = eval_expr(expr, env)?;
                if let Val::Namespace(ns) = env.get(target) {
                    ns.borrow_mut().insert(attr.clone(), v);
                }
            }
            Node::Macro { name, params, body } => {
                env.macros.insert(
                    name.clone(),
                    MacroDef {
                        params: params.clone(),
                        body: body.clone(),
                    },
                );
            }
        }
    }
    Ok(LoopFlow::Normal)
}

/// Compiled Jinja2 chat template ready for zero-overhead rendering!
#[derive(Debug, Clone)]
pub struct JinjaTemplate {
    ast: Vec<Node>,
}

impl JinjaTemplate {
    pub fn parse(src: &str) -> Result<Self, String> {
        let chunks = tokenize_template(src)?;
        let mut pos = 0usize;
        let (ast, _) = parse_nodes(&chunks, &mut pos, &[])?;
        Ok(Self { ast })
    }

    pub fn render_chat(
        &self,
        messages: &[Json],
        tools: Option<&[Json]>,
        bos_token: &str,
        eos_token: &str,
        add_generation_prompt: bool,
        enable_thinking: bool,
    ) -> Result<String, String> {
        let mut globals = BTreeMap::new();
        globals.insert("messages".into(), Val::List(messages.iter().map(Val::from_json).collect()));
        if let Some(t) = tools {
            if !t.is_empty() {
                globals.insert("tools".into(), Val::List(t.iter().map(Val::from_json).collect()));
            } else {
                globals.insert("tools".into(), Val::None);
            }
        } else {
            globals.insert("tools".into(), Val::None);
        }
        globals.insert("bos_token".into(), Val::Str(bos_token.to_string()));
        globals.insert("eos_token".into(), Val::Str(eos_token.to_string()));
        globals.insert("add_generation_prompt".into(), Val::Bool(add_generation_prompt));
        globals.insert("enable_thinking".into(), Val::Bool(enable_thinking));
        globals.insert(
            "reasoning_effort".into(),
            if enable_thinking { Val::Str("low".into()) } else { Val::None },
        );
        let mut env = Env::new(globals);
        let mut out = String::new();
        let _ = eval_nodes(&self.ast, &mut env, &mut out)?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jinja_filtered_for_and_macro_render_extra_keys() {
        let tmpl_src = r#"{% macro render_extra_keys(json_dict, handled_keys) %}
{%- if json_dict is mapping %}
{%- for json_key in json_dict if json_key not in handled_keys %}
{%- if json_dict[json_key] is mapping or (json_dict[json_key] is sequence and json_dict[json_key] is not string) %}
{{- '<' ~ json_key ~ '>' ~ (json_dict[json_key] | tojson | safe) ~ '</' ~ json_key ~ '>' }}
{%- else %}
{{- '<' ~ json_key ~ '>' ~ (json_dict[json_key] | string) ~ '</' ~ json_key ~ '>' }}
{%- endif %}
{%- endfor %}
{%- endif %}
{% endmacro %}
{%- set handled = ['name', 'type'] -%}
{{- render_extra_keys(messages[0], handled) -}}"#;
        let tmpl = JinjaTemplate::parse(tmpl_src).expect("parse filtered for macro");
        let msg = Json::parse(r#"{"name":"x","type":"int","min":1,"tags":["a","b"]}"#).unwrap();
        let out = tmpl
            .render_chat(&[msg], None, "", "", false, false)
            .expect("render");
        assert_eq!(out.trim(), r#"<min>1</min><tags>["a", "b"]</tags>"#);
    }

    #[test]
    fn jinja_nemotron_cascade3_full_template_if_present() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/nemotron-cascade-3-30b-a3b-4bit/chat_template.jinja");
        if !path.exists() {
            return;
        }
        let src = std::fs::read_to_string(path).unwrap();
        let tmpl = JinjaTemplate::parse(&src).expect("parse Nemotron-Cascade-3 chat_template.jinja");
        let msgs = vec![
            Json::parse(r#"{"role":"system","content":"You are helpful."}"#).unwrap(),
            Json::parse(r#"{"role":"user","content":"Hi"}"#).unwrap(),
        ];
        let tools = vec![Json::parse(
            r#"{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string","description":"City","x-extra":[1,2]}},"required":["city"]}}}"#,
        )
        .unwrap()];
        let rendered_no_tools = tmpl
            .render_chat(&msgs, None, "<s>", "<|im_end|>", true, false)
            .expect("render without tools");
        assert!(rendered_no_tools.contains("<|im_start|>system\nYou are helpful.<|im_end|>"));
        assert!(rendered_no_tools.contains("<|im_start|>user\nHi<|im_end|>"));
        assert!(rendered_no_tools.ends_with("<|im_start|>assistant\n<think></think>"));

        let rendered_tools = tmpl
            .render_chat(&msgs, Some(&tools), "<s>", "<|im_end|>", true, true)
            .expect("render with tools");
        assert!(rendered_tools.contains("<name>get_weather</name>"));
        assert!(rendered_tools.contains("<x-extra>[1, 2]</x-extra>"));
        assert!(rendered_tools.ends_with("<|im_start|>assistant\n<think>"));
    }
}
