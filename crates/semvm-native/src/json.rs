//! Zero-dependency fast JSON parser for `config.json`, `.safetensors` headers, `tokenizer.json`,
//! and `.slab` manifests (RFC 8259 compliant, exact `i64` integers, insertion-ordered objects,
//! UTF-16 surrogate pairs & scientific floats).

use std::collections::HashMap;
use std::ops::Index;

/// Zero-dependency insertion-ordered string map with O(1) lookup (matches Python `dict` / JSON key order).
#[derive(Debug, Clone)]
pub struct OrderedMap<V> {
    entries: Vec<(String, V)>,
    index: HashMap<String, usize>,
}

impl<V> Default for OrderedMap<V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V> OrderedMap<V> {
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
            index: HashMap::new(),
        }
    }

    #[allow(dead_code)]
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            entries: Vec::with_capacity(cap),
            index: HashMap::with_capacity(cap),
        }
    }

    pub fn insert(&mut self, key: String, val: V) -> Option<V> {
        if let Some(&idx) = self.index.get(&key) {
            Some(std::mem::replace(&mut self.entries[idx].1, val))
        } else {
            let idx = self.entries.len();
            self.index.insert(key.clone(), idx);
            self.entries.push((key, val));
            None
        }
    }

    pub fn get(&self, key: &str) -> Option<&V> {
        self.index.get(key).map(|&i| &self.entries[i].1)
    }

    pub fn contains_key(&self, key: &str) -> bool {
        self.index.contains_key(key)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = (&String, &V)> {
        self.entries.iter().map(|(k, v)| (k, v))
    }

    pub fn keys(&self) -> impl Iterator<Item = &String> {
        self.entries.iter().map(|(k, _)| k)
    }

    pub fn values(&self) -> impl Iterator<Item = &V> {
        self.entries.iter().map(|(_, v)| v)
    }
}

impl<V> Index<&str> for OrderedMap<V> {
    type Output = V;
    fn index(&self, key: &str) -> &Self::Output {
        self.get(key).expect("key not found in OrderedMap")
    }
}

impl<V> Index<&String> for OrderedMap<V> {
    type Output = V;
    fn index(&self, key: &String) -> &Self::Output {
        self.get(key.as_str()).expect("key not found in OrderedMap")
    }
}

impl<'a, V> IntoIterator for &'a OrderedMap<V> {
    type Item = (&'a String, &'a V);
    type IntoIter = std::iter::Map<std::slice::Iter<'a, (String, V)>, fn(&'a (String, V)) -> (&'a String, &'a V)>;

    fn into_iter(self) -> Self::IntoIter {
        fn proj<V>(pair: &(String, V)) -> (&String, &V) {
            (&pair.0, &pair.1)
        }
        self.entries.iter().map(proj::<V>)
    }
}

#[derive(Debug, Clone)]
pub enum Json {
    Null,
    Bool(bool),
    Int(i64),
    Num(f64),
    /// Exact lexeme for integers overflowing `i64` (e.g. `9223372036854775809`) or
    /// non-finite floats (e.g. `1e999`), preventing silent saturation or `null` coercion (TOOL-03).
    BigNum(String),
    Str(String),
    Arr(Vec<Json>),
    Obj(OrderedMap<Json>),
}

impl Json {
    pub fn parse(input: &str) -> Result<Self, String> {
        let mut p = Parser {
            b: input.as_bytes(),
            pos: 0,
            depth: 0,
        };
        let v = p.parse_value()?;
        p.skip_ws();
        if p.pos != p.b.len() {
            return Err(format!("trailing bytes after JSON value at offset {}", p.pos));
        }
        Ok(v)
    }

    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(m) => m.get(key),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    #[allow(dead_code)]
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Json::Int(i) => Some(*i),
            Json::Num(n)
                if n.is_finite()
                    && n.fract() == 0.0
                    && n.abs() < 9_007_199_254_740_992.0 =>
            {
                Some(*n as i64)
            }
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Json::Int(i) => Some(*i as f64),
            Json::Num(n) => Some(*n),
            Json::BigNum(s) => s.parse::<f64>().ok().filter(|x| x.is_finite()),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Json::Int(i) if *i >= 0 => Some(*i as u64),
            Json::BigNum(s) => s.parse::<u64>().ok(),
            Json::Num(n) if n.is_finite() && *n >= 0.0 && *n < 9_007_199_254_740_992.0 => {
                Some(*n as u64)
            }
            _ => None,
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        self.as_u64().map(|v| v as usize)
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Json::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_arr(&self) -> Option<&[Json]> {
        match self {
            Json::Arr(a) => Some(a.as_slice()),
            _ => None,
        }
    }

    pub fn as_obj(&self) -> Option<&OrderedMap<Json>> {
        match self {
            Json::Obj(m) => Some(m),
            _ => None,
        }
    }
}

/// Maximum container nesting accepted by the parser (serde_json's
/// 128-style guard): hostile/corrupt inputs like `[[[[...` must error,
/// not overflow the stack via recursive parse_value/Json drop.
const MAX_DEPTH: usize = 128;

struct Parser<'a> {
    b: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> Parser<'a> {
    #[inline]
    fn skip_ws(&mut self) {
        while self.pos < self.b.len() {
            match self.b[self.pos] {
                b' ' | b'\n' | b'\r' | b'\t' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn parse_value(&mut self) -> Result<Json, String> {
        self.skip_ws();
        if self.pos >= self.b.len() {
            return Err("unexpected EOF in JSON".into());
        }
        match self.b[self.pos] {
            b'"' => Ok(Json::Str(self.parse_string()?)),
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b't' => {
                if self.b[self.pos..].starts_with(b"true") {
                    self.pos += 4;
                    Ok(Json::Bool(true))
                } else {
                    Err("invalid literal".into())
                }
            }
            b'f' => {
                if self.b[self.pos..].starts_with(b"false") {
                    self.pos += 5;
                    Ok(Json::Bool(false))
                } else {
                    Err("invalid literal".into())
                }
            }
            b'n' => {
                if self.b[self.pos..].starts_with(b"null") {
                    self.pos += 4;
                    Ok(Json::Null)
                } else {
                    Err("invalid literal".into())
                }
            }
            b'-' | b'0'..=b'9' => self.parse_number(),
            c => Err(format!("unexpected byte '{}' at {}", c as char, self.pos)),
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.pos + 4 > self.b.len() {
            return Err("truncated \\uXXXX escape".into());
        }
        let s = std::str::from_utf8(&self.b[self.pos..self.pos + 4]).map_err(|_| "bad utf8")?;
        self.pos += 4;
        u16::from_str_radix(s, 16).map_err(|_| format!("bad hex '{}'", s))
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.pos += 1; // skip opening '"'
        let start = self.pos;
        // Fast path: scan for '"' or '\\'
        while self.pos < self.b.len() {
            let c = self.b[self.pos];
            if c == b'"' {
                let s = std::str::from_utf8(&self.b[start..self.pos])
                    .map_err(|_| "invalid utf8 in json string")?
                    .to_string();
                self.pos += 1;
                return Ok(s);
            }
            if c == b'\\' {
                break;
            }
            if c < 0x20 {
                return Err("unescaped control character in JSON string".into());
            }
            self.pos += 1;
        }

        let mut out = String::from(
            std::str::from_utf8(&self.b[start..self.pos]).map_err(|_| "bad utf8")?,
        );
        while self.pos < self.b.len() {
            let c = self.b[self.pos];
            self.pos += 1;
            if c == b'"' {
                return Ok(out);
            }
            if c < 0x20 {
                return Err("unescaped control character in JSON string".into());
            }
            if c == b'\\' {
                if self.pos >= self.b.len() {
                    return Err("truncated escape".into());
                }
                let esc = self.b[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if self.pos + 2 <= self.b.len()
                                && self.b[self.pos] == b'\\'
                                && self.b[self.pos + 1] == b'u'
                            {
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                let combined = 0x10000
                                    + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                                if let Some(ch) = char::from_u32(combined) {
                                    out.push(ch);
                                }
                            }
                        } else if let Some(ch) = char::from_u32(code as u32) {
                            out.push(ch);
                        }
                    }
                    other => return Err(format!("invalid JSON escape '\\{}'", other as char)),
                }
            } else {
                // Multi-byte UTF-8 passthrough
                let s0 = self.pos - 1;
                while self.pos < self.b.len() && (self.b[self.pos] & 0xC0) == 0x80 {
                    self.pos += 1;
                }
                let chunk = std::str::from_utf8(&self.b[s0..self.pos]).map_err(|_| "bad utf8")?;
                out.push_str(chunk);
            }
        }
        Err("unterminated JSON string".into())
    }

    fn parse_number(&mut self) -> Result<Json, String> {
        let start = self.pos;
        if self.b[self.pos] == b'-' {
            self.pos += 1;
        }
        if self.pos >= self.b.len() || !self.b[self.pos].is_ascii_digit() {
            return Err("invalid JSON number".into());
        }
        if self.b[self.pos] == b'0' {
            self.pos += 1;
            if self.pos < self.b.len() && self.b[self.pos].is_ascii_digit() {
                return Err("leading zero not allowed in JSON number".into());
            }
        } else {
            while self.pos < self.b.len() && self.b[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
        }
        let mut is_float = false;
        if self.pos < self.b.len() && self.b[self.pos] == b'.' {
            is_float = true;
            self.pos += 1;
            let frac_start = self.pos;
            while self.pos < self.b.len() && self.b[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
            if self.pos == frac_start {
                return Err("missing fractional digits in JSON number".into());
            }
        }
        if self.pos < self.b.len() && matches!(self.b[self.pos], b'e' | b'E') {
            is_float = true;
            self.pos += 1;
            if self.pos < self.b.len() && matches!(self.b[self.pos], b'+' | b'-') {
                self.pos += 1;
            }
            let exp_start = self.pos;
            while self.pos < self.b.len() && self.b[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
            if self.pos == exp_start {
                return Err("missing exponent digits in JSON number".into());
            }
        }
        let s = std::str::from_utf8(&self.b[start..self.pos]).map_err(|_| "bad num utf8")?;
        if !is_float {
            if let Ok(iv) = s.parse::<i64>() {
                return Ok(Json::Int(iv));
            }
            return Ok(Json::BigNum(s.to_string()));
        }
        let v: f64 = s.parse().map_err(|_| format!("invalid number '{}'", s))?;
        if !v.is_finite() {
            return Ok(Json::BigNum(s.to_string()));
        }
        Ok(Json::Num(v))
    }

    fn parse_array(&mut self) -> Result<Json, String> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err("JSON nesting too deep".into());
        }
        self.pos += 1;
        let mut out = Vec::new();
        self.skip_ws();
        if self.pos < self.b.len() && self.b[self.pos] == b']' {
            self.pos += 1;
            self.depth -= 1;
            return Ok(Json::Arr(out));
        }
        loop {
            out.push(self.parse_value()?);
            self.skip_ws();
            if self.pos >= self.b.len() {
                return Err("unterminated array".into());
            }
            match self.b[self.pos] {
                b',' => self.pos += 1,
                b']' => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(Json::Arr(out));
                }
                c => return Err(format!("expected ',' or ']', got '{}'", c as char)),
            }
        }
    }

    fn parse_object(&mut self) -> Result<Json, String> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err("JSON nesting too deep".into());
        }
        self.pos += 1;
        let mut map = OrderedMap::new();
        self.skip_ws();
        if self.pos < self.b.len() && self.b[self.pos] == b'}' {
            self.pos += 1;
            self.depth -= 1;
            return Ok(Json::Obj(map));
        }
        loop {
            self.skip_ws();
            if self.pos >= self.b.len() || self.b[self.pos] != b'"' {
                return Err("expected string key in object".into());
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.pos >= self.b.len() || self.b[self.pos] != b':' {
                return Err("expected ':' after object key".into());
            }
            self.pos += 1;
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            if self.pos >= self.b.len() {
                return Err("unterminated object".into());
            }
            match self.b[self.pos] {
                b',' => self.pos += 1,
                b'}' => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(Json::Obj(map));
                }
                c => return Err(format!("expected ',' or '}}', got '{}'", c as char)),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deep_nesting_errors_instead_of_stack_overflow() {
        let mut s = "[".repeat(100_000);
        s.push_str(&"]".repeat(100_000));
        let e = Json::parse(&s).unwrap_err();
        assert!(e.contains("too deep"), "got: {e}");
        let mut o = String::new();
        for _ in 0..100_000 {
            o.push_str("{\"a\":");
        }
        o.push('1');
        for _ in 0..100_000 {
            o.push('}');
        }
        assert!(Json::parse(&o).unwrap_err().contains("too deep"));
        // Legitimate nesting under the cap still parses.
        let ok = format!("{}1{}", "[".repeat(64), "]".repeat(64));
        assert!(Json::parse(&ok).is_ok());
        let v = Json::parse("{\"a\":[1,2.5,\"x\",true,null]}").unwrap();
        assert_eq!(v.as_obj().unwrap().get("a").unwrap().as_arr().unwrap().len(), 5);
    }
}
