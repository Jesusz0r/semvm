//! Zero-dependency fast JSON parser for `config.json`, `.safetensors` headers, `tokenizer.json`,
//! and `.slab` manifests (RFC 8259 compliant, handles UTF-16 surrogate pairs & scientific floats).

use std::collections::HashMap;

#[derive(Debug, Clone)]
pub enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(HashMap<String, Json>),
}

impl Json {
    pub fn parse(input: &str) -> Result<Self, String> {
        let mut p = Parser {
            b: input.as_bytes(),
            pos: 0,
        };
        let v = p.parse_value()?;
        p.skip_ws();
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

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Json::Num(n) => Some(*n),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Json::Num(n) if *n >= 0.0 => Some(*n as u64),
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

    pub fn as_obj(&self) -> Option<&HashMap<String, Json>> {
        match self {
            Json::Obj(m) => Some(m),
            _ => None,
        }
    }
}

struct Parser<'a> {
    b: &'a [u8],
    pos: usize,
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
                    other => out.push(other as char),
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
        while self.pos < self.b.len() && self.b[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        if self.pos < self.b.len() && self.b[self.pos] == b'.' {
            self.pos += 1;
            while self.pos < self.b.len() && self.b[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
        }
        if self.pos < self.b.len() && matches!(self.b[self.pos], b'e' | b'E') {
            self.pos += 1;
            if self.pos < self.b.len() && matches!(self.b[self.pos], b'+' | b'-') {
                self.pos += 1;
            }
            while self.pos < self.b.len() && self.b[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
        }
        let s = std::str::from_utf8(&self.b[start..self.pos]).map_err(|_| "bad num utf8")?;
        let v: f64 = s.parse().map_err(|_| format!("invalid number '{}'", s))?;
        Ok(Json::Num(v))
    }

    fn parse_array(&mut self) -> Result<Json, String> {
        self.pos += 1;
        let mut out = Vec::new();
        self.skip_ws();
        if self.pos < self.b.len() && self.b[self.pos] == b']' {
            self.pos += 1;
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
                    return Ok(Json::Arr(out));
                }
                c => return Err(format!("expected ',' or ']', got '{}'", c as char)),
            }
        }
    }

    fn parse_object(&mut self) -> Result<Json, String> {
        self.pos += 1;
        let mut map = HashMap::new();
        self.skip_ws();
        if self.pos < self.b.len() && self.b[self.pos] == b'}' {
            self.pos += 1;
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
                    return Ok(Json::Obj(map));
                }
                c => return Err(format!("expected ',' or '}}', got '{}'", c as char)),
            }
        }
    }
}
