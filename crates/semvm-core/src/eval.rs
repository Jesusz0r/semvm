//! Deterministic interpreter & functional verifier for `TypedPipe` programs.
//!
//! Enables measuring true execution accuracy (`pass@1` against hidden test inputs),
//! not just syntactic or static type validity.

use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    List(Vec<Value>),
    Struct(String, HashMap<String, Value>),
}

impl Value {
    pub fn approx_eq(&self, other: &Value) -> bool {
        match (self, other) {
            (Value::Float(a), Value::Float(b)) => (a - b).abs() < 1e-4,
            (Value::List(a), Value::List(b)) => {
                a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.approx_eq(y))
            }
            _ => self == other,
        }
    }
}

pub type HostFn = Box<dyn Fn(&[Value]) -> Result<Value, String>>;

pub struct EvalEnv {
    pub vars: HashMap<String, Value>,
    pub fns: HashMap<String, HostFn>,
}

impl EvalEnv {
    pub fn new() -> Self {
        Self {
            vars: HashMap::new(),
            fns: HashMap::new(),
        }
    }

    pub fn set_var(&mut self, name: &str, val: Value) {
        self.vars.insert(name.to_string(), val);
    }

    pub fn add_fn<F>(&mut self, name: &str, f: F)
    where
        F: Fn(&[Value]) -> Result<Value, String> + 'static,
    {
        self.fns.insert(name.to_string(), Box::new(f));
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Let,
    Return,
    If,
    Else,
    True,
    False,
    Ident(String),
    Int(i64),
    Float(f64),
    Str(String),
    Colon,
    Semi,
    Comma,
    Dot,
    Eq,
    EqEq,
    Neq,
    Lt,
    Le,
    Gt,
    Ge,
    Plus,
    Minus,
    Star,
    Slash,
    AndAnd,
    OrOr,
    LParen,
    RParen,
    LBrace,
    RBrace,
}

fn lex(src: &str) -> Result<Vec<Tok>, String> {
    let bytes = src.as_bytes();
    let mut i = 0;
    let mut out = Vec::new();
    while i < bytes.len() {
        let b = bytes[i];
        if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
            i += 1;
            continue;
        }
        if b == b'"' {
            i += 1;
            let mut s = String::new();
            let mut closed = false;
            while i < bytes.len() {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 1;
                    match bytes[i] {
                        b'"' => s.push('"'),
                        b'\\' => s.push('\\'),
                        b'n' => s.push('\n'),
                        b't' => s.push('\t'),
                        other => return Err(format!("bad escape \\{}", other as char)),
                    }
                    i += 1;
                } else if bytes[i] == b'"' {
                    i += 1;
                    closed = true;
                    break;
                } else {
                    s.push(bytes[i] as char);
                    i += 1;
                }
            }
            if !closed {
                return Err("unterminated string".into());
            }
            out.push(Tok::Str(s));
            continue;
        }
        if b.is_ascii_digit() {
            let start = i;
            let mut is_float = false;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if i < bytes.len() && bytes[i] == b'.' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit() {
                is_float = true;
                i += 1;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
            }
            let raw = &src[start..i];
            if is_float {
                out.push(Tok::Float(raw.parse::<f64>().map_err(|e| e.to_string())?));
            } else {
                out.push(Tok::Int(raw.parse::<i64>().map_err(|e| e.to_string())?));
            }
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let word = &src[start..i];
            out.push(match word {
                "let" => Tok::Let,
                "return" => Tok::Return,
                "if" => Tok::If,
                "else" => Tok::Else,
                "true" => Tok::True,
                "false" => Tok::False,
                _ => Tok::Ident(word.to_string()),
            });
            continue;
        }
        // Two-char tokens
        if i + 1 < bytes.len() {
            let two = &src[i..i + 2];
            let matched = match two {
                "==" => Some(Tok::EqEq),
                "!=" => Some(Tok::Neq),
                "<=" => Some(Tok::Le),
                ">=" => Some(Tok::Ge),
                "&&" => Some(Tok::AndAnd),
                "||" => Some(Tok::OrOr),
                _ => None,
            };
            if let Some(tok) = matched {
                out.push(tok);
                i += 2;
                continue;
            }
        }
        let tok = match b {
            b':' => Tok::Colon,
            b';' => Tok::Semi,
            b',' => Tok::Comma,
            b'.' => Tok::Dot,
            b'=' => Tok::Eq,
            b'<' => Tok::Lt,
            b'>' => Tok::Gt,
            b'+' => Tok::Plus,
            b'-' => Tok::Minus,
            b'*' => Tok::Star,
            b'/' => Tok::Slash,
            b'(' => Tok::LParen,
            b')' => Tok::RParen,
            b'{' => Tok::LBrace,
            b'}' => Tok::RBrace,
            _ => return Err(format!("unexpected char '{}'", b as char)),
        };
        out.push(tok);
        i += 1;
    }
    Ok(out)
}

struct Parser<'a> {
    toks: Vec<Tok>,
    pos: usize,
    env: &'a mut EvalEnv,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }

    fn next(&mut self) -> Option<Tok> {
        if self.pos < self.toks.len() {
            let t = self.toks[self.pos].clone();
            self.pos += 1;
            Some(t)
        } else {
            None
        }
    }

    fn expect(&mut self, expected: Tok) -> Result<(), String> {
        match self.next() {
            Some(t) if t == expected => Ok(()),
            other => Err(format!("expected {:?}, got {:?}", expected, other)),
        }
    }

    fn run_program(&mut self) -> Result<Value, String> {
        while let Some(t) = self.peek().cloned() {
            match t {
                Tok::Let => {
                    self.next();
                    let name = match self.next() {
                        Some(Tok::Ident(s)) => s,
                        other => return Err(format!("expected ident after let, got {:?}", other)),
                    };
                    self.expect(Tok::Colon)?;
                    // Skip type annotation (`Ident` or `List<Ident>`).
                    self.skip_type()?;
                    self.expect(Tok::Eq)?;
                    let val = self.eval_or()?;
                    self.expect(Tok::Semi)?;
                    self.env.vars.insert(name, val);
                }
                Tok::Return => {
                    self.next();
                    let val = self.eval_or()?;
                    self.expect(Tok::Semi)?;
                    return Ok(val);
                }
                other => return Err(format!("unexpected token {:?} at stmt level", other)),
            }
        }
        Err("missing return statement".into())
    }

    fn skip_type(&mut self) -> Result<(), String> {
        match self.next() {
            Some(Tok::Ident(_)) => {
                if self.peek() == Some(&Tok::Lt) {
                    self.next();
                    self.skip_type()?;
                    self.expect(Tok::Gt)?;
                }
                Ok(())
            }
            other => Err(format!("expected type name, got {:?}", other)),
        }
    }

    fn eval_or(&mut self) -> Result<Value, String> {
        let mut lhs = self.eval_and()?;
        while self.peek() == Some(&Tok::OrOr) {
            self.next();
            let rhs = self.eval_and()?;
            match (lhs, rhs) {
                (Value::Bool(a), Value::Bool(b)) => lhs = Value::Bool(a || b),
                _ => return Err("type error in ||".into()),
            }
        }
        Ok(lhs)
    }

    fn eval_and(&mut self) -> Result<Value, String> {
        let mut lhs = self.eval_cmp()?;
        while self.peek() == Some(&Tok::AndAnd) {
            self.next();
            let rhs = self.eval_cmp()?;
            match (lhs, rhs) {
                (Value::Bool(a), Value::Bool(b)) => lhs = Value::Bool(a && b),
                _ => return Err("type error in &&".into()),
            }
        }
        Ok(lhs)
    }

    fn eval_cmp(&mut self) -> Result<Value, String> {
        let mut lhs = self.eval_add()?;
        while let Some(op @ (Tok::EqEq | Tok::Neq | Tok::Lt | Tok::Le | Tok::Gt | Tok::Ge)) =
            self.peek().cloned()
        {
            self.next();
            let rhs = self.eval_add()?;
            lhs = match (lhs, rhs, op) {
                (Value::Int(a), Value::Int(b), Tok::EqEq) => Value::Bool(a == b),
                (Value::Int(a), Value::Int(b), Tok::Neq) => Value::Bool(a != b),
                (Value::Int(a), Value::Int(b), Tok::Lt) => Value::Bool(a < b),
                (Value::Int(a), Value::Int(b), Tok::Le) => Value::Bool(a <= b),
                (Value::Int(a), Value::Int(b), Tok::Gt) => Value::Bool(a > b),
                (Value::Int(a), Value::Int(b), Tok::Ge) => Value::Bool(a >= b),
                (Value::Float(a), Value::Float(b), Tok::EqEq) => Value::Bool((a - b).abs() < 1e-9),
                (Value::Float(a), Value::Float(b), Tok::Neq) => Value::Bool((a - b).abs() >= 1e-9),
                (Value::Float(a), Value::Float(b), Tok::Lt) => Value::Bool(a < b),
                (Value::Float(a), Value::Float(b), Tok::Le) => Value::Bool(a <= b),
                (Value::Float(a), Value::Float(b), Tok::Gt) => Value::Bool(a > b),
                (Value::Float(a), Value::Float(b), Tok::Ge) => Value::Bool(a >= b),
                (Value::Str(a), Value::Str(b), Tok::EqEq) => Value::Bool(a == b),
                (Value::Str(a), Value::Str(b), Tok::Neq) => Value::Bool(a != b),
                (Value::Bool(a), Value::Bool(b), Tok::EqEq) => Value::Bool(a == b),
                (Value::Bool(a), Value::Bool(b), Tok::Neq) => Value::Bool(a != b),
                _ => return Err("type error in comparison".into()),
            };
        }
        Ok(lhs)
    }

    fn eval_add(&mut self) -> Result<Value, String> {
        let mut lhs = self.eval_mul()?;
        while let Some(op @ (Tok::Plus | Tok::Minus)) = self.peek().cloned() {
            self.next();
            let rhs = self.eval_mul()?;
            lhs = match (lhs, rhs, op) {
                (Value::Int(a), Value::Int(b), Tok::Plus) => Value::Int(a + b),
                (Value::Int(a), Value::Int(b), Tok::Minus) => Value::Int(a - b),
                (Value::Float(a), Value::Float(b), Tok::Plus) => Value::Float(a + b),
                (Value::Float(a), Value::Float(b), Tok::Minus) => Value::Float(a - b),
                (Value::Str(a), Value::Str(b), Tok::Plus) => Value::Str(format!("{}{}", a, b)),
                _ => return Err("type error in +/-".into()),
            };
        }
        Ok(lhs)
    }

    fn eval_mul(&mut self) -> Result<Value, String> {
        let mut lhs = self.eval_postfix()?;
        while let Some(op @ (Tok::Star | Tok::Slash)) = self.peek().cloned() {
            self.next();
            let rhs = self.eval_postfix()?;
            lhs = match (lhs, rhs, op) {
                (Value::Int(a), Value::Int(b), Tok::Star) => Value::Int(a * b),
                (Value::Int(a), Value::Int(b), Tok::Slash) => {
                    if b == 0 {
                        return Err("division by zero".into());
                    }
                    Value::Int(a / b)
                }
                (Value::Float(a), Value::Float(b), Tok::Star) => Value::Float(a * b),
                (Value::Float(a), Value::Float(b), Tok::Slash) => {
                    if b.abs() < 1e-12 {
                        return Err("float division by zero".into());
                    }
                    Value::Float(a / b)
                }
                _ => return Err("type error in * or /".into()),
            };
        }
        Ok(lhs)
    }

    fn eval_postfix(&mut self) -> Result<Value, String> {
        let mut val = self.eval_primary()?;
        while self.peek() == Some(&Tok::Dot) {
            self.next();
            let field = match self.next() {
                Some(Tok::Ident(s)) => s,
                other => return Err(format!("expected field name, got {:?}", other)),
            };
            match val {
                Value::Struct(sname, fields) => {
                    val = fields
                        .get(&field)
                        .cloned()
                        .ok_or_else(|| format!("struct {} has no field {}", sname, field))?;
                }
                _ => return Err(format!("cannot access field '{}' on non-struct", field)),
            }
        }
        Ok(val)
    }

    fn eval_primary(&mut self) -> Result<Value, String> {
        match self.next() {
            Some(Tok::Int(n)) => Ok(Value::Int(n)),
            Some(Tok::Float(x)) => Ok(Value::Float(x)),
            Some(Tok::True) => Ok(Value::Bool(true)),
            Some(Tok::False) => Ok(Value::Bool(false)),
            Some(Tok::Str(s)) => Ok(Value::Str(s)),
            Some(Tok::Minus) => match self.eval_primary()? {
                Value::Int(n) => Ok(Value::Int(-n)),
                Value::Float(x) => Ok(Value::Float(-x)),
                _ => Err("unary minus on non-number".into()),
            },
            Some(Tok::LParen) => {
                let v = self.eval_or()?;
                self.expect(Tok::RParen)?;
                Ok(v)
            }
            Some(Tok::If) => {
                let cond = self.eval_or()?;
                let cond_bool = match cond {
                    Value::Bool(b) => b,
                    _ => return Err("if condition must be Bool".into()),
                };
                self.expect(Tok::LBrace)?;
                let then_val = self.eval_or()?;
                self.expect(Tok::RBrace)?;
                self.expect(Tok::Else)?;
                self.expect(Tok::LBrace)?;
                let else_val = self.eval_or()?;
                self.expect(Tok::RBrace)?;
                Ok(if cond_bool { then_val } else { else_val })
            }
            Some(Tok::Ident(name)) => {
                if self.peek() == Some(&Tok::LParen) {
                    self.next();
                    let mut args = Vec::new();
                    if self.peek() != Some(&Tok::RParen) {
                        loop {
                            args.push(self.eval_or()?);
                            if self.peek() == Some(&Tok::Comma) {
                                self.next();
                            } else {
                                break;
                            }
                        }
                    }
                    self.expect(Tok::RParen)?;
                    let f = self
                        .env
                        .fns
                        .get(&name)
                        .ok_or_else(|| format!("unknown host function '{}'", name))?;
                    f(&args)
                } else {
                    self.env
                        .vars
                        .get(&name)
                        .cloned()
                        .ok_or_else(|| format!("undefined variable '{}'", name))
                }
            }
            other => Err(format!("unexpected token {:?} in expression", other)),
        }
    }
}

pub fn eval_program(src: &str, env: &mut EvalEnv) -> Result<Value, String> {
    let toks = lex(src)?;
    let mut p = Parser { toks, pos: 0, env };
    p.run_program()
}
