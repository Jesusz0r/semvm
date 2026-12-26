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
            (Value::Float(a), Value::Float(b)) => a == b || (a - b).abs() < 1e-4,
            (Value::List(a), Value::List(b)) => {
                a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.approx_eq(y))
            }
            (Value::Struct(n1, f1), Value::Struct(n2, f2)) => {
                n1 == n2
                    && f1.len() == f2.len()
                    && f1.iter().all(|(k, v)| f2.get(k).is_some_and(|w| v.approx_eq(w)))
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
                    // Whole UTF-8 char (i is always on a char boundary here):
                    // pushing single bytes as chars would mangle multibyte text.
                    let ch = src[i..].chars().next().unwrap();
                    s.push(ch);
                    i += ch.len_utf8();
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
        // Two-char tokens (get(): i+2 may split a multibyte char, which
        // must fall through to the unexpected-char error, not panic)
        if i + 1 < bytes.len() {
            let two = src.get(i..i + 2).unwrap_or("");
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
            _ => return Err(format!("unexpected char '{}'", src[i..].chars().next().unwrap_or(b as char))),
        };
        out.push(tok);
        i += 1;
    }
    Ok(out)
}

/// Maximum expression/type nesting accepted by the parser. Generated or
/// hostile programs nest via parens, unary minus, if-expressions and
/// `List<...>` types; without a bound they overflow the stack and abort.
/// 64 levels is far beyond generated programs and stays well inside the
/// default test-thread stack even with ~8 debug frames per level.
const MAX_DEPTH: usize = 64;

#[derive(Debug, Clone)]
enum Expr {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    Var(String),
    Call(String, Vec<Expr>),
    Neg(Box<Expr>),
    Bin(BinOp, Box<Expr>, Box<Expr>),
    And(Box<Expr>, Box<Expr>),
    Or(Box<Expr>, Box<Expr>),
    Field(Box<Expr>, String),
    If(Box<Expr>, Box<Expr>, Box<Expr>),
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Debug, Clone)]
enum Stmt {
    Let(String, Expr),
    Return(Expr),
}

struct Parser {
    toks: Vec<Tok>,
    pos: usize,
    depth: usize,
}

impl Parser {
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

    fn parse_program(&mut self) -> Result<Vec<Stmt>, String> {
        let mut stmts = Vec::new();
        let mut seen_return = false;
        while let Some(t) = self.peek().cloned() {
            if seen_return {
                return Err("tokens after return statement".into());
            }
            match t {
                Tok::Let => {
                    self.next();
                    let name = match self.next() {
                        Some(Tok::Ident(s)) => s,
                        other => return Err(format!("expected ident after let, got {:?}", other)),
                    };
                    self.expect(Tok::Colon)?;
                    self.skip_type(0)?;
                    self.expect(Tok::Eq)?;
                    let expr = self.parse_or()?;
                    self.expect(Tok::Semi)?;
                    stmts.push(Stmt::Let(name, expr));
                }
                Tok::Return => {
                    self.next();
                    let expr = self.parse_or()?;
                    self.expect(Tok::Semi)?;
                    stmts.push(Stmt::Return(expr));
                    seen_return = true;
                }
                other => return Err(format!("unexpected token {:?} at stmt level", other)),
            }
        }
        if !seen_return {
            return Err("missing return statement".into());
        }
        Ok(stmts)
    }

    fn skip_type(&mut self, depth: usize) -> Result<(), String> {
        if depth > MAX_DEPTH {
            return Err("type nesting too deep".into());
        }
        match self.next() {
            Some(Tok::Ident(_)) => {
                if self.peek() == Some(&Tok::Lt) {
                    self.next();
                    self.skip_type(depth + 1)?;
                    self.expect(Tok::Gt)?;
                }
                Ok(())
            }
            other => Err(format!("expected type name, got {:?}", other)),
        }
    }

    fn parse_or(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_and()?;
        while self.peek() == Some(&Tok::OrOr) {
            self.next();
            let rhs = self.parse_and()?;
            lhs = Expr::Or(Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_and(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_cmp()?;
        while self.peek() == Some(&Tok::AndAnd) {
            self.next();
            let rhs = self.parse_cmp()?;
            lhs = Expr::And(Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_cmp(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_add()?;
        while let Some(op) = match self.peek() {
            Some(Tok::EqEq) => Some(BinOp::Eq),
            Some(Tok::Neq) => Some(BinOp::Ne),
            Some(Tok::Lt) => Some(BinOp::Lt),
            Some(Tok::Le) => Some(BinOp::Le),
            Some(Tok::Gt) => Some(BinOp::Gt),
            Some(Tok::Ge) => Some(BinOp::Ge),
            _ => None,
        } {
            self.next();
            let rhs = self.parse_add()?;
            lhs = Expr::Bin(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_mul()?;
        while let Some(op) = match self.peek() {
            Some(Tok::Plus) => Some(BinOp::Add),
            Some(Tok::Minus) => Some(BinOp::Sub),
            _ => None,
        } {
            self.next();
            let rhs = self.parse_mul()?;
            lhs = Expr::Bin(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_postfix()?;
        while let Some(op) = match self.peek() {
            Some(Tok::Star) => Some(BinOp::Mul),
            Some(Tok::Slash) => Some(BinOp::Div),
            _ => None,
        } {
            self.next();
            let rhs = self.parse_postfix()?;
            lhs = Expr::Bin(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_postfix(&mut self) -> Result<Expr, String> {
        let mut val = self.parse_primary()?;
        while self.peek() == Some(&Tok::Dot) {
            self.next();
            let field = match self.next() {
                Some(Tok::Ident(s)) => s,
                other => return Err(format!("expected field name, got {:?}", other)),
            };
            val = Expr::Field(Box::new(val), field);
        }
        Ok(val)
    }

    fn parse_primary(&mut self) -> Result<Expr, String> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            self.depth -= 1;
            return Err("expression nesting too deep".into());
        }
        let r = self.parse_primary_inner();
        self.depth -= 1;
        r
    }

    fn parse_primary_inner(&mut self) -> Result<Expr, String> {
        match self.next() {
            Some(Tok::Int(n)) => Ok(Expr::Int(n)),
            Some(Tok::Float(x)) => Ok(Expr::Float(x)),
            Some(Tok::True) => Ok(Expr::Bool(true)),
            Some(Tok::False) => Ok(Expr::Bool(false)),
            Some(Tok::Str(s)) => Ok(Expr::Str(s)),
            Some(Tok::Minus) => Ok(Expr::Neg(Box::new(self.parse_primary()?))),
            Some(Tok::LParen) => {
                let v = self.parse_or()?;
                self.expect(Tok::RParen)?;
                Ok(v)
            }
            Some(Tok::If) => {
                let cond = self.parse_or()?;
                self.expect(Tok::LBrace)?;
                let then_expr = self.parse_or()?;
                self.expect(Tok::RBrace)?;
                self.expect(Tok::Else)?;
                self.expect(Tok::LBrace)?;
                let else_expr = self.parse_or()?;
                self.expect(Tok::RBrace)?;
                Ok(Expr::If(Box::new(cond), Box::new(then_expr), Box::new(else_expr)))
            }
            Some(Tok::Ident(name)) => {
                if self.peek() == Some(&Tok::LParen) {
                    self.next();
                    let mut args = Vec::new();
                    if self.peek() != Some(&Tok::RParen) {
                        loop {
                            args.push(self.parse_or()?);
                            if self.peek() == Some(&Tok::Comma) {
                                self.next();
                            } else {
                                break;
                            }
                        }
                    }
                    self.expect(Tok::RParen)?;
                    Ok(Expr::Call(name, args))
                } else {
                    Ok(Expr::Var(name))
                }
            }
            other => Err(format!("unexpected token {:?} in expression", other)),
        }
    }
}

fn floats_eq(a: f64, b: f64) -> bool {
    a == b || (a.is_finite() && b.is_finite() && (a - b).abs() < 1e-9)
}

fn eval_expr(expr: &Expr, env: &EvalEnv) -> Result<Value, String> {
    match expr {
        Expr::Int(n) => Ok(Value::Int(*n)),
        Expr::Float(x) => Ok(Value::Float(*x)),
        Expr::Bool(b) => Ok(Value::Bool(*b)),
        Expr::Str(s) => Ok(Value::Str(s.clone())),
        Expr::Var(name) => env
            .vars
            .get(name)
            .cloned()
            .ok_or_else(|| format!("undefined variable '{}'", name)),
        Expr::Call(name, arg_exprs) => {
            // Resolve first: an unknown function must not evaluate args
            // (side-effecting host fns, division by zero in args, ...).
            let f = env
                .fns
                .get(name)
                .ok_or_else(|| format!("unknown host function '{}'", name))?;
            let mut args = Vec::with_capacity(arg_exprs.len());
            for a in arg_exprs {
                args.push(eval_expr(a, env)?);
            }
            f(&args)
        }
        Expr::Neg(inner) => match eval_expr(inner, env)? {
            Value::Int(n) => n
                .checked_neg()
                .map(Value::Int)
                .ok_or_else(|| "integer overflow in unary -".to_string()),
            Value::Float(x) => Ok(Value::Float(-x)),
            _ => Err("unary minus on non-number".into()),
        },
        Expr::Field(inner, field) => match eval_expr(inner, env)? {
            Value::Struct(sname, fields) => fields
                .get(field)
                .cloned()
                .ok_or_else(|| format!("struct {} has no field {}", sname, field)),
            _ => Err(format!("cannot access field '{}' on non-struct", field)),
        },
        Expr::If(cond, then_expr, else_expr) => match eval_expr(cond, env)? {
            Value::Bool(true) => eval_expr(then_expr, env),
            Value::Bool(false) => eval_expr(else_expr, env),
            _ => Err("if condition must be Bool".into()),
        },
        Expr::And(lhs, rhs) => match eval_expr(lhs, env)? {
            Value::Bool(false) => Ok(Value::Bool(false)),
            Value::Bool(true) => match eval_expr(rhs, env)? {
                b @ Value::Bool(_) => Ok(b),
                _ => Err("type error in &&".into()),
            },
            _ => Err("type error in &&".into()),
        },
        Expr::Or(lhs, rhs) => match eval_expr(lhs, env)? {
            Value::Bool(true) => Ok(Value::Bool(true)),
            Value::Bool(false) => match eval_expr(rhs, env)? {
                b @ Value::Bool(_) => Ok(b),
                _ => Err("type error in ||".into()),
            },
            _ => Err("type error in ||".into()),
        },
        Expr::Bin(op, lhs, rhs) => {
            let l = eval_expr(lhs, env)?;
            let r = eval_expr(rhs, env)?;
            eval_binop(*op, l, r)
        }
    }
}

fn int_overflow(op: &str) -> String {
    format!("integer overflow in {}", op)
}

fn eval_binop(op: BinOp, l: Value, r: Value) -> Result<Value, String> {
    match op {
        BinOp::Add => match (l, r) {
            (Value::Int(a), Value::Int(b)) => a.checked_add(b).map(Value::Int).ok_or_else(|| int_overflow("+")),
            (Value::Float(a), Value::Float(b)) => Ok(Value::Float(a + b)),
            (Value::Str(a), Value::Str(b)) => Ok(Value::Str(format!("{}{}", a, b))),
            _ => Err("type error in +/-".into()),
        },
        BinOp::Sub => match (l, r) {
            (Value::Int(a), Value::Int(b)) => a.checked_sub(b).map(Value::Int).ok_or_else(|| int_overflow("-")),
            (Value::Float(a), Value::Float(b)) => Ok(Value::Float(a - b)),
            _ => Err("type error in +/-".into()),
        },
        BinOp::Mul => match (l, r) {
            (Value::Int(a), Value::Int(b)) => a.checked_mul(b).map(Value::Int).ok_or_else(|| int_overflow("*")),
            (Value::Float(a), Value::Float(b)) => Ok(Value::Float(a * b)),
            _ => Err("type error in * or /".into()),
        },
        BinOp::Div => match (l, r) {
            (Value::Int(a), Value::Int(b)) => {
                if b == 0 {
                    return Err("division by zero".into());
                }
                a.checked_div(b).map(Value::Int).ok_or_else(|| int_overflow("/ (MIN / -1)"))
            }
            (Value::Float(a), Value::Float(b)) => {
                if b == 0.0 {
                    return Err("float division by zero".into());
                }
                Ok(Value::Float(a / b))
            }
            _ => Err("type error in * or /".into()),
        },
        BinOp::Eq | BinOp::Ne => {
            let eq = match (&l, &r) {
                (Value::Int(a), Value::Int(b)) => Some(a == b),
                (Value::Float(a), Value::Float(b)) => Some(floats_eq(*a, *b)),
                (Value::Str(a), Value::Str(b)) => Some(a == b),
                (Value::Bool(a), Value::Bool(b)) => Some(a == b),
                _ => None,
            };
            match eq {
                Some(eq) => Ok(Value::Bool(if op == BinOp::Eq { eq } else { !eq })),
                None => Err("type error in comparison".into()),
            }
        }
        BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
            match (l, r, op) {
                (Value::Int(a), Value::Int(b), BinOp::Lt) => Ok(Value::Bool(a < b)),
                (Value::Int(a), Value::Int(b), BinOp::Le) => Ok(Value::Bool(a <= b)),
                (Value::Int(a), Value::Int(b), BinOp::Gt) => Ok(Value::Bool(a > b)),
                (Value::Int(a), Value::Int(b), BinOp::Ge) => Ok(Value::Bool(a >= b)),
                (Value::Float(a), Value::Float(b), BinOp::Lt) => Ok(Value::Bool(a < b)),
                (Value::Float(a), Value::Float(b), BinOp::Le) => Ok(Value::Bool(a <= b)),
                (Value::Float(a), Value::Float(b), BinOp::Gt) => Ok(Value::Bool(a > b)),
                (Value::Float(a), Value::Float(b), BinOp::Ge) => Ok(Value::Bool(a >= b)),
                _ => Err("type error in comparison".into()),
            }
        }
    }
}

pub fn eval_program(src: &str, env: &mut EvalEnv) -> Result<Value, String> {
    let toks = lex(src)?;
    let mut p = Parser { toks, pos: 0, depth: 0 };
    let stmts = p.parse_program()?;
    for stmt in &stmts {
        match stmt {
            Stmt::Let(name, expr) => {
                let val = eval_expr(expr, env)?;
                env.vars.insert(name.clone(), val);
            }
            Stmt::Return(expr) => return eval_expr(expr, env),
        }
    }
    Err("missing return statement".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn run(src: &str) -> Result<Value, String> {
        eval_program(src, &mut EvalEnv::new())
    }

    #[test]
    fn multibyte_char_outside_string_is_error_not_panic() {
        // Lexer two-char lookahead must not slice mid-char (€ = 3 bytes,
        // emoji = 4 bytes); both must be clean errors.
        assert!(run("return \u{20ac};").is_err());
        assert!(run("return \u{1f600};").is_err());
        assert!(run("return \u{20ac} + 1;").is_err());
    }

    #[test]
    fn multibyte_string_content_preserved() {
        let out = run("return \"caf\u{00e9} \u{20ac} \u{1f600}\";").unwrap();
        assert_eq!(out, Value::Str("caf\u{00e9} \u{20ac} \u{1f600}".into()));
    }

    #[test]
    fn integer_overflow_is_error_not_wrap_or_panic() {
        assert!(run("return 9223372036854775807 + 1;").unwrap_err().contains("overflow"));
        assert!(run("return 9223372036854775807 * 2;").unwrap_err().contains("overflow"));
        let mut env = EvalEnv::new();
        env.set_var("m", Value::Int(i64::MIN));
        assert!(eval_program("return m / -1;", &mut env).unwrap_err().contains("overflow"));
        assert!(eval_program("return m * -1;", &mut env).unwrap_err().contains("overflow"));
        assert!(eval_program("return -m;", &mut env).unwrap_err().contains("overflow"));
        assert!(eval_program("return m - 1;", &mut env).unwrap_err().contains("overflow"));
        // Ordinary division by zero still errors distinctly.
        assert!(run("return 1 / 0;").unwrap_err().contains("division by zero"));
    }

    #[test]
    fn deep_nesting_is_error_not_stack_overflow() {
        let mut src = String::from("return ");
        src.push_str(&"(".repeat(100_000));
        src.push('1');
        src.push_str(&")".repeat(100_000));
        src.push(';');
        assert!(run(&src).is_err());
        let mut src2 = String::from("return ");
        src2.push_str(&"-".repeat(100_000));
        src2.push_str("1;");
        assert!(run(&src2).is_err());
        // Deep type nesting in let annotations too.
        let mut src3 = String::from("let x: ");
        src3.push_str(&"List<".repeat(100_000));
        src3.push_str("Int");
        src3.push_str(&">".repeat(100_000));
        src3.push_str(" = 1; return x;");
        assert!(run(&src3).is_err());
    }

    #[test]
    fn if_and_logic_are_lazy() {
        assert_eq!(run("return if true { 1 } else { 1 / 0 };").unwrap(), Value::Int(1));
        assert_eq!(run("return if false { 1 / 0 } else { 2 };").unwrap(), Value::Int(2));
        assert_eq!(run("return if false { unknown_fn(1) } else { 2 };").unwrap(), Value::Int(2));
        assert_eq!(run("return false && (1 / 0 == 0);").unwrap(), Value::Bool(false));
        assert_eq!(run("return true || (1 / 0 == 0);").unwrap(), Value::Bool(true));
        assert!(run("return true && (1 / 0 == 0);").is_err());
    }

    #[test]
    fn trailing_tokens_after_return_are_error() {
        assert!(run("return 1; return 2;").is_err());
        assert!(run("return 1; let x: Int = 2;").is_err());
        assert_eq!(run("return 1;").unwrap(), Value::Int(1));
    }

    #[test]
    fn unknown_function_resolves_before_arg_eval() {
        let e = run("return unknown_fn(1 / 0);").unwrap_err();
        assert!(e.contains("unknown host function"), "got: {e}");
    }

    #[test]
    fn float_division_and_equality_edges() {
        let mut env = EvalEnv::new();
        env.set_var("tiny", Value::Float(1e-13));
        env.set_var("inf", Value::Float(f64::INFINITY));
        assert_eq!(eval_program("return 1.0 / tiny;", &mut env).unwrap(), Value::Float(1e13));
        assert!(eval_program("return 1.0 / 0.0;", &mut env).is_err());
        assert_eq!(eval_program("return inf == inf;", &mut env).unwrap(), Value::Bool(true));
        assert_eq!(eval_program("return inf != inf;", &mut env).unwrap(), Value::Bool(false));
    }

    #[test]
    fn approx_eq_structs_and_infinities() {
        let s = |v: f64| {
            let mut f = HashMap::new();
            f.insert("x".into(), Value::Float(v));
            Value::Struct("S".into(), f)
        };
        assert!(s(1.0).approx_eq(&s(1.00001)));
        assert!(s(f64::INFINITY).approx_eq(&s(f64::INFINITY)));
        assert!(!s(1.0).approx_eq(&s(1.1)));
        assert!(!Value::Float(f64::NAN).approx_eq(&Value::Float(f64::NAN)));
    }
}

