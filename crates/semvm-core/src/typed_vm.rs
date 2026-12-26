//! Incremental Bidirectional Type-Aware Semantic VM (`TypedPipeVM`).
//!
//! Enforces lexical scoping, bidirectional type soundness, struct field reachability
//! via a precomputed Type Reachability Graph, function arity/parameter types, and
//! operator typing token-by-token during LLM decoding.

use std::collections::HashMap;
use std::sync::Arc;

use crate::vm::{OpenClass, SemanticFrontier, SemanticVM};

/// Compact interned type identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TypeId(pub u16);

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum TypeKind {
    Int,
    Float,
    Bool,
    Str,
    List(TypeId),
    Struct(String),
    /// Nominal unit/refinement wrapper over a primitive base type (e.g. `Money` over `Float`,
    /// `Rate` over `Float`, `Cents` over `Int`). Strictly distinct from its base and sibling
    /// nominal types, preventing unit/argument swaps at token generation time.
    Nominal { name: String, base: TypeId },
}

#[derive(Debug, Clone)]
pub struct FieldDef {
    pub name: String,
    pub ty: TypeId,
}

#[derive(Debug, Clone)]
pub struct StructDef {
    pub name: String,
    pub ty: TypeId,
    pub fields: Vec<FieldDef>,
}

#[derive(Debug, Clone)]
pub struct FnSig {
    pub name: String,
    pub params: Vec<TypeId>,
    pub ret: TypeId,
}

/// Immutable task schema + precomputed Type Reachability Matrices (`F*` and `R*`).
#[derive(Debug, Clone)]
pub struct EnvSchema {
    pub types: Vec<TypeKind>,
    pub type_names: Vec<String>,
    pub name_to_type: HashMap<String, TypeId>,
    pub structs: HashMap<TypeId, StructDef>,
    pub functions: Vec<FnSig>,
    pub initial_vars: Vec<(String, TypeId)>,
    pub goal_type: TypeId,
    pub int_ty: TypeId,
    pub float_ty: TypeId,
    pub bool_ty: TypeId,
    pub str_ty: TypeId,
    /// `field_reach[a * n + b]` = true iff type `a` can reach `b` via >= 1 field projections.
    field_reach: Vec<bool>,
    /// `expr_reach[a * n + b]` = true iff type `a` can reach `b` via >= 0 field projections
    /// and/or binary operators (including `a == b`).
    expr_reach: Vec<bool>,
}

impl EnvSchema {
    pub fn builder() -> EnvSchemaBuilder {
        EnvSchemaBuilder::new()
    }

    #[inline]
    pub fn num_types(&self) -> usize {
        self.types.len()
    }

    #[inline]
    pub fn can_reach_via_fields(&self, src: TypeId, dst: TypeId) -> bool {
        let n = self.types.len();
        self.field_reach[src.0 as usize * n + dst.0 as usize]
    }

    #[inline]
    pub fn can_reach_expr(&self, src: TypeId, dst: TypeId) -> bool {
        let n = self.types.len();
        self.expr_reach[src.0 as usize * n + dst.0 as usize]
    }

    #[inline]
    pub fn nominal_base(&self, ty: TypeId) -> Option<TypeId> {
        match self.types[ty.0 as usize] {
            TypeKind::Nominal { base, .. } => Some(base),
            _ => None,
        }
    }

    #[inline]
    pub fn is_nominal_of(&self, ty: TypeId, base_ty: TypeId) -> bool {
        self.nominal_base(ty) == Some(base_ty)
    }

    /// Operators valid on `lhs_ty` whose result can still reach `target_ty`.
    pub fn valid_binary_ops(&self, lhs_ty: TypeId, target_ty: TypeId) -> Vec<(&'static str, TypeId, TypeId)> {
        // Returns (op_str, rhs_ty, result_ty)
        let mut ops = Vec::new();
        if let Some(base) = self.nominal_base(lhs_ty) {
            // Dimensional algebra for nominal unit types:
            // same-unit +/- preserves unit; same-unit comparisons yield Bool.
            if base == self.int_ty || base == self.float_ty {
                if self.can_reach_expr(lhs_ty, target_ty) {
                    ops.push(("+", lhs_ty, lhs_ty));
                    ops.push(("-", lhs_ty, lhs_ty));
                }
                if self.can_reach_expr(self.bool_ty, target_ty) {
                    for op in ["==", "!=", "<", "<=", ">", ">="] {
                        ops.push((op, lhs_ty, self.bool_ty));
                    }
                }
            } else if base == self.str_ty {
                if self.can_reach_expr(self.bool_ty, target_ty) {
                    ops.push(("==", lhs_ty, self.bool_ty));
                    ops.push(("!=", lhs_ty, self.bool_ty));
                }
            }
            return ops;
        }
        if lhs_ty == self.int_ty {
            if self.can_reach_expr(self.int_ty, target_ty) {
                for op in ["+", "-", "*", "/"] {
                    ops.push((op, self.int_ty, self.int_ty));
                }
            }
            if self.can_reach_expr(self.bool_ty, target_ty) {
                for op in ["==", "!=", "<", "<=", ">", ">="] {
                    ops.push((op, self.int_ty, self.bool_ty));
                }
            }
        } else if lhs_ty == self.float_ty {
            if self.can_reach_expr(self.float_ty, target_ty) {
                for op in ["+", "-", "*", "/"] {
                    ops.push((op, self.float_ty, self.float_ty));
                }
            }
            if self.can_reach_expr(self.bool_ty, target_ty) {
                for op in ["==", "!=", "<", "<=", ">", ">="] {
                    ops.push((op, self.float_ty, self.bool_ty));
                }
            }
        } else if lhs_ty == self.str_ty {
            if self.can_reach_expr(self.str_ty, target_ty) {
                ops.push(("+", self.str_ty, self.str_ty));
            }
            if self.can_reach_expr(self.bool_ty, target_ty) {
                ops.push(("==", self.str_ty, self.bool_ty));
                ops.push(("!=", self.str_ty, self.bool_ty));
            }
        } else if lhs_ty == self.bool_ty {
            if self.can_reach_expr(self.bool_ty, target_ty) {
                for op in ["&&", "||", "==", "!="] {
                    ops.push((op, self.bool_ty, self.bool_ty));
                }
            }
        }
        ops
    }

    pub fn struct_fields_reaching(&self, struct_ty: TypeId, target_ty: TypeId) -> Vec<&FieldDef> {
        let Some(sd) = self.structs.get(&struct_ty) else {
            return Vec::new();
        };
        sd.fields
            .iter()
            .filter(|f| self.can_reach_expr(f.ty, target_ty))
            .collect()
    }

    pub fn functions_reaching(&self, target_ty: TypeId) -> Vec<&FnSig> {
        self.functions
            .iter()
            .filter(|f| self.can_reach_expr(f.ret, target_ty))
            .collect()
    }

    pub fn lookup_function(&self, name: &str) -> Option<&FnSig> {
        self.functions.iter().find(|f| f.name == name)
    }

    pub fn type_name(&self, ty: TypeId) -> &str {
        &self.type_names[ty.0 as usize]
    }
}

pub struct EnvSchemaBuilder {
    types: Vec<TypeKind>,
    type_names: Vec<String>,
    name_to_type: HashMap<String, TypeId>,
    structs: HashMap<TypeId, StructDef>,
    functions: Vec<FnSig>,
    initial_vars: Vec<(String, TypeId)>,
    int_ty: TypeId,
    float_ty: TypeId,
    bool_ty: TypeId,
    str_ty: TypeId,
}

impl EnvSchemaBuilder {
    pub fn new() -> Self {
        let mut b = Self {
            types: Vec::new(),
            type_names: Vec::new(),
            name_to_type: HashMap::new(),
            structs: HashMap::new(),
            functions: Vec::new(),
            initial_vars: Vec::new(),
            int_ty: TypeId(0),
            float_ty: TypeId(1),
            bool_ty: TypeId(2),
            str_ty: TypeId(3),
        };
        b.int_ty = b.register_type("Int", TypeKind::Int);
        b.float_ty = b.register_type("Float", TypeKind::Float);
        b.bool_ty = b.register_type("Bool", TypeKind::Bool);
        b.str_ty = b.register_type("Str", TypeKind::Str);
        b
    }

    fn register_type(&mut self, name: &str, kind: TypeKind) -> TypeId {
        if let Some(&id) = self.name_to_type.get(name) {
            return id;
        }
        let id = TypeId(self.types.len() as u16);
        self.types.push(kind);
        self.type_names.push(name.to_string());
        self.name_to_type.insert(name.to_string(), id);
        id
    }

    pub fn int(&self) -> TypeId {
        self.int_ty
    }
    pub fn float(&self) -> TypeId {
        self.float_ty
    }
    pub fn bool(&self) -> TypeId {
        self.bool_ty
    }
    pub fn str(&self) -> TypeId {
        self.str_ty
    }

    pub fn list_of(&mut self, elem: TypeId) -> TypeId {
        let name = format!("List<{}>", self.type_names[elem.0 as usize]);
        self.register_type(&name, TypeKind::List(elem))
    }

    pub fn declare_struct(&mut self, name: &str) -> TypeId {
        self.register_type(name, TypeKind::Struct(name.to_string()))
    }

    pub fn declare_newtype(&mut self, name: &str, base: TypeId) -> TypeId {
        self.register_type(
            name,
            TypeKind::Nominal {
                name: name.to_string(),
                base,
            },
        )
    }

    pub fn define_struct_fields(&mut self, struct_ty: TypeId, fields: Vec<(&str, TypeId)>) {
        let name = self.type_names[struct_ty.0 as usize].clone();
        let defs = fields
            .into_iter()
            .map(|(n, ty)| FieldDef {
                name: n.to_string(),
                ty,
            })
            .collect();
        self.structs.insert(
            struct_ty,
            StructDef {
                name,
                ty: struct_ty,
                fields: defs,
            },
        );
    }

    pub fn add_function(&mut self, name: &str, params: Vec<TypeId>, ret: TypeId) {
        self.functions.push(FnSig {
            name: name.to_string(),
            params,
            ret,
        });
    }

    pub fn add_var(&mut self, name: &str, ty: TypeId) {
        self.initial_vars.push((name.to_string(), ty));
    }

    pub fn build(self, goal_type: TypeId) -> Arc<EnvSchema> {
        let n = self.types.len();
        let mut field_reach = vec![false; n * n];
        for (src_ty, sd) in &self.structs {
            for f in &sd.fields {
                field_reach[src_ty.0 as usize * n + f.ty.0 as usize] = true;
            }
        }
        // Floyd-Warshall transitive closure for field reachability (>= 1 hop).
        for k in 0..n {
            for i in 0..n {
                if field_reach[i * n + k] {
                    for j in 0..n {
                        if field_reach[k * n + j] {
                            field_reach[i * n + j] = true;
                        }
                    }
                }
            }
        }

        // Combined expression reachability (reflexive + fields + binary ops).
        let mut expr_reach = field_reach.clone();
        for i in 0..n {
            expr_reach[i * n + i] = true;
        }
        // Operator result edges: Int -> Bool, Float -> Bool, Str -> Bool, plus comparable Nominals -> Bool.
        expr_reach[self.int_ty.0 as usize * n + self.bool_ty.0 as usize] = true;
        expr_reach[self.float_ty.0 as usize * n + self.bool_ty.0 as usize] = true;
        expr_reach[self.str_ty.0 as usize * n + self.bool_ty.0 as usize] = true;
        for (idx, tk) in self.types.iter().enumerate() {
            if let TypeKind::Nominal { base, .. } = *tk {
                if base == self.int_ty || base == self.float_ty || base == self.str_ty {
                    expr_reach[idx * n + self.bool_ty.0 as usize] = true;
                }
            }
        }

        // Transitive closure of expr_reach (e.g., User -> Int -> Bool via user.age > 18).
        for k in 0..n {
            for i in 0..n {
                if expr_reach[i * n + k] {
                    for j in 0..n {
                        if expr_reach[k * n + j] {
                            expr_reach[i * n + j] = true;
                        }
                    }
                }
            }
        }

        Arc::new(EnvSchema {
            types: self.types,
            type_names: self.type_names,
            name_to_type: self.name_to_type,
            structs: self.structs,
            functions: self.functions,
            initial_vars: self.initial_vars,
            goal_type,
            int_ty: self.int_ty,
            float_ty: self.float_ty,
            bool_ty: self.bool_ty,
            str_ty: self.str_ty,
            field_reach,
            expr_reach,
        })
    }
}

const RESERVED_KEYWORDS: [&str; 6] = ["let", "return", "if", "else", "true", "false"];

#[derive(Debug, Clone, PartialEq, Eq)]
enum ExprEnd {
    /// End of a `let name: Ty = <expr>;` statement.
    LetSemicolon { var_name: String, var_ty: TypeId },
    /// End of final `return <expr>;` statement.
    ReturnSemicolon,
    /// Inside a function call argument list.
    CallArg {
        fn_name: String,
        arg_idx: usize,
        param_types: Vec<TypeId>,
        ret_ty: TypeId,
    },
    /// Inside parenthesized `(<expr>)`.
    ParenClose,
    /// Right-hand side of a binary operator; finishes into `result_ty` for parent frame.
    BinRhs { result_ty: TypeId },
    /// Inside `if <cond> { ... } else { ... }`.
    IfCond { branch_ty: TypeId },
    IfThen { branch_ty: TypeId },
    IfElse { branch_ty: TypeId },
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ExprFrame {
    target_ty: TypeId,
    end: ExprEnd,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Cursor {
    /// Expecting `let` or `return`.
    StmtStart { partial: String },
    /// After `let`, expecting mandatory whitespace before variable name.
    LetNeedWs,
    /// Reading brand-new variable name after `let `.
    LetIdent { buf: String },
    /// After `let name`, expecting `:` (optional leading ws).
    LetExpectColon { var_name: String },
    /// After `let name:`, reading a valid schema type name (e.g. `Int`, `List<Str>`).
    LetType { var_name: String, partial: String },
    /// After `let name: Type`, expecting `=`.
    LetExpectEq { var_name: String, var_ty: TypeId },
    /// After `return`, expecting mandatory whitespace before expression.
    ReturnNeedWs,
    /// Expecting the start of an expression of type `top_frame.target_ty`.
    ExpectExpr,
    /// Typing an identifier/keyword at expression start (`var`, `fn`, `true`, `false`, `if`).
    ExprIdent { buf: String },
    /// Expecting `(` immediately after a function name (or optional ws).
    FnExpectLParen { fn_name: String },
    /// Inside an integer literal (`-?[0-9]+`).
    ExprIntLit { has_digits: bool },
    /// Inside a float literal (`-?[0-9]+(\.[0-9]+)?`).
    ExprFloatLit { has_digits: bool, has_dot: bool, has_frac: bool },
    /// Inside a string literal `"..."`.
    ExprStrLit { escaped: bool },
    /// After a complete expression value of type `cur_ty`.
    AfterValue { cur_ty: TypeId },
    /// After `.`, reading a valid field name of `struct_ty` reaching `top_frame.target_ty`.
    AfterDot { struct_ty: TypeId, buf: String },
    /// After first character of a potentially 2-char operator (`=`, `!`, `<`, `>`, `&`, `|`).
    OpPartial { lhs_ty: TypeId, first: char },
    /// Expecting `else` keyword after `if <cond> { <then> }`.
    ExpectElse { partial: String, branch_ty: TypeId },
    /// Expecting `{` after `else`.
    ExpectElseLBrace { branch_ty: TypeId },
    /// Program finished (`return <expr>;` complete). Only trailing whitespace or EOS allowed.
    Done,
}

/// Incremental bidirectional type-checking Semantic VM for `TypedPipe`.
#[derive(Debug, Clone)]
pub struct TypedPipeVM {
    schema: Arc<EnvSchema>,
    scope: Vec<(String, TypeId)>,
    frames: Vec<ExprFrame>,
    cursor: Cursor,
    stmt_count: usize,
    max_let_stmts: usize,
    max_expr_depth: usize,
}

impl TypedPipeVM {
    pub fn new(schema: Arc<EnvSchema>) -> Self {
        let scope = schema.initial_vars.clone();
        Self {
            schema,
            scope,
            frames: Vec::with_capacity(16),
            cursor: Cursor::StmtStart {
                partial: String::new(),
            },
            stmt_count: 0,
            max_let_stmts: 6,
            max_expr_depth: 10,
        }
    }

    pub fn with_limits(mut self, max_let_stmts: usize, max_expr_depth: usize) -> Self {
        self.max_let_stmts = max_let_stmts;
        self.max_expr_depth = max_expr_depth;
        self
    }

    #[inline]
    fn current_target_ty(&self) -> Option<TypeId> {
        self.frames.last().map(|f| f.target_ty)
    }

    fn var_type(&self, name: &str) -> Option<TypeId> {
        self.scope
            .iter()
            .rev()
            .find(|(n, _)| n == name)
            .map(|(_, ty)| *ty)
    }

    /// Valid identifier/keyword strings at `ExpectExpr` for the current `target_ty`.
    fn valid_expr_start_words(&self) -> Vec<String> {
        let Some(target) = self.current_target_ty() else {
            return Vec::new();
        };
        let mut out = Vec::new();
        // 1. In-scope variables that can reach `target`.
        for (name, ty) in &self.scope {
            if self.schema.can_reach_expr(*ty, target) && !out.contains(name) {
                out.push(name.clone());
            }
        }
        // 2. Functions whose return type can reach `target` (acyclic call stack + depth bound).
        let active_calls = self
            .frames
            .iter()
            .filter(|fr| matches!(fr.end, ExprEnd::CallArg { .. }))
            .count();
        if self.frames.len() < self.max_expr_depth && active_calls < 4 {
            for f in self.schema.functions_reaching(target) {
                // Acyclic call-stack guard: forbid directly nesting `f(...)` inside `f(...)`,
                // eliminating neural repetition loops like `apply_discount(apply_discount(...))`.
                let already_active = self.frames.iter().any(|fr| match &fr.end {
                    ExprEnd::CallArg { fn_name, .. } => fn_name == &f.name,
                    _ => false,
                });
                if !already_active && !out.contains(&f.name) {
                    out.push(f.name.clone());
                }
            }
            // 3. `if` conditional expression is valid for any target type.
            out.push("if".to_string());
        }
        // 4. Boolean literals if Bool can reach target.
        if self.schema.can_reach_expr(self.schema.bool_ty, target) {
            out.push("true".to_string());
            out.push("false".to_string());
        }
        out
    }

    fn can_use_int_lit(&self, target: TypeId) -> bool {
        self.schema.can_reach_expr(self.schema.int_ty, target)
            || self.schema.is_nominal_of(target, self.schema.int_ty)
    }

    fn can_use_float_lit(&self, target: TypeId) -> bool {
        self.schema.can_reach_expr(self.schema.float_ty, target)
            || self.schema.is_nominal_of(target, self.schema.float_ty)
    }

    fn can_use_str_lit(&self, target: TypeId) -> bool {
        self.schema.can_reach_expr(self.schema.str_ty, target)
            || self.schema.is_nominal_of(target, self.schema.str_ty)
    }

    fn resolved_literal_ty(&self, prim_ty: TypeId) -> TypeId {
        if let Some(target) = self.current_target_ty() {
            if self.schema.is_nominal_of(target, prim_ty) {
                return target;
            }
        }
        prim_ty
    }

    /// Check if `cur_ty` can legally close the top frame (or cascade-pop `BinRhs` frames)
    /// when receiving delimiter byte `b`.
    fn try_close_frames_on_byte(&mut self, cur_ty: TypeId, b: u8) -> Result<(), String> {
        let Some(top) = self.frames.last().cloned() else {
            return Err("empty expression stack".into());
        };
        if cur_ty != top.target_ty {
            return Err(format!(
                "type mismatch: got {}, expected {}",
                self.schema.type_name(cur_ty),
                self.schema.type_name(top.target_ty)
            ));
        }
        match top.end {
            ExprEnd::BinRhs { result_ty } => {
                // Pop BinRhs, propagate `result_ty` to parent frame, and retry byte `b`.
                self.frames.pop();
                self.cursor = Cursor::AfterValue { cur_ty: result_ty };
                self.step_byte(b)
            }
            ExprEnd::LetSemicolon { var_name, var_ty } => {
                if b == b';' {
                    self.frames.pop();
                    self.scope.push((var_name, var_ty));
                    self.stmt_count += 1;
                    self.cursor = Cursor::StmtStart {
                        partial: String::new(),
                    };
                    Ok(())
                } else {
                    Err("expected ';' to end let statement".into())
                }
            }
            ExprEnd::ReturnSemicolon => {
                if b == b';' {
                    self.frames.pop();
                    self.cursor = Cursor::Done;
                    Ok(())
                } else {
                    Err("expected ';' to end return statement".into())
                }
            }
            ExprEnd::CallArg {
                fn_name,
                arg_idx,
                param_types,
                ret_ty,
            } => {
                // `>=` (not `==`): zero-arg calls push arg_idx=0 with an
                // empty param list, where 0 + 1 == 0 is false and the ')'
                // close would be misread as expecting ','.
                let last_arg = arg_idx + 1 >= param_types.len();
                if !last_arg && b == b',' {
                    let next_idx = arg_idx + 1;
                    let next_ty = param_types[next_idx];
                    self.frames.pop();
                    self.frames.push(ExprFrame {
                        target_ty: next_ty,
                        end: ExprEnd::CallArg {
                            fn_name,
                            arg_idx: next_idx,
                            param_types,
                            ret_ty,
                        },
                    });
                    self.cursor = Cursor::ExpectExpr;
                    Ok(())
                } else if last_arg && b == b')' {
                    self.frames.pop();
                    self.cursor = Cursor::AfterValue { cur_ty: ret_ty };
                    Ok(())
                } else {
                    Err(format!(
                        "expected {} in call to {}",
                        if last_arg { "')'" } else { "','" },
                        fn_name
                    ))
                }
            }
            ExprEnd::ParenClose => {
                if b == b')' {
                    self.frames.pop();
                    self.cursor = Cursor::AfterValue { cur_ty };
                    Ok(())
                } else {
                    Err("expected ')'".into())
                }
            }
            ExprEnd::IfCond { branch_ty } => {
                if b == b'{' {
                    self.frames.pop();
                    self.frames.push(ExprFrame {
                        target_ty: branch_ty,
                        end: ExprEnd::IfThen { branch_ty },
                    });
                    self.cursor = Cursor::ExpectExpr;
                    Ok(())
                } else {
                    Err("expected '{' after if condition".into())
                }
            }
            ExprEnd::IfThen { branch_ty } => {
                if b == b'}' {
                    self.frames.pop();
                    self.cursor = Cursor::ExpectElse {
                        partial: String::new(),
                        branch_ty,
                    };
                    Ok(())
                } else {
                    Err("expected '}' after then branch".into())
                }
            }
            ExprEnd::IfElse { branch_ty } => {
                if b == b'}' {
                    self.frames.pop();
                    self.cursor = Cursor::AfterValue { cur_ty: branch_ty };
                    Ok(())
                } else {
                    Err("expected '}' after else branch".into())
                }
            }
        }
    }

    /// Resolve a completed `ExprIdent` buffer into a value, function call, or `if` condition,
    /// then process the delimiter byte `delim`.
    fn finish_expr_ident(&mut self, ident: String, delim: u8) -> Result<(), String> {
        let target = self
            .current_target_ty()
            .ok_or_else(|| "no active expr frame".to_string())?;

        if ident == "if" {
            if self.frames.len() >= self.max_expr_depth {
                return Err("max expr depth exceeded".into());
            }
            if !is_ws(delim) && delim != b'(' {
                return Err("expected whitespace or '(' after 'if'".into());
            }
            self.frames.push(ExprFrame {
                target_ty: self.schema.bool_ty,
                end: ExprEnd::IfCond { branch_ty: target },
            });
            self.cursor = Cursor::ExpectExpr;
            return self.step_byte(delim);
        }

        if ident == "true" || ident == "false" {
            if !self.schema.can_reach_expr(self.schema.bool_ty, target) {
                return Err("bool literal cannot reach target type".into());
            }
            self.cursor = Cursor::AfterValue {
                cur_ty: self.schema.bool_ty,
            };
            return self.step_byte(delim);
        }

        // Check function call first if followed by '(' (or whitespace before '(' if not a var).
        if let Some(sig) = self.schema.lookup_function(&ident).cloned() {
            if self.schema.can_reach_expr(sig.ret, target) {
                if delim == b'(' {
                    return self.enter_fn_call(sig);
                }
                // Zero-arg functions may also be used bare (`now;`,
                // `now + 1;`): the name alone is a value of the return
                // type. Whitespace first goes through FnExpectLParen so
                // the spaced form `now ();` keeps working.
                if sig.params.is_empty() && !is_ws(delim) {
                    self.cursor = Cursor::AfterValue { cur_ty: sig.ret };
                    return self.step_byte(delim);
                }
                if is_ws(delim) && self.var_type(&ident).is_none() {
                    self.cursor = Cursor::FnExpectLParen { fn_name: ident };
                    return Ok(());
                }
            }
        }

        // Check variable in scope.
        if let Some(vty) = self.var_type(&ident) {
            if self.schema.can_reach_expr(vty, target) {
                self.cursor = Cursor::AfterValue { cur_ty: vty };
                return self.step_byte(delim);
            }
            return Err(format!(
                "variable '{}' of type {} cannot reach {}",
                ident,
                self.schema.type_name(vty),
                self.schema.type_name(target)
            ));
        }

        Err(format!("unknown or ill-typed identifier '{}'", ident))
    }

    fn enter_fn_call(&mut self, sig: FnSig) -> Result<(), String> {
        let active_calls = self
            .frames
            .iter()
            .filter(|fr| matches!(fr.end, ExprEnd::CallArg { .. }))
            .count();
        if self.frames.len() >= self.max_expr_depth || active_calls >= 4 {
            return Err("max expr/call depth exceeded".into());
        }
        let already_active = self.frames.iter().any(|fr| match &fr.end {
            ExprEnd::CallArg { fn_name, .. } => fn_name == &sig.name,
            _ => false,
        });
        if already_active {
            return Err(format!("recursive self-nesting of '{}' forbidden", sig.name));
        }
        if sig.params.is_empty() {
            // Zero-arg function: expect ')' next.
            self.frames.push(ExprFrame {
                target_ty: sig.ret,
                end: ExprEnd::CallArg {
                    fn_name: sig.name,
                    arg_idx: 0,
                    param_types: Vec::new(),
                    ret_ty: sig.ret,
                },
            });
            self.cursor = Cursor::AfterValue { cur_ty: sig.ret };
            return Ok(());
        }
        let first_ty = sig.params[0];
        self.frames.push(ExprFrame {
            target_ty: first_ty,
            end: ExprEnd::CallArg {
                fn_name: sig.name,
                arg_idx: 0,
                param_types: sig.params,
                ret_ty: sig.ret,
            },
        });
        self.cursor = Cursor::ExpectExpr;
        Ok(())
    }

    fn apply_binary_op(&mut self, lhs_ty: TypeId, op: &str) -> Result<(), String> {
        if self.frames.len() >= self.max_expr_depth {
            return Err("max expr depth exceeded".into());
        }
        let target = self
            .current_target_ty()
            .ok_or_else(|| "no active expr frame".to_string())?;
        let ops = self.schema.valid_binary_ops(lhs_ty, target);
        if let Some(&(_, rhs_ty, result_ty)) = ops.iter().find(|&&(o, _, _)| o == op) {
            self.frames.push(ExprFrame {
                target_ty: rhs_ty,
                end: ExprEnd::BinRhs { result_ty },
            });
            self.cursor = Cursor::ExpectExpr;
            Ok(())
        } else {
            Err(format!(
                "operator '{}' invalid for {} -> {}",
                op,
                self.schema.type_name(lhs_ty),
                self.schema.type_name(target)
            ))
        }
    }

    fn step_byte(&mut self, b: u8) -> Result<(), String> {
        let c = b as char;
        match self.cursor.clone() {
            Cursor::StmtStart { mut partial } => {
                if partial.is_empty() && is_ws(b) {
                    return Ok(());
                }
                if b.is_ascii_alphabetic() {
                    partial.push(c);
                    let can_let = self.stmt_count < self.max_let_stmts && "let".starts_with(&partial);
                    let can_ret = "return".starts_with(&partial);
                    if !can_let && !can_ret {
                        return Err(format!("expected 'let' or 'return', got '{}'", partial));
                    }
                    if partial == "let" {
                        self.cursor = Cursor::LetNeedWs;
                    } else if partial == "return" {
                        self.cursor = Cursor::ReturnNeedWs;
                    } else {
                        self.cursor = Cursor::StmtStart { partial };
                    }
                    Ok(())
                } else {
                    Err(format!("unexpected byte '{}' at statement start", c))
                }
            }
            Cursor::LetNeedWs => {
                if is_ws(b) {
                    self.cursor = Cursor::LetIdent { buf: String::new() };
                    Ok(())
                } else {
                    Err("expected whitespace after 'let'".into())
                }
            }
            Cursor::LetIdent { mut buf } => {
                if buf.is_empty() {
                    if is_ws(b) {
                        return Ok(());
                    }
                    if b.is_ascii_alphabetic() || b == b'_' {
                        buf.push(c);
                        self.cursor = Cursor::LetIdent { buf };
                        Ok(())
                    } else {
                        Err("expected identifier start after 'let'".into())
                    }
                } else if b.is_ascii_alphanumeric() || b == b'_' {
                    if buf.len() >= 32 {
                        return Err("identifier too long".into());
                    }
                    buf.push(c);
                    self.cursor = Cursor::LetIdent { buf };
                    Ok(())
                } else if b == b':' || is_ws(b) {
                    if RESERVED_KEYWORDS.contains(&buf.as_str()) {
                        return Err(format!("'{}' is a reserved keyword", buf));
                    }
                    if self.var_type(&buf).is_some() || self.schema.lookup_function(&buf).is_some() {
                        return Err(format!("identifier '{}' already defined", buf));
                    }
                    if b == b':' {
                        self.cursor = Cursor::LetType {
                            var_name: buf,
                            partial: String::new(),
                        };
                    } else {
                        self.cursor = Cursor::LetExpectColon { var_name: buf };
                    }
                    Ok(())
                } else {
                    Err("expected ':' or whitespace after let identifier".into())
                }
            }
            Cursor::LetExpectColon { var_name } => {
                if is_ws(b) {
                    Ok(())
                } else if b == b':' {
                    self.cursor = Cursor::LetType {
                        var_name,
                        partial: String::new(),
                    };
                    Ok(())
                } else {
                    Err("expected ':' in let binding".into())
                }
            }
            Cursor::LetType {
                var_name,
                mut partial,
            } => {
                if partial.is_empty() && is_ws(b) {
                    return Ok(());
                }
                if b == b'=' || is_ws(b) {
                    if let Some(&ty) = self.schema.name_to_type.get(&partial) {
                        if b == b'=' {
                            self.frames.push(ExprFrame {
                                target_ty: ty,
                                end: ExprEnd::LetSemicolon {
                                    var_name,
                                    var_ty: ty,
                                },
                            });
                            self.cursor = Cursor::ExpectExpr;
                        } else {
                            self.cursor = Cursor::LetExpectEq {
                                var_name,
                                var_ty: ty,
                            };
                        }
                        return Ok(());
                    }
                    return Err(format!("unknown type '{}'", partial));
                }
                partial.push(c);
                let any_prefix = self
                    .schema
                    .type_names
                    .iter()
                    .any(|tn| tn.starts_with(&partial));
                if !any_prefix {
                    return Err(format!("invalid type prefix '{}'", partial));
                }
                self.cursor = Cursor::LetType { var_name, partial };
                Ok(())
            }
            Cursor::LetExpectEq { var_name, var_ty } => {
                if is_ws(b) {
                    Ok(())
                } else if b == b'=' {
                    self.frames.push(ExprFrame {
                        target_ty: var_ty,
                        end: ExprEnd::LetSemicolon { var_name, var_ty },
                    });
                    self.cursor = Cursor::ExpectExpr;
                    Ok(())
                } else {
                    Err("expected '=' after let type".into())
                }
            }
            Cursor::ReturnNeedWs => {
                if is_ws(b) {
                    self.frames.push(ExprFrame {
                        target_ty: self.schema.goal_type,
                        end: ExprEnd::ReturnSemicolon,
                    });
                    self.cursor = Cursor::ExpectExpr;
                    Ok(())
                } else {
                    Err("expected whitespace after 'return'".into())
                }
            }
            Cursor::ExpectExpr => {
                if is_ws(b) {
                    return Ok(());
                }
                let target = self
                    .current_target_ty()
                    .ok_or_else(|| "no active expr frame".to_string())?;
                if b == b'(' {
                    if self.frames.len() >= self.max_expr_depth {
                        return Err("max expr depth exceeded".into());
                    }
                    self.frames.push(ExprFrame {
                        target_ty: target,
                        end: ExprEnd::ParenClose,
                    });
                    self.cursor = Cursor::ExpectExpr;
                    return Ok(());
                }
                if b == b'"' {
                    if self.can_use_str_lit(target) {
                        self.cursor = Cursor::ExprStrLit { escaped: false };
                        return Ok(());
                    }
                    return Err("string literal cannot reach target type".into());
                }
                if b == b'-' {
                    if self.can_use_int_lit(target) {
                        self.cursor = Cursor::ExprIntLit { has_digits: false };
                        return Ok(());
                    }
                    if self.can_use_float_lit(target) {
                        self.cursor = Cursor::ExprFloatLit {
                            has_digits: false,
                            has_dot: false,
                            has_frac: false,
                        };
                        return Ok(());
                    }
                    return Err("negative numeric literal invalid for target type".into());
                }
                if b.is_ascii_digit() {
                    // Prefer Float literal state if target is Float or a Float-based nominal unit.
                    let prefers_float = (target == self.schema.float_ty
                        || self.schema.is_nominal_of(target, self.schema.float_ty))
                        && !self.can_use_int_lit(target);
                    if prefers_float {
                        self.cursor = Cursor::ExprFloatLit {
                            has_digits: true,
                            has_dot: false,
                            has_frac: false,
                        };
                        return Ok(());
                    }
                    if self.can_use_int_lit(target) {
                        self.cursor = Cursor::ExprIntLit { has_digits: true };
                        return Ok(());
                    }
                    if self.can_use_float_lit(target) {
                        self.cursor = Cursor::ExprFloatLit {
                            has_digits: true,
                            has_dot: false,
                            has_frac: false,
                        };
                        return Ok(());
                    }
                    return Err("numeric literal cannot reach target type".into());
                }
                if b.is_ascii_alphabetic() || b == b'_' {
                    let s = c.to_string();
                    let words = self.valid_expr_start_words();
                    if words.iter().any(|w| w.starts_with(&s)) {
                        self.cursor = Cursor::ExprIdent { buf: s };
                        return Ok(());
                    }
                    return Err(format!(
                        "no valid symbol starting with '{}' reaches {}",
                        s,
                        self.schema.type_name(target)
                    ));
                }
                Err(format!("unexpected byte '{}' at expression start", c))
            }
            Cursor::ExprIdent { mut buf } => {
                if b.is_ascii_alphanumeric() || b == b'_' {
                    buf.push(c);
                    let words = self.valid_expr_start_words();
                    if words.iter().any(|w| w.starts_with(&buf)) {
                        self.cursor = Cursor::ExprIdent { buf };
                        Ok(())
                    } else {
                        Err(format!("invalid symbol prefix '{}'", buf))
                    }
                } else {
                    self.finish_expr_ident(buf, b)
                }
            }
            Cursor::FnExpectLParen { fn_name } => {
                if is_ws(b) {
                    Ok(())
                } else if b == b'(' {
                    let sig = self
                        .schema
                        .lookup_function(&fn_name)
                        .cloned()
                        .ok_or_else(|| format!("unknown fn '{}'", fn_name))?;
                    self.enter_fn_call(sig)
                } else if self.schema.lookup_function(&fn_name).is_some_and(|s| s.params.is_empty()) {
                    // Bare zero-arg use after whitespace (`now + 1;`):
                    // the name was already a complete value.
                    let ret = self.schema.lookup_function(&fn_name).unwrap().ret;
                    self.cursor = Cursor::AfterValue { cur_ty: ret };
                    self.step_byte(b)
                } else {
                    Err("expected '(' after function name".into())
                }
            }
            Cursor::ExprIntLit { has_digits } => {
                if b.is_ascii_digit() {
                    self.cursor = Cursor::ExprIntLit { has_digits: true };
                    Ok(())
                } else if has_digits
                    && b == b'.'
                    && self
                        .current_target_ty()
                        .map(|t| self.can_use_float_lit(t))
                        .unwrap_or(false)
                {
                    // Seamless upgrade from integer digits to float literal (e.g. `12.5`).
                    self.cursor = Cursor::ExprFloatLit {
                        has_digits: true,
                        has_dot: true,
                        has_frac: false,
                    };
                    Ok(())
                } else if has_digits {
                    let lit_ty = self.resolved_literal_ty(self.schema.int_ty);
                    self.cursor = Cursor::AfterValue { cur_ty: lit_ty };
                    self.step_byte(b)
                } else {
                    Err("expected digit after '-'".into())
                }
            }
            Cursor::ExprFloatLit {
                has_digits,
                has_dot,
                has_frac,
            } => {
                if b.is_ascii_digit() {
                    self.cursor = Cursor::ExprFloatLit {
                        has_digits: true,
                        has_dot,
                        has_frac: has_frac || has_dot,
                    };
                    Ok(())
                } else if b == b'.' && has_digits && !has_dot {
                    self.cursor = Cursor::ExprFloatLit {
                        has_digits: true,
                        has_dot: true,
                        has_frac: false,
                    };
                    Ok(())
                } else if has_digits && has_dot && has_frac {
                    let lit_ty = self.resolved_literal_ty(self.schema.float_ty);
                    self.cursor = Cursor::AfterValue { cur_ty: lit_ty };
                    self.step_byte(b)
                } else {
                    Err("incomplete float literal (requires digits.digits)".into())
                }
            }
            Cursor::ExprStrLit { escaped } => {
                if escaped {
                    if matches!(b, b'"' | b'\\' | b'n' | b't') {
                        self.cursor = Cursor::ExprStrLit { escaped: false };
                        Ok(())
                    } else {
                        Err("invalid string escape".into())
                    }
                } else if b == b'\\' {
                    self.cursor = Cursor::ExprStrLit { escaped: true };
                    Ok(())
                } else if b == b'"' {
                    let lit_ty = self.resolved_literal_ty(self.schema.str_ty);
                    self.cursor = Cursor::AfterValue { cur_ty: lit_ty };
                    Ok(())
                } else if b >= 0x20 && b != 0x7f {
                    Ok(())
                } else {
                    Err("control char in string literal".into())
                }
            }
            Cursor::AfterValue { cur_ty } => {
                if is_ws(b) {
                    return Ok(());
                }
                // Zero-arg call pending its ')': no operator or field may
                // be applied before the paren closes (phantom-op bug:
                // `now() + 1` used to apply '+' to the not-yet-closed call).
                let pending_zero_call = matches!(
                    self.frames.last().map(|f| &f.end),
                    Some(ExprEnd::CallArg { param_types, .. }) if param_types.is_empty()
                );
                if pending_zero_call && b != b')' {
                    return self.try_close_frames_on_byte(cur_ty, b);
                }
                let target = self
                    .current_target_ty()
                    .ok_or_else(|| "no active expr frame".to_string())?;
                // 1. Struct field access `.`
                if b == b'.' {
                    if !self.schema.struct_fields_reaching(cur_ty, target).is_empty() {
                        self.cursor = Cursor::AfterDot {
                            struct_ty: cur_ty,
                            buf: String::new(),
                        };
                        return Ok(());
                    }
                    return Err("no struct field reaches target type".into());
                }
                // 2. Single-char unambiguous binary ops (cascade-pop BinRhs if op applies to parent result_ty)
                if matches!(b, b'+' | b'-' | b'*' | b'/') {
                    let op = c.to_string();
                    if self.apply_binary_op(cur_ty, &op).is_ok() {
                        return Ok(());
                    }
                    return self.try_close_frames_on_byte(cur_ty, b);
                }
                // 3. Potentially 2-char binary ops (cascade-pop BinRhs if op applies to parent result_ty)
                if matches!(b, b'=' | b'!' | b'<' | b'>' | b'&' | b'|') {
                    let ops = self.schema.valid_binary_ops(cur_ty, target);
                    if ops.iter().any(|&(o, _, _)| o.starts_with(c)) {
                        self.cursor = Cursor::OpPartial {
                            lhs_ty: cur_ty,
                            first: c,
                        };
                        return Ok(());
                    }
                    return self.try_close_frames_on_byte(cur_ty, b);
                }
                // 4. Closing delimiters / frame termination
                self.try_close_frames_on_byte(cur_ty, b)
            }
            Cursor::AfterDot { struct_ty, mut buf } => {
                let target = self
                    .current_target_ty()
                    .ok_or_else(|| "no active expr frame".to_string())?;
                let fields = self.schema.struct_fields_reaching(struct_ty, target);
                if b.is_ascii_alphanumeric() || b == b'_' {
                    buf.push(c);
                    if fields.iter().any(|f| f.name.starts_with(&buf)) {
                        self.cursor = Cursor::AfterDot { struct_ty, buf };
                        Ok(())
                    } else {
                        Err(format!("invalid field prefix '{}'", buf))
                    }
                } else if !buf.is_empty() {
                    if let Some(f) = fields.iter().find(|f| f.name == buf) {
                        self.cursor = Cursor::AfterValue { cur_ty: f.ty };
                        self.step_byte(b)
                    } else {
                        Err(format!("incomplete or invalid field '{}'", buf))
                    }
                } else {
                    Err("expected field name after '.'".into())
                }
            }
            Cursor::OpPartial { lhs_ty, first } => {
                let two = format!("{}{}", first, c);
                let target = self
                    .current_target_ty()
                    .ok_or_else(|| "no active expr frame".to_string())?;
                let ops = self.schema.valid_binary_ops(lhs_ty, target);
                if ops.iter().any(|&(o, _, _)| o == two) {
                    return self.apply_binary_op(lhs_ty, &two);
                }
                // Otherwise try committing single-char op (`<` or `>`) and replaying `b`.
                let one = first.to_string();
                if ops.iter().any(|&(o, _, _)| o == one) {
                    self.apply_binary_op(lhs_ty, &one)?;
                    return self.step_byte(b);
                }
                Err(format!("invalid operator sequence '{}'", two))
            }
            Cursor::ExpectElse {
                mut partial,
                branch_ty,
            } => {
                if partial.is_empty() && is_ws(b) {
                    return Ok(());
                }
                if b.is_ascii_alphabetic() {
                    partial.push(c);
                    if !"else".starts_with(&partial) {
                        return Err(format!("expected 'else', got '{}'", partial));
                    }
                    if partial == "else" {
                        self.cursor = Cursor::ExpectElseLBrace { branch_ty };
                    } else {
                        self.cursor = Cursor::ExpectElse { partial, branch_ty };
                    }
                    Ok(())
                } else {
                    Err("expected 'else' keyword".into())
                }
            }
            Cursor::ExpectElseLBrace { branch_ty } => {
                if is_ws(b) {
                    Ok(())
                } else if b == b'{' {
                    self.frames.push(ExprFrame {
                        target_ty: branch_ty,
                        end: ExprEnd::IfElse { branch_ty },
                    });
                    self.cursor = Cursor::ExpectExpr;
                    Ok(())
                } else {
                    Err("expected '{' after 'else'".into())
                }
            }
            Cursor::Done => {
                if is_ws(b) {
                    Ok(())
                } else {
                    Err("unexpected trailing tokens after completed return statement".into())
                }
            }
        }
    }

    /// Collect all delimiters valid right now if `cur_ty` matches the top frame
    /// (including cascading through `BinRhs` frames!).
    fn valid_closing_delimiters(&self, cur_ty: TypeId) -> Vec<String> {
        let mut out = Vec::new();
        let mut idx = self.frames.len();
        let mut ty = cur_ty;
        while idx > 0 {
            idx -= 1;
            let f = &self.frames[idx];
            if ty != f.target_ty {
                break;
            }
            match &f.end {
                ExprEnd::BinRhs { result_ty } => {
                    // Cascade to parent frame with `result_ty`.
                    ty = *result_ty;
                    // Also operators valid on `result_ty` against parent's target are valid!
                    if idx > 0 {
                        let parent_target = self.frames[idx - 1].target_ty;
                        for &(op, _, _) in &self.schema.valid_binary_ops(ty, parent_target) {
                            let s = op.to_string();
                            if !out.contains(&s) {
                                out.push(s);
                            }
                        }
                    }
                }
                ExprEnd::LetSemicolon { .. } | ExprEnd::ReturnSemicolon => {
                    out.push(";".to_string());
                    break;
                }
                ExprEnd::CallArg {
                    arg_idx,
                    param_types,
                    ..
                } => {
                    if *arg_idx + 1 >= param_types.len() {
                        out.push(")".to_string());
                    } else {
                        out.push(",".to_string());
                    }
                    break;
                }
                ExprEnd::ParenClose => {
                    out.push(")".to_string());
                    break;
                }
                ExprEnd::IfCond { .. } => {
                    out.push("{".to_string());
                    break;
                }
                ExprEnd::IfThen { .. } | ExprEnd::IfElse { .. } => {
                    out.push("}".to_string());
                    break;
                }
            }
        }
        out
    }
}

impl SemanticVM for TypedPipeVM {
    fn advance_bytes(&mut self, bytes: &[u8]) -> Result<(), String> {
        let mut probe = self.clone();
        for &b in bytes {
            probe.step_byte(b)?;
        }
        *self = probe;
        Ok(())
    }

    fn frontier(&self) -> SemanticFrontier {
        let mut f = SemanticFrontier {
            exact_completions: Vec::new(),
            allow_leading_ws: false,
            open_classes: Vec::new(),
            allow_eos: false,
            check_overshoot: true,
        };

        match &self.cursor {
            Cursor::StmtStart { partial } => {
                f.allow_leading_ws = partial.is_empty();
                if self.stmt_count < self.max_let_stmts && "let".starts_with(partial) {
                    f.exact_completions.push("let"[partial.len()..].to_string());
                }
                if "return".starts_with(partial) {
                    f.exact_completions
                        .push("return"[partial.len()..].to_string());
                }
            }
            Cursor::LetNeedWs => {
                f.open_classes.push(OpenClass::Whitespace);
                f.open_classes.push(OpenClass::WsIdentStart);
                f.exact_completions.push(" ".to_string());
            }
            Cursor::ReturnNeedWs => {
                f.open_classes.push(OpenClass::Whitespace);
                f.exact_completions.push(" ".to_string());
                // Include leading-space BPE tokens (`" user"`, `" concat"`, `" if"`, `" ("`, etc.)
                // so `return` + `" user"` stays 100% inside Sparse Semantic lm_head!
                let goal = self.schema.goal_type;
                let mut probe = self.clone();
                if probe.step_byte(b' ').is_ok() {
                    let sub = probe.frontier();
                    for sym in sub.exact_completions {
                        if !sym.starts_with(' ') {
                            f.exact_completions.push(format!(" {}", sym));
                        }
                    }
                    if self.can_use_int_lit(goal) || self.can_use_float_lit(goal) {
                        f.exact_completions.push(" -".to_string());
                    }
                }
            }
            Cursor::LetIdent { buf } => {
                if buf.is_empty() {
                    f.allow_leading_ws = true;
                    f.open_classes.push(OpenClass::NewIdentStart);
                } else {
                    f.open_classes.push(OpenClass::NewIdentCont);
                    if !RESERVED_KEYWORDS.contains(&buf.as_str())
                        && self.var_type(buf).is_none()
                        && self.schema.lookup_function(buf).is_none()
                    {
                        f.exact_completions.push(":".to_string());
                        f.exact_completions.push(" :".to_string());
                        f.open_classes.push(OpenClass::Whitespace);
                        f.open_classes.push(OpenClass::NewIdentContTerm);
                    }
                }
            }
            Cursor::LetExpectColon { .. } => {
                f.allow_leading_ws = true;
                f.exact_completions.push(":".to_string());
            }
            Cursor::LetType { partial, .. } => {
                f.allow_leading_ws = partial.is_empty();
                for tn in &self.schema.type_names {
                    if tn.starts_with(partial) {
                        let rem = &tn[partial.len()..];
                        if !rem.is_empty() {
                            f.exact_completions.push(rem.to_string());
                        }
                    }
                }
                if self.schema.name_to_type.contains_key(partial) {
                    f.exact_completions.push("=".to_string());
                    f.exact_completions.push(" =".to_string());
                    f.open_classes.push(OpenClass::Whitespace);
                }
            }
            Cursor::LetExpectEq { .. } => {
                f.allow_leading_ws = true;
                f.exact_completions.push("=".to_string());
            }
            Cursor::ExpectExpr => {
                f.allow_leading_ws = true;
                if let Some(target) = self.current_target_ty() {
                    for w in self.valid_expr_start_words() {
                        f.exact_completions.push(w);
                    }
                    if self.frames.len() < self.max_expr_depth {
                        f.exact_completions.push("(".to_string());
                    }
                    if self.can_use_str_lit(target) {
                        f.exact_completions.push("\"".to_string());
                    }
                    if self.can_use_int_lit(target) {
                        f.open_classes.push(OpenClass::IntLiteral);
                        f.exact_completions.push("-".to_string());
                    }
                    if self.can_use_float_lit(target) {
                        f.open_classes.push(OpenClass::FloatLiteralStart);
                        if !f.exact_completions.iter().any(|s| s == "-") {
                            f.exact_completions.push("-".to_string());
                        }
                    }
                }
            }
            Cursor::ExprIdent { buf } => {
                let words = self.valid_expr_start_words();
                for w in &words {
                    if w.starts_with(buf) && w.len() > buf.len() {
                        f.exact_completions.push(w[buf.len()..].to_string());
                    }
                }
                // If `buf` is already an exact valid symbol, also emit its valid follow-ups!
                if buf == "if" {
                    f.open_classes.push(OpenClass::Whitespace);
                    f.exact_completions.push(" ".to_string());
                    f.exact_completions.push("(".to_string());
                } else {
                    if let Some(target) = self.current_target_ty() {
                        if let Some(sig) = self.schema.lookup_function(buf) {
                            if self.schema.can_reach_expr(sig.ret, target) {
                                f.exact_completions.push("(".to_string());
                                // Zero-arg functions are also complete values
                                // bare (`now;`, `now + 1;`): offer value follow-ups.
                                if sig.params.is_empty() {
                                    self.push_after_value_frontier(sig.ret, target, &mut f);
                                }
                            }
                        }
                        let exact_ty = if buf == "true" || buf == "false" {
                            Some(self.schema.bool_ty)
                        } else {
                            self.var_type(buf)
                        };
                        if let Some(vty) = exact_ty {
                            if self.schema.can_reach_expr(vty, target) {
                                self.push_after_value_frontier(vty, target, &mut f);
                            }
                        }
                    }
                }
            }
            Cursor::FnExpectLParen { fn_name } => {
                f.allow_leading_ws = true;
                f.exact_completions.push("(".to_string());
                // Bare zero-arg completion is also legal from here
                // (`now + 1`): offer the value follow-ups of the return type.
                if let Some(target) = self.current_target_ty() {
                    if let Some(sig) = self.schema.lookup_function(fn_name) {
                        if sig.params.is_empty() && self.schema.can_reach_expr(sig.ret, target) {
                            self.push_after_value_frontier(sig.ret, target, &mut f);
                        }
                    }
                }
            }
            Cursor::ExprIntLit { has_digits } => {
                f.open_classes.push(OpenClass::IntLiteral);
                if *has_digits {
                    if let Some(target) = self.current_target_ty() {
                        if self.can_use_float_lit(target) {
                            f.exact_completions.push(".".to_string());
                        }
                        let lit_ty = self.resolved_literal_ty(self.schema.int_ty);
                        self.push_after_value_frontier(lit_ty, target, &mut f);
                    }
                }
            }
            Cursor::ExprFloatLit {
                has_digits,
                has_dot,
                has_frac,
            } => {
                if !has_dot {
                    f.open_classes.push(OpenClass::IntLiteral);
                    if *has_digits {
                        f.exact_completions.push(".".to_string());
                        f.open_classes.push(OpenClass::FloatLiteralCont);
                    }
                } else {
                    f.open_classes.push(OpenClass::IntLiteral);
                    if *has_frac {
                        if let Some(target) = self.current_target_ty() {
                            let lit_ty = self.resolved_literal_ty(self.schema.float_ty);
                            self.push_after_value_frontier(lit_ty, target, &mut f);
                        }
                    }
                }
            }
            Cursor::ExprStrLit { escaped } => {
                f.check_overshoot = false;
                if *escaped {
                    for s in ["\"", "\\", "n", "t"] {
                        f.exact_completions.push(s.to_string());
                    }
                } else {
                    f.open_classes.push(OpenClass::StringBody);
                    f.open_classes.push(OpenClass::StringClose);
                }
            }
            Cursor::AfterValue { cur_ty } => {
                f.allow_leading_ws = true;
                // Zero-arg call pending ')': only ')' (and whitespace) may
                // follow — no operators or fields yet (phantom-op guard,
                // mirroring step_byte).
                let pending_zero = matches!(
                    self.frames.last().map(|fr| &fr.end),
                    Some(ExprEnd::CallArg { param_types, .. }) if param_types.is_empty()
                );
                if pending_zero {
                    f.exact_completions.push(")".to_string());
                } else if let Some(target) = self.current_target_ty() {
                    self.push_after_value_frontier(*cur_ty, target, &mut f);
                }
            }
            Cursor::AfterDot { struct_ty, buf } => {
                if let Some(target) = self.current_target_ty() {
                    let fields = self.schema.struct_fields_reaching(*struct_ty, target);
                    for fd in &fields {
                        if fd.name.starts_with(buf) && fd.name.len() > buf.len() {
                            f.exact_completions.push(fd.name[buf.len()..].to_string());
                        }
                        if fd.name == *buf {
                            self.push_after_value_frontier(fd.ty, target, &mut f);
                        }
                    }
                }
            }
            Cursor::OpPartial { lhs_ty, first } => {
                if let Some(target) = self.current_target_ty() {
                    let ops = self.schema.valid_binary_ops(*lhs_ty, target);
                    let mut single_ok = false;
                    for &(op, _, _) in &ops {
                        if op.len() == 2 && op.starts_with(*first) {
                            f.exact_completions.push(op[1..].to_string());
                        } else if op.len() == 1 && op.starts_with(*first) {
                            single_ok = true;
                        }
                    }
                    if single_ok {
                        f.open_classes.push(OpenClass::Whitespace);
                        f.exact_completions.push(" ".to_string());
                    }
                }
            }
            Cursor::ExpectElse { partial, .. } => {
                f.allow_leading_ws = partial.is_empty();
                if "else".starts_with(partial) {
                    f.exact_completions.push("else"[partial.len()..].to_string());
                }
            }
            Cursor::ExpectElseLBrace { .. } => {
                f.allow_leading_ws = true;
                f.exact_completions.push("{".to_string());
            }
            Cursor::Done => {
                f.allow_eos = true;
                f.open_classes.push(OpenClass::Whitespace);
                f.check_overshoot = false;
            }
        }
        f
    }

    fn is_complete(&self) -> bool {
        matches!(self.cursor, Cursor::Done)
    }

    fn is_semantic_choice(&self) -> bool {
        matches!(
            self.cursor,
            Cursor::StmtStart { ref partial } if partial.is_empty()
        ) || matches!(
            self.cursor,
            Cursor::ExpectExpr
                | Cursor::AfterDot { .. }
                | Cursor::LetType { .. }
        )
    }

    fn is_exact_sparse_slot(&self) -> bool {
        matches!(
            self.cursor,
            Cursor::AfterDot { .. }
                | Cursor::LetType { .. }
                | Cursor::LetExpectColon { .. }
                | Cursor::LetExpectEq { .. }
                | Cursor::FnExpectLParen { .. }
                | Cursor::ExpectElse { .. }
                | Cursor::ExpectElseLBrace { .. }
                | Cursor::Done
        )
    }

    fn progress_score(&self) -> f32 {
        match self.cursor {
            Cursor::Done => 1.0,
            _ => (self.stmt_count as f32 * 0.15).min(0.8),
        }
    }

    fn draft_semantic_hint(&self) -> Option<String> {
        match &self.cursor {
            // Forced punctuation & structural continuations
            Cursor::LetNeedWs | Cursor::ReturnNeedWs => Some(" ".to_string()),
            Cursor::LetExpectColon { .. } => Some(": ".to_string()),
            Cursor::LetExpectEq { .. } => Some(" = ".to_string()),
            Cursor::FnExpectLParen { .. } => Some("(".to_string()),
            Cursor::ExpectElse { partial, .. } => {
                Some(format!("{} {{ ", &"else"[partial.len()..]))
            }
            Cursor::ExpectElseLBrace { .. } => Some(" { ".to_string()),
            // Partial keyword completion (`le` -> `t `, `ret` -> `urn `)
            Cursor::StmtStart { partial } if !partial.is_empty() => {
                if "let".starts_with(partial) && !"return".starts_with(partial) {
                    Some(format!("{} ", &"let"[partial.len()..]))
                } else if "return".starts_with(partial) && !"let".starts_with(partial) {
                    Some(format!("{} ", &"return"[partial.len()..]))
                } else {
                    None
                }
            }
            // At statement start: if the most recently bound variable already has `goal_type`,
            // speculate `return <var>;` (4–5 tokens verified in ONE single GPU forward pass!)
            Cursor::StmtStart { partial } if partial.is_empty() && self.stmt_count > 0 => {
                if let Some((last_var, last_ty)) = self.scope.last() {
                    if *last_ty == self.schema.goal_type {
                        return Some(format!("\nreturn {};", last_var));
                    }
                }
                None
            }
            // Partial type name completion (e.g. `Mon` -> `ey = `)
            Cursor::LetType { partial, .. } if !partial.is_empty() => {
                let matches: Vec<&String> = self
                    .schema
                    .type_names
                    .iter()
                    .filter(|tn| tn.starts_with(partial))
                    .collect();
                if matches.len() == 1 {
                    let rem = &matches[0][partial.len()..];
                    return Some(format!("{} = ", rem));
                }
                None
            }
            // Partial identifier completion (e.g. `apply_dis` -> `count(`, `ord` -> `er.`)
            Cursor::ExprIdent { buf } => {
                let words = self.valid_expr_start_words();
                let matches: Vec<&String> = words.iter().filter(|w| w.starts_with(buf)).collect();
                if matches.len() == 1 {
                    let full = matches[0];
                    let rem = &full[buf.len()..];
                    if self.schema.lookup_function(full).is_some() {
                        return Some(format!("{}(", rem));
                    }
                    if let (Some(vty), Some(target)) = (self.var_type(full), self.current_target_ty())
                    {
                        if vty != target
                            && !self.schema.struct_fields_reaching(vty, target).is_empty()
                        {
                            return Some(format!("{}.", rem));
                        }
                    }
                    if !rem.is_empty() {
                        return Some(rem.to_string());
                    }
                }
                None
            }
            // After `.`: if only 1 field reaches `target`, draft it (and chain `.` if needed!)
            Cursor::AfterDot { struct_ty, buf } => {
                let target = self.current_target_ty()?;
                let fields = self.schema.struct_fields_reaching(*struct_ty, target);
                let matches: Vec<_> = fields.iter().filter(|f| f.name.starts_with(buf)).collect();
                if matches.len() == 1 {
                    let f = matches[0];
                    let rem = &f.name[buf.len()..];
                    if f.ty != target
                        && !self.schema.struct_fields_reaching(f.ty, target).is_empty()
                    {
                        return Some(format!("{}.", rem));
                    }
                    if f.ty == target {
                        let delims = self.valid_closing_delimiters(f.ty);
                        if delims.len() == 1 {
                            let d = if delims[0] == "," { ", " } else { delims[0].as_str() };
                            return Some(format!("{}{}", rem, d));
                        }
                    }
                    if !rem.is_empty() {
                        return Some(rem.to_string());
                    }
                }
                None
            }
            // After value: if cur_ty != target and only `.` reaches target -> force `.`!
            // If cur_ty == target and no field/op extends it -> force closing delimiter (`;`, `,`, `)`)!
            Cursor::AfterValue { cur_ty } => {
                let target = self.current_target_ty()?;
                let has_fields = !self.schema.struct_fields_reaching(*cur_ty, target).is_empty();
                let has_ops = !self.schema.valid_binary_ops(*cur_ty, target).is_empty();
                if *cur_ty != target && has_fields && !has_ops {
                    return Some(".".to_string());
                }
                let delims = self.valid_closing_delimiters(*cur_ty);
                if *cur_ty == target && !has_fields && delims.len() == 1 {
                    let d = &delims[0];
                    if d == "," {
                        return Some(", ".to_string());
                    }
                    return Some(d.clone());
                }
                None
            }
            // At ExpectExpr: if there is a unique in-scope variable (or unique struct path)
            // directly matching a nominal/distinct target type, speculate it!
            Cursor::ExpectExpr => {
                let target = self.current_target_ty()?;
                let exact_vars: Vec<&String> = self
                    .scope
                    .iter()
                    .rev()
                    .filter(|(_, ty)| *ty == target)
                    .map(|(n, _)| n)
                    .collect();
                if exact_vars.len() == 1 {
                    return Some(exact_vars[0].clone());
                }
                None
            }
            _ => None,
        }
    }
}

impl TypedPipeVM {
    fn push_after_value_frontier(
        &self,
        cur_ty: TypeId,
        target: TypeId,
        f: &mut SemanticFrontier,
    ) {
        if !self.schema.struct_fields_reaching(cur_ty, target).is_empty() {
            f.exact_completions.push(".".to_string());
        }
        if self.frames.len() < self.max_expr_depth {
            for &(op, _, _) in &self.schema.valid_binary_ops(cur_ty, target) {
                let s = op.to_string();
                if !f.exact_completions.contains(&s) {
                    f.exact_completions.push(s);
                }
            }
        }
        for d in self.valid_closing_delimiters(cur_ty) {
            if !f.exact_completions.contains(&d) {
                f.exact_completions.push(d);
            }
        }
        // Post-value states skip whitespace before operators/delimiters:
        // enable space-prefixed completion variants (MaskEngine verifies
        // each with can_accept_bytes before walking) — relay_t7 sweep.
        f.allow_leading_ws = true;
        if !f.open_classes.contains(&OpenClass::Whitespace) {
            f.open_classes.push(OpenClass::Whitespace);
        }
    }
}

#[inline]
fn is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}

/// Parse a line-based `TypedPipeVM` schema spec into an `EnvSchema`.
pub fn parse_schema_spec(spec: &str) -> Result<Arc<EnvSchema>, String> {
    let mut builder = EnvSchema::builder();
    let mut pending_newtypes: Vec<(String, String)> = Vec::new();
    let mut pending_structs: Vec<(TypeId, Vec<(String, String)>)> = Vec::new();
    let mut pending_fns: Vec<(String, Vec<String>, String)> = Vec::new();
    let mut pending_vars: Vec<(String, String)> = Vec::new();
    let mut goal_name: Option<String> = None;

    for raw_line in spec.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        match parts[0] {
            "NEWTYPE" => {
                if parts.len() != 3 {
                    return Err(format!("NEWTYPE requires Name BaseType: {}", line));
                }
                pending_newtypes.push((parts[1].to_string(), parts[2].to_string()));
            }
            "STRUCT" => {
                if parts.len() < 2 {
                    return Err("STRUCT requires a name".into());
                }
                let ty = builder.declare_struct(parts[1]);
                let mut fields = Vec::new();
                for &fp in &parts[2..] {
                    let Some((fname, fty)) = fp.split_once(':') else {
                        return Err(format!("invalid field spec '{}', expected name:Type", fp));
                    };
                    fields.push((fname.to_string(), fty.to_string()));
                }
                pending_structs.push((ty, fields));
            }
            "FN" => {
                let arrow_pos = parts
                    .iter()
                    .position(|&p| p == "->")
                    .ok_or_else(|| format!("FN missing '->': {}", line))?;
                if arrow_pos < 2 || arrow_pos + 1 >= parts.len() {
                    return Err(format!("malformed FN line: {}", line));
                }
                let fname = parts[1].to_string();
                let params: Vec<String> = parts[2..arrow_pos]
                    .iter()
                    .map(|s| s.to_string())
                    .collect();
                let ret = parts[arrow_pos + 1].to_string();
                pending_fns.push((fname, params, ret));
            }
            "VAR" => {
                if parts.len() != 3 {
                    return Err(format!("VAR requires name and Type: {}", line));
                }
                pending_vars.push((parts[1].to_string(), parts[2].to_string()));
            }
            "GOAL" => {
                if parts.len() != 2 {
                    return Err(format!("GOAL requires a Type: {}", line));
                }
                goal_name = Some(parts[1].to_string());
            }
            other => return Err(format!("unknown directive '{}'", other)),
        }
    }

    fn resolve_ty(builder: &mut EnvSchemaBuilder, name: &str) -> Result<TypeId, String> {
        match name {
            "Int" => Ok(builder.int()),
            "Float" => Ok(builder.float()),
            "Bool" => Ok(builder.bool()),
            "Str" => Ok(builder.str()),
            _ => {
                if let Some(inner) = name.strip_prefix("List<").and_then(|s| s.strip_suffix('>')) {
                    let inner_ty = resolve_ty(builder, inner)?;
                    Ok(builder.list_of(inner_ty))
                } else {
                    Ok(builder.declare_struct(name))
                }
            }
        }
    }

    for (nt_name, base_name) in pending_newtypes {
        let base_ty = resolve_ty(&mut builder, &base_name)?;
        builder.declare_newtype(&nt_name, base_ty);
    }

    for (sty, fields) in pending_structs {
        let mut resolved = Vec::new();
        for (fname, fty_name) in fields {
            let fty = resolve_ty(&mut builder, &fty_name)?;
            resolved.push((fname, fty));
        }
        let borrowed: Vec<(&str, TypeId)> = resolved.iter().map(|(n, t)| (n.as_str(), *t)).collect();
        builder.define_struct_fields(sty, borrowed);
    }

    for (fname, params, ret_name) in pending_fns {
        let mut p_ids = Vec::with_capacity(params.len());
        for p in params {
            p_ids.push(resolve_ty(&mut builder, &p)?);
        }
        let r_id = resolve_ty(&mut builder, &ret_name)?;
        builder.add_function(&fname, p_ids, r_id);
    }

    for (vname, vty_name) in pending_vars {
        let vty = resolve_ty(&mut builder, &vty_name)?;
        builder.add_var(&vname, vty);
    }

    let goal_str = goal_name.ok_or_else(|| "missing GOAL directive".to_string())?;
    let goal_ty = resolve_ty(&mut builder, &goal_str)?;
    Ok(builder.build(goal_ty))
}
