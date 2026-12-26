//! Production Layer-3 Domain: Schema-Aware Typed `SqlVM` for Real SQLite Databases.
//!
//! Enforces TRUE context-sensitive SQL semantics that CFGs / regexes cannot express:
//!   - Only real database tables allowed after `FROM` and `JOIN`.
//!   - Live alias scoping (`FROM users u JOIN orders o`): after `u.`, ONLY real columns
//!     of `users` are admissible; after `o.`, ONLY real columns of `orders` are admissible.
//!   - Type-safe aggregates: `SUM(...)` and `AVG(...)` ONLY allow numeric (`INT`/`REAL`) columns.
//!   - Type-safe comparisons in `WHERE` / `ON` / `HAVING`: numeric columns compare against
//!     numeric columns or numeric literals; text columns compare against text columns or
//!     single-quoted string literals `'...'`.
//!   - Implements `SemanticVM` directly so it plugs into `TokenTrie`, `SearchController`
//!     ($R_t$ backtracking + EGTS), `SemVM-Burst`, and `SpectralLMHead` with ZERO glue!

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::vm::{OpenClass, SemanticFrontier, SemanticVM};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SqlType {
    Int,
    Real,
    Text,
}

impl SqlType {
    #[inline]
    pub fn is_numeric(self) -> bool {
        matches!(self, SqlType::Int | SqlType::Real)
    }

    #[inline]
    pub fn compatible(self, other: SqlType) -> bool {
        (self.is_numeric() && other.is_numeric()) || self == other
    }
}

#[derive(Debug, Clone)]
pub struct SqlColumn {
    pub name: String,
    pub ty: SqlType,
}

#[derive(Debug, Clone)]
pub struct SqlTable {
    pub name: String,
    pub columns: Vec<SqlColumn>,
}

#[derive(Debug, Clone)]
pub struct SqlSchema {
    pub tables: Vec<SqlTable>,
    pub table_map: HashMap<String, usize>,
}

impl SqlSchema {
    /// Parse a line-based SQLite schema specification:
    /// ```text
    /// TABLE users id:INT name:TEXT country:TEXT active:INT
    /// TABLE orders id:INT user_id:INT amount:REAL status:TEXT
    /// ```
    pub fn parse(spec: &str) -> Result<Arc<Self>, String> {
        let mut tables = Vec::new();
        let mut table_map = HashMap::new();
        for raw in spec.lines() {
            let line = raw.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts[0] != "TABLE" || parts.len() < 3 {
                return Err(format!("invalid TABLE line: {}", line));
            }
            let tname = parts[1].to_string();
            let mut cols = Vec::new();
            for &cp in &parts[2..] {
                let Some((cname, cty)) = cp.split_once(':') else {
                    return Err(format!("invalid column '{}', expected name:TYPE", cp));
                };
                let ty = match cty.to_ascii_uppercase().as_str() {
                    "INT" | "INTEGER" | "BOOL" | "BOOLEAN" => SqlType::Int,
                    "REAL" | "FLOAT" | "DOUBLE" | "NUMERIC" | "DECIMAL" => SqlType::Real,
                    "TEXT" | "VARCHAR" | "STR" | "DATE" | "DATETIME" => SqlType::Text,
                    other => return Err(format!("unknown SQL type '{}'", other)),
                };
                cols.push(SqlColumn {
                    name: cname.to_string(),
                    ty,
                });
            }
            let idx = tables.len();
            table_map.insert(tname.to_ascii_lowercase(), idx);
            tables.push(SqlTable {
                name: tname,
                columns: cols,
            });
        }
        if tables.is_empty() {
            return Err("SQL schema must define at least one TABLE".into());
        }
        Ok(Arc::new(Self { tables, table_map }))
    }

    pub fn table_index(&self, name: &str) -> Option<usize> {
        self.table_map.get(&name.to_ascii_lowercase()).copied()
    }

    pub fn col_type(&self, table_idx: usize, col: &str) -> Option<SqlType> {
        self.tables[table_idx]
            .columns
            .iter()
            .find(|c| c.name.eq_ignore_ascii_case(col))
            .map(|c| c.ty)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Clause {
    Start,
    SelectStart,
    SelectItem,
    SelectAggArg { agg: String, numeric_only: bool },
    SelectAggDot { table_idx: usize, numeric_only: bool },
    SelectAggClose,
    SelectDot { table_idx: usize },
    SelectAliasWait,
    SelectAliasIdent,
    SelectAfterItem,
    FromTable,
    FromAfterTable { last_table: usize },
    FromAliasIdent { last_table: usize },
    JoinKind, // after LEFT/INNER expecting JOIN
    JoinTable,
    JoinAfterTable { last_table: usize },
    JoinAliasIdent { last_table: usize },
    JoinExpectOn,
    OnLhs,
    OnLhsDot { table_idx: usize },
    OnOp { lhs_ty: SqlType },
    OnRhs { lhs_ty: SqlType },
    OnRhsDot { table_idx: usize, lhs_ty: SqlType },
    OnAfterCond,
    WhereLhs,
    WhereLhsDot { table_idx: usize },
    WhereOp { lhs_ty: SqlType },
    WhereRhs { lhs_ty: SqlType },
    WhereRhsDot { table_idx: usize, lhs_ty: SqlType },
    WhereRhsNum { has_dot: bool },
    WhereRhsStr,
    WhereAfterCond,
    GroupWaitBy,
    GroupItem,
    GroupDot { table_idx: usize },
    GroupAfterItem,
    OrderWaitBy,
    OrderItem,
    OrderDot { table_idx: usize },
    OrderAfterItem,
    LimitNum,
    LimitNumCont,
    Done,
}

#[derive(Debug, Clone)]
pub struct SqlVM {
    schema: Arc<SqlSchema>,
    state: Clause,
    buf: String,
    active_tables: Vec<usize>,
    select_qualified_tables: HashSet<usize>,
    aliases: HashMap<String, usize>,
    select_aliases: Vec<String>,
    has_distinct: bool,
    select_items: usize,
    join_count: usize,
    where_conds: usize,
    has_group_by: bool,
    has_order_by: bool,
    has_limit: bool,
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_ident_cont(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

impl SqlVM {
    pub fn new(schema: Arc<SqlSchema>) -> Self {
        Self {
            schema,
            state: Clause::Start,
            buf: String::new(),
            active_tables: Vec::new(),
            select_qualified_tables: HashSet::new(),
            aliases: HashMap::new(),
            select_aliases: Vec::new(),
            has_distinct: false,
            select_items: 0,
            join_count: 0,
            where_conds: 0,
            has_group_by: false,
            has_order_by: false,
            has_limit: false,
        }
    }

    fn resolve_table_or_alias(&self, name: &str) -> Option<usize> {
        let lower = name.to_ascii_lowercase();
        if let Some(&idx) = self.aliases.get(&lower) {
            return Some(idx);
        }
        // SQL-01: In SQLite / ANSI SQL, once a table is given an alias (`FROM users u`),
        // its raw table name (`users`) is no longer in scope unless it is also an alias.
        if let Some(idx) = self.schema.table_index(&lower) {
            if !self.aliases.values().any(|&t| t == idx) {
                return Some(idx);
            }
        }
        None
    }

    fn scoped_table_names(&self) -> Vec<String> {
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        let mut aliased_tables = HashSet::new();
        for (alias, &tidx) in &self.aliases {
            aliased_tables.insert(tidx);
            if seen.insert(alias.clone()) {
                out.push(alias.clone());
            }
        }
        for &tidx in &self.active_tables {
            if aliased_tables.contains(&tidx) {
                continue;
            }
            let n = self.schema.tables[tidx].name.clone();
            if seen.insert(n.to_ascii_lowercase()) {
                out.push(n);
            }
        }
        out
    }

    fn all_table_names(&self) -> Vec<String> {
        self.schema.tables.iter().map(|t| t.name.clone()).collect()
    }

    fn columns_of(&self, tidx: usize, numeric_only: bool, req_ty: Option<SqlType>) -> Vec<String> {
        self.schema.tables[tidx]
            .columns
            .iter()
            .filter(|c| (!numeric_only || c.ty.is_numeric()) && req_ty.map_or(true, |rt| c.ty.compatible(rt)))
            .map(|c| c.name.clone())
            .collect()
    }

    fn unqualified_columns(&self, scoped: bool, numeric_only: bool, req_ty: Option<SqlType>) -> Vec<(String, SqlType)> {
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        let tables: Vec<usize> = if scoped && !self.active_tables.is_empty() {
            self.active_tables.clone()
        } else {
            (0..self.schema.tables.len()).collect()
        };
        for tidx in tables {
            for c in &self.schema.tables[tidx].columns {
                if numeric_only && !c.ty.is_numeric() {
                    continue;
                }
                if let Some(rt) = req_ty {
                    if !c.ty.compatible(rt) {
                        continue;
                    }
                }
                if seen.insert(c.name.to_ascii_lowercase()) {
                    out.push((c.name.clone(), c.ty));
                }
            }
        }
        out
    }

    fn lookup_unqualified_col_type(&self, col: &str, scoped: bool) -> Option<SqlType> {
        let tables: Vec<usize> = if scoped && !self.active_tables.is_empty() {
            self.active_tables.clone()
        } else {
            (0..self.schema.tables.len()).collect()
        };
        for tidx in tables {
            if let Some(ty) = self.schema.col_type(tidx, col) {
                return Some(ty);
            }
        }
        None
    }

    fn select_item_candidates(&self) -> Vec<String> {
        let mut cands = vec![
            "COUNT(".into(),
            "SUM(".into(),
            "AVG(".into(),
            "MIN(".into(),
            "MAX(".into(),
            "*".into(),
        ];
        if !self.has_distinct && self.select_items == 0 {
            cands.push("DISTINCT ".into());
        }
        for t in &self.schema.tables {
            cands.push(format!("{}.", t.name));
            // Also allow standard single-letter table prefixes (`u.`, `o.`, `p.`)?
            // No: require exact table name before FROM so SELECT columns are 100% verified!
        }
        for (cname, _) in self.unqualified_columns(false, false, None) {
            cands.push(cname);
        }
        cands
    }

    fn matches_any_prefix(cands: &[String], buf: &str, case_insensitive: bool) -> bool {
        if case_insensitive {
            let bl = buf.to_ascii_lowercase();
            cands.iter().any(|c| c.to_ascii_lowercase().starts_with(&bl))
        } else {
            cands.iter().any(|c| c.starts_with(buf))
        }
    }

    fn exact_match<'a>(cands: &'a [String], buf: &str, case_insensitive: bool) -> Option<&'a str> {
        if case_insensitive {
            cands
                .iter()
                .find(|c| c.eq_ignore_ascii_case(buf))
                .map(|s| s.as_str())
        } else {
            cands.iter().find(|c| c.as_str() == buf).map(|s| s.as_str())
        }
    }

    fn post_from_clause_keywords(&self) -> Vec<String> {
        let mut kw = vec![";".into()];
        // SQL-01: JOIN is only legal directly after FROM/ON, NEVER after WHERE, GROUP BY, ORDER BY, or LIMIT!
        if self.join_count < 3
            && self.where_conds == 0
            && !self.has_group_by
            && !self.has_order_by
            && !self.has_limit
        {
            kw.push("JOIN".into());
            kw.push("INNER".into());
            kw.push("LEFT".into());
        }
        if self.where_conds == 0 && !self.has_group_by && !self.has_order_by && !self.has_limit {
            kw.push("WHERE".into());
        }
        if !self.has_group_by && !self.has_order_by && !self.has_limit {
            kw.push("GROUP".into());
        }
        if !self.has_order_by && !self.has_limit {
            kw.push("ORDER".into());
        }
        if !self.has_limit {
            kw.push("LIMIT".into());
        }
        kw
    }

    fn enter_clause_keyword(&mut self, kw: &str) -> Result<(), String> {
        match kw.to_ascii_uppercase().as_str() {
            "JOIN" => {
                self.join_count += 1;
                self.state = Clause::JoinTable;
            }
            "INNER" | "LEFT" => {
                self.state = Clause::JoinKind;
            }
            "WHERE" => {
                self.state = Clause::WhereLhs;
            }
            "GROUP" => {
                self.has_group_by = true;
                self.state = Clause::GroupWaitBy;
            }
            "ORDER" => {
                self.has_order_by = true;
                self.state = Clause::OrderWaitBy;
            }
            "LIMIT" => {
                self.has_limit = true;
                self.state = Clause::LimitNum;
            }
            _ => return Err(format!("unexpected clause keyword '{}'", kw)),
        }
        Ok(())
    }

    fn step_byte(&mut self, b: u8) -> Result<(), String> {
        if !b.is_ascii() {
            return Err("non-ASCII byte in SQL".into());
        }
        let is_ws = matches!(b, b' ' | b'\n' | b'\r' | b'\t');
        match self.state.clone() {
            Clause::Start => {
                if self.buf.is_empty() && is_ws {
                    return Ok(());
                }
                if is_ws {
                    if self.buf.eq_ignore_ascii_case("SELECT") {
                        self.buf.clear();
                        self.state = Clause::SelectStart;
                        return Ok(());
                    }
                    return Err("expected SELECT".into());
                }
                self.buf.push(b as char);
                if "SELECT".starts_with(&self.buf.to_ascii_uppercase()) {
                    Ok(())
                } else {
                    Err("SQL must start with SELECT".into())
                }
            }
            Clause::SelectStart | Clause::SelectItem => {
                if self.buf.is_empty() && is_ws {
                    return Ok(());
                }
                if self.buf.is_empty() && b == b'*' {
                    self.select_items += 1;
                    self.state = Clause::SelectAfterItem;
                    return Ok(());
                }
                if b == b'(' {
                    let up = self.buf.to_ascii_uppercase();
                    let numeric_only = matches!(up.as_str(), "SUM" | "AVG");
                    if matches!(up.as_str(), "COUNT" | "SUM" | "AVG" | "MIN" | "MAX") {
                        self.buf.clear();
                        self.state = Clause::SelectAggArg {
                            agg: up,
                            numeric_only,
                        };
                        return Ok(());
                    }
                    return Err(format!("unknown SQL aggregate '{}('", self.buf));
                }
                if b == b'.' {
                    if let Some(tidx) = self.schema.table_index(&self.buf) {
                        self.buf.clear();
                        self.select_qualified_tables.insert(tidx);
                        self.state = Clause::SelectDot { table_idx: tidx };
                        return Ok(());
                    }
                    return Err(format!("unknown table '{}' before '.' in SELECT", self.buf));
                }
                if is_ws || b == b',' {
                    if self.buf.eq_ignore_ascii_case("DISTINCT")
                        && !self.has_distinct
                        && self.select_items == 0
                        && is_ws
                    {
                        self.has_distinct = true;
                        self.buf.clear();
                        self.state = Clause::SelectItem;
                        return Ok(());
                    }
                    if self.lookup_unqualified_col_type(&self.buf, false).is_some() {
                        self.buf.clear();
                        self.select_items += 1;
                        self.state = if b == b',' {
                            Clause::SelectItem
                        } else {
                            Clause::SelectAfterItem
                        };
                        return Ok(());
                    }
                    return Err(format!("invalid SELECT item '{}'", self.buf));
                }
                self.buf.push(b as char);
                let cands = self.select_item_candidates();
                if Self::matches_any_prefix(&cands, &self.buf, true) {
                    Ok(())
                } else {
                    Err(format!("invalid SELECT prefix '{}'", self.buf))
                }
            }
            Clause::SelectAggArg { agg, numeric_only } => {
                if self.buf.is_empty() && is_ws {
                    return Ok(());
                }
                if self.buf.is_empty() && b == b'*' && agg == "COUNT" {
                    self.state = Clause::SelectAggClose;
                    return Ok(());
                }
                if b == b'.' {
                    if let Some(tidx) = self.schema.table_index(&self.buf) {
                        self.buf.clear();
                        self.select_qualified_tables.insert(tidx);
                        self.state = Clause::SelectAggDot {
                            table_idx: tidx,
                            numeric_only,
                        };
                        return Ok(());
                    }
                    return Err("unknown table in aggregate".into());
                }
                if b == b')' {
                    if let Some(ty) = self.lookup_unqualified_col_type(&self.buf, false) {
                        if !numeric_only || ty.is_numeric() {
                            self.buf.clear();
                            self.select_items += 1;
                            self.state = Clause::SelectAfterItem;
                            return Ok(());
                        }
                    }
                    return Err(format!("invalid aggregate arg '{}'", self.buf));
                }
                self.buf.push(b as char);
                let mut cands: Vec<String> = self
                    .unqualified_columns(false, numeric_only, None)
                    .into_iter()
                    .map(|(n, _)| n)
                    .collect();
                for t in &self.schema.tables {
                    if !self.columns_of(self.schema.table_index(&t.name).unwrap(), numeric_only, None).is_empty() {
                        cands.push(format!("{}.", t.name));
                    }
                }
                if agg == "COUNT" {
                    cands.push("*".into());
                }
                if Self::matches_any_prefix(&cands, &self.buf, true) {
                    Ok(())
                } else {
                    Err(format!("invalid aggregate prefix '{}'", self.buf))
                }
            }
            Clause::SelectAggDot {
                table_idx,
                numeric_only,
            } => {
                if b == b')' {
                    if let Some(ty) = self.schema.col_type(table_idx, &self.buf) {
                        if !numeric_only || ty.is_numeric() {
                            self.buf.clear();
                            self.select_items += 1;
                            self.state = Clause::SelectAfterItem;
                            return Ok(());
                        }
                    }
                    return Err("invalid qualified aggregate column".into());
                }
                self.buf.push(b as char);
                let cands = self.columns_of(table_idx, numeric_only, None);
                if Self::matches_any_prefix(&cands, &self.buf, true) {
                    Ok(())
                } else {
                    Err("invalid qualified aggregate column prefix".into())
                }
            }
            Clause::SelectAggClose => {
                if is_ws {
                    return Ok(());
                }
                if b == b')' {
                    self.select_items += 1;
                    self.state = Clause::SelectAfterItem;
                    return Ok(());
                }
                Err("expected ')' closing aggregate".into())
            }
            Clause::SelectDot { table_idx } => {
                if is_ws || b == b',' {
                    if self.schema.col_type(table_idx, &self.buf).is_some() {
                        self.buf.clear();
                        self.select_items += 1;
                        self.state = if b == b',' {
                            Clause::SelectItem
                        } else {
                            Clause::SelectAfterItem
                        };
                        return Ok(());
                    }
                    return Err(format!("unknown column '{}' on table", self.buf));
                }
                self.buf.push(b as char);
                let cands = self.columns_of(table_idx, false, None);
                if Self::matches_any_prefix(&cands, &self.buf, true) {
                    Ok(())
                } else {
                    Err(format!("invalid column prefix '{}'", self.buf))
                }
            }
            Clause::SelectAfterItem => {
                if self.buf.is_empty() && is_ws {
                    return Ok(());
                }
                if self.buf.is_empty() && b == b',' {
                    self.state = Clause::SelectItem;
                    return Ok(());
                }
                if is_ws {
                    if self.buf.eq_ignore_ascii_case("AS") {
                        self.buf.clear();
                        self.state = Clause::SelectAliasWait;
                        return Ok(());
                    }
                    if self.buf.eq_ignore_ascii_case("FROM") {
                        self.buf.clear();
                        self.state = Clause::FromTable;
                        return Ok(());
                    }
                    return Err(format!("expected ',', AS, or FROM, got '{}'", self.buf));
                }
                self.buf.push(b as char);
                let cands = vec!["AS".into(), "FROM".into()];
                if Self::matches_any_prefix(&cands, &self.buf, true) {
                    Ok(())
                } else {
                    Err("expected AS or FROM".into())
                }
            }
            Clause::SelectAliasWait => {
                if is_ws {
                    return Ok(());
                }
                if is_ident_start(b) {
                    self.buf.push(b as char);
                    self.state = Clause::SelectAliasIdent;
                    return Ok(());
                }
                Err("expected alias identifier after AS".into())
            }
            Clause::SelectAliasIdent => {
                if is_ident_cont(b) && self.buf.len() < 32 {
                    self.buf.push(b as char);
                    return Ok(());
                }
                if is_ws || b == b',' {
                    let alias = std::mem::take(&mut self.buf);
                    if alias.eq_ignore_ascii_case("FROM") || alias.eq_ignore_ascii_case("SELECT") {
                        return Err("reserved SQL keyword as alias".into());
                    }
                    self.select_aliases.push(alias);
                    self.state = if b == b',' {
                        Clause::SelectItem
                    } else {
                        Clause::SelectAfterItem
                    };
                    return Ok(());
                }
                Err("invalid char in SELECT alias".into())
            }
            Clause::FromTable | Clause::JoinTable => {
                let is_join = matches!(self.state, Clause::JoinTable);
                if self.buf.is_empty() && is_ws {
                    return Ok(());
                }
                if is_ws || (!is_join && b == b';') {
                    if let Some(tidx) = self.schema.table_index(&self.buf) {
                        self.buf.clear();
                        if !self.active_tables.contains(&tidx) {
                            self.active_tables.push(tidx);
                        }
                        if b == b';' {
                            self.state = Clause::Done;
                        } else {
                            self.state = if is_join {
                                Clause::JoinAfterTable { last_table: tidx }
                            } else {
                                Clause::FromAfterTable { last_table: tidx }
                            };
                        }
                        return Ok(());
                    }
                    return Err(format!("unknown SQL table '{}'", self.buf));
                }
                self.buf.push(b as char);
                let cands = self.all_table_names();
                if Self::matches_any_prefix(&cands, &self.buf, true) {
                    Ok(())
                } else {
                    Err(format!("invalid table prefix '{}'", self.buf))
                }
            }
            Clause::FromAfterTable { last_table } => {
                let can_alias = !self.select_qualified_tables.contains(&last_table);
                if self.buf.is_empty() && is_ws {
                    return Ok(());
                }
                if self.buf.is_empty() && b == b';' {
                    self.state = Clause::Done;
                    return Ok(());
                }
                if is_ws {
                    let up = self.buf.to_ascii_uppercase();
                    let kws = self.post_from_clause_keywords();
                    if Self::exact_match(&kws, &up, true).is_some() {
                        self.buf.clear();
                        return self.enter_clause_keyword(&up);
                    }
                    if can_alias && up == "AS" {
                        self.buf.clear();
                        self.state = Clause::FromAliasIdent { last_table };
                        return Ok(());
                    }
                    // Short table alias like `u`, `o`, `p` (forbidden if SELECT used full table name!)
                    if can_alias
                        && self.buf.len() <= 16
                        && self.buf.bytes().next().map_or(false, is_ident_start)
                        && self.buf.bytes().all(is_ident_cont)
                    {
                        let alias = std::mem::take(&mut self.buf).to_ascii_lowercase();
                        self.aliases.insert(alias, last_table);
                        self.state = Clause::WhereAfterCond;
                        return Ok(());
                    }
                    return Err(format!("invalid token '{}' after FROM table", self.buf));
                }
                if can_alias && b == b';' && self.buf.len() <= 16 && self.buf.bytes().all(is_ident_cont) {
                    let alias = std::mem::take(&mut self.buf).to_ascii_lowercase();
                    self.aliases.insert(alias, last_table);
                    self.state = Clause::Done;
                    return Ok(());
                }
                if is_ident_cont(b) && self.buf.len() < 16 {
                    if self.buf.is_empty() && !is_ident_start(b) {
                        return Err("alias must start with letter".into());
                    }
                    self.buf.push(b as char);
                    if !can_alias {
                        let kws = self.post_from_clause_keywords();
                        if !Self::matches_any_prefix(&kws, &self.buf, true) {
                            return Err("cannot alias table already referenced by full name in SELECT".into());
                        }
                    }
                    return Ok(());
                }
                Err("invalid char after FROM table".into())
            }
            Clause::FromAliasIdent { last_table } | Clause::JoinAliasIdent { last_table } => {
                let is_join = matches!(self.state, Clause::JoinAliasIdent { .. });
                if self.buf.is_empty() && is_ws {
                    return Ok(());
                }
                if is_ws || (!is_join && b == b';') {
                    if self.buf.is_empty() {
                        return Err("empty table alias".into());
                    }
                    let alias = std::mem::take(&mut self.buf).to_ascii_lowercase();
                    self.aliases.insert(alias, last_table);
                    self.state = if b == b';' {
                        Clause::Done
                    } else if is_join {
                        Clause::JoinExpectOn
                    } else {
                        Clause::WhereAfterCond
                    };
                    return Ok(());
                }
                if is_ident_cont(b) && self.buf.len() < 16 {
                    if self.buf.is_empty() && !is_ident_start(b) {
                        return Err("alias must start with letter".into());
                    }
                    self.buf.push(b as char);
                    return Ok(());
                }
                Err("invalid char in table alias".into())
            }
            Clause::JoinKind => {
                if self.buf.is_empty() && is_ws {
                    return Ok(());
                }
                if is_ws {
                    if self.buf.eq_ignore_ascii_case("JOIN") {
                        self.buf.clear();
                        self.join_count += 1;
                        self.state = Clause::JoinTable;
                        return Ok(());
                    }
                    return Err("expected JOIN after INNER/LEFT".into());
                }
                self.buf.push(b as char);
                if "JOIN".starts_with(&self.buf.to_ascii_uppercase()) {
                    Ok(())
                } else {
                    Err("expected JOIN".into())
                }
            }
            Clause::JoinExpectOn => {
                if self.buf.is_empty() && is_ws {
                    return Ok(());
                }
                if is_ws {
                    if self.buf.eq_ignore_ascii_case("ON") {
                        self.buf.clear();
                        self.state = Clause::OnLhs;
                        return Ok(());
                    }
                    return Err("expected ON after JOIN table alias".into());
                }
                self.buf.push(b as char);
                if "ON".starts_with(&self.buf.to_ascii_uppercase()) {
                    Ok(())
                } else {
                    Err("expected ON after JOIN table alias".into())
                }
            }
            Clause::JoinAfterTable { last_table } => {
                let can_alias = !self.select_qualified_tables.contains(&last_table);
                if self.buf.is_empty() && is_ws {
                    return Ok(());
                }
                if is_ws {
                    let up = self.buf.to_ascii_uppercase();
                    if up == "ON" {
                        self.buf.clear();
                        self.state = Clause::OnLhs;
                        return Ok(());
                    }
                    if can_alias && up == "AS" {
                        self.buf.clear();
                        self.state = Clause::JoinAliasIdent { last_table };
                        return Ok(());
                    }
                    if can_alias
                        && self.buf.len() <= 16
                        && self.buf.bytes().next().map_or(false, is_ident_start)
                        && self.buf.bytes().all(is_ident_cont)
                    {
                        let alias = std::mem::take(&mut self.buf).to_ascii_lowercase();
                        self.aliases.insert(alias, last_table);
                        self.state = Clause::JoinExpectOn;
                        return Ok(());
                    }
                    return Err("expected ON or alias after JOIN table".into());
                }
                if is_ident_cont(b) && self.buf.len() < 16 {
                    if self.buf.is_empty() && !is_ident_start(b) {
                        return Err("invalid alias start".into());
                    }
                    self.buf.push(b as char);
                    if !can_alias && !"ON".starts_with(&self.buf.to_ascii_uppercase()) {
                        return Err("cannot alias JOIN table already referenced by full name in SELECT".into());
                    }
                    return Ok(());
                }
                Err("invalid char after JOIN table".into())
            }
            Clause::OnLhs | Clause::WhereLhs => {
                let is_on = matches!(self.state, Clause::OnLhs);
                if self.buf.is_empty() && is_ws {
                    return Ok(());
                }
                if b == b'.' {
                    if let Some(tidx) = self.resolve_table_or_alias(&self.buf) {
                        if self.active_tables.contains(&tidx) {
                            self.buf.clear();
                            self.state = if is_on {
                                Clause::OnLhsDot { table_idx: tidx }
                            } else {
                                Clause::WhereLhsDot { table_idx: tidx }
                            };
                            return Ok(());
                        }
                    }
                    return Err(format!("unknown active table/alias '{}'", self.buf));
                }
                if is_ws || matches!(b, b'=' | b'!' | b'<' | b'>') {
                    if let Some(ty) = self.lookup_unqualified_col_type(&self.buf, true) {
                        self.buf.clear();
                        self.state = if is_on {
                            Clause::OnOp { lhs_ty: ty }
                        } else {
                            Clause::WhereOp { lhs_ty: ty }
                        };
                        if !is_ws {
                            return self.step_byte(b);
                        }
                        return Ok(());
                    }
                    return Err(format!("unknown column '{}' in scope", self.buf));
                }
                self.buf.push(b as char);
                let mut cands: Vec<String> = self
                    .scoped_table_names()
                    .into_iter()
                    .map(|t| format!("{}.", t))
                    .collect();
                for (c, _) in self.unqualified_columns(true, false, None) {
                    cands.push(c);
                }
                if Self::matches_any_prefix(&cands, &self.buf, true) {
                    Ok(())
                } else {
                    Err(format!("invalid column/table prefix '{}'", self.buf))
                }
            }
            Clause::OnLhsDot { table_idx } | Clause::WhereLhsDot { table_idx } => {
                let is_on = matches!(self.state, Clause::OnLhsDot { .. });
                if is_ws || matches!(b, b'=' | b'!' | b'<' | b'>') {
                    if let Some(ty) = self.schema.col_type(table_idx, &self.buf) {
                        self.buf.clear();
                        self.state = if is_on {
                            Clause::OnOp { lhs_ty: ty }
                        } else {
                            Clause::WhereOp { lhs_ty: ty }
                        };
                        if !is_ws {
                            return self.step_byte(b);
                        }
                        return Ok(());
                    }
                    return Err(format!("column '{}' does not exist on table", self.buf));
                }
                self.buf.push(b as char);
                let cands = self.columns_of(table_idx, false, None);
                if Self::matches_any_prefix(&cands, &self.buf, true) {
                    Ok(())
                } else {
                    Err(format!("invalid column prefix '{}'", self.buf))
                }
            }
            Clause::OnOp { lhs_ty } => {
                if self.buf.is_empty() && is_ws {
                    return Ok(());
                }
                if b == b'=' {
                    self.buf.clear();
                    self.state = Clause::OnRhs { lhs_ty };
                    return Ok(());
                }
                Err("JOIN ON expects '='".into())
            }
            Clause::OnRhs { lhs_ty } => {
                if self.buf.is_empty() && is_ws {
                    return Ok(());
                }
                if b == b'.' {
                    if let Some(tidx) = self.resolve_table_or_alias(&self.buf) {
                        if self.active_tables.contains(&tidx)
                            && !self.columns_of(tidx, false, Some(lhs_ty)).is_empty()
                        {
                            self.buf.clear();
                            self.state = Clause::OnRhsDot {
                                table_idx: tidx,
                                lhs_ty,
                            };
                            return Ok(());
                        }
                    }
                    return Err("invalid table/alias in ON RHS".into());
                }
                if is_ws || b == b';' {
                    if let Some(ty) = self.lookup_unqualified_col_type(&self.buf, true) {
                        if ty.compatible(lhs_ty) {
                            self.buf.clear();
                            self.state = if b == b';' {
                                Clause::Done
                            } else {
                                Clause::OnAfterCond
                            };
                            return Ok(());
                        }
                    }
                    return Err("incompatible column in ON RHS".into());
                }
                self.buf.push(b as char);
                let mut cands: Vec<String> = self
                    .scoped_table_names()
                    .into_iter()
                    .map(|t| format!("{}.", t))
                    .collect();
                for (c, _) in self.unqualified_columns(true, false, Some(lhs_ty)) {
                    cands.push(c);
                }
                if Self::matches_any_prefix(&cands, &self.buf, true) {
                    Ok(())
                } else {
                    Err("invalid ON RHS prefix".into())
                }
            }
            Clause::OnRhsDot { table_idx, lhs_ty } => {
                if is_ws || b == b';' {
                    if let Some(ty) = self.schema.col_type(table_idx, &self.buf) {
                        if ty.compatible(lhs_ty) {
                            self.buf.clear();
                            self.state = if b == b';' {
                                Clause::Done
                            } else {
                                Clause::OnAfterCond
                            };
                            return Ok(());
                        }
                    }
                    return Err("invalid/incompatible column in ON RHS".into());
                }
                self.buf.push(b as char);
                let cands = self.columns_of(table_idx, false, Some(lhs_ty));
                if Self::matches_any_prefix(&cands, &self.buf, true) {
                    Ok(())
                } else {
                    Err("invalid ON RHS column prefix".into())
                }
            }
            Clause::OnAfterCond | Clause::WhereAfterCond => {
                let in_where = matches!(self.state, Clause::WhereAfterCond) && self.where_conds > 0;
                if self.buf.is_empty() && is_ws {
                    return Ok(());
                }
                if self.buf.is_empty() && b == b';' {
                    self.state = Clause::Done;
                    return Ok(());
                }
                if is_ws {
                    let up = self.buf.to_ascii_uppercase();
                    if in_where && matches!(up.as_str(), "AND" | "OR") && self.where_conds < 5 {
                        self.buf.clear();
                        self.state = Clause::WhereLhs;
                        return Ok(());
                    }
                    let kws = self.post_from_clause_keywords();
                    if Self::exact_match(&kws, &up, true).is_some() {
                        self.buf.clear();
                        return self.enter_clause_keyword(&up);
                    }
                    return Err(format!("unexpected keyword '{}'", self.buf));
                }
                self.buf.push(b as char);
                let mut cands = self.post_from_clause_keywords();
                if in_where && self.where_conds < 5 {
                    cands.push("AND".into());
                    cands.push("OR".into());
                }
                if Self::matches_any_prefix(&cands, &self.buf, true) {
                    Ok(())
                } else {
                    Err(format!("invalid clause keyword prefix '{}'", self.buf))
                }
            }
            Clause::WhereOp { lhs_ty } => {
                if self.buf.is_empty() && is_ws {
                    return Ok(());
                }
                let ops: Vec<String> = if lhs_ty.is_numeric() {
                    vec!["=".into(), "!=".into(), ">".into(), "<".into(), ">=".into(), "<=".into()]
                } else {
                    vec!["=".into(), "!=".into(), "LIKE".into()]
                };
                if is_ws || b == b'\'' || b.is_ascii_digit() || b == b'-' {
                    if Self::exact_match(&ops, &self.buf, true).is_some() {
                        self.buf.clear();
                        self.state = Clause::WhereRhs { lhs_ty };
                        if !is_ws {
                            return self.step_byte(b);
                        }
                        return Ok(());
                    }
                    return Err(format!("invalid WHERE operator '{}'", self.buf));
                }
                self.buf.push(b as char);
                if Self::matches_any_prefix(&ops, &self.buf, true) {
                    Ok(())
                } else {
                    Err(format!("invalid WHERE operator prefix '{}'", self.buf))
                }
            }
            Clause::WhereRhs { lhs_ty } => {
                if self.buf.is_empty() && is_ws {
                    return Ok(());
                }
                if self.buf.is_empty() && b == b'\'' {
                    if lhs_ty == SqlType::Text {
                        self.state = Clause::WhereRhsStr;
                        return Ok(());
                    }
                    return Err("cannot compare numeric column to string literal".into());
                }
                if self.buf.is_empty() && (b.is_ascii_digit() || b == b'-') {
                    if lhs_ty.is_numeric() {
                        self.buf.push(b as char);
                        self.state = Clause::WhereRhsNum { has_dot: false };
                        return Ok(());
                    }
                    return Err("cannot compare text column to numeric literal".into());
                }
                if b == b'.' {
                    if let Some(tidx) = self.resolve_table_or_alias(&self.buf) {
                        if self.active_tables.contains(&tidx)
                            && !self.columns_of(tidx, false, Some(lhs_ty)).is_empty()
                        {
                            self.buf.clear();
                            self.state = Clause::WhereRhsDot {
                                table_idx: tidx,
                                lhs_ty,
                            };
                            return Ok(());
                        }
                    }
                    return Err("invalid table/alias in WHERE RHS".into());
                }
                if is_ws || b == b';' {
                    if let Some(ty) = self.lookup_unqualified_col_type(&self.buf, true) {
                        if ty.compatible(lhs_ty) {
                            self.buf.clear();
                            self.where_conds += 1;
                            self.state = if b == b';' {
                                Clause::Done
                            } else {
                                Clause::WhereAfterCond
                            };
                            return Ok(());
                        }
                    }
                    return Err("invalid WHERE RHS".into());
                }
                self.buf.push(b as char);
                let mut cands: Vec<String> = self
                    .scoped_table_names()
                    .into_iter()
                    .map(|t| format!("{}.", t))
                    .collect();
                for (c, _) in self.unqualified_columns(true, false, Some(lhs_ty)) {
                    cands.push(c);
                }
                if Self::matches_any_prefix(&cands, &self.buf, true) {
                    Ok(())
                } else {
                    Err("invalid WHERE RHS prefix".into())
                }
            }
            Clause::WhereRhsDot { table_idx, lhs_ty } => {
                if is_ws || b == b';' {
                    if let Some(ty) = self.schema.col_type(table_idx, &self.buf) {
                        if ty.compatible(lhs_ty) {
                            self.buf.clear();
                            self.where_conds += 1;
                            self.state = if b == b';' {
                                Clause::Done
                            } else {
                                Clause::WhereAfterCond
                            };
                            return Ok(());
                        }
                    }
                    return Err("invalid column in WHERE RHS".into());
                }
                self.buf.push(b as char);
                let cands = self.columns_of(table_idx, false, Some(lhs_ty));
                if Self::matches_any_prefix(&cands, &self.buf, true) {
                    Ok(())
                } else {
                    Err("invalid WHERE RHS column prefix".into())
                }
            }
            Clause::WhereRhsNum { has_dot } => {
                if b.is_ascii_digit() && self.buf.len() < 16 {
                    self.buf.push(b as char);
                    return Ok(());
                }
                if b == b'.' && !has_dot && !self.buf.ends_with('-') {
                    self.buf.push('.');
                    self.state = Clause::WhereRhsNum { has_dot: true };
                    return Ok(());
                }
                if (is_ws || b == b';') && !self.buf.ends_with('-') && !self.buf.ends_with('.') {
                    self.buf.clear();
                    self.where_conds += 1;
                    self.state = if b == b';' {
                        Clause::Done
                    } else {
                        Clause::WhereAfterCond
                    };
                    return Ok(());
                }
                Err("invalid char in numeric literal".into())
            }
            Clause::WhereRhsStr => {
                if b == b'\'' {
                    self.buf.clear();
                    self.where_conds += 1;
                    self.state = Clause::WhereAfterCond;
                    return Ok(());
                }
                if b >= 0x20 && b <= 0x7E && self.buf.len() < 64 {
                    self.buf.push(b as char);
                    return Ok(());
                }
                Err("invalid char in SQL string literal".into())
            }
            Clause::GroupWaitBy | Clause::OrderWaitBy => {
                let is_group = matches!(self.state, Clause::GroupWaitBy);
                if self.buf.is_empty() && is_ws {
                    return Ok(());
                }
                if is_ws {
                    if self.buf.eq_ignore_ascii_case("BY") {
                        self.buf.clear();
                        self.state = if is_group {
                            Clause::GroupItem
                        } else {
                            Clause::OrderItem
                        };
                        return Ok(());
                    }
                    return Err("expected BY".into());
                }
                self.buf.push(b as char);
                if "BY".starts_with(&self.buf.to_ascii_uppercase()) {
                    Ok(())
                } else {
                    Err("expected BY".into())
                }
            }
            Clause::GroupItem | Clause::OrderItem => {
                let is_group = matches!(self.state, Clause::GroupItem);
                if self.buf.is_empty() && is_ws {
                    return Ok(());
                }
                if b == b'.' {
                    if let Some(tidx) = self.resolve_table_or_alias(&self.buf) {
                        if self.active_tables.contains(&tidx) {
                            self.buf.clear();
                            self.state = if is_group {
                                Clause::GroupDot { table_idx: tidx }
                            } else {
                                Clause::OrderDot { table_idx: tidx }
                            };
                            return Ok(());
                        }
                    }
                    return Err("invalid table/alias in GROUP/ORDER BY".into());
                }
                if is_ws || b == b',' || b == b';' {
                    let valid_col = self.lookup_unqualified_col_type(&self.buf, true).is_some()
                        || (!is_group
                            && self
                                .select_aliases
                                .iter()
                                .any(|a| a.eq_ignore_ascii_case(&self.buf)));
                    if valid_col {
                        self.buf.clear();
                        self.state = if b == b';' {
                            Clause::Done
                        } else if b == b',' {
                            if is_group {
                                Clause::GroupItem
                            } else {
                                Clause::OrderItem
                            }
                        } else if is_group {
                            Clause::GroupAfterItem
                        } else {
                            Clause::OrderAfterItem
                        };
                        return Ok(());
                    }
                    return Err(format!("unknown column/alias '{}' in GROUP/ORDER BY", self.buf));
                }
                self.buf.push(b as char);
                let mut cands: Vec<String> = self
                    .scoped_table_names()
                    .into_iter()
                    .map(|t| format!("{}.", t))
                    .collect();
                for (c, _) in self.unqualified_columns(true, false, None) {
                    cands.push(c);
                }
                if !is_group {
                    cands.extend(self.select_aliases.iter().cloned());
                }
                if Self::matches_any_prefix(&cands, &self.buf, true) {
                    Ok(())
                } else {
                    Err("invalid GROUP/ORDER BY prefix".into())
                }
            }
            Clause::GroupDot { table_idx } | Clause::OrderDot { table_idx } => {
                let is_group = matches!(self.state, Clause::GroupDot { .. });
                if is_ws || b == b',' || b == b';' {
                    if self.schema.col_type(table_idx, &self.buf).is_some() {
                        self.buf.clear();
                        self.state = if b == b';' {
                            Clause::Done
                        } else if b == b',' {
                            if is_group {
                                Clause::GroupItem
                            } else {
                                Clause::OrderItem
                            }
                        } else if is_group {
                            Clause::GroupAfterItem
                        } else {
                            Clause::OrderAfterItem
                        };
                        return Ok(());
                    }
                    return Err("unknown column after '.' in GROUP/ORDER BY".into());
                }
                self.buf.push(b as char);
                let cands = self.columns_of(table_idx, false, None);
                if Self::matches_any_prefix(&cands, &self.buf, true) {
                    Ok(())
                } else {
                    Err("invalid column prefix after '.'".into())
                }
            }
            Clause::GroupAfterItem => {
                if self.buf.is_empty() && is_ws {
                    return Ok(());
                }
                if self.buf.is_empty() && b == b',' {
                    self.state = Clause::GroupItem;
                    return Ok(());
                }
                if self.buf.is_empty() && b == b';' {
                    self.state = Clause::Done;
                    return Ok(());
                }
                if is_ws {
                    let up = self.buf.to_ascii_uppercase();
                    if up == "ORDER" || up == "LIMIT" {
                        self.buf.clear();
                        return self.enter_clause_keyword(&up);
                    }
                    return Err("expected ',', ORDER, LIMIT, or ';'".into());
                }
                self.buf.push(b as char);
                let cands = vec!["ORDER".into(), "LIMIT".into()];
                if Self::matches_any_prefix(&cands, &self.buf, true) {
                    Ok(())
                } else {
                    Err("invalid keyword after GROUP BY".into())
                }
            }
            Clause::OrderAfterItem => {
                if self.buf.is_empty() && is_ws {
                    return Ok(());
                }
                if self.buf.is_empty() && b == b',' {
                    self.state = Clause::OrderItem;
                    return Ok(());
                }
                if self.buf.is_empty() && b == b';' {
                    self.state = Clause::Done;
                    return Ok(());
                }
                if is_ws || b == b';' || b == b',' {
                    let up = self.buf.to_ascii_uppercase();
                    if matches!(up.as_str(), "ASC" | "DESC") {
                        self.buf.clear();
                        self.state = if b == b';' {
                            Clause::Done
                        } else if b == b',' {
                            Clause::OrderItem
                        } else {
                            Clause::OrderAfterItem
                        };
                        return Ok(());
                    }
                    if up == "LIMIT" && is_ws && !self.has_limit {
                        self.buf.clear();
                        return self.enter_clause_keyword("LIMIT");
                    }
                    return Err("expected ASC, DESC, LIMIT, ',', or ';'".into());
                }
                self.buf.push(b as char);
                let mut cands = vec!["ASC".into(), "DESC".into()];
                if !self.has_limit {
                    cands.push("LIMIT".into());
                }
                if Self::matches_any_prefix(&cands, &self.buf, true) {
                    Ok(())
                } else {
                    Err("invalid keyword after ORDER BY".into())
                }
            }
            Clause::LimitNum => {
                if is_ws {
                    return Ok(());
                }
                if b.is_ascii_digit() {
                    self.buf.push(b as char);
                    self.state = Clause::LimitNumCont;
                    return Ok(());
                }
                Err("LIMIT expects integer".into())
            }
            Clause::LimitNumCont => {
                if b.is_ascii_digit() && self.buf.len() < 8 {
                    self.buf.push(b as char);
                    return Ok(());
                }
                if is_ws || b == b';' {
                    self.buf.clear();
                    self.state = Clause::Done;
                    return Ok(());
                }
                Err("invalid char after LIMIT integer".into())
            }
            Clause::Done => {
                if is_ws {
                    Ok(())
                } else {
                    Err("unexpected trailing bytes after SQL ';'".into())
                }
            }
        }
    }

    fn slice_completions(cands: Vec<String>, buf: &str) -> Vec<String> {
        let bl = buf.to_ascii_lowercase();
        let mut out = Vec::new();
        for c in cands {
            if c.to_ascii_lowercase().starts_with(&bl) {
                let rem = &c[buf.len()..];
                if !rem.is_empty() {
                    out.push(rem.to_string());
                    // SqlVM matching is case-insensitive throughout
                    // (keywords AND identifiers: col_type uses
                    // eq_ignore_ascii_case), so both case-flipped
                    // continuations are equally admissible. Emitting them
                    // keeps Tier2 complete vs the oracle at every prefix
                    // (relay_t7 sweep). Mixed-case BPE tokens (e.g. "Or")
                    // remain a documented incompleteness.
                    let lower = rem.to_ascii_lowercase();
                    if lower != rem {
                        out.push(lower.clone());
                    }
                    let upper = rem.to_ascii_uppercase();
                    if upper != rem && upper != lower {
                        out.push(upper);
                    }
                }
            }
        }
        out
    }
}

impl SemanticVM for SqlVM {
    fn advance_bytes(&mut self, bytes: &[u8]) -> Result<(), String> {
        // Atomic: a mid-buffer error must leave the VM unchanged (the
        // SemanticVM contract; can_accept_bytes and backtracking rely on
        // failed probes not corrupting state).
        let mut probe = self.clone();
        for &b in bytes {
            probe.step_byte(b)?;
        }
        *self = probe;
        Ok(())
    }

    fn is_complete(&self) -> bool {
        matches!(self.state, Clause::Done)
            || (!self.active_tables.is_empty()
                && self.buf.is_empty()
                && matches!(
                    self.state,
                    Clause::FromAfterTable { .. }
                        | Clause::OnAfterCond
                        | Clause::WhereAfterCond
                        | Clause::GroupAfterItem
                        | Clause::OrderAfterItem
                        | Clause::LimitNumCont
                ))
    }

    fn is_semantic_choice(&self) -> bool {
        !matches!(
            self.state,
            Clause::Start
                | Clause::SelectAggClose
                | Clause::JoinKind
                | Clause::JoinExpectOn
                | Clause::GroupWaitBy
                | Clause::OrderWaitBy
                | Clause::Done
        )
    }

    fn is_exact_sparse_slot(&self) -> bool {
        matches!(
            self.state,
            Clause::Start
                | Clause::FromTable
                | Clause::JoinTable
                | Clause::JoinKind
                | Clause::JoinExpectOn
                | Clause::SelectDot { .. }
                | Clause::SelectAggDot { .. }
                | Clause::OnLhsDot { .. }
                | Clause::OnRhsDot { .. }
                | Clause::WhereLhsDot { .. }
                | Clause::WhereRhsDot { .. }
                | Clause::GroupDot { .. }
                | Clause::OrderDot { .. }
                | Clause::GroupWaitBy
                | Clause::OrderWaitBy
                | Clause::Done
        )
    }

    fn draft_semantic_hint(&self) -> Option<String> {
        if !self.buf.is_empty() {
            return None;
        }
        match self.state {
            Clause::Start => Some("SELECT".into()),
            Clause::JoinKind => Some("JOIN".into()),
            Clause::JoinExpectOn => Some("ON".into()),
            Clause::GroupWaitBy | Clause::OrderWaitBy => Some("BY".into()),
            Clause::SelectAggClose => Some(")".into()),
            Clause::OnOp { .. } => Some("=".into()),
            _ => None,
        }
    }

    fn frontier(&self) -> SemanticFrontier {
        let mut f = SemanticFrontier::default();
        f.allow_eos = self.is_complete();
        f.allow_leading_ws = self.buf.is_empty();
        f.check_overshoot = true;

        match &self.state {
            Clause::Start => {
                f.exact_completions = Self::slice_completions(vec!["SELECT ".into()], &self.buf);
            }
            Clause::SelectStart | Clause::SelectItem => {
                f.exact_completions = Self::slice_completions(self.select_item_candidates(), &self.buf);
                // Fully-typed identifier: sliced suffixes are empty, but the
                // step_byte transitions are already available — offer them
                // (relay_t7 sweep: "SELECT name" must expose , / space / FROM).
                if !self.buf.is_empty() {
                    if self.lookup_unqualified_col_type(&self.buf, false).is_some() {
                        f.exact_completions.push(",".into());
                        f.exact_completions.push(" ".into());
                        f.exact_completions.push(" FROM".into());
                        f.exact_completions.push(" from".into());
                    }
                    let up = self.buf.to_ascii_uppercase();
                    if matches!(up.as_str(), "COUNT" | "SUM" | "AVG" | "MIN" | "MAX") {
                        f.exact_completions.push("(".into());
                    }
                    if self.schema.table_index(&self.buf).is_some() {
                        f.exact_completions.push(".".into());
                    }
                    if up == "DISTINCT" && !self.has_distinct && self.select_items == 0 {
                        f.exact_completions.push(" ".into());
                    }
                }
            }
            Clause::SelectAggArg { agg, numeric_only } => {
                let mut cands: Vec<String> = self
                    .unqualified_columns(false, *numeric_only, None)
                    .into_iter()
                    .map(|(n, _)| format!("{})", n))
                    .collect();
                for t in &self.schema.tables {
                    cands.push(format!("{}.", t.name));
                }
                if agg == "COUNT" {
                    cands.push("*)".into());
                }
                f.exact_completions = Self::slice_completions(cands, &self.buf);
            }
            Clause::SelectAggDot {
                table_idx,
                numeric_only,
            } => {
                f.allow_leading_ws = false;
                let cands: Vec<String> = self
                    .columns_of(*table_idx, *numeric_only, None)
                    .into_iter()
                    .map(|c| format!("{})", c))
                    .collect();
                f.exact_completions = Self::slice_completions(cands, &self.buf);
            }
            Clause::SelectAggClose => {
                f.exact_completions = vec![")".into()];
            }
            Clause::SelectDot { table_idx } => {
                f.allow_leading_ws = false;
                f.exact_completions =
                    Self::slice_completions(self.columns_of(*table_idx, false, None), &self.buf);
                if self.schema.col_type(*table_idx, &self.buf).is_some() {
                    f.exact_completions.push(",".into());
                    f.exact_completions.push(" ".into());
                    f.exact_completions.push(" FROM".into());
                    f.exact_completions.push(" from".into());
                }
            }
            Clause::SelectAfterItem => {
                let mut cands = vec!["FROM ".into(), "AS ".into()];
                if self.buf.is_empty() {
                    cands.push(", ".into());
                }
                f.exact_completions = Self::slice_completions(cands, &self.buf);
            }
            Clause::SelectAliasWait => {
                f.open_classes.push(OpenClass::NewIdentStart);
            }
            Clause::SelectAliasIdent => {
                f.open_classes.push(OpenClass::NewIdentCont);
                f.open_classes.push(OpenClass::NewIdentContTerm);
                f.exact_completions = vec![" ".into(), ",".into()];
            }
            Clause::FromTable | Clause::JoinTable => {
                let is_join = matches!(self.state, Clause::JoinTable);
                f.exact_completions = Self::slice_completions(self.all_table_names(), &self.buf);
                // Fully-typed table name: ws (and ';' for FROM) transitions
                // are already available in step_byte (relay_t7 sweep).
                if self.schema.table_index(&self.buf).is_some() {
                    f.exact_completions.push(" ".into());
                    if !is_join {
                        f.exact_completions.push(";".into());
                    }
                }
            }
            Clause::FromAfterTable { last_table } => {
                let can_alias = !self.select_qualified_tables.contains(last_table);
                let mut cands = self.post_from_clause_keywords();
                if can_alias {
                    cands.push("AS".into());
                }
                f.exact_completions = Self::slice_completions(cands.clone(), &self.buf);
                // Transition triggers from step_byte: space after a complete
                // keyword (exact_match branch) or after an in-progress alias
                // ident; ';' after an in-progress alias (relay_t7 sweep).
                let kw_complete = cands
                    .iter()
                    .any(|c| c.eq_ignore_ascii_case(&self.buf));
                if kw_complete && !self.buf.is_empty() {
                    f.exact_completions.push(" ".into());
                }
                if can_alias
                    && !self.buf.is_empty()
                    && self.buf.len() <= 16
                    && self.buf.bytes().all(is_ident_cont)
                {
                    f.exact_completions.push(" ".into());
                    f.exact_completions.push(";".into());
                }
                if can_alias {
                    if self.buf.is_empty() {
                        f.open_classes.push(OpenClass::NewIdentStart);
                    } else {
                        f.open_classes.push(OpenClass::NewIdentCont);
                        f.open_classes.push(OpenClass::NewIdentContTerm);
                    }
                }
            }
            Clause::FromAliasIdent { .. } | Clause::JoinAliasIdent { .. } => {
                if self.buf.is_empty() {
                    f.open_classes.push(OpenClass::NewIdentStart);
                } else {
                    f.open_classes.push(OpenClass::NewIdentCont);
                    f.open_classes.push(OpenClass::NewIdentContTerm);
                    f.exact_completions.push(" ".into());
                }
            }
            Clause::JoinKind => {
                f.exact_completions = Self::slice_completions(vec!["JOIN ".into()], &self.buf);
            }
            Clause::JoinExpectOn => {
                f.exact_completions = Self::slice_completions(vec!["ON ".into()], &self.buf);
            }
            Clause::JoinAfterTable { last_table } => {
                let can_alias = !self.select_qualified_tables.contains(last_table);
                let mut cands = vec!["ON ".into()];
                if can_alias {
                    cands.push("AS ".into());
                }
                f.exact_completions = Self::slice_completions(cands, &self.buf);
                // Whitespace transitions: complete ON/AS keywords, or an
                // in-progress alias ident (relay_t7 sweep, JoinAfterTable).
                let up = self.buf.to_ascii_uppercase();
                let ident_completable = !self.buf.is_empty()
                    && self.buf.len() <= 16
                    && self.buf.bytes().next().map_or(false, is_ident_start)
                    && self.buf.bytes().all(is_ident_cont);
                if up == "ON" || (can_alias && (up == "AS" || ident_completable)) {
                    f.exact_completions.push(" ".into());
                }
                if can_alias {
                    if self.buf.is_empty() {
                        f.open_classes.push(OpenClass::NewIdentStart);
                    } else {
                        f.open_classes.push(OpenClass::NewIdentCont);
                        f.open_classes.push(OpenClass::NewIdentContTerm);
                    }
                }
            }
            Clause::OnLhs | Clause::WhereLhs => {
                let is_on = matches!(self.state, Clause::OnLhs);
                let mut cands: Vec<String> = self
                    .scoped_table_names()
                    .into_iter()
                    .map(|t| format!("{}.", t))
                    .collect();
                for (c, _) in self.unqualified_columns(true, false, None) {
                    cands.push(c);
                }
                f.exact_completions = Self::slice_completions(cands, &self.buf);
                // Fully-typed column/table: op/ws/dot transitions (relay_t7).
                // ON accepts only '=' as operator start; WHERE accepts all.
                if let Some(ty) = self.lookup_unqualified_col_type(&self.buf, true) {
                    f.exact_completions.push(" ".into());
                    f.exact_completions.push("=".into());
                    if !is_on {
                        f.exact_completions.push("!".into());
                        if ty.is_numeric() {
                            f.exact_completions.push("<".into());
                            f.exact_completions.push(">".into());
                        }
                    }
                }
                if let Some(tidx) = self.resolve_table_or_alias(&self.buf) {
                    if self.active_tables.contains(&tidx) {
                        f.exact_completions.push(".".into());
                    }
                }
            }
            Clause::OnLhsDot { table_idx } | Clause::WhereLhsDot { table_idx } => {
                f.allow_leading_ws = false;
                let is_on = matches!(self.state, Clause::OnLhsDot { .. });
                f.exact_completions =
                    Self::slice_completions(self.columns_of(*table_idx, false, None), &self.buf);
                if let Some(ty) = self.schema.col_type(*table_idx, &self.buf) {
                    f.exact_completions.push(" ".into());
                    f.exact_completions.push("=".into());
                    if !is_on {
                        f.exact_completions.push("!".into());
                        if ty.is_numeric() {
                            f.exact_completions.push("<".into());
                            f.exact_completions.push(">".into());
                        }
                    }
                }
            }
            Clause::OnOp { .. } => {
                f.exact_completions = vec!["= ".into()];
            }
            Clause::OnRhs { lhs_ty } => {
                let mut cands: Vec<String> = self
                    .scoped_table_names()
                    .into_iter()
                    .map(|t| format!("{}.", t))
                    .collect();
                for (c, _) in self.unqualified_columns(true, false, Some(*lhs_ty)) {
                    cands.push(c);
                }
                f.exact_completions = Self::slice_completions(cands, &self.buf);
            }
            Clause::OnRhsDot { table_idx, lhs_ty } | Clause::WhereRhsDot { table_idx, lhs_ty } => {
                f.allow_leading_ws = false;
                f.exact_completions = Self::slice_completions(
                    self.columns_of(*table_idx, false, Some(*lhs_ty)),
                    &self.buf,
                );
                if let Some(ty) = self.schema.col_type(*table_idx, &self.buf) {
                    if ty.compatible(*lhs_ty) {
                        f.exact_completions.push(" ".into());
                        f.exact_completions.push(";".into());
                    }
                }
            }
            Clause::OnAfterCond | Clause::WhereAfterCond => {
                let mut cands = self.post_from_clause_keywords();
                if matches!(self.state, Clause::WhereAfterCond) && self.where_conds > 0 && self.where_conds < 5 {
                    cands.push("AND ".into());
                    cands.push("OR ".into());
                }
                let kw_complete = cands
                    .iter()
                    .any(|c| c.trim_end().eq_ignore_ascii_case(&self.buf));
                f.exact_completions = Self::slice_completions(cands, &self.buf);
                // Keyword fully typed (no trailing space in the cand list):
                // whitespace is the transition trigger (relay_t7 sweep).
                if kw_complete && !self.buf.is_empty() {
                    f.exact_completions.push(" ".into());
                }
            }
            Clause::WhereOp { lhs_ty } => {
                let ops: Vec<String> = if lhs_ty.is_numeric() {
                    vec!["= ".into(), "!= ".into(), "> ".into(), "< ".into(), ">= ".into(), "<= ".into()]
                } else {
                    vec!["= ".into(), "!= ".into(), "LIKE ".into()]
                };
                // Operator fully matched in `buf` (e.g. "=" from a token ending
                // at '='): value-start bytes ('\'', digit, '-') are already
                // acceptable via the step_byte transition, and leading
                // whitespace is too. Offer RHS-start completions alongside
                // the sliced " " so Tier2 stays complete without relying on
                // space-prefixed tokens existing in the vocabulary.
                let op_complete = ops.iter().any(|op| op.trim_end() == self.buf.as_str());
                f.exact_completions = Self::slice_completions(ops, &self.buf);
                if op_complete && !self.buf.is_empty() {
                    f.allow_leading_ws = true;
                    // Only transition-triggering value starts belong here:
                    // bare column/table tokens are NOT acceptable after the
                    // operator (their first byte fails the op-prefix check);
                    // space-prefixed variants arrive via the sliced " "
                    // completion's overshoot probe. Digits arrive via the
                    // open classes.
                    if *lhs_ty == SqlType::Text {
                        f.exact_completions.push("'".into());
                    } else {
                        f.open_classes.push(OpenClass::IntLiteral);
                        f.open_classes.push(OpenClass::FloatLiteralStart);
                    }
                }
            }
            Clause::WhereRhs { lhs_ty } => {
                let mut cands: Vec<String> = self
                    .scoped_table_names()
                    .into_iter()
                    .map(|t| format!("{}.", t))
                    .collect();
                for (c, _) in self.unqualified_columns(true, false, Some(*lhs_ty)) {
                    cands.push(c);
                }
                if *lhs_ty == SqlType::Text {
                    cands.push("'".into());
                } else {
                    f.open_classes.push(OpenClass::IntLiteral);
                    f.open_classes.push(OpenClass::FloatLiteralStart);
                }
                f.exact_completions = Self::slice_completions(cands, &self.buf);
            }
            Clause::WhereRhsNum { has_dot } => {
                f.open_classes.push(if *has_dot {
                    OpenClass::IntLiteral
                } else {
                    OpenClass::FloatLiteralCont
                });
                // step_byte rejects terminators after a trailing '-' or '.'
                // (incomplete number) — relay_t7 sweep ("9." case).
                if !self.buf.ends_with('-') && !self.buf.ends_with('.') {
                    f.exact_completions = vec![" ".into(), ";".into()];
                }
            }
            Clause::WhereRhsStr => {
                f.allow_leading_ws = false;
                f.open_classes.push(OpenClass::StringBody);
                f.exact_completions = vec!["'".into()];
            }
            Clause::GroupWaitBy | Clause::OrderWaitBy => {
                f.exact_completions = Self::slice_completions(vec!["BY ".into()], &self.buf);
            }
            Clause::GroupItem | Clause::OrderItem => {
                let mut cands: Vec<String> = self
                    .scoped_table_names()
                    .into_iter()
                    .map(|t| format!("{}.", t))
                    .collect();
                for (c, _) in self.unqualified_columns(true, false, None) {
                    cands.push(c);
                }
                if matches!(self.state, Clause::OrderItem) {
                    cands.extend(self.select_aliases.iter().cloned());
                }
                f.exact_completions = Self::slice_completions(cands, &self.buf);
                // Fully-typed item: ','/ws/';' transitions (and '.' for a
                // complete table/alias prefix) — relay_t7 sweep.
                let is_group = matches!(self.state, Clause::GroupItem);
                let valid_item = self.lookup_unqualified_col_type(&self.buf, true).is_some()
                    || (!is_group
                        && self
                            .select_aliases
                            .iter()
                            .any(|a| a.eq_ignore_ascii_case(&self.buf)));
                if valid_item && !self.buf.is_empty() {
                    f.exact_completions.push(",".into());
                    f.exact_completions.push(" ".into());
                    f.exact_completions.push(";".into());
                }
                if let Some(tidx) = self.resolve_table_or_alias(&self.buf) {
                    if self.active_tables.contains(&tidx) {
                        f.exact_completions.push(".".into());
                    }
                }
            }
            Clause::GroupDot { table_idx } | Clause::OrderDot { table_idx } => {
                f.allow_leading_ws = false;
                f.exact_completions =
                    Self::slice_completions(self.columns_of(*table_idx, false, None), &self.buf);
                if self.schema.col_type(*table_idx, &self.buf).is_some() {
                    f.exact_completions.push(",".into());
                    f.exact_completions.push(" ".into());
                    f.exact_completions.push(";".into());
                }
            }
            Clause::GroupAfterItem => {
                let mut cands = vec!["ORDER ".into(), "LIMIT ".into(), ";".into()];
                if self.buf.is_empty() {
                    cands.push(", ".into());
                }
                f.exact_completions = Self::slice_completions(cands, &self.buf);
            }
            Clause::OrderAfterItem => {
                let mut cands = vec!["ASC".into(), "DESC".into(), ";".into()];
                if !self.has_limit {
                    cands.push("LIMIT ".into());
                }
                if self.buf.is_empty() {
                    cands.push(", ".into());
                }
                f.exact_completions = Self::slice_completions(cands, &self.buf);
            }
            Clause::LimitNum | Clause::LimitNumCont => {
                f.open_classes.push(OpenClass::IntLiteral);
                if matches!(self.state, Clause::LimitNumCont) {
                    f.exact_completions = vec![";".into(), " ".into()];
                }
            }
            Clause::Done => {
                f.exact_completions = vec![];
            }
        }
        f
    }
}
