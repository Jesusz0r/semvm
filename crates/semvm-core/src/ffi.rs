//! Zero-dependency C-ABI (`libsemvm_core.dylib`) for direct MLX / Python / Metal interop.

use std::slice;
use std::sync::Arc;

use crate::search::{BacktrackReason, SearchConfig, SearchController, StepDecision};
use crate::sql_vm::{SqlSchema, SqlVM};
use crate::trie::TokenTrie;
use crate::typed_vm::{EnvSchema, TypeId, TypedPipeVM};
use crate::vm::{SemanticFrontier, SemanticVM};

#[derive(Clone)]
pub enum AnyVM {
    TypedPipe(TypedPipeVM),
    Sql(SqlVM),
}

impl SemanticVM for AnyVM {
    #[inline]
    fn advance_bytes(&mut self, bytes: &[u8]) -> Result<(), String> {
        match self {
            AnyVM::TypedPipe(v) => v.advance_bytes(bytes),
            AnyVM::Sql(v) => v.advance_bytes(bytes),
        }
    }
    #[inline]
    fn frontier(&self) -> SemanticFrontier {
        match self {
            AnyVM::TypedPipe(v) => v.frontier(),
            AnyVM::Sql(v) => v.frontier(),
        }
    }
    #[inline]
    fn is_complete(&self) -> bool {
        match self {
            AnyVM::TypedPipe(v) => v.is_complete(),
            AnyVM::Sql(v) => v.is_complete(),
        }
    }
    #[inline]
    fn is_semantic_choice(&self) -> bool {
        match self {
            AnyVM::TypedPipe(v) => v.is_semantic_choice(),
            AnyVM::Sql(v) => v.is_semantic_choice(),
        }
    }
    #[inline]
    fn is_exact_sparse_slot(&self) -> bool {
        match self {
            AnyVM::TypedPipe(v) => v.is_exact_sparse_slot(),
            AnyVM::Sql(v) => v.is_exact_sparse_slot(),
        }
    }
    #[inline]
    fn progress_score(&self) -> f32 {
        match self {
            AnyVM::TypedPipe(v) => v.progress_score(),
            AnyVM::Sql(v) => v.progress_score(),
        }
    }
    #[inline]
    fn draft_semantic_hint(&self) -> Option<String> {
        match self {
            AnyVM::TypedPipe(v) => v.draft_semantic_hint(),
            AnyVM::Sql(v) => v.draft_semantic_hint(),
        }
    }
}

pub struct SchemaHandle {
    pub schema: Arc<EnvSchema>,
}

pub struct SqlSchemaHandle {
    pub schema: Arc<SqlSchema>,
}

pub struct SessionHandle {
    pub controller: SearchController<AnyVM>,
    pub trie: *const TokenTrie,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CStepResult {
    /// 0 = Emit, 1 = BT_DeadEnd, 2 = BT_HighFriction, 3 = Finish, 4 = Failed,
    /// 5 = BT_ContractFailed, 6 = NeedTier2Logits
    pub action: u8,
    pub used_tier1: u8,
    pub _pad: u16,
    pub token_id: u32,
    pub rewind_to_step: u32,
    pub valid_tokens: u32,
    pub friction_r: f32,
    pub entropy_h: f32,
    pub base_logprob: f32,
}

/// Parse a simple line-based schema spec into an `EnvSchema`:
///
/// ```text
/// STRUCT Org id:Int name:Str plan:Str seats:Int
/// STRUCT User id:Int name:Str email:Str age:Int active:Bool org:Org
/// FN to_str Int -> Str
/// FN discount Float Float -> Float
/// VAR user User
/// GOAL Str
/// ```
pub fn parse_schema_spec(spec: &str) -> Result<Arc<EnvSchema>, String> {
    let mut builder = EnvSchema::builder();
    let mut pending_newtypes: Vec<(String, String)> = Vec::new();
    let mut pending_structs: Vec<(TypeId, Vec<(String, String)>)> = Vec::new();
    let mut pending_fns: Vec<(String, Vec<String>, String)> = Vec::new();
    let mut pending_vars: Vec<(String, String)> = Vec::new();
    let mut goal_name: Option<String> = None;

    // Pass 1: declare nominal newtypes and struct names so forward references resolve cleanly.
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

    fn resolve_ty(
        builder: &mut crate::typed_vm::EnvSchemaBuilder,
        name: &str,
    ) -> Result<TypeId, String> {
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

    // Register nominal unit types BEFORE resolving struct fields/functions/vars!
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

/// Build a `TokenTrie` from a flat byte blob + `vocab_size + 1` u32 offsets.
#[no_mangle]
pub unsafe extern "C" fn semvm_trie_create(
    vocab_size: u32,
    eos_token_id: u32,
    blob_ptr: *const u8,
    blob_len: usize,
    offsets_ptr: *const u32,
) -> *mut TokenTrie {
    if blob_ptr.is_null() || offsets_ptr.is_null() || vocab_size == 0 {
        return std::ptr::null_mut();
    }
    let vs = vocab_size as usize;
    let blob = slice::from_raw_parts(blob_ptr, blob_len);
    let offsets = slice::from_raw_parts(offsets_ptr, vs + 1);
    let mut pairs: Vec<(&[u8], u32)> = Vec::with_capacity(vs);
    for id in 0..vs {
        let s = offsets[id] as usize;
        let e = offsets[id + 1] as usize;
        if e <= blob.len() && s <= e {
            pairs.push((&blob[s..e], id as u32));
        }
    }
    let trie = TokenTrie::build(vs, eos_token_id, &pairs);
    Box::into_raw(Box::new(trie))
}

#[no_mangle]
pub unsafe extern "C" fn semvm_trie_free(ptr: *mut TokenTrie) {
    if !ptr.is_null() {
        drop(Box::from_raw(ptr));
    }
}

#[no_mangle]
pub unsafe extern "C" fn semvm_schema_create(
    spec_ptr: *const u8,
    spec_len: usize,
) -> *mut SchemaHandle {
    if spec_ptr.is_null() {
        return std::ptr::null_mut();
    }
    let bytes = slice::from_raw_parts(spec_ptr, spec_len);
    let Ok(spec) = std::str::from_utf8(bytes) else {
        return std::ptr::null_mut();
    };
    match parse_schema_spec(spec) {
        Ok(schema) => Box::into_raw(Box::new(SchemaHandle { schema })),
        Err(_) => std::ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn semvm_schema_free(ptr: *mut SchemaHandle) {
    if !ptr.is_null() {
        drop(Box::from_raw(ptr));
    }
}

#[no_mangle]
pub unsafe extern "C" fn semvm_session_create(
    schema_ptr: *const SchemaHandle,
    trie_ptr: *const TokenTrie,
    temperature: f32,
    entropy_threshold: f32,
    friction_step_threshold: f32,
    friction_budget: f32,
    max_backtracks: u32,
    max_steps: u32,
) -> *mut SessionHandle {
    if schema_ptr.is_null() || trie_ptr.is_null() {
        return std::ptr::null_mut();
    }
    let schema = (*schema_ptr).schema.clone();
    let trie = &*trie_ptr;
    let vm = AnyVM::TypedPipe(TypedPipeVM::new(schema));
    let mut cfg = SearchConfig::default();
    cfg.temperature = temperature;
    cfg.entropy_checkpoint_threshold = entropy_threshold;
    cfg.friction_step_threshold = friction_step_threshold;
    cfg.friction_budget_before_backtrack = friction_budget;
    cfg.max_backtracks = max_backtracks as usize;
    cfg.max_steps = max_steps as usize;
    let mut controller = SearchController::new(vm, trie.vocab_size(), cfg);
    // If friction_budget <= 0.0, start in greedy-first mode (Candidate 1 runs pure greedy
    // while still recording semantic checkpoints; friction escape activates on reject_candidate).
    if friction_budget <= 0.0 {
        controller.friction_backtrack_enabled = false;
        controller.config.friction_budget_before_backtrack = 3.5;
    }
    Box::into_raw(Box::new(SessionHandle {
        controller,
        trie: trie_ptr,
    }))
}

#[no_mangle]
pub unsafe extern "C" fn semvm_session_step(
    session_ptr: *mut SessionHandle,
    logits_ptr: *const f32,
    logits_len: usize,
    out_result: *mut CStepResult,
) -> i32 {
    if session_ptr.is_null() || logits_ptr.is_null() || out_result.is_null() {
        return -1;
    }
    let session = &mut *session_ptr;
    let trie = &*session.trie;
    let logits = slice::from_raw_parts(logits_ptr, logits_len);
    if logits.len() < trie.vocab_size() {
        return -2;
    }
    let decision = session
        .controller
        .step_logits(&logits[..trie.vocab_size()], trie);
    let res = match decision {
        StepDecision::Emit {
            token_id,
            base_logprob,
            friction_r,
            entropy_h,
            telemetry,
        } => CStepResult {
            action: 0,
            used_tier1: u8::from(telemetry.used_tier1_fastpath),
            _pad: 0,
            token_id,
            rewind_to_step: 0,
            valid_tokens: telemetry.valid_token_count as u32,
            friction_r,
            entropy_h,
            base_logprob,
        },
        StepDecision::Backtrack {
            rewind_to_step,
            next_token_id,
            reason,
            friction_r,
        } => CStepResult {
            action: match reason {
                BacktrackReason::DeadEnd => 1,
                BacktrackReason::HighSemanticFriction => 2,
                BacktrackReason::ContractFailed => 5,
            },
            used_tier1: 0,
            _pad: 0,
            token_id: next_token_id,
            rewind_to_step: rewind_to_step as u32,
            valid_tokens: 0,
            friction_r,
            entropy_h: 0.0,
            base_logprob: 0.0,
        },
        StepDecision::Finish {
            eos_token_id,
            total_base_logprob,
            avg_friction,
            ..
        } => CStepResult {
            action: 3,
            used_tier1: 0,
            _pad: 0,
            token_id: eos_token_id,
            rewind_to_step: 0,
            valid_tokens: 0,
            friction_r: avg_friction,
            entropy_h: 0.0,
            base_logprob: total_base_logprob,
        },
        StepDecision::Failed { .. } => CStepResult {
            action: 4,
            ..Default::default()
        },
    };
    *out_result = res;
    0
}

fn decision_to_c(decision: StepDecision) -> CStepResult {
    match decision {
        StepDecision::Emit {
            token_id,
            base_logprob,
            friction_r,
            entropy_h,
            telemetry,
        } => CStepResult {
            action: 0,
            used_tier1: u8::from(telemetry.used_tier1_fastpath),
            _pad: 0,
            token_id,
            rewind_to_step: 0,
            valid_tokens: telemetry.valid_token_count as u32,
            friction_r,
            entropy_h,
            base_logprob,
        },
        StepDecision::Backtrack {
            rewind_to_step,
            next_token_id,
            reason,
            friction_r,
        } => CStepResult {
            action: match reason {
                BacktrackReason::DeadEnd => 1,
                BacktrackReason::HighSemanticFriction => 2,
                BacktrackReason::ContractFailed => 5,
            },
            used_tier1: 0,
            _pad: 0,
            token_id: next_token_id,
            rewind_to_step: rewind_to_step as u32,
            valid_tokens: 0,
            friction_r,
            entropy_h: 0.0,
            base_logprob: 0.0,
        },
        StepDecision::Finish {
            eos_token_id,
            total_base_logprob,
            avg_friction,
            ..
        } => CStepResult {
            action: 3,
            used_tier1: 0,
            _pad: 0,
            token_id: eos_token_id,
            rewind_to_step: 0,
            valid_tokens: 0,
            friction_r: avg_friction,
            entropy_h: 0.0,
            base_logprob: total_base_logprob,
        },
        StepDecision::Failed { .. } => CStepResult {
            action: 4,
            ..Default::default()
        },
    }
}

/// Zero-Copy GPU Top-K Fast-Path: accepts only top-K `(ids, scaled_logits)` + `log_z` (516 B vs 606 KB!).
/// Sets `out_result.action = 6` (with `valid_tokens = M`) if Tier-2 masked logits are needed.
#[no_mangle]
pub unsafe extern "C" fn semvm_session_step_topk(
    session_ptr: *mut SessionHandle,
    top_ids_ptr: *const u32,
    top_logits_ptr: *const f32,
    k: usize,
    log_z: f64,
    out_result: *mut CStepResult,
) -> i32 {
    if session_ptr.is_null() || top_ids_ptr.is_null() || top_logits_ptr.is_null() || out_result.is_null() {
        return -1;
    }
    let session = &mut *session_ptr;
    let trie = &*session.trie;
    let ids = slice::from_raw_parts(top_ids_ptr, k);
    let vals = slice::from_raw_parts(top_logits_ptr, k);
    if let Some(dec) = session.controller.step_topk_gpu(ids, vals, log_z, trie) {
        *out_result = decision_to_c(dec);
    } else {
        *out_result = CStepResult {
            action: 6,
            valid_tokens: session.controller.current_allowed_ids().len() as u32,
            ..Default::default()
        };
    }
    0
}

/// Copy the Tier-2 allowed token IDs into `out_ids_ptr` (up to `cap`). Returns exact count copied.
#[no_mangle]
pub unsafe extern "C" fn semvm_session_get_allowed_ids(
    session_ptr: *const SessionHandle,
    out_ids_ptr: *mut u32,
    cap: usize,
) -> usize {
    if session_ptr.is_null() || out_ids_ptr.is_null() {
        return 0;
    }
    let allowed = (*session_ptr).controller.current_allowed_ids();
    let n = allowed.len().min(cap);
    std::ptr::copy_nonoverlapping(allowed.as_ptr(), out_ids_ptr, n);
    n
}

/// Complete a Tier-2 step with ONLY the scaled logits for `allowed_ids`.
#[no_mangle]
pub unsafe extern "C" fn semvm_session_step_masked(
    session_ptr: *mut SessionHandle,
    masked_logits_ptr: *const f32,
    len: usize,
    log_z: f64,
    out_result: *mut CStepResult,
) -> i32 {
    if session_ptr.is_null() || out_result.is_null() {
        return -1;
    }
    let session = &mut *session_ptr;
    let trie = &*session.trie;
    let vals = if len == 0 || masked_logits_ptr.is_null() {
        &[][..]
    } else {
        slice::from_raw_parts(masked_logits_ptr, len)
    };
    let dec = session.controller.step_with_masked_logits(vals, log_z, trie);
    *out_result = decision_to_c(dec);
    0
}

/// Precompute the exact semantic mask BEFORE running `lm_head` (~3 us).
/// Returns `|allowed_ids|`; caller skips dense 122 MB `lm_head` if `<= max_sparse`.
#[no_mangle]
pub unsafe extern "C" fn semvm_session_prepare_sparse_mask(
    session_ptr: *mut SessionHandle,
) -> usize {
    if session_ptr.is_null() {
        return 0;
    }
    let session = &mut *session_ptr;
    let trie = &*session.trie;
    session.controller.prepare_sparse_mask(trie)
}

/// Complete a step using ONLY the raw logits from Metal `sparse_lm_head_q4` on `allowed_ids`.
#[no_mangle]
pub unsafe extern "C" fn semvm_session_step_sparse_head(
    session_ptr: *mut SessionHandle,
    raw_logits_ptr: *const f32,
    len: usize,
    out_result: *mut CStepResult,
) -> i32 {
    if session_ptr.is_null() || out_result.is_null() {
        return -1;
    }
    let session = &mut *session_ptr;
    let trie = &*session.trie;
    let vals = if len == 0 || raw_logits_ptr.is_null() {
        &[][..]
    } else {
        slice::from_raw_parts(raw_logits_ptr, len)
    };
    let dec = session.controller.step_sparse_head(vals, trie);
    *out_result = decision_to_c(dec);
    0
}

/// Zero-Draft-Model Semantic Speculative Drafter: writes up to `max_tokens` valid draft token IDs
/// into `out_ids_ptr` (~15 us) for ONE parallel verification pass on GPU!
#[no_mangle]
pub unsafe extern "C" fn semvm_session_draft_burst(
    session_ptr: *const SessionHandle,
    out_ids_ptr: *mut u32,
    max_tokens: usize,
) -> usize {
    if session_ptr.is_null() || out_ids_ptr.is_null() || max_tokens == 0 {
        return 0;
    }
    let session = &*session_ptr;
    let trie = &*session.trie;
    let draft = session.controller.draft_semantic_burst(trie, max_tokens);
    let n = draft.len().min(max_tokens);
    std::ptr::copy_nonoverlapping(draft.as_ptr(), out_ids_ptr, n);
    n
}

/// Execution-Guided Tree Search hook: reject a completed candidate that failed the
/// runtime contract/example and rewind best-first to the next unexplored checkpoint.
#[no_mangle]
pub unsafe extern "C" fn semvm_session_reject_candidate(
    session_ptr: *mut SessionHandle,
    out_result: *mut CStepResult,
) -> i32 {
    if session_ptr.is_null() || out_result.is_null() {
        return -1;
    }
    let session = &mut *session_ptr;
    let trie = &*session.trie;
    let decision = session.controller.reject_candidate(trie);
    let res = match decision {
        StepDecision::Backtrack {
            rewind_to_step,
            next_token_id,
            reason,
            friction_r,
        } => CStepResult {
            action: match reason {
                BacktrackReason::DeadEnd => 1,
                BacktrackReason::HighSemanticFriction => 2,
                BacktrackReason::ContractFailed => 5,
            },
            used_tier1: 0,
            _pad: 0,
            token_id: next_token_id,
            rewind_to_step: rewind_to_step as u32,
            valid_tokens: 0,
            friction_r,
            entropy_h: 0.0,
            base_logprob: 0.0,
        },
        _ => CStepResult {
            action: 4,
            ..Default::default()
        },
    };
    *out_result = res;
    0
}

#[no_mangle]
pub unsafe extern "C" fn semvm_session_free(ptr: *mut SessionHandle) {
    if !ptr.is_null() {
        drop(Box::from_raw(ptr));
    }
}

/// Static semantic verification of any candidate program string against `schema_ptr`.
/// Returns `1` if complete and 100% type/scope-sound, `0` otherwise, `<0` on invalid args.
#[no_mangle]
pub unsafe extern "C" fn semvm_verify_static(
    schema_ptr: *const SchemaHandle,
    code_ptr: *const u8,
    code_len: usize,
) -> i32 {
    if schema_ptr.is_null() || code_ptr.is_null() {
        return -1;
    }
    let schema = (*schema_ptr).schema.clone();
    let bytes = slice::from_raw_parts(code_ptr, code_len);
    let mut vm = TypedPipeVM::new(schema);
    if vm.advance_bytes(bytes).is_ok() && vm.is_complete() {
        1
    } else {
        0
    }
}

// ---------------------------------------------------------------------------
// Production SQL Domain (`SqlVM`) C-ABI
// ---------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "C" fn semvm_sql_schema_create(
    spec_ptr: *const u8,
    spec_len: usize,
) -> *mut SqlSchemaHandle {
    if spec_ptr.is_null() {
        return std::ptr::null_mut();
    }
    let Ok(spec) = std::str::from_utf8(slice::from_raw_parts(spec_ptr, spec_len)) else {
        return std::ptr::null_mut();
    };
    match SqlSchema::parse(spec) {
        Ok(schema) => Box::into_raw(Box::new(SqlSchemaHandle { schema })),
        Err(_) => std::ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn semvm_sql_schema_free(ptr: *mut SqlSchemaHandle) {
    if !ptr.is_null() {
        drop(Box::from_raw(ptr));
    }
}

#[no_mangle]
pub unsafe extern "C" fn semvm_sql_session_create(
    schema_ptr: *const SqlSchemaHandle,
    trie_ptr: *const TokenTrie,
    temperature: f32,
    entropy_threshold: f32,
    friction_step_threshold: f32,
    friction_budget: f32,
    max_backtracks: u32,
    max_steps: u32,
) -> *mut SessionHandle {
    if schema_ptr.is_null() || trie_ptr.is_null() {
        return std::ptr::null_mut();
    }
    let schema = (*schema_ptr).schema.clone();
    let trie = &*trie_ptr;
    let vm = AnyVM::Sql(SqlVM::new(schema));
    let mut cfg = SearchConfig::default();
    cfg.temperature = temperature;
    cfg.entropy_checkpoint_threshold = entropy_threshold;
    cfg.friction_step_threshold = friction_step_threshold;
    cfg.friction_budget_before_backtrack = friction_budget;
    cfg.max_backtracks = max_backtracks as usize;
    cfg.max_steps = max_steps as usize;
    let mut controller = SearchController::new(vm, trie.vocab_size(), cfg);
    if friction_budget <= 0.0 {
        controller.friction_backtrack_enabled = false;
        controller.config.friction_budget_before_backtrack = 3.5;
    }
    Box::into_raw(Box::new(SessionHandle {
        controller,
        trie: trie_ptr,
    }))
}

#[no_mangle]
pub unsafe extern "C" fn semvm_sql_verify_static(
    schema_ptr: *const SqlSchemaHandle,
    code_ptr: *const u8,
    code_len: usize,
) -> i32 {
    if schema_ptr.is_null() || code_ptr.is_null() {
        return -1;
    }
    let schema = (*schema_ptr).schema.clone();
    let bytes = slice::from_raw_parts(code_ptr, code_len);
    let mut vm = SqlVM::new(schema);
    if vm.advance_bytes(bytes).is_ok() && vm.is_complete() {
        1
    } else {
        0
    }
}

