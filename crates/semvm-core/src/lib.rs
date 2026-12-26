pub mod arena;
pub mod certify;
pub mod effects;
pub mod gdn;
pub mod kvpages;
pub mod eval;
pub mod search;
pub mod slab;
pub mod sql_vm;
pub mod tool_vm;
pub mod trie;
pub mod typed_vm;
pub mod vm;

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use crate::eval::{eval_program, EvalEnv, Value};
    use crate::search::{BacktrackReason, SearchConfig, SearchController, StepDecision};
    use crate::trie::{TokenMask, TokenTrie};
    use crate::typed_vm::{parse_schema_spec, TypedPipeVM};
    use crate::vm::{MaskConfig, MaskEngine, SemanticVM};

    fn sample_schema_spec() -> &'static str {
        r#"
        STRUCT Org id:Int name:Str plan:Str seats:Int
        STRUCT User id:Int name:Str email:Str age:Int active:Bool org:Org
        STRUCT Order id:Int total:Float paid:Bool
        FN to_str Int -> Str
        FN concat Str Str -> Str
        FN apply_discount Float Float -> Float
        VAR user User
        VAR order Order
        GOAL Str
        "#
    }

    #[test]
    fn type_reachability_prunes_dead_fields_and_variables() {
        let schema = parse_schema_spec(sample_schema_spec()).unwrap();
        let mut vm = TypedPipeVM::new(schema);

        // Start `return ` expecting Str.
        vm.advance_bytes(b"return ").unwrap();

        // `order` (Order { id: Int, total: Float, paid: Bool }) CANNOT reach Str -> MUST be rejected!
        assert!(!vm.can_accept_bytes(b"order"));
        // `apply_discount` returns Float -> cannot reach Str -> MUST be rejected!
        assert!(!vm.can_accept_bytes(b"apply_discount"));

        // `user` CAN reach Str (via name, email, org.name, org.plan) -> MUST be accepted!
        vm.advance_bytes(b"user").unwrap();
        // `user` has type User != Str -> semicolon MUST be rejected!
        assert!(!vm.can_accept_bytes(b";"));
        // `.` MUST be accepted.
        vm.advance_bytes(b".").unwrap();

        // Fields of User that cannot reach Str (`id`, `age`, `active`) MUST be pruned!
        assert!(!vm.can_accept_bytes(b"id"));
        assert!(!vm.can_accept_bytes(b"age"));
        assert!(!vm.can_accept_bytes(b"active"));
        // Fields that reach Str (`name`, `email`, `org`) MUST be accepted!
        assert!(vm.can_accept_bytes(b"name;"));
        assert!(vm.can_accept_bytes(b"email;"));

        // Multi-hop: `user.org.` -> only `name` and `plan` reach Str (`id`, `seats` pruned!).
        vm.advance_bytes(b"org.").unwrap();
        assert!(!vm.can_accept_bytes(b"id"));
        assert!(!vm.can_accept_bytes(b"seats"));
        vm.advance_bytes(b"plan;").unwrap();
        assert!(vm.is_complete());
    }

    #[test]
    fn complex_let_conditionals_and_deterministic_eval() {
        let schema = parse_schema_spec(sample_schema_spec()).unwrap();
        let mut vm = TypedPipeVM::new(schema);

        let prog = r#"let is_adult: Bool = user.age >= 18 && user.active;
let tag: Str = if is_adult { user.org.plan } else { "guest" };
return concat(user.name, ":" + tag);"#;

        // Feed byte-by-byte AND chunked like BPE tokens to verify incremental soundness.
        for chunk in prog.as_bytes().chunks(3) {
            vm.advance_bytes(chunk)
                .unwrap_or_else(|e| panic!("failed on chunk {:?}: {}", std::str::from_utf8(chunk), e));
        }
        assert!(vm.is_complete());

        // Now execute deterministically and verify functional output!
        let mut env = EvalEnv::new();
        let mut org_map = HashMap::new();
        org_map.insert("id".into(), Value::Int(10));
        org_map.insert("name".into(), Value::Str("Acme".into()));
        org_map.insert("plan".into(), Value::Str("pro".into()));
        org_map.insert("seats".into(), Value::Int(25));

        let mut user_map = HashMap::new();
        user_map.insert("id".into(), Value::Int(1));
        user_map.insert("name".into(), Value::Str("Ada".into()));
        user_map.insert("email".into(), Value::Str("ada@acme.io".into()));
        user_map.insert("age".into(), Value::Int(29));
        user_map.insert("active".into(), Value::Bool(true));
        user_map.insert("org".into(), Value::Struct("Org".into(), org_map));

        env.set_var("user", Value::Struct("User".into(), user_map));
        env.add_fn("concat", |args| match (&args[0], &args[1]) {
            (Value::Str(a), Value::Str(b)) => Ok(Value::Str(format!("{}{}", a, b))),
            _ => Err("concat expects (Str, Str)".into()),
        });

        let out = eval_program(prog, &mut env).unwrap();
        assert_eq!(out, Value::Str("Ada:pro".into()));
    }

    #[test]
    fn token_trie_projects_bpe_subwords_and_overshoot_tokens() {
        let vocab: Vec<&[u8]> = vec![
            b"<eos>",   // 0
            b"return",  // 1
            b" ",       // 2
            b"user",    // 3
            b" user",   // 4
            b"user.",   // 5 (BPE overshoot!)
            b"order",   // 6 (ill-typed for Str!)
            b"or",      // 7 (prefix of `org` after `.`, invalid at root for Str)
            b"g.",      // 8 (completes `org` and overshoots into `.`)
            b"name",    // 9
            b"name;",   // 10 (completes field and overshoots into `;`)
            b"age",     // 11 (ill-typed field for Str!)
            b"age;",    // 12 (ill-typed overshoot!)
            b";",       // 13
            b".",       // 14
        ];
        let pairs: Vec<(&[u8], u32)> = vocab
            .iter()
            .enumerate()
            .map(|(i, &b)| (b, i as u32))
            .collect();
        let trie = TokenTrie::build(vocab.len(), 0, &pairs);

        let schema = parse_schema_spec(sample_schema_spec()).unwrap();
        let mut vm = TypedPipeVM::new(schema);
        vm.advance_bytes(b"return ").unwrap();

        let engine = MaskEngine::new(MaskConfig::default());
        let mut mask = TokenMask::new(vocab.len());
        engine.compute_tier2_mask(&vm, &trie, &mut mask);

        // `user`, ` user`, and `user.` MUST be allowed; `order`, `or`, `age` MUST be masked!
        assert!(mask.contains(3), "expected 'user'");
        assert!(mask.contains(4), "expected ' user'");
        assert!(mask.contains(5), "expected overshoot 'user.'");
        assert!(!mask.contains(6), "'order' must be masked for Str goal");
        assert!(!mask.contains(7), "'or' must be masked at expr start for Str goal");

        // Advance with overshoot token `user.` and check field projection!
        vm.advance_bytes(trie.token_bytes(5)).unwrap();
        engine.compute_tier2_mask(&vm, &trie, &mut mask);
        assert!(mask.contains(7), "'or' is a valid prefix of field 'org'");
        assert!(mask.contains(9), "'name' is valid");
        assert!(mask.contains(10), "'name;' overshoot is valid");
        assert!(!mask.contains(11), "'age' must be masked for Str goal");
        assert!(!mask.contains(12), "'age;' must be masked for Str goal");
    }

    #[test]
    fn relay_t0_tier2_mask_instrumentation_counts_without_changing_decisions() {
        // T0 (RELAY §8): per-operator instrumentation must count Tier-2 mask
        // evaluations (len histogram + exact-slot hits) without altering decisions.
        let vocab: Vec<&[u8]> = vec![
            b"<eos>",   // 0
            b"return ", // 1
            b"user.",   // 2
            b"org.",    // 3
            b"name;",   // 4
            b"seats;",  // 5
            b"plan;",   // 6
        ];
        let pairs: Vec<(&[u8], u32)> = vocab
            .iter()
            .enumerate()
            .map(|(i, &b)| (b, i as u32))
            .collect();
        let trie = TokenTrie::build(vocab.len(), 0, &pairs);
        let schema = parse_schema_spec(sample_schema_spec()).unwrap();

        // Uniform logits keep Tier-1 valid mass < 0.92, forcing Tier-2 projection.
        let mut vm = TypedPipeVM::new(schema.clone());
        vm.advance_bytes(b"return user.").unwrap();
        assert!(vm.is_exact_sparse_slot(), "AfterDot must be an exact slot");
        let mut ctrl = SearchController::new(vm, vocab.len(), SearchConfig::default());
        let uniform = vec![0.0f32; vocab.len()];
        assert!(matches!(
            ctrl.step_logits(&uniform, &trie),
            StepDecision::Emit { .. } | StepDecision::Backtrack { .. }
        ));
        assert_eq!(ctrl.stats.tier2_mask_steps, 1, "one Tier-2 mask evaluation");
        assert_eq!(ctrl.stats.exact_slot_steps, 1, "AfterDot is an exact slot");
        assert!(ctrl.stats.mask_total_len >= 1);
        assert_eq!(ctrl.stats.mask_max_len, ctrl.stats.mask_total_len);
        assert_eq!(ctrl.stats.mask_empty_steps, 0);

        // prepare_sparse_mask is another Tier-2 evaluation site on an exact slot.
        let mut vm2 = TypedPipeVM::new(schema.clone());
        vm2.advance_bytes(b"return user.").unwrap();
        let mut ctrl2 = SearchController::new(vm2, vocab.len(), SearchConfig::default());
        let n = ctrl2.prepare_sparse_mask(&trie);
        assert!(n >= 1, "exact slot must project a non-empty mask, got {n}");
        assert_eq!(ctrl2.stats.exact_slot_steps, 1);
        assert_eq!(ctrl2.stats.tier2_mask_steps, 1);
        assert_eq!(ctrl2.stats.mask_total_len, n);

        // Completed program: Tier-2 mask is the EOS singleton.
        let mut vm3 = TypedPipeVM::new(schema);
        vm3.advance_bytes(b"return user.name;").unwrap();
        assert!(vm3.is_complete());
        let mut ctrl3 = SearchController::new(vm3, vocab.len(), SearchConfig::default());
        assert!(matches!(
            ctrl3.step_logits(&uniform, &trie),
            StepDecision::Finish { eos_token_id: 0, .. }
        ));
        assert_eq!(ctrl3.stats.mask_singleton_steps, 1, "EOS-only mask is a singleton");
        assert_eq!(ctrl3.stats.mask_total_len, 1);
    }

    #[test]
    fn semantic_friction_rt_triggers_backtrack_out_of_garden_path() {
        // Construct a tiny vocab where a model gets lured into `user.org.` (valid prefix),
        // then tries to hallucinate invalid tokens (high R_t friction), causing SearchController
        // to rewind to the high-entropy checkpoint after `user.` and switch to `name;`!
        let vocab: Vec<&[u8]> = vec![
            b"<eos>",   // 0
            b"return ", // 1
            b"user.",   // 2
            b"org.",    // 3 (branch A: garden path)
            b"name;",   // 4 (branch B: clean solution)
            b"seats;",  // 5 (INVALID after `user.org.` for Str goal!)
            b"plan;",   // 6 (valid after `user.org.`)
        ];
        let pairs: Vec<(&[u8], u32)> = vocab
            .iter()
            .enumerate()
            .map(|(i, &b)| (b, i as u32))
            .collect();
        let trie = TokenTrie::build(vocab.len(), 0, &pairs);
        let schema = parse_schema_spec(sample_schema_spec()).unwrap();
        let vm = TypedPipeVM::new(schema);

        let mut cfg = SearchConfig::default();
        cfg.entropy_checkpoint_threshold = 0.25;
        cfg.friction_step_threshold = 0.80;
        cfg.friction_budget_before_backtrack = 2.0; // -ln(1 - 0.99) ~ 4.6 > 2.0 -> immediate backtrack!

        let mut ctrl = SearchController::new(vm, vocab.len(), cfg);

        // Step 0: model strongly emits `return ` (tok 1)
        let mut l0 = vec![-10.0; vocab.len()];
        l0[1] = 10.0;
        assert!(matches!(ctrl.step_logits(&l0, &trie), StepDecision::Emit { token_id: 1, .. }));

        // Step 1: model emits `user.` (tok 2)
        let mut l1 = vec![-10.0; vocab.len()];
        l1[2] = 10.0;
        assert!(matches!(ctrl.step_logits(&l1, &trie), StepDecision::Emit { token_id: 2, .. }));

        // Step 2: high-entropy choice between `org.` (tok 3, slight lead) and `name;` (tok 4)
        let mut l2 = vec![-10.0; vocab.len()];
        l2[3] = 5.2;
        l2[4] = 4.9;
        assert!(matches!(ctrl.step_logits(&l2, &trie), StepDecision::Emit { token_id: 3, .. }));
        assert_eq!(ctrl.stats.checkpoints_created, 1);

        // Step 3: inside `user.org.`, model desperately wants `seats;` (tok 5, INVALID -> R_t > 0.99!)
        let mut l3 = vec![-10.0; vocab.len()];
        l3[5] = 12.0; // huge logit on invalid token
        l3[6] = 1.0;  // tiny logit on valid `plan;`
        match ctrl.step_logits(&l3, &trie) {
            StepDecision::Backtrack {
                rewind_to_step,
                next_token_id,
                reason,
                friction_r,
            } => {
                assert_eq!(rewind_to_step, 2);
                assert_eq!(next_token_id, 4, "must switch to checkpoint alt `name;`");
                assert_eq!(reason, BacktrackReason::HighSemanticFriction);
                assert!(friction_r > 0.99);
            }
            other => panic!("expected HighSemanticFriction backtrack, got {:?}", other),
        }

        // Step 4: now after `return user.name;`, model emits EOS (tok 0) -> Finish!
        let mut l4 = vec![-10.0; vocab.len()];
        l4[0] = 10.0;
        assert!(matches!(ctrl.step_logits(&l4, &trie), StepDecision::Finish { backtracks: 1, .. }));
    }

    #[test]
    fn nominal_unit_types_block_argument_swaps_and_unit_mixing() {
        let spec = r#"
            NEWTYPE Money Float
            NEWTYPE Rate Float
            NEWTYPE Cents Int
            NEWTYPE Currency Str
            STRUCT Billing currency:Currency tax_rate:Rate credit_limit:Money
            STRUCT Order subtotal:Money discount_rate:Rate amount_cents:Cents
            FN apply_discount Money Rate -> Money
            FN calc_tax Money Rate -> Money
            FN format_money Money Currency -> Str
            VAR billing Billing
            VAR order Order
            GOAL Str
        "#;
        let schema = parse_schema_spec(spec).unwrap();
        let mut vm = TypedPipeVM::new(schema.clone());

        // B5 bug: swapping Money and Rate in apply_discount(rate, subtotal) MUST be rejected!
        assert!(
            !vm.can_accept_bytes(
                b"let d: Money = apply_discount(order.discount_rate, order.subtotal);"
            ),
            "Rate must NOT be accepted where Money is expected"
        );

        // D2 bug: passing a Money literal variable `fee` as Rate into calc_tax MUST be rejected!
        assert!(
            !vm.can_accept_bytes(
                b"let fee: Money = 4.5; let t: Money = calc_tax(order.subtotal, fee);"
            ),
            "Money must NOT be accepted where Rate is expected"
        );

        // Valid nominal program with literals inhabiting Money + same-unit arithmetic + Currency!
        let valid = b"let fee: Money = 4.5;\nlet net: Money = apply_discount(order.subtotal, order.discount_rate) + fee;\nreturn format_money(net, billing.currency);";
        vm.advance_bytes(valid).unwrap();
        assert!(vm.is_complete());

        // Cross-unit arithmetic `Money + Rate` MUST be rejected!
        let vm2 = TypedPipeVM::new(schema);
        assert!(
            !vm2.can_accept_bytes(b"let bad: Money = order.subtotal + order.discount_rate;"),
            "Money + Rate must be rejected"
        );
    }

    #[test]
    fn execution_guided_reject_candidate_rewinds_best_first() {
        let vocab: Vec<&[u8]> = vec![
            b"<eos>",   // 0
            b"return ", // 1
            b"user.",   // 2
            b"email;",  // 3 (branch A: higher prior, fails runtime contract)
            b"name;",   // 4 (branch B: second best, passes runtime contract!)
        ];
        let pairs: Vec<(&[u8], u32)> = vocab
            .iter()
            .enumerate()
            .map(|(i, &b)| (b, i as u32))
            .collect();
        let trie = TokenTrie::build(vocab.len(), 0, &pairs);
        let schema = parse_schema_spec(sample_schema_spec()).unwrap();
        let vm = TypedPipeVM::new(schema);

        let mut cfg = SearchConfig::default();
        cfg.entropy_checkpoint_threshold = 0.15;
        let mut ctrl = SearchController::new(vm, vocab.len(), cfg);

        let mut l0 = vec![-10.0; vocab.len()];
        l0[1] = 10.0;
        assert!(matches!(ctrl.step_logits(&l0, &trie), StepDecision::Emit { token_id: 1, .. }));

        let mut l1 = vec![-10.0; vocab.len()];
        l1[2] = 10.0;
        assert!(matches!(ctrl.step_logits(&l1, &trie), StepDecision::Emit { token_id: 2, .. }));

        // High-entropy choice: `email;` (5.1) slightly beats `name;` (4.8)
        let mut l2 = vec![-10.0; vocab.len()];
        l2[3] = 5.1;
        l2[4] = 4.8;
        assert!(matches!(ctrl.step_logits(&l2, &trie), StepDecision::Emit { token_id: 3, .. }));

        // Candidate 1 finishes cleanly on EOS (`return user.email;`)
        let mut l3 = vec![-10.0; vocab.len()];
        l3[0] = 10.0;
        assert!(matches!(ctrl.step_logits(&l3, &trie), StepDecision::Finish { .. }));

        // External runtime contract fails -> reject_candidate rewinds best-first to `name;`!
        match ctrl.reject_candidate(&trie) {
            StepDecision::Backtrack {
                rewind_to_step,
                next_token_id,
                reason,
                ..
            } => {
                assert_eq!(rewind_to_step, 2);
                assert_eq!(next_token_id, 4);
                assert_eq!(reason, BacktrackReason::ContractFailed);
            }
            other => panic!("expected ContractFailed backtrack, got {:?}", other),
        }

        // Now EOS completes Candidate 2 (`return user.name;`)!
        assert!(matches!(ctrl.step_logits(&l3, &trie), StepDecision::Finish { backtracks: 1, .. }));
    }

    #[test]
    fn zero_draft_model_semantic_burst_chains_forced_path() {
        let spec = r#"
            NEWTYPE Currency Str
            STRUCT Billing currency:Currency
            STRUCT Org billing:Billing
            STRUCT User org:Org
            VAR user User
            GOAL Currency
        "#;
        let vocab: Vec<&[u8]> = vec![
            b"<eos>",     // 0
            b"return ",   // 1
            b"user",      // 2
            b".",         // 3
            b"org",       // 4
            b"billing",   // 5
            b"currency",  // 6
            b";",         // 7
        ];
        let pairs: Vec<(&[u8], u32)> = vocab
            .iter()
            .enumerate()
            .map(|(i, &b)| (b, i as u32))
            .collect();
        let trie = TokenTrie::build(vocab.len(), 0, &pairs);
        let schema = parse_schema_spec(spec).unwrap();
        let mut vm = TypedPipeVM::new(schema);
        vm.advance_bytes(b"return user").unwrap();

        let ctrl = SearchController::new(vm, vocab.len(), SearchConfig::default());
        let burst = ctrl.draft_semantic_burst(&trie, 8);
        let decoded: String = burst
            .iter()
            .map(|&id| std::str::from_utf8(trie.token_bytes(id)).unwrap())
            .collect();
        // Should chain the ENTIRE forced path `.org.billing.currency;` with ZERO GPU calls!
        assert_eq!(decoded, ".org.billing.currency;");
        assert_eq!(burst.len(), 7);
    }

    #[test]
    fn sql_vm_enforces_tables_aliases_and_numeric_aggregates() {
        use crate::sql_vm::{SqlSchema, SqlVM};
        let spec = r#"
            TABLE users id:INT name:TEXT country:TEXT active:INT
            TABLE orders id:INT user_id:INT amount:REAL status:TEXT
        "#;
        let schema = SqlSchema::parse(spec).unwrap();

        // 1. Valid multi-table JOIN with full table qualification, numeric SUM, WHERE, GROUP BY, ORDER BY, LIMIT
        let valid_q = "SELECT users.name, SUM(orders.amount) AS total_spend FROM users JOIN orders ON orders.user_id = users.id WHERE users.country = 'US' AND orders.amount >= 50.0 GROUP BY users.name ORDER BY total_spend DESC LIMIT 10;";
        let mut vm = SqlVM::new(schema.clone());
        for chunk in valid_q.as_bytes().chunks(3) {
            vm.advance_bytes(chunk).unwrap_or_else(|e| {
                panic!("valid SQL rejected on {:?}: {}", std::str::from_utf8(chunk), e)
            });
        }
        assert!(vm.is_complete());

        // 1b. ANSI/SQLite shadow guard: if SELECT used `users.name`, aliasing `FROM users u` MUST be rejected!
        let vm_shadow = SqlVM::new(schema.clone());
        assert!(!vm_shadow.can_accept_bytes(b"SELECT users.name FROM users u WHERE u.country = 'US';"));

        // 1c. Unqualified SELECT with alias IS allowed and enforces alias-scoped columns!
        let mut vm_alias = SqlVM::new(schema.clone());
        vm_alias.advance_bytes(b"SELECT name FROM users u WHERE u.country = 'US';").unwrap();
        assert!(vm_alias.is_complete());

        // 2. Hallucinated table MUST be rejected!
        let vm2 = SqlVM::new(schema.clone());
        assert!(!vm2.can_accept_bytes(b"SELECT name FROM customers;"));

        // 3. Wrong-table column on alias (`u.amount` -> `amount` belongs to orders, NOT users!)
        let vm3 = SqlVM::new(schema.clone());
        assert!(!vm3.can_accept_bytes(
            b"SELECT name FROM users u JOIN orders o ON o.user_id = u.id WHERE u.amount > 10;"
        ));

        // 4. Non-numeric column inside SUM(`users.name`) MUST be rejected!
        let vm4 = SqlVM::new(schema.clone());
        assert!(!vm4.can_accept_bytes(b"SELECT SUM(users.name) FROM users;"));

        // 5. Type mismatch: comparing numeric `o.amount` to string literal `'abc'` MUST be rejected!
        let vm5 = SqlVM::new(schema.clone());
        assert!(!vm5.can_accept_bytes(b"SELECT id FROM orders o WHERE o.amount = 'abc';"));

        // 6. SQL-01: Double alias after JOIN (`JOIN orders o x ON ...`) MUST be rejected!
        let vm6 = SqlVM::new(schema.clone());
        assert!(
            !vm6.can_accept_bytes(b"SELECT name FROM users u JOIN orders o x ON o.user_id = u.id;"),
            "double JOIN alias must be rejected (SQL-01)"
        );
        let vm6_as = SqlVM::new(schema.clone());
        assert!(
            !vm6_as.can_accept_bytes(b"SELECT name FROM users u JOIN orders AS o x ON o.user_id = u.id;"),
            "double JOIN AS alias must be rejected (SQL-01)"
        );

        // 7. SQL-02: Tier-2 string_body mask MUST NOT admit tokens containing `'` inside SQL string!
        let mut vm7 = SqlVM::new(schema);
        vm7.advance_bytes(b"SELECT name FROM users WHERE country = '").unwrap();
        let vocab: Vec<&[u8]> = vec![b"<eos>", b"US", b"'s", b"'", b"don't", b"FR"];
        let pairs: Vec<(&[u8], u32)> = vocab.iter().enumerate().map(|(i, &b)| (b, i as u32)).collect();
        let trie = TokenTrie::build(vocab.len(), 0, &pairs);
        let engine = MaskEngine::new(MaskConfig::default());
        let mut mask = TokenMask::new(vocab.len());
        engine.compute_tier2_mask(&vm7, &trie, &mut mask);
        assert!(mask.contains(1), "'US' must be allowed");
        assert!(mask.contains(3), "closing quote must be allowed");
        assert!(!mask.contains(2), "'s must be masked inside SQL single-quoted string (SQL-02)");
        assert!(!mask.contains(4), "don't must be masked inside SQL single-quoted string (SQL-02)");
    }

    #[test]
    fn tool_call_vm_enforces_rfc8259_and_utf8_enums() {
        use crate::tool_vm::{ParamType, ToolCallVM, ToolParam, ToolSpec};
        let specs = vec![ToolSpec::pure(
            "place_order",
            vec![
                ToolParam::simple("x", ParamType::Integer, true),
                ToolParam::simple("y", ParamType::Number, false),
                ToolParam::simple("drink", ParamType::Enum(vec!["café".into(), "té".into()]), false),
                ToolParam::simple("note", ParamType::String, false),
            ],
        )];

        // TOOL-01: Reject trailing comma `{"x": 2,}`!
        let vm_comma = ToolCallVM::new(specs.clone(), "", "");
        assert!(
            !vm_comma.can_accept_bytes(b"{\"name\": \"place_order\", \"arguments\": {\"x\": 2,}}"),
            "trailing comma must be rejected (TOOL-01)"
        );

        // TOOL-01: Reject leading zero `01` and `-01`!
        let vm_lz = ToolCallVM::new(specs.clone(), "", "");
        assert!(
            !vm_lz.can_accept_bytes(b"{\"name\": \"place_order\", \"arguments\": {\"x\": 01}}"),
            "leading zero integer must be rejected (TOOL-01)"
        );
        let vm_nlz = ToolCallVM::new(specs.clone(), "", "");
        assert!(
            !vm_nlz.can_accept_bytes(b"{\"name\": \"place_order\", \"arguments\": {\"x\": -01}}"),
            "negative leading zero must be rejected (TOOL-01)"
        );

        // TOOL-02: Accept scientific notation `1e3`, `-2.5E-4`, `\u0061`, `\b`, `\f`, and UTF-8 enum `"café"`!
        let mut vm_ok = ToolCallVM::new(specs, "", "");
        let valid = "{\"name\": \"place_order\", \"arguments\": {\"x\": 0, \"y\": -1.25e-3, \"drink\": \"café\", \"note\": \"ok \\u0061\\b\\f\"}}";
        for chunk in valid.as_bytes().chunks(2) {
            vm_ok.advance_bytes(chunk).unwrap_or_else(|e| {
                panic!("valid RFC 8259 / UTF-8 tool call failed: {}", e)
            });
        }
        assert!(vm_ok.is_complete());
    }

    #[test]
    fn rust_slab_reader_parallel_pread_and_prefetch_hits() {
        use crate::slab::SlabReader;
        use std::fs::File;
        use std::io::Write;
        let tmp = std::env::temp_dir().join("semvm_test_experts.slab");
        let n_layers = 4u32;
        let n_experts = 8u32;
        let rec_bytes = 3000usize;
        let rec_stride = 4096usize;
        {
            let mut f = File::create(&tmp).unwrap();
            for l in 0..n_layers {
                for e in 0..n_experts {
                    let mut buf = vec![0u8; rec_stride];
                    let tag = ((l * 31 + e * 7) & 0xFF) as u8;
                    for b in &mut buf[..rec_bytes] {
                        *b = tag;
                    }
                    f.write_all(&buf).unwrap();
                }
            }
            f.sync_all().unwrap();
        }

        let reader = SlabReader::open_file(
            tmp.to_str().unwrap(),
            n_layers,
            n_experts,
            rec_bytes,
            rec_stride,
            4,
            16,
            false,
        )
        .unwrap();

        // Trigger async prefetch for layer 2 experts [1, 3, 5]
        reader.prefetch(2, &[1, 3, 5]);
        std::thread::sleep(std::time::Duration::from_millis(15));

        let mut dst = vec![0u8; 4 * rec_bytes];
        reader.read_batch(2, &[1, 3, 5, 7], &mut dst).unwrap();
        for (slot, &eid) in [1u32, 3, 5, 7].iter().enumerate() {
            let expected = ((2 * 31 + eid * 7) & 0xFF) as u8;
            assert!(dst[slot * rec_bytes..(slot + 1) * rec_bytes]
                .iter()
                .all(|&b| b == expected));
        }
        let st = reader.stats();
        assert!(st.prefetch_hits >= 1, "expected prefetch hits, got {:?}", st);
        assert_eq!(st.bytes_read, 4 * rec_bytes as u64);
        drop(reader);
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn zero_copy_arena_preadv_scatter_and_intrusive_lru() {
        use crate::arena::{ZeroCopyArena, NUM_EXPERT_PARTS};
        use crate::slab::SlabReader;
        use std::fs::File;
        use std::io::Write;

        let tmp = std::env::temp_dir().join("semvm_test_arena.slab");
        let n_layers = 2u32;
        let n_experts = 10u32;
        let part_lens: [usize; NUM_EXPERT_PARTS] = [128, 32, 32, 128, 32, 32, 128, 32, 32];
        let mut part_offs = [0usize; NUM_EXPERT_PARTS];
        let mut off = 0usize;
        for p in 0..NUM_EXPERT_PARTS {
            part_offs[p] = off;
            off += part_lens[p];
        }
        let rec_bytes = off;
        let rec_stride = 4096usize;

        {
            let mut f = File::create(&tmp).unwrap();
            for l in 0..n_layers {
                for e in 0..n_experts {
                    let mut buf = vec![0u8; rec_stride];
                    for p in 0..NUM_EXPERT_PARTS {
                        let val = ((l * 41 + e * 13 + p as u32) & 0xFF) as u8;
                        for b in &mut buf[part_offs[p]..part_offs[p] + part_lens[p]] {
                            *b = val;
                        }
                    }
                    f.write_all(&buf).unwrap();
                }
            }
            f.sync_all().unwrap();
        }

        let reader = SlabReader::open_file(
            tmp.to_str().unwrap(),
            n_layers,
            n_experts,
            rec_bytes,
            rec_stride,
            2,
            16,
            false,
        )
        .unwrap();

        let cap = 4usize;
        let mut arena = ZeroCopyArena::new(&reader as *const SlabReader, n_layers, n_experts, cap);

        // Simulate 9 separate pre-allocated MTLBuffers of shape `[cap, part_lens[p]]`!
        let mut bufs: Vec<Vec<u8>> = part_lens.iter().map(|&l| vec![0u8; cap * l]).collect();
        let mut bases = [0usize; NUM_EXPERT_PARTS];
        for p in 0..NUM_EXPERT_PARTS {
            bases[p] = bufs[p].as_mut_ptr() as usize;
        }
        arena.register_layer_buffers(1, &bases, &part_lens, &part_offs).unwrap();

        // Batch 1: misses [2, 5, 7] -> scattered directly via preadv into the 9 buffers!
        let mut slots = [0u32; 3];
        arena.resolve_batch(1, &[2, 5, 7], &mut slots).unwrap();
        for (i, &eid) in [2u32, 5, 7].iter().enumerate() {
            let sl = slots[i] as usize;
            for p in 0..NUM_EXPERT_PARTS {
                let expected = ((1 * 41 + eid * 13 + p as u32) & 0xFF) as u8;
                assert!(bufs[p][sl * part_lens[p]..(sl + 1) * part_lens[p]]
                    .iter()
                    .all(|&b| b == expected));
            }
        }

        // Batch 2: [5, 7, 9] -> 5 and 7 MUST be O(1) cache hits with same slots!
        let mut slots2 = [0u32; 3];
        arena.resolve_batch(1, &[5, 7, 9], &mut slots2).unwrap();
        assert_eq!(slots2[0], slots[1]);
        assert_eq!(slots2[1], slots[2]);
        let st = arena.stats();
        assert_eq!(st.cache_hits, 2);
        assert_eq!(st.cache_misses, 4);

        drop(arena);
        drop(reader);
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn validation_p1_sql01_sql02_and_tool02_escaped_keys() {
        use crate::sql_vm::{SqlSchema, SqlVM};
        use crate::tool_vm::{ParamType, ToolCallVM, ToolParam, ToolSpec};

        let schema = SqlSchema::parse(
            "TABLE users id:INT name:TEXT country:TEXT active:INT\nTABLE orders id:INT user_id:INT amount:REAL status:TEXT\n",
        )
        .unwrap();

        // SQL-01: Once `users` is aliased as `u`, `users.active` MUST be rejected (matching SQLite)!
        let mut vm_alias = SqlVM::new(schema.clone());
        assert!(
            vm_alias
                .advance_bytes(b"SELECT name FROM users u WHERE users.active = 1;")
                .is_err(),
            "aliased table raw name `users.active` must be rejected (SQL-01)"
        );
        // Valid alias usage MUST still pass!
        let mut vm_alias_ok = SqlVM::new(schema.clone());
        vm_alias_ok
            .advance_bytes(b"SELECT name FROM users u WHERE u.active = 1;")
            .unwrap();
        assert!(vm_alias_ok.is_complete());

        // SQL-01: JOIN after WHERE MUST be rejected (matching SQLite)!
        let mut vm_join_order = SqlVM::new(schema.clone());
        assert!(
            vm_join_order
                .advance_bytes(b"SELECT name FROM users WHERE active = 1 JOIN orders ON users.id = orders.user_id;")
                .is_err(),
            "JOIN after WHERE must be rejected (SQL-01)"
        );
        // Valid JOIN before WHERE MUST still pass!
        let mut vm_join_ok = SqlVM::new(schema.clone());
        vm_join_ok
            .advance_bytes(b"SELECT name FROM users u JOIN orders o ON u.id = o.user_id WHERE u.active = 1;")
            .unwrap();
        assert!(vm_join_ok.is_complete());

        // SQL-02: At 63 chars inside `WHERE country = 'aaa...`, Tier-2 mask MUST reject 2-byte `AB`
        // so `mask ⊆ acceptable_tokens` holds strictly!
        let vocab: Vec<&[u8]> = vec![b"<eos>", b"A", b"AB", b"'", b"'"];
        let pairs: Vec<(&[u8], u32)> = vocab
            .iter()
            .enumerate()
            .map(|(i, &b)| (b, i as u32))
            .collect();
        let trie = TokenTrie::build(vocab.len(), 0, &pairs);

        let mut vm_str = SqlVM::new(schema);
        let mut prefix = b"SELECT name FROM users WHERE country = '".to_vec();
        prefix.extend_from_slice(&[b'a'; 63]);
        vm_str.advance_bytes(&prefix).unwrap();

        let engine = MaskEngine::new(MaskConfig::default());
        let mut mask = TokenMask::new(vocab.len());
        engine.compute_tier2_mask(&vm_str, &trie, &mut mask);
        assert!(mask.contains(1), "1-byte 'A' reaches 64 chars -> valid");
        assert!(!mask.contains(2), "2-byte 'AB' would exceed 64 chars -> MUST be masked (SQL-02)");
        assert!(mask.contains(3), "closing quote must be valid");
        for tok_id in 0..vocab.len() as u32 {
            if mask.contains(tok_id) {
                assert!(
                    vm_str.can_accept_bytes(trie.token_bytes(tok_id)),
                    "mask soundness violated for tok {}",
                    tok_id
                );
            }
        }

        // TOOL-02: Escaped quotes/newlines in param names & enum values produce valid JSON!
        let specs = vec![ToolSpec::pure(
            "op",
            vec![ToolParam::simple(
                "a\"b",
                ParamType::Enum(vec!["x\"y".into()]),
                true,
            )],
        )];
        let mut tvm = ToolCallVM::new(specs, "", "");
        tvm.advance_bytes(b"{\"name\": \"op\", \"arguments\": {\"a\\\"b\": \"x\\\"y\"}}")
            .unwrap();
        assert!(tvm.is_complete());
    }

    // ---- Relay T1.1: slow oracle + SemanticDecision -------------------------

    fn tier2_ids<V: SemanticVM>(vm: &V, trie: &TokenTrie) -> Vec<u32> {
        let engine = MaskEngine::new(MaskConfig::default());
        let mut mask = TokenMask::new(trie.vocab_size());
        engine.compute_tier2_mask(vm, trie, &mut mask);
        let mut ids: Vec<u32> = mask.allowed_ids().to_vec();
        ids.sort_unstable();
        ids
    }

    #[test]
    fn relay_t1_oracle_matches_tier2_on_typedpipe_exact_slots() {
        use crate::vm::{oracle_acceptable_ids_slow, oracle_decision_slow, SemanticDecision};

        let vocab: Vec<&[u8]> = vec![
            b"<eos>", // 0
            b"return", b" ", b"user", b" user", b"user.", b"order", b"or", b"g.",
            b"name", b"name;", b"age", b"age;", b";", b".", // 1..=14
        ];
        let pairs: Vec<(&[u8], u32)> =
            vocab.iter().enumerate().map(|(i, &b)| (b, i as u32)).collect();
        let trie = TokenTrie::build(vocab.len(), 0, &pairs);
        let schema = parse_schema_spec(sample_schema_spec()).unwrap();

        // AfterDot (exact slot): acceptable = {or(7), name(9), name;(10)}.
        // `g.` must NOT appear here (no partial `or` typed yet), `age*` is ill-typed.
        let mut vm = TypedPipeVM::new(schema.clone());
        vm.advance_bytes(b"return user.").unwrap();
        assert!(vm.is_exact_sparse_slot());
        assert_eq!(oracle_acceptable_ids_slow(&vm, &trie), vec![7, 9, 10]);
        assert_eq!(tier2_ids(&vm, &trie), vec![7, 9, 10], "Tier2 must equal oracle at AfterDot");
        assert_eq!(
            oracle_decision_slow(&vm, &trie),
            SemanticDecision::ExactCandidates(vec![7, 9, 10])
        );

        // Partial field `or`: only `g.` (completes `org`, overshoots `.`) is acceptable.
        let mut vm = TypedPipeVM::new(schema.clone());
        vm.advance_bytes(b"return user.or").unwrap();
        assert_eq!(oracle_acceptable_ids_slow(&vm, &trie), vec![8]);
        assert_eq!(oracle_decision_slow(&vm, &trie), SemanticDecision::ForcedToken(8));
        assert_eq!(tier2_ids(&vm, &trie), vec![8], "Tier2 must equal oracle at partial field");

        // Typed leaf field: `;` completes, and the VM also skips a raw space
        // token here (AfterValue leading-ws), so the exact set is {space, `;`}.
        let mut vm = TypedPipeVM::new(schema.clone());
        vm.advance_bytes(b"return user.name").unwrap();
        assert_eq!(oracle_acceptable_ids_slow(&vm, &trie), vec![2, 13]);
        assert_eq!(
            oracle_decision_slow(&vm, &trie),
            SemanticDecision::ExactCandidates(vec![2, 13])
        );
        assert_eq!(tier2_ids(&vm, &trie), vec![2, 13], "Tier2 must equal oracle after leaf field");

        // Same state in a vocab WITHOUT a whitespace token: `;` is truly forced.
        let vocab_f: Vec<&[u8]> = vec![b"<eos>", b"return", b"user.", b"name", b"name;", b";", b"."];
        let pairs_f: Vec<(&[u8], u32)> =
            vocab_f.iter().enumerate().map(|(i, &b)| (b, i as u32)).collect();
        let trie_f = TokenTrie::build(vocab_f.len(), 0, &pairs_f);
        let mut vm_f = TypedPipeVM::new(schema.clone());
        vm_f.advance_bytes(b"return user.name").unwrap();
        assert_eq!(oracle_acceptable_ids_slow(&vm_f, &trie_f), vec![5]);
        assert_eq!(oracle_decision_slow(&vm_f, &trie_f), SemanticDecision::ForcedToken(5));
        assert_eq!(tier2_ids(&vm_f, &trie_f), vec![5], "Tier2 must equal oracle at forced `;`");

        // Done (exact slot): EOS plus a trailing-space token (VM skips ws at Done).
        let mut vm = TypedPipeVM::new(schema.clone());
        vm.advance_bytes(b"return user.name;").unwrap();
        assert!(vm.is_complete() && vm.is_exact_sparse_slot());
        assert_eq!(oracle_acceptable_ids_slow(&vm, &trie), vec![0, 2]);
        assert_eq!(
            oracle_decision_slow(&vm, &trie),
            SemanticDecision::ExactCandidates(vec![0, 2])
        );
        assert_eq!(tier2_ids(&vm, &trie), vec![0, 2], "Tier2 must equal oracle at Done");
    }

    #[test]
    fn relay_t1_oracle_matches_tier2_on_sql_exact_slots() {
        use crate::sql_vm::{SqlSchema, SqlVM};
        use crate::vm::{oracle_acceptable_ids_slow, oracle_decision_slow, SemanticDecision};

        let spec = r#"
            TABLE users id:INT name:TEXT country:TEXT active:INT
            TABLE orders id:INT user_id:INT amount:REAL status:TEXT
        "#;
        let schema = SqlSchema::parse(spec).unwrap();
        let vocab: Vec<&[u8]> = vec![
            b"<eos>",   // 0
            b"users",   // 1
            b"orders",  // 2
            b"customers", // 3 (not a table)
            b" ",       // 4
            b";",       // 5
            b"WHERE",   // 6
        ];
        let pairs: Vec<(&[u8], u32)> =
            vocab.iter().enumerate().map(|(i, &b)| (b, i as u32)).collect();
        let trie = TokenTrie::build(vocab.len(), 0, &pairs);

        // FromTable (exact slot): both tables (+ optional leading space if VM accepts it).
        let mut vm = SqlVM::new(schema.clone());
        vm.advance_bytes(b"SELECT name FROM ").unwrap();
        assert!(vm.is_exact_sparse_slot(), "FromTable must be an exact slot");
        let oracle = oracle_acceptable_ids_slow(&vm, &trie);
        assert!(oracle.contains(&1) && oracle.contains(&2), "tables acceptable: {oracle:?}");
        assert!(!oracle.contains(&3) && !oracle.contains(&0) && !oracle.contains(&5));
        assert_eq!(tier2_ids(&vm, &trie), oracle, "Tier2 must equal oracle at FromTable");
        assert!(matches!(
            oracle_decision_slow(&vm, &trie),
            SemanticDecision::ExactCandidates(_)
        ));

        // After a complete predicate SqlVM is_complete() is already true:
        // exact set = {EOS, space, `;`} in this mini-vocab (no clause keywords).
        let mut vm = SqlVM::new(schema.clone());
        vm.advance_bytes(b"SELECT name FROM users WHERE country = 'US'").unwrap();
        assert_eq!(oracle_acceptable_ids_slow(&vm, &trie), vec![0, 4, 5]);
        assert_eq!(
            oracle_decision_slow(&vm, &trie),
            SemanticDecision::ExactCandidates(vec![0, 4, 5])
        );
        assert_eq!(tier2_ids(&vm, &trie), vec![0, 4, 5], "Tier2 must equal oracle after predicate");

        // WhereRhs (TEXT lhs): only the opening quote may start the value here.
        // `name` (bare column token) must stay excluded: after `=` its first
        // byte fails the operator-prefix check (no transition trigger).
        let vocab_s: Vec<&[u8]> = vec![b"<eos>", b"'", b"US", b";", b"name"];
        let pairs_s: Vec<(&[u8], u32)> =
            vocab_s.iter().enumerate().map(|(i, &b)| (b, i as u32)).collect();
        let trie_s = TokenTrie::build(vocab_s.len(), 0, &pairs_s);
        let mut vm_s = SqlVM::new(schema.clone());
        vm_s.advance_bytes(b"SELECT name FROM users WHERE country =").unwrap();
        assert_eq!(oracle_acceptable_ids_slow(&vm_s, &trie_s), vec![1]);
        assert_eq!(oracle_decision_slow(&vm_s, &trie_s), SemanticDecision::ForcedToken(1));
        // FIXED (post-T1.1 audit): Tier2 was empty here because WhereOp's
        // frontier sliced op completions ("= ") by buf="=" down to [" "],
        // missing bare value-start tokens (quote/digit) that step_byte
        // accepts via the operator-complete transition. Frontier now also
        // offers RHS-start completions when the operator is fully matched.
        assert_eq!(tier2_ids(&vm_s, &trie_s), vec![1], "Tier2 must equal oracle at WhereOp-after-=");

        // Numeric lhs variant: bare digit after `=` is forced in this vocab.
        let vocab_n: Vec<&[u8]> = vec![b"<eos>", b"5", b"x", b";", b"'", b"amount"];
        let pairs_n: Vec<(&[u8], u32)> =
            vocab_n.iter().enumerate().map(|(i, &b)| (b, i as u32)).collect();
        let trie_n = TokenTrie::build(vocab_n.len(), 0, &pairs_n);
        let mut vm_n = SqlVM::new(schema);
        vm_n.advance_bytes(b"SELECT amount FROM orders WHERE amount =").unwrap();
        assert_eq!(oracle_acceptable_ids_slow(&vm_n, &trie_n), vec![1]);
        assert_eq!(tier2_ids(&vm_n, &trie_n), vec![1], "Tier2 must equal oracle at numeric WhereOp-after-=");
    }

    #[test]
    fn relay_t1_oracle_toolcall_forced_close_brace_and_custom_vm_edges() {
        use crate::tool_vm::{ParamType, ToolCallVM, ToolParam, ToolSpec};
        use crate::vm::{oracle_acceptable_ids_slow, oracle_decision_slow, SemanticDecision};

        let specs = vec![ToolSpec::pure(
            "place_order",
            vec![
                ToolParam::simple("x", ParamType::Integer, true),
                ToolParam::simple("y", ParamType::Number, false),
                ToolParam::simple("drink", ParamType::Enum(vec!["café".into()]), false),
                ToolParam::simple("note", ParamType::String, false),
            ],
        )];
        let vocab: Vec<&[u8]> = vec![
            b"<eos>", // 0
            b"}",     // 1
            b",",     // 2
            b"\"",    // 3
            b"x",     // 4
        ];
        let pairs: Vec<(&[u8], u32)> =
            vocab.iter().enumerate().map(|(i, &b)| (b, i as u32)).collect();
        let trie = TokenTrie::build(vocab.len(), 0, &pairs);

        // All params present except the closing braces: only `}` may follow.
        let mut vm = ToolCallVM::new(specs, "", "");
        vm.advance_bytes(
            b"{\"name\": \"place_order\", \"arguments\": {\"x\": 2, \"y\": 3, \"drink\": \"caf\xc3\xa9\", \"note\": \"ok\"",
        )
        .unwrap();
        assert_eq!(oracle_acceptable_ids_slow(&vm, &trie), vec![1]);
        assert_eq!(oracle_decision_slow(&vm, &trie), SemanticDecision::ForcedToken(1));

        // Custom VMs: dead state -> Impossible; empty-bytes token must be skipped
        // even when the VM would accept empty input; EOS only when complete.
        #[derive(Clone)]
        struct StubVm {
            accept_all: bool,
        }
        impl SemanticVM for StubVm {
            fn advance_bytes(&mut self, bytes: &[u8]) -> Result<(), String> {
                if bytes.is_empty() || self.accept_all {
                    Ok(())
                } else {
                    Err("dead".into())
                }
            }
            fn frontier(&self) -> SemanticFrontier {
                SemanticFrontier::default()
            }
            fn is_complete(&self) -> bool {
                false
            }
        }
        use crate::vm::SemanticFrontier;
        let vocab2: Vec<&[u8]> = vec![b"<eos>", b"", b"a", b"b"];
        let pairs2: Vec<(&[u8], u32)> =
            vocab2.iter().enumerate().map(|(i, &b)| (b, i as u32)).collect();
        let trie2 = TokenTrie::build(vocab2.len(), 0, &pairs2);
        let dead = StubVm { accept_all: false };
        assert_eq!(oracle_decision_slow(&dead, &trie2), SemanticDecision::Impossible);
        let open = StubVm { accept_all: true };
        assert_eq!(oracle_acceptable_ids_slow(&open, &trie2), vec![2, 3]);
        assert_eq!(
            oracle_decision_slow(&open, &trie2),
            SemanticDecision::ExactCandidates(vec![2, 3])
        );
    }

    #[test]
    fn relay_t1_observe_mode_counts_forced_streaks_without_skipping_heads() {
        // T1.2 (Relay §2 paso 3): observation counts would-be forced steps
        // (VM-declared exact slot + Tier2 singleton from a scratch mask)
        // WITHOUT changing the decision path. Certification rule (v1, shared
        // with T1.3): only slots where `vm.is_exact_sparse_slot()` holds.
        let vocab: Vec<&[u8]> = vec![
            b"<eos>", // 0
            b"return", b" ", b"user", b" user", b"user.", b"order", b"or", b"g.",
            b"name", b"name;", b"age", b"age;", b";", b".", // 1..=14
        ];
        let pairs: Vec<(&[u8], u32)> =
            vocab.iter().enumerate().map(|(i, &b)| (b, i as u32)).collect();
        let trie = TokenTrie::build(vocab.len(), 0, &pairs);
        let schema = parse_schema_spec(sample_schema_spec()).unwrap();
        let uniform = vec![0.0f32; vocab.len()];

        // Disabled by default: no observation counters move.
        let mut vm = TypedPipeVM::new(schema.clone());
        vm.advance_bytes(b"return user.or").unwrap();
        let mut ctrl = SearchController::new(vm, vocab.len(), SearchConfig::default());
        assert!(matches!(ctrl.step_logits(&uniform, &trie), StepDecision::Emit { token_id: 8, .. }));
        assert_eq!(ctrl.stats.obs_steps, 0);
        assert_eq!(ctrl.stats.obs_forced_steps, 0);

        // Enabled: partial field `or` -> forced `g.` (AfterDot exact slot).
        let mut cfg = SearchConfig::default();
        cfg.observe_semantic_decisions = true;
        let mut vm = TypedPipeVM::new(schema.clone());
        vm.advance_bytes(b"return user.or").unwrap();
        let mut ctrl = SearchController::new(vm, vocab.len(), cfg);
        assert!(matches!(ctrl.step_logits(&uniform, &trie), StepDecision::Emit { token_id: 8, .. }));
        assert_eq!(ctrl.stats.obs_steps, 1);
        assert_eq!(ctrl.stats.obs_forced_steps, 1);
        assert_eq!(ctrl.stats.obs_forced_current_streak, 1);
        assert_eq!(ctrl.stats.obs_forced_max_streak, 1);

        // Done in this vocab is {EOS, space}: exact but NOT forced -> streak resets.
        ctrl.vm.advance_bytes(b"name;").unwrap();
        assert!(ctrl.vm.is_complete());
        assert!(matches!(
            ctrl.step_logits(&uniform, &trie),
            StepDecision::Finish { eos_token_id: 0, .. }
        ));
        assert_eq!(ctrl.stats.obs_steps, 2);
        assert_eq!(ctrl.stats.obs_forced_steps, 1, "Done with EOS+space must not count as forced");
        assert_eq!(ctrl.stats.obs_forced_current_streak, 0);
        assert_eq!(ctrl.stats.obs_forced_max_streak, 1);

        // Done in a vocab WITHOUT whitespace tokens: EOS alone is forced.
        let vocab_f: Vec<&[u8]> = vec![b"<eos>", b"return", b"user.", b"name", b"name;", b";", b"."];
        let pairs_f: Vec<(&[u8], u32)> =
            vocab_f.iter().enumerate().map(|(i, &b)| (b, i as u32)).collect();
        let trie_f = TokenTrie::build(vocab_f.len(), 0, &pairs_f);
        let uniform_f = vec![0.0f32; vocab_f.len()];
        let mut vm_f = TypedPipeVM::new(schema.clone());
        vm_f.advance_bytes(b"return user.name;").unwrap();
        let mut ctrl_f = SearchController::new(vm_f, vocab_f.len(), cfg);
        assert!(matches!(
            ctrl_f.step_logits(&uniform_f, &trie_f),
            StepDecision::Finish { eos_token_id: 0, .. }
        ));
        assert_eq!(ctrl_f.stats.obs_forced_steps, 1, "EOS-only Done must count as forced");
        assert_eq!(ctrl_f.stats.obs_forced_max_streak, 1);

        // Non-exact slot (statement start): observed but never forced.
        let vm = TypedPipeVM::new(schema);
        let mut ctrl = SearchController::new(vm, vocab.len(), cfg);
        let mut peaked = vec![-10.0f32; vocab.len()];
        peaked[1] = 10.0; // "return" is the only sane start; still not an exact slot
        let _ = ctrl.step_logits(&peaked, &trie);
        assert_eq!(ctrl.stats.obs_steps, 1);
        assert_eq!(ctrl.stats.obs_forced_steps, 0);
        assert_eq!(ctrl.stats.obs_forced_current_streak, 0);
    }

    #[test]
    fn relay_t1_forced_skip_matches_logits_path_and_respects_gates() {
        // T1.3 (Relay §2 pasos 4-5): certified ForcedToken steps must produce
        // the SAME emitted sequence / VM state / termination as the logits
        // path, with head evaluations skipped and counted.
        let vocab: Vec<&[u8]> = vec![
            b"<eos>", // 0
            b"return", b" ", b"user", b" user", b"user.", b"order", b"or", b"g.",
            b"name", b"name;", b"age", b"age;", b";", b".", // 1..=14
        ];
        let pairs: Vec<(&[u8], u32)> =
            vocab.iter().enumerate().map(|(i, &b)| (b, i as u32)).collect();
        let trie = TokenTrie::build(vocab.len(), 0, &pairs);
        let schema = parse_schema_spec(sample_schema_spec()).unwrap();

        // Scripted expected continuation: g. (forced) -> name -> ; -> EOS.
        // Peaked logits point at the expected token each step so the drive is
        // deterministic regardless of mask-order tie-breaks (uniform logits
        // can loop on whitespace-skipping states now that Tier2 is complete).
        let expected: [u32; 3] = [8, 9, 13];
        let drive = |skip: bool| {
            let mut cfg = SearchConfig::default();
            cfg.skip_head_for_forced = skip;
            cfg.max_backtracks = 0; // friction gate: no mass-dependent backtracking
            cfg.observe_semantic_decisions = true;
            let mut vm = TypedPipeVM::new(schema.clone());
            vm.advance_bytes(b"return user.or").unwrap();
            let mut ctrl = SearchController::new(vm, vocab.len(), cfg);
            let mut finished = false;
            for step in 0..8 {
                let mut progressed = false;
                if skip {
                    if let Some(burst) = ctrl.plan_forced_burst(&trie, 8) {
                        match ctrl.commit_forced_burst(&burst, &trie) {
                            StepDecision::Emit { .. } => progressed = true,
                            StepDecision::Finish { .. } => {
                                finished = true;
                                progressed = true;
                            }
                            other => panic!("unexpected burst decision: {other:?}"),
                        }
                    }
                }
                if finished {
                    break;
                }
                if !progressed {
                    let want = if step < expected.len() { expected[step] } else { trie.eos_token_id() };
                    let mut peaked = vec![-10.0f32; vocab.len()];
                    peaked[want as usize] = 10.0;
                    match ctrl.step_logits(&peaked, &trie) {
                        StepDecision::Emit { .. } => {}
                        StepDecision::Finish { .. } => {
                            finished = true;
                            break;
                        }
                        other => panic!("unexpected logits decision: {other:?}"),
                    }
                }
            }
            (ctrl.emitted_tokens().to_vec(), ctrl.vm.is_complete(), finished, ctrl.stats)
        };

        let (toks_skip, done_skip, fin_skip, st_skip) = drive(true);
        let (toks_logits, done_logits, fin_logits, st_logits) = drive(false);
        assert!(fin_skip && fin_logits, "both paths must finish");
        assert_eq!(toks_skip, toks_logits, "forced-skip must emit identical tokens");
        assert_eq!(done_skip, done_logits);
        assert!(done_skip, "program must be complete");
        assert_eq!(toks_skip[0], 8, "first token is the forced overshoot `g.`");
        assert_eq!(toks_skip, expected.to_vec(), "scripted continuation must be followed exactly");
        assert!(st_skip.forced_accepted_steps >= 1, "at least the `g.` step was skipped: {:?}", st_skip.forced_accepted_steps);
        assert!(st_skip.forced_burst_tokens >= 1 && st_skip.forced_burst_tokens <= toks_skip.len());
        assert!(st_skip.forced_accepted_steps >= st_skip.forced_burst_tokens);
        assert_eq!(st_logits.forced_accepted_steps, 0);

        // Gates: flag off -> no burst; friction backtracking on -> no burst.
        let mut vm = TypedPipeVM::new(schema.clone());
        vm.advance_bytes(b"return user.or").unwrap();
        let mut ctrl = SearchController::new(vm, vocab.len(), SearchConfig::default());
        assert!(ctrl.plan_forced_burst(&trie, 8).is_none(), "flag off must not plan bursts");
        let mut cfg = SearchConfig::default();
        cfg.skip_head_for_forced = true; // max_backtracks default 6 -> friction on
        let mut vm = TypedPipeVM::new(schema.clone());
        vm.advance_bytes(b"return user.or").unwrap();
        let mut ctrl = SearchController::new(vm, vocab.len(), cfg);
        assert!(ctrl.plan_forced_burst(&trie, 8).is_none(), "friction gate must block bursts");
        assert!(ctrl.try_forced_step(&trie).is_none(), "friction gate must block single steps");
    }

    #[test]
    fn relay_t1_forced_burst_streak_and_eos() {
        use crate::search::ForcedBurst;

        let schema = parse_schema_spec(sample_schema_spec()).unwrap();

        // Streak of 2: partial `els` -> forced `e`, then forced `{`.
        let vocab: Vec<&[u8]> = vec![b"<eos>", b"e", b"{", b"x"];
        let pairs: Vec<(&[u8], u32)> =
            vocab.iter().enumerate().map(|(i, &b)| (b, i as u32)).collect();
        let trie = TokenTrie::build(vocab.len(), 0, &pairs);
        let prog = "let is_adult: Bool = user.active;\nlet tag: Str = if is_adult { user.org.plan } els";
        let mut vm = TypedPipeVM::new(schema.clone());
        vm.advance_bytes(prog.as_bytes()).unwrap();
        let mut cfg = SearchConfig::default();
        cfg.skip_head_for_forced = true;
        cfg.max_backtracks = 0;
        let mut ctrl = SearchController::new(vm, vocab.len(), cfg);
        let burst = ctrl.plan_forced_burst(&trie, 8).expect("else streak must be certified");
        assert_eq!(burst, ForcedBurst { tokens: vec![1, 2], ends_with_forced_eos: false });
        // Planning must not have mutated the real controller.
        assert!(ctrl.emitted_tokens().is_empty());
        let dec = ctrl.commit_forced_burst(&burst, &trie);
        assert!(matches!(dec, StepDecision::Emit { token_id: 2, .. }));
        assert_eq!(ctrl.emitted_tokens(), &[1, 2]);
        assert_eq!(ctrl.stats.forced_burst_tokens, 2);
        assert_eq!(ctrl.stats.forced_accepted_steps, 2);

        // EOS-only burst at Done in a vocab without whitespace tokens.
        let vocab_f: Vec<&[u8]> = vec![b"<eos>", b"return", b"user.", b"name", b"name;", b";", b"."];
        let pairs_f: Vec<(&[u8], u32)> =
            vocab_f.iter().enumerate().map(|(i, &b)| (b, i as u32)).collect();
        let trie_f = TokenTrie::build(vocab_f.len(), 0, &pairs_f);
        let mut vm = TypedPipeVM::new(schema.clone());
        vm.advance_bytes(b"return user.name;").unwrap();
        let mut ctrl = SearchController::new(vm, vocab_f.len(), cfg);
        let burst = ctrl.plan_forced_burst(&trie_f, 8).expect("EOS must be certified at Done");
        assert_eq!(burst, ForcedBurst { tokens: vec![], ends_with_forced_eos: true });
        assert!(matches!(
            ctrl.commit_forced_burst(&burst, &trie_f),
            StepDecision::Finish { eos_token_id: 0, .. }
        ));
        assert!(ctrl.emitted_tokens().is_empty(), "EOS is never emitted into the token stream");

        // max_steps respected: at the step limit no burst is planned.
        let mut cfg_lim = cfg;
        cfg_lim.max_steps = 0;
        let mut vm = TypedPipeVM::new(schema);
        vm.advance_bytes(b"return user.name;").unwrap();
        let mut ctrl = SearchController::new(vm, vocab_f.len(), cfg_lim);
        assert!(ctrl.plan_forced_burst(&trie_f, 8).is_none());
    }

    #[test]
    fn relay_t6_capabilities_gate_planner_and_sparse_mask() {
        // T6 (Relay §7): one capability contract (`EXACT_FRONTIER`) drives
        // both the semantic planner and the sparse-head mask gate.
        use crate::vm::VmCapabilities;

        let vocab: Vec<&[u8]> = vec![
            b"<eos>", b"return", b" ", b"user", b" user", b"user.", b"order", b"or",
            b"g.", b"name", b"name;", b"age", b"age;", b";", b".",
        ];
        let pairs: Vec<(&[u8], u32)> =
            vocab.iter().enumerate().map(|(i, &b)| (b, i as u32)).collect();
        let trie = TokenTrie::build(vocab.len(), 0, &pairs);
        let schema = parse_schema_spec(sample_schema_spec()).unwrap();

        // Exact slot (AfterDot): capability present, planner certifies a set.
        let mut vm = TypedPipeVM::new(schema.clone());
        vm.advance_bytes(b"return user.").unwrap();
        assert!(vm.capabilities().contains(VmCapabilities::EXACT_FRONTIER));
        let mut ctrl = SearchController::new(vm, vocab.len(), SearchConfig::default());
        let dec = ctrl.plan_semantic_decision(&trie);
        assert!(dec.is_exact(), "exact slot must classify exactly, got {dec:?}");
        assert!(ctrl.prepare_sparse_mask(&trie) > 0, "sparse mask gate must open on exact slot");

        // Non-exact slot (statement start): opaque, planner unrestricted,
        // sparse mask closed — even though Tier2 could project candidates.
        let vm = TypedPipeVM::new(schema);
        assert!(vm.capabilities().is_opaque());
        let mut ctrl = SearchController::new(vm, vocab.len(), SearchConfig::default());
        assert_eq!(ctrl.plan_semantic_decision(&trie), crate::vm::SemanticDecision::Unrestricted);
        assert_eq!(ctrl.prepare_sparse_mask(&trie), 0);

        // Capability derivation is exactly the VM's exact-slot claim.
        assert_eq!(VmCapabilities::EXACT_FRONTIER.contains(VmCapabilities::EXACT_FRONTIER), true);
        assert_eq!(VmCapabilities::OPAQUE.contains(VmCapabilities::EXACT_FRONTIER), false);
    }

    #[test]
    fn relay_t7_sql_frontier_sweep_matches_oracle_at_every_prefix() {
        // Systematic audit: at EVERY byte prefix of representative queries,
        // the Tier-2 mask must equal the slow-oracle admissible set exactly.
        // Catches frontier-completeness bugs per cursor class (the WhereOp
        // gap fixed in 781b741 was found this way at a single position).
        use crate::sql_vm::{SqlSchema, SqlVM};
        use crate::vm::oracle_acceptable_ids_slow;

        let spec = r#"
            TABLE users id:INT name:TEXT country:TEXT active:INT
            TABLE orders id:INT user_id:INT amount:REAL status:TEXT
        "#;
        let schema = SqlSchema::parse(spec).unwrap();

        let mut vocab: Vec<&[u8]> = vec![b"<eos>"];
        for b in b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.,;()'*=<>!%- " {
            vocab.push(std::slice::from_ref(b));
        }
        for t in [
            &b"SELECT"[..], &b" FROM"[..], &b" WHERE"[..], &b"GROUP"[..], &b" BY"[..],
            &b"ORDER"[..], &b"LIMIT"[..], &b"AND"[..], &b"OR"[..], &b"LIKE"[..],
            &b"COUNT"[..], &b"JOIN"[..], &b"ON"[..], &b"AS"[..], &b"DESC"[..],
            &b"name"[..], &b"country"[..], &b"users"[..], &b"orders"[..], &b"amount"[..],
            &b"active"[..], &b"status"[..], &b"user_id"[..], &b"id"[..], &b"u"[..], &b"o"[..],
            &b" ="[..], &b" >"[..], &b" !="[..], &b">="[..], &b"'US'"[..], &b"'A%'"[..],
            &b"10"[..], &b"  "[..], &b" u"[..], &b" o"[..], &b"u."[..], &b"o."[..],
        ] {
            if !vocab.contains(&t) {
                vocab.push(t);
            }
        }
        let pairs: Vec<(&[u8], u32)> =
            vocab.iter().enumerate().map(|(i, &b)| (b, i as u32)).collect();
        let trie = TokenTrie::build(vocab.len(), 0, &pairs);

        let queries = [
            "SELECT name, country FROM users WHERE country = 'US' AND active > 3 ORDER BY name LIMIT 10;",
            "SELECT users.name FROM users JOIN orders ON users.id = orders.user_id;",
            "SELECT country, COUNT(*) FROM users GROUP BY country;",
            "SELECT name FROM users WHERE name LIKE 'A%' OR country != 'FR';",
            "SELECT status, amount FROM orders WHERE amount >= 9.5;",
        ];
        for q in queries {
            let bytes = q.as_bytes();
            let mut vm = SqlVM::new(schema.clone());
            for pos in 0..=bytes.len() {
                let oracle = oracle_acceptable_ids_slow(&vm, &trie);
                let tier2 = tier2_ids(&vm, &trie);
                assert_eq!(
                    tier2, oracle,
                    "frontier mismatch in {q:?} at prefix {pos} ({:?}):\n  tier2={tier2:?}\n  oracle={oracle:?}\n  tier2-only={:?}\n  oracle-only={:?}",
                    String::from_utf8_lossy(&bytes[..pos]),
                    tier2.iter().filter(|i| !oracle.contains(i)).collect::<Vec<_>>(),
                    oracle.iter().filter(|i| !tier2.contains(i)).collect::<Vec<_>>()
                );
                if pos < bytes.len() {
                    vm.advance_bytes(&bytes[pos..pos + 1]).unwrap_or_else(|e| {
                        panic!("query {q:?} rejected at byte {} ({:?}): {e}", pos, (bytes[pos] as char))
                    });
                }
            }
            assert!(vm.is_complete(), "query must complete: {q:?}");
        }
    }

    #[test]
    fn relay_t7_typedpipe_sweep_matches_oracle_at_every_prefix() {
        use crate::vm::oracle_acceptable_ids_slow;

        let schema = parse_schema_spec(sample_schema_spec()).unwrap();
        let mut vocab: Vec<&[u8]> = vec![b"<eos>"];
        for b in b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.,;(){}:=<>!+-\" \n" {
            vocab.push(std::slice::from_ref(b));
        }
        for t in [
            &b"return"[..], &b"return "[..], &b"let"[..], &b"let "[..], &b"user"[..],
            &b"user."[..], &b"org."[..], &b"billing."[..], &b"currency"[..], &b"currency;"[..],
            &b"name"[..], &b"name;"[..], &b"age"[..], &b"age;"[..], &b"active"[..],
            &b"tag"[..], &b"tag;"[..], &b"if"[..], &b"else"[..], &b"guest"[..],
            &b"\"guest\""[..], &b"plan"[..], &b"email"[..], &b"seats;"[..], &b"total"[..],
            &b"paid"[..], &b"Int"[..], &b"Str"[..], &b"Bool"[..], &b"Float"[..],
            &b" \"guest\""[..], &b" { "[..], &b" } else { "[..],
        ] {
            if !vocab.contains(&t) {
                vocab.push(t);
            }
        }
        let pairs: Vec<(&[u8], u32)> =
            vocab.iter().enumerate().map(|(i, &b)| (b, i as u32)).collect();
        let trie = TokenTrie::build(vocab.len(), 0, &pairs);

        let programs = [
            "return user.name;",
            "return user.org.plan;",
            "let name: Str = user.name;\nreturn name;",
            "let tag: Str = if user.active { user.name } else { \"guest\" };\nreturn tag;",
        ];
        for prog in programs {
            let bytes = prog.as_bytes();
            let mut vm = TypedPipeVM::new(schema.clone());
            for pos in 0..=bytes.len() {
                let oracle = oracle_acceptable_ids_slow(&vm, &trie);
                let tier2 = tier2_ids(&vm, &trie);
                assert_eq!(
                    tier2, oracle,
                    "typedpipe frontier mismatch in {prog:?} at prefix {pos} ({:?}):\n  tier2-only={:?}\n  oracle-only={:?}",
                    String::from_utf8_lossy(&bytes[..pos]),
                    tier2.iter().filter(|i| !oracle.contains(i)).collect::<Vec<_>>(),
                    oracle.iter().filter(|i| !tier2.contains(i)).collect::<Vec<_>>()
                );
                if pos < bytes.len() {
                    // Bytewise advance: every intermediate VM state (including
                    // mid-token partial buffers) gets oracle-checked.
                    vm.advance_bytes(&bytes[pos..pos + 1]).unwrap_or_else(|e| {
                        panic!("program {prog:?} rejected at byte {} ({:?}): {e}", pos, (bytes[pos] as char))
                    });
                }
            }
            assert!(vm.is_complete(), "program must complete: {prog:?}");
        }
    }

    #[test]
    fn blood_effects_capabilities_refinements_and_def_cache() {
        use crate::effects::{CapabilityPolicy, DefCache, EffectSet, ParamRefinement, ToolInvariant};
        use crate::tool_vm::{ParamType, ToolCallVM, ToolParam, ToolSpec};

        let tools = vec![
            ToolSpec::pure(
                "read_file",
                vec![
                    ToolParam::simple("path", ParamType::String, true).with_refinement(
                        ParamRefinement::StringConstraint {
                            prefix: Some("src/".into()),
                            no_path_traversal: true,
                            max_len: Some(32),
                        },
                    ),
                    ToolParam::simple("limit", ParamType::Integer, true).with_refinement(
                        ParamRefinement::IntRange {
                            min: Some(10),
                            max: Some(250),
                        },
                    ),
                ],
            )
            .with_effects(EffectSet::FS_READ)
            .with_fails(vec!["NotFound".into(), "PermissionDenied".into()]),
            ToolSpec::pure(
                "write_file",
                vec![ToolParam::simple("path", ParamType::String, true)],
            )
            .with_effects(EffectSet::FS_WRITE),
            ToolSpec::pure(
                "run_bash",
                vec![ToolParam::simple("cmd", ParamType::String, true)],
            )
            .with_effects(EffectSet::EXEC),
            ToolSpec::pure(
                "calc",
                vec![ToolParam::simple("delta", ParamType::Integer, true).with_refinement(
                    ParamRefinement::IntRange {
                        min: Some(-50),
                        max: Some(-5),
                    },
                )],
            )
            .with_effects(EffectSet::PURE),
        ];

        // 1. Static capability pruning: only FS_READ granted -> `read_file` & `calc` allowed; `write_file` & `run_bash` pruned!
        let read_only = CapabilityPolicy::with_effects(EffectSet::FS_READ);
        let vm = ToolCallVM::with_policy(tools.clone(), &read_only, "", "").unwrap();
        assert_eq!(vm.allowed_tool_names(), vec!["read_file", "calc"]);
        assert!(!vm.can_accept_bytes(b"{\"name\": \"write_file\""));
        assert!(!vm.can_accept_bytes(b"{\"name\": \"run_bash\""));

        // Policy rejecting every tool returns a clear missing-effect error
        let no_write = CapabilityPolicy::with_effects(EffectSet::PURE);
        let err = ToolCallVM::with_policy(vec![tools[1].clone()], &no_write, "", "").unwrap_err();
        assert!(err.contains("fs_write"), "unexpected policy error: {}", err);

        // 2. Byte-level StringConstraint: prefix + no_path_traversal (including Unicode escape bypass!) + max_len
        let mut ok_vm = vm.clone();
        ok_vm
            .advance_bytes(b"{\"name\": \"read_file\", \"arguments\": {\"path\": \"src/main.rs\", \"limit\": 120}}")
            .unwrap();
        assert!(ok_vm.is_complete());

        // Zero-draft burst hint must guide right into required prefix `"src/`!
        let mut hint_vm = vm.clone();
        hint_vm.advance_bytes(b"{\"name\": \"read_file\", \"arguments\": {\"path\": ").unwrap();
        assert_eq!(hint_vm.draft_semantic_hint().as_deref(), Some("\"src/"));

        // Reject wrong prefix, absolute path, `..` traversal, backslash, Unicode-escaped `..`, and max_len overflow!
        for bad in [
            b"{\"name\": \"read_file\", \"arguments\": {\"path\": \"etc/passwd\"".as_slice(),
            b"{\"name\": \"read_file\", \"arguments\": {\"path\": \"/etc/passwd\"".as_slice(),
            b"{\"name\": \"read_file\", \"arguments\": {\"path\": \"src/../secret\"".as_slice(),
            b"{\"name\": \"read_file\", \"arguments\": {\"path\": \"src/\\u002e\\u002e/secret\"".as_slice(),
            b"{\"name\": \"read_file\", \"arguments\": {\"path\": \"src/a\\u0000b\"".as_slice(),
            b"{\"name\": \"read_file\", \"arguments\": {\"path\": \"src/\\\\\"".as_slice(),
            b"{\"name\": \"read_file\", \"arguments\": {\"path\": \"src/012345678901234567890123456789\"".as_slice(),
        ] {
            assert!(
                !vm.can_accept_bytes(bad),
                "expected StringConstraint to reject {:?}",
                std::str::from_utf8(bad)
            );
        }

        // 3. Sound digit-by-digit IntRange [10, 250] and negative range [-50, -5]
        for bad_int in [
            b"{\"name\": \"read_file\", \"arguments\": {\"path\": \"src/a.rs\", \"limit\": -".as_slice(),
            b"{\"name\": \"read_file\", \"arguments\": {\"path\": \"src/a.rs\", \"limit\": 0".as_slice(),
            b"{\"name\": \"read_file\", \"arguments\": {\"path\": \"src/a.rs\", \"limit\": 3}".as_slice(),
            b"{\"name\": \"read_file\", \"arguments\": {\"path\": \"src/a.rs\", \"limit\": 251".as_slice(),
            b"{\"name\": \"read_file\", \"arguments\": {\"path\": \"src/a.rs\", \"limit\": 300".as_slice(),
            b"{\"name\": \"calc\", \"arguments\": {\"delta\": 1".as_slice(),
            b"{\"name\": \"calc\", \"arguments\": {\"delta\": -4}".as_slice(),
            b"{\"name\": \"calc\", \"arguments\": {\"delta\": -51".as_slice(),
        ] {
            assert!(
                !vm.can_accept_bytes(bad_int),
                "expected IntRange to reject {:?}",
                std::str::from_utf8(bad_int)
            );
        }
        // Valid boundary values MUST succeed
        for good_int in [
            b"{\"name\": \"read_file\", \"arguments\": {\"path\": \"src/a.rs\", \"limit\": 10}}".as_slice(),
            b"{\"name\": \"read_file\", \"arguments\": {\"path\": \"src/a.rs\", \"limit\": 250}}".as_slice(),
            b"{\"name\": \"calc\", \"arguments\": {\"delta\": -5}}".as_slice(),
            b"{\"name\": \"calc\", \"arguments\": {\"delta\": -50}}".as_slice(),
        ] {
            let mut gvm = vm.clone();
            gvm.advance_bytes(good_int)
                .unwrap_or_else(|e| panic!("expected valid boundary {:?}, got {}", std::str::from_utf8(good_int), e));
            assert!(gvm.is_complete());
        }

        // 4. Definition-addressed DefCache + Cross-argument ToolInvariants
        let mut cache = DefCache::new(64);
        let mut eval_count = 0usize;
        let r1 = cache.verify_or_insert("  read_file( \"src/a.rs\" , 10 ) ", || {
            eval_count += 1;
            Ok(())
        });
        let r2 = cache.verify_or_insert("read_file( \"src/a.rs\" , 10 )", || {
            eval_count += 1;
            Err("should not run".into())
        });
        assert!(r1.passed && r2.passed);
        assert_eq!(eval_count, 1, "DefCache must memoize whitespace-equivalent canonical definitions");
        assert_eq!(cache.stats().hits, 1);
        assert_eq!(cache.stats().misses, 1);

        let mut raw_args = HashMap::new();
        raw_args.insert("start_line".into(), "20".into());
        raw_args.insert("end_line".into(), "10".into());
        raw_args.insert("old".into(), "\"abc\"".into());
        raw_args.insert("new".into(), "\"abc\"".into());
        assert!(ToolInvariant::IntLe("start_line".into(), "end_line".into()).check_raw_map(&raw_args).is_err());
        assert!(ToolInvariant::DistinctParams("old".into(), "new".into()).check_raw_map(&raw_args).is_err());
    }
}
