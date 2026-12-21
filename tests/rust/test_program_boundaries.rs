//! Public compatibility and binding order without access to the ledger.
#![cfg(all(feature = "cpu", feature = "ready"))]

use serde_json::json;
use vllm_router_rs::admission;
use vllm_router_rs::program_scheduling::{
    ProgramBindingCandidate, ProgramBindingStrategy, ProgramBindings, ProgramIdentity,
    ProgramTarget,
};

fn identity(pool: &str, name: &str) -> ProgramIdentity {
    ProgramIdentity::from_request(
        None,
        Some(&json!({"vllm_xargs":{"agentic_context":{
            "program_id":name, "expected_resume":true
        }}})),
        Some(pool),
    )
    .unwrap()
    .unwrap()
}

fn targets() -> [ProgramTarget; 2] {
    ["b", "a"].map(|name| ProgramTarget {
        id: name.into(),
        base_url: format!("http://{name}"),
        dp_rank: None,
    })
}

#[test]
fn standalone_bindings_keep_legacy_imports_and_model_scoped_cursors() {
    let mut bindings: ProgramBindings =
        admission::ProgramBindings::new(ProgramBindingStrategy::ProgramRoundRobin, 160);
    let candidates = targets().map(|rank| ProgramBindingCandidate {
        target_id: rank.id,
        accounted_programs: 0,
        accounted_tokens: 0.0,
        capacity_tokens: None,
        kv_pressure: 0.0,
        immediately_admissible: true,
    });
    let id = identity("pool", "one");
    assert_eq!(bindings.bind(&id, &candidates, None).as_deref(), Some("a"));
    assert_eq!(bindings.bind(&id, &candidates, None).as_deref(), Some("a"));
    let other = identity("other", "one");
    assert_eq!(
        bindings.bind(&other, &candidates, None).as_deref(),
        Some("a")
    );
    assert_eq!(bindings.release(&id).as_deref(), Some("a"));
    assert_eq!(bindings.bind(&id, &candidates, None).as_deref(), Some("b"));
    assert_eq!(bindings.binding(&other), Some("a"));
}
