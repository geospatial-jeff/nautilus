//! The documents of the three target jobs, which the Python side writes and the planner reads.

use nautilus_core::plan::{Literal, Node, Plan};

fn read(name: &str) -> String {
    std::fs::read_to_string(format!("{}/tests/plans/{name}.json", env!("CARGO_MANIFEST_DIR"))).unwrap()
}

#[test]
fn the_target_jobs_can_be_written_as_plans() {
    for name in ["parquet", "zarr", "season"] {
        let plan = Plan::from_json(&read(name)).unwrap();
        let again = serde_json::to_string(&plan).unwrap();
        assert_eq!(Plan::from_json(&again).unwrap(), plan, "{name}");
        // Nothing of the document may be ignored: a field that the reader does not know would change the result.
        let document: serde_json::Value = serde_json::from_str(&read(name)).unwrap();
        assert_eq!(serde_json::to_value(&plan).unwrap(), document, "{name}");
    }
}

#[test]
fn both_outputs_of_the_season_share_one_scan() {
    let plan = Plan::from_json(&read("season")).unwrap();
    let source = |mut at: usize| {
        while let Some(input) = plan.nodes[at].input() {
            at = input;
        }
        at
    };
    assert_eq!(plan.outputs.iter().map(|o| source(o.input)).collect::<Vec<_>>(), [0, 0]);
    assert!(matches!(plan.nodes[0], Node::ReadCog { .. }));
}

#[test]
fn a_plan_that_this_engine_does_not_know_is_refused() {
    let refused = |from: &str, to: &str| Plan::from_json(&read("parquet").replace(from, to)).unwrap_err().message;
    assert!(refused("\"version\": 1", "\"version\": 2").contains("version 2"));
    assert!(refused("\"input\": 0", "\"input\": 1").contains("before its input"));
    assert!(refused("\"keys\"", "\"sort\": true, \"keys\"").contains("sort"));
    assert!(refused("\"input\": 1", "\"input\": 7").contains("no node 7"));
}

#[test]
fn a_literal_comes_back_as_the_number_it_was() {
    let numbers =
        [0.1, 1.8233521453552415, 5.0, -0.0, f64::MAX, f64::NAN, f64::INFINITY, f64::NEG_INFINITY].map(Literal::Float);
    for literal in numbers.into_iter().chain([i64::MIN, 0, i64::MAX].map(Literal::Int)).chain([Literal::Bool(true)]) {
        let written = serde_json::to_string(&literal).unwrap();
        let read: Literal = serde_json::from_str(&written).unwrap();
        // NaN is not equal to itself.
        assert_eq!(format!("{read:?}"), format!("{literal:?}"), "{written}");
    }
    assert_eq!(serde_json::to_string(&Literal::Float(f64::NAN)).unwrap(), "\"NaN\"");
    for refused in ["null", "\"nan\"", "9223372036854775808"] {
        assert!(serde_json::from_str::<Literal>(refused).is_err(), "{refused}");
    }
}
