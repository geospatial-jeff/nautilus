//! The documents of the three target jobs, which the Python side writes and the planner reads.

use nautilus_core::plan::{Node, Plan};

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
