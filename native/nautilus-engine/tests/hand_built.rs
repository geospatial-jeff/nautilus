//! The planner's plans for the season and the Zarr job equal the ones written by hand, in everything that `Debug` shows:
//! the order and size of every split, the expressions, the layouts, the closing ranks and the state.

mod common;

use common::{Files, document, plan, season, weather};
use nautilus_core::physical::PhysicalPlan;
use nautilus_core::plan::Constant;
use nautilus_engine::hand_built;
use serde_json::{Value, json};

fn by_hand(job: &str, arguments: &Value, constants: &[Constant], files: &Files) -> PhysicalPlan {
    let mut plan = hand_built::plan(job, &arguments.to_string(), constants, files, 12).unwrap();
    // The planner calls an output by its path.
    for output in &mut plan.outputs {
        output.name = match &*output.name {
            "monthly" => "monthly.zarr".into(),
            "weekly" => "field_week.parquet".into(),
            other => other.into(),
        };
    }
    plan
}

#[test]
fn the_season() {
    for scenes in [1, 13, 64] {
        let mut files = Files::default();
        let constants = season(scenes, &mut files);
        let document = document("season");
        let window = &document["nodes"][0]["read_cog"]["window"];
        let arguments = json!({"window": window, "monthly": "monthly.zarr", "weekly": "field_week.parquet"});
        let expected = by_hand("season", &arguments, &constants, &files);
        let found = plan(&document, &constants, &files, 12).unwrap();
        assert_eq!(format!("{found:#?}"), format!("{expected:#?}"), "{scenes} scenes");
    }
}

#[test]
fn the_mean_per_latitude() {
    let mut files = Files::default();
    weather(&mut files, [240, 721, 1440], 1);
    let arguments = json!({"path": "input.zarr"});
    let expected = by_hand("zarr", &arguments, &[], &files);
    let found = plan(&document("zarr"), &[], &files, 12).unwrap();
    assert_eq!(format!("{found:#?}"), format!("{expected:#?}"));
}
