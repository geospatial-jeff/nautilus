//! A graph in which every split carries one value, its rank, and state is held both in the scan and by owners.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Duration;

use arrow::array::{RecordBatch, UInt64Array};
use nautilus_core::physical::StateCost;
use nautilus_core::*;
use nautilus_runtime::Graph;
use nautilus_store::Store;

/// Bytes that every instance pays for each group.
pub const STATE: u64 = 10;
/// Bytes that every split pays.
pub const SPLIT: u64 = 100;
const OWNERS: usize = 3;

/// Which group each split belongs to, and how wild the delays are.
#[derive(Clone, Debug)]
pub struct Job {
    pub group_of_rank: Vec<u32>,
    pub threads: usize,
    pub delay_us: u64,
    pub seed: u64,
}

impl Job {
    fn groups(&self) -> impl Iterator<Item = (u32, Rank, Rank)> {
        let mut spans = BTreeMap::new();
        for (rank, group) in self.group_of_rank.iter().enumerate() {
            spans.entry(*group).or_insert((rank as Rank, 0)).1 = rank as Rank + 1;
        }
        spans.into_iter().map(|(group, (opens, closes))| (group, opens, closes))
    }

    /// What the state of all groups costs at the rank where most is open, with one split.
    #[allow(dead_code)] // each test file compiles this module for itself
    pub fn smallest_limit(&self) -> u64 {
        let state = (self.threads as u64 + 1 + OWNERS as u64) * STATE;
        let open = |rank| self.groups().filter(|(_, opens, closes)| (*opens..*closes).contains(&rank)).count() as u64;
        (0..self.group_of_rank.len() as Rank).map(|rank| open(rank) * state + SPLIT).max().unwrap_or(0)
    }

    pub fn graph(&self) -> Graph {
        let closes: Arc<BTreeMap<u32, Rank>> =
            Arc::new(self.groups().map(|(group, _, closes)| (group, closes)).collect());
        let end = self.group_of_rank.len() as Rank;
        let delay = Delay { most_us: self.delay_us, next: Arc::new(AtomicU64::new(self.seed | 1)) };
        let held = || Held { closes: closes.clone(), closed: 0, values: BTreeMap::new(), delay: delay.clone() };
        let stage = |name, keyed, instances| Stage { name, keyed, instances };
        let keeper = |output| Box::new(Keeper { held: held(), output }) as Box<dyn Operator>;
        let state_bytes = (self.threads as u64 + 1 + OWNERS as u64) * STATE;
        let split = |rank| Split { item: rank as u32, blocks: vec![0], reads: vec![], decoded_bytes: SPLIT };
        let group_of_item: Arc<[u32]> = self.group_of_rank.clone().into();
        let scan = |_| Box::new(Scan { held: held(), group_of_item: group_of_item.clone() }) as Box<dyn Operator>;
        Graph {
            splits: (0..self.group_of_rank.len()).map(split).collect(),
            stages: vec![
                stage("scan", false, (0..self.threads).map(scan).collect()),
                stage("state", true, std::iter::once(0).chain([1; OWNERS]).map(keeper).collect()),
                stage("encode", false, (0..self.threads).map(|_| Box::new(Pass(delay.clone())) as _).collect()),
                stage(
                    "sink",
                    true,
                    (0..2).map(|output| Box::new(Collect { output, end, parts: vec![] }) as _).collect(),
                ),
            ],
            closes: closes.values().copied().collect(),
            state: self.groups().map(|(_, opens, closes)| StateCost { opens, closes, bytes: state_bytes }).collect(),
            fixed_bytes: 0,
            outputs: 2,
            store: Store::new(1),
        }
    }
}

/// Sleeps for a random time, so that frames overtake each other in as many ways as possible.
#[derive(Clone)]
struct Delay {
    most_us: u64,
    next: Arc<AtomicU64>,
}
impl Delay {
    fn wait(&self) {
        let n = self.next.fetch_add(0x9e37_79b9_7f4a_7c15, Relaxed);
        let n = (n ^ (n >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        if self.most_us > 0 && n % 3 != 0 {
            std::thread::sleep(Duration::from_micros((n >> 33) % self.most_us));
        }
    }
}

/// The values of open groups. A value that comes after its group has closed is an error of the runtime.
struct Held {
    closes: Arc<BTreeMap<u32, Rank>>,
    closed: Rank,
    values: BTreeMap<u32, Vec<u64>>,
    delay: Delay,
}
impl Held {
    fn add(&mut self, group: u32, values: &[u64]) -> Result<()> {
        if self.closes[&group] <= self.closed {
            return Err(Error::internal(format!("{values:?} came after group {group} had closed")));
        }
        self.values.entry(group).or_default().extend(values);
        Ok(())
    }
    /// The groups that close, with a lease for each, also for those of which nothing was seen.
    fn close(&mut self, mark: Rank, out: &dyn Out) -> Vec<State> {
        let closing = self.closes.iter().filter(|(_, rank)| (self.closed + 1..=mark).contains(rank));
        let states = closing.map(|(group, _)| State {
            group: *group,
            block: None,
            columns: vec![u64::values(self.values.remove(group).unwrap_or_default())],
            lease: out.lease(STATE),
        });
        let states = states.collect();
        self.closed = mark;
        states
    }
}

/// Keeps the value of a split until its group closes, and sends it to an owner at once: the two ways in which state
/// is held.
struct Scan {
    held: Held,
    group_of_item: Arc<[u32]>,
}
impl Operator for Scan {
    fn on_data(&mut self, _: usize, payload: Payload, out: &dyn Out) -> Result<()> {
        let Payload::Split(split) = payload else { panic!("{payload:?}") };
        self.held.delay.wait();
        let item = split.split.item;
        let (group, value) = (self.group_of_item[item as usize], item as u64);
        self.held.add(group, &[value])?;
        let state = State { group, block: None, columns: vec![u64::values(vec![value])], lease: Lease::none() };
        out.send(To::Instance { stage: 1, instance: 1 + item as usize % OWNERS }, 1, Payload::State(state))
    }
    fn on_advance(&mut self, mark: Rank, out: &dyn Out) -> Result<()> {
        self.held.delay.wait();
        for state in self.held.close(mark, out) {
            out.send(To::Instance { stage: 1, instance: 0 }, 0, Payload::State(state))?;
        }
        Ok(())
    }
}

/// The merger of what the scan held (output 0), or an owner of what it sent at once (output 1).
struct Keeper {
    held: Held,
    output: usize,
}
impl Operator for Keeper {
    fn on_data(&mut self, output: usize, payload: Payload, _: &dyn Out) -> Result<()> {
        let Payload::State(state) = payload else { panic!("{payload:?}") };
        assert_eq!(output, self.output);
        self.held.delay.wait();
        self.held.add(state.group, u64::slice(&state.columns[0]).unwrap())
    }
    fn on_advance(&mut self, mark: Rank, out: &dyn Out) -> Result<()> {
        self.held.delay.wait();
        for State { group, columns, lease, .. } in self.held.close(mark, out) {
            let values = u64::slice(&columns[0]).unwrap();
            let groups = vec![group as u64; values.len()];
            let data = ResultData::Table(table(groups, values.to_vec()));
            out.send(To::Any { stage: 2 }, self.output, Payload::Result(ResultPart { data, lease }))?;
        }
        Ok(())
    }
}

struct Pass(Delay);
impl Operator for Pass {
    fn on_data(&mut self, output: usize, payload: Payload, out: &dyn Out) -> Result<()> {
        let Payload::Result(ResultPart { data: ResultData::Table(table), .. }) = payload else { panic!("{payload:?}") };
        self.0.wait();
        out.send(To::Instance { stage: 3, instance: output }, output, Payload::Encoded(Encoded::Table(table)))
    }
    fn on_advance(&mut self, _: Rank, _: &dyn Out) -> Result<()> {
        Ok(())
    }
}

struct Collect {
    output: usize,
    end: Rank,
    parts: Vec<RecordBatch>,
}
impl Operator for Collect {
    fn on_data(&mut self, _: usize, payload: Payload, _: &dyn Out) -> Result<()> {
        let Payload::Encoded(Encoded::Table(table)) = payload else { panic!("{payload:?}") };
        self.parts.push(table);
        Ok(())
    }
    fn on_advance(&mut self, mark: Rank, out: &dyn Out) -> Result<()> {
        if mark == self.end {
            let column = |at| self.parts.iter().flat_map(|p| values(p, at)).collect();
            out.publish(self.output, table(column(0), column(1)));
        }
        Ok(())
    }
}

fn table(groups: Vec<u64>, values: Vec<u64>) -> RecordBatch {
    let columns = [("group", UInt64Array::from(groups)), ("value", UInt64Array::from(values))];
    RecordBatch::try_from_iter(columns.map(|(name, column)| (name, Arc::new(column) as _))).unwrap()
}

/// A column of a published table.
pub fn values(table: &RecordBatch, column: usize) -> Vec<u64> {
    table.column(column).as_any().downcast_ref::<UInt64Array>().unwrap().values().to_vec()
}
