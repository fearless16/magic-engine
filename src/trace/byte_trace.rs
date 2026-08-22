use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};

#[cfg(test)]
use std::collections::HashMap;

#[cfg(test)]
use std::thread::ThreadId;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct TokenContext {
    pub token_index: usize,
    pub token_id: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ByteTraceEvent {
    pub token: Option<TokenContext>,
    pub tensor: String,
    pub tensor_offset: u64,
    pub bytes: u64,
}

impl ByteTraceEvent {
    pub fn end_offset(&self) -> u64 {
        self.tensor_offset
            .checked_add(self.bytes)
            .expect("byte trace range overflow")
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RequiredByteRegion {
    pub tensor: String,
    pub tensor_offset: u64,
    pub bytes: u64,
}

impl RequiredByteRegion {
    pub fn end_offset(&self) -> u64 {
        self.tensor_offset
            .checked_add(self.bytes)
            .expect("required byte region overflow")
    }
}

#[derive(Debug, Default)]
struct TraceState {
    events: Vec<ByteTraceEvent>,
    current_token: Option<TokenContext>,
}

#[cfg(not(test))]
static TRACE_STATE: OnceLock<Mutex<TraceState>> = OnceLock::new();

#[cfg(test)]
static TEST_TRACE_STATE: OnceLock<Mutex<HashMap<ThreadId, TraceState>>> = OnceLock::new();

pub fn init() {
    with_state_mut(|state| {
        state.events.clear();
        state.current_token = None;
    });
}

pub fn begin_token(token_index: usize, token_id: usize) {
    let active = current_token();

    assert!(
        active.is_none(),
        "byte trace token already active: {active:?}"
    );

    with_state_mut(|state| {
        state.current_token = Some(TokenContext {
            token_index,
            token_id,
        });
    });
}

pub fn end_token() -> TokenContext {
    let active = current_token();

    let Some(token) = active else {
        panic!("byte trace has no active token");
    };

    with_state_mut(|state| {
        state.current_token = None;
    });

    token
}

pub fn current_token() -> Option<TokenContext> {
    with_state(|state| state.current_token)
}

pub fn record(tensor: &str, tensor_offset: u64, bytes: u64) {
    assert!(
        !tensor.is_empty(),
        "byte trace tensor name must not be empty"
    );

    assert!(bytes > 0, "byte trace size must be greater than zero");

    tensor_offset
        .checked_add(bytes)
        .expect("byte trace range overflow");

    with_state_mut(|state| {
        state.events.push(ByteTraceEvent {
            token: state.current_token,
            tensor: tensor.to_string(),
            tensor_offset,
            bytes,
        });
    });
}

pub fn events() -> Vec<ByteTraceEvent> {
    with_state(|state| state.events.clone())
}

pub fn event_count() -> usize {
    with_state(|state| state.events.len())
}

pub fn total_bytes() -> u64 {
    total_bytes_from_events(&events())
}

pub fn tokens() -> Vec<TokenContext> {
    let mut tokens = BTreeMap::<usize, usize>::new();

    for event in events() {
        let Some(token) = event.token else {
            continue;
        };

        if let Some(existing_token_id) = tokens.insert(token.token_index, token.token_id) {
            assert_eq!(
                existing_token_id, token.token_id,
                "token index {} was recorded with multiple token ids",
                token.token_index
            );
        }
    }

    tokens
        .into_iter()
        .map(|(token_index, token_id)| TokenContext {
            token_index,
            token_id,
        })
        .collect()
}

pub fn events_for_token(token_index: usize) -> Vec<ByteTraceEvent> {
    events()
        .into_iter()
        .filter(|event| {
            event
                .token
                .is_some_and(|token| token.token_index == token_index)
        })
        .collect()
}

pub fn event_count_for_token(token_index: usize) -> usize {
    events_for_token(token_index).len()
}

pub fn total_bytes_for_token(token_index: usize) -> u64 {
    total_bytes_from_events(&events_for_token(token_index))
}

pub fn unique_regions() -> Vec<RequiredByteRegion> {
    regions_from_events(&events())
}

pub fn unique_bytes() -> u64 {
    total_region_bytes(&unique_regions())
}

pub fn unique_regions_for_token(token_index: usize) -> Vec<RequiredByteRegion> {
    regions_from_events(&events_for_token(token_index))
}

pub fn unique_bytes_for_token(token_index: usize) -> u64 {
    total_region_bytes(&unique_regions_for_token(token_index))
}

pub fn print_summary() {
    let regions = unique_regions();

    println!();
    println!("required logical byte regions");
    println!("=============================");

    for region in &regions {
        println!(
            "{}: tensor_bytes={}..{} bytes={}",
            region.tensor,
            region.tensor_offset,
            region.end_offset(),
            region.bytes
        );
    }

    println!();
    println!("raw accesses: {}", event_count());
    println!("raw bytes required: {}", total_bytes());
    println!("unique logical bytes required: {}", unique_bytes());
}

pub fn print_token_summary() {
    println!();
    println!("required logical bytes by token");
    println!("===============================");

    for token in tokens() {
        println!();
        println!(
            "token_index={} token_id={}",
            token.token_index, token.token_id
        );

        let regions = unique_regions_for_token(token.token_index);

        for region in &regions {
            println!(
                "  {}: tensor_bytes={}..{} bytes={}",
                region.tensor,
                region.tensor_offset,
                region.end_offset(),
                region.bytes
            );
        }

        println!(
            "  raw_accesses={}",
            event_count_for_token(token.token_index)
        );

        println!("  raw_bytes={}", total_bytes_for_token(token.token_index));

        println!(
            "  unique_bytes={}",
            unique_bytes_for_token(token.token_index)
        );
    }
}

fn total_bytes_from_events(events: &[ByteTraceEvent]) -> u64 {
    events.iter().fold(0_u64, |total, event| {
        total
            .checked_add(event.bytes)
            .expect("byte trace total overflow")
    })
}

fn total_region_bytes(regions: &[RequiredByteRegion]) -> u64 {
    regions.iter().fold(0_u64, |total, region| {
        total
            .checked_add(region.bytes)
            .expect("unique byte trace total overflow")
    })
}

fn regions_from_events(events: &[ByteTraceEvent]) -> Vec<RequiredByteRegion> {
    let mut by_tensor: BTreeMap<String, Vec<(u64, u64)>> = BTreeMap::new();

    for event in events {
        let end_offset = event.end_offset();

        by_tensor
            .entry(event.tensor.clone())
            .or_default()
            .push((event.tensor_offset, end_offset));
    }

    let mut regions = Vec::new();

    for (tensor, mut ranges) in by_tensor {
        ranges.sort_unstable_by_key(|range| range.0);

        let mut ranges = ranges.into_iter();

        let Some((mut current_start, mut current_end)) = ranges.next() else {
            continue;
        };

        for (start, end) in ranges {
            if start <= current_end {
                current_end = current_end.max(end);
                continue;
            }

            regions.push(RequiredByteRegion {
                tensor: tensor.clone(),
                tensor_offset: current_start,
                bytes: current_end - current_start,
            });

            current_start = start;
            current_end = end;
        }

        regions.push(RequiredByteRegion {
            tensor,
            tensor_offset: current_start,
            bytes: current_end - current_start,
        });
    }

    regions
}

#[cfg(not(test))]
fn trace_state() -> &'static Mutex<TraceState> {
    TRACE_STATE.get_or_init(|| Mutex::new(TraceState::default()))
}

#[cfg(not(test))]
fn with_state<R>(f: impl FnOnce(&TraceState) -> R) -> R {
    let guard = trace_state().lock().expect("byte trace mutex poisoned");

    f(&guard)
}

#[cfg(not(test))]
fn with_state_mut<R>(f: impl FnOnce(&mut TraceState) -> R) -> R {
    let mut guard = trace_state().lock().expect("byte trace mutex poisoned");

    f(&mut guard)
}

#[cfg(test)]
fn current_test_thread() -> ThreadId {
    std::thread::current().id()
}

#[cfg(test)]
fn test_trace_state() -> &'static Mutex<HashMap<ThreadId, TraceState>> {
    TEST_TRACE_STATE.get_or_init(|| Mutex::new(HashMap::new()))
}

#[cfg(test)]
fn with_state<R>(f: impl FnOnce(&TraceState) -> R) -> R {
    let thread_id = current_test_thread();

    let guard = test_trace_state()
        .lock()
        .expect("byte trace test mutex poisoned");

    let empty = TraceState::default();
    let state = guard.get(&thread_id).unwrap_or(&empty);

    f(state)
}

#[cfg(test)]
fn with_state_mut<R>(f: impl FnOnce(&mut TraceState) -> R) -> R {
    let thread_id = current_test_thread();

    let mut guard = test_trace_state()
        .lock()
        .expect("byte trace test mutex poisoned");

    let state = guard.entry(thread_id).or_default();

    f(state)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_tensor_relative_byte_range() {
        init();

        record("embedding.weight", 24, 8);

        assert_eq!(
            events(),
            vec![ByteTraceEvent {
                token: None,
                tensor: "embedding.weight".to_string(),
                tensor_offset: 24,
                bytes: 8,
            }]
        );

        assert_eq!(event_count(), 1);
        assert_eq!(total_bytes(), 8);
    }

    #[test]
    fn preserves_access_order() {
        init();

        record("a.weight", 0, 8);
        record("b.weight", 16, 4);
        record("a.weight", 8, 8);

        let events = events();

        assert_eq!(events.len(), 3);

        assert_eq!(events[0].tensor, "a.weight");
        assert_eq!(events[0].tensor_offset, 0);

        assert_eq!(events[1].tensor, "b.weight");
        assert_eq!(events[1].tensor_offset, 16);

        assert_eq!(events[2].tensor, "a.weight");
        assert_eq!(events[2].tensor_offset, 8);
    }

    #[test]
    fn begin_token_attaches_context_to_events() {
        init();

        begin_token(0, 42);

        record("embedding.weight", 16, 8);
        record("layer.weight", 0, 16);

        assert_eq!(
            current_token(),
            Some(TokenContext {
                token_index: 0,
                token_id: 42,
            })
        );

        let events = events();

        assert_eq!(events.len(), 2);

        assert_eq!(
            events[0].token,
            Some(TokenContext {
                token_index: 0,
                token_id: 42,
            })
        );

        assert_eq!(
            events[1].token,
            Some(TokenContext {
                token_index: 0,
                token_id: 42,
            })
        );

        assert_eq!(
            end_token(),
            TokenContext {
                token_index: 0,
                token_id: 42,
            }
        );

        assert_eq!(current_token(), None);
    }

    #[test]
    fn separates_multiple_token_steps() {
        init();

        begin_token(0, 10);
        record("embedding.weight", 0, 8);
        record("dense.weight", 0, 16);
        end_token();

        begin_token(1, 20);
        record("embedding.weight", 16, 8);
        record("dense.weight", 0, 16);
        end_token();

        assert_eq!(
            tokens(),
            vec![
                TokenContext {
                    token_index: 0,
                    token_id: 10,
                },
                TokenContext {
                    token_index: 1,
                    token_id: 20,
                },
            ]
        );

        let token_zero = events_for_token(0);
        let token_one = events_for_token(1);

        assert_eq!(token_zero.len(), 2);
        assert_eq!(token_one.len(), 2);

        assert_eq!(token_zero[0].tensor_offset, 0);
        assert_eq!(token_one[0].tensor_offset, 16);
    }

    #[test]
    fn calculates_per_token_byte_totals() {
        init();

        begin_token(0, 10);
        record("embedding.weight", 0, 8);
        record("dense.weight", 0, 16);
        end_token();

        begin_token(1, 20);
        record("embedding.weight", 8, 8);
        record("dense.weight", 0, 16);
        end_token();

        assert_eq!(event_count_for_token(0), 2);
        assert_eq!(event_count_for_token(1), 2);

        assert_eq!(total_bytes_for_token(0), 24);
        assert_eq!(total_bytes_for_token(1), 24);

        assert_eq!(unique_bytes_for_token(0), 24);
        assert_eq!(unique_bytes_for_token(1), 24);

        /*
        Across both tokens:

        embedding:
            0..8
            8..16

        merges into:
            0..16

        dense:
            same 0..16 used twice

        Overall unique:
            16 + 16 = 32 bytes
        */
        assert_eq!(unique_bytes(), 32);
    }

    #[test]
    fn merges_overlapping_ranges() {
        init();

        record("a.weight", 0, 8);
        record("a.weight", 4, 8);

        assert_eq!(
            unique_regions(),
            vec![RequiredByteRegion {
                tensor: "a.weight".to_string(),
                tensor_offset: 0,
                bytes: 12,
            }]
        );

        assert_eq!(total_bytes(), 16);
        assert_eq!(unique_bytes(), 12);
    }

    #[test]
    fn merges_adjacent_ranges() {
        init();

        record("a.weight", 0, 8);
        record("a.weight", 8, 8);
        record("a.weight", 16, 8);

        assert_eq!(
            unique_regions(),
            vec![RequiredByteRegion {
                tensor: "a.weight".to_string(),
                tensor_offset: 0,
                bytes: 24,
            }]
        );

        assert_eq!(unique_bytes(), 24);
    }

    #[test]
    fn keeps_disconnected_ranges_separate() {
        init();

        record("a.weight", 0, 8);
        record("a.weight", 16, 8);

        assert_eq!(
            unique_regions(),
            vec![
                RequiredByteRegion {
                    tensor: "a.weight".to_string(),
                    tensor_offset: 0,
                    bytes: 8,
                },
                RequiredByteRegion {
                    tensor: "a.weight".to_string(),
                    tensor_offset: 16,
                    bytes: 8,
                },
            ]
        );

        assert_eq!(unique_bytes(), 16);
    }

    #[test]
    fn repeated_identical_access_counts_once_as_unique_bytes() {
        init();

        record("a.weight", 0, 16);
        record("a.weight", 0, 16);
        record("a.weight", 0, 16);

        assert_eq!(event_count(), 3);
        assert_eq!(total_bytes(), 48);
        assert_eq!(unique_bytes(), 16);
    }

    #[test]
    fn same_tensor_can_have_different_regions_per_token() {
        init();

        begin_token(0, 1);
        record("embedding.weight", 0, 8);
        end_token();

        begin_token(1, 2);
        record("embedding.weight", 8, 8);
        end_token();

        assert_eq!(
            unique_regions_for_token(0),
            vec![RequiredByteRegion {
                tensor: "embedding.weight".to_string(),
                tensor_offset: 0,
                bytes: 8,
            }]
        );

        assert_eq!(
            unique_regions_for_token(1),
            vec![RequiredByteRegion {
                tensor: "embedding.weight".to_string(),
                tensor_offset: 8,
                bytes: 8,
            }]
        );
    }

    #[test]
    fn init_clears_events_and_active_token() {
        init();

        begin_token(0, 7);
        record("a.weight", 0, 8);

        assert_eq!(event_count(), 1);
        assert!(current_token().is_some());

        init();

        assert!(events().is_empty());
        assert_eq!(event_count(), 0);
        assert_eq!(total_bytes(), 0);
        assert_eq!(unique_bytes(), 0);
        assert_eq!(current_token(), None);
    }

    #[test]
    #[should_panic(expected = "byte trace token already active")]
    fn rejects_nested_token_boundaries() {
        init();

        begin_token(0, 1);
        begin_token(1, 2);
    }

    #[test]
    #[should_panic(expected = "byte trace has no active token")]
    fn rejects_end_token_without_begin_token() {
        init();

        end_token();
    }

    #[test]
    #[should_panic(expected = "byte trace size must be greater than zero")]
    fn rejects_zero_length_access() {
        init();

        record("a.weight", 0, 0);
    }

    #[test]
    #[should_panic(expected = "byte trace range overflow")]
    fn rejects_range_overflow() {
        init();

        record("a.weight", u64::MAX, 1);
    }
}
