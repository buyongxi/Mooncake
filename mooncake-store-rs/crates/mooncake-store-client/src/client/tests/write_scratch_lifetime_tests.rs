use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use mooncake_store_core::{ClientLifecycleState, Result, SegmentName, StoreError};
use mooncake_store_rs_metadata::InMemoryMetadataBackend;
use mooncake_store_rs_transport::{SegmentInfo, TransferProgress, TransferRequest, TransferStatus};
use mooncake_store_test_utils::transport::TestTransport;
use parking_lot::{Condvar, Mutex};

use crate::transport::StoreTransport;
use crate::{
    BandwidthShaping, MooncakeCompatibilityFacade, PlacementPlanner, StoreClient,
    StoreClientBuilder,
};

use super::{
    storage_config_with_bytes, storage_config_with_layout, test_future_expiry_ms,
    ReplicaWriteTarget,
};

const SCRATCH_BYTES: usize = 256;

#[derive(Clone, Copy, PartialEq)]
enum DelayPoint {
    Submit,
    Completion,
    Free,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum FailurePoint {
    Allocate,
    Submit,
    Poll,
    Timeout,
    Free,
}

#[derive(Default)]
struct Gate {
    state: Mutex<(bool, bool)>,
    changed: Condvar,
}

impl Gate {
    fn pause(&self) {
        let mut state = self.state.lock();
        state.0 = true;
        self.changed.notify_all();
        while !state.1 {
            let timeout = self.changed.wait_for(&mut state, Duration::from_secs(10));
            assert!(
                !timeout.timed_out() || state.1,
                "test did not release the delayed transfer"
            );
        }
    }

    fn wait_until_paused(&self) -> bool {
        let mut state = self.state.lock();
        while !state.0 {
            if self
                .changed
                .wait_for(&mut state, Duration::from_secs(10))
                .timed_out()
                && !state.0
            {
                return false;
            }
        }
        true
    }

    fn release(&self) {
        self.state.lock().1 = true;
        self.changed.notify_all();
    }
}

struct SavedWrite {
    source: usize,
    target_id: u64,
    target_offset: u64,
    length: u64,
}

struct DelayedTransport {
    defer_source: AtomicBool,
    pending: Mutex<Option<(u64, Vec<SavedWrite>)>>,
    pending_status: Mutex<TransferStatus>,
    completed_prefix: AtomicUsize,
    cleanup_calls: AtomicUsize,
    inner: TestTransport,
    point: DelayPoint,
    armed: AtomicBool,
    delay_calls: AtomicUsize,
    delay_calls_to_skip: AtomicUsize,
    gate: Arc<Gate>,
    failure: Mutex<Option<FailurePoint>>,
}

impl DelayedTransport {
    fn consume_pending(&self) -> Vec<u8> {
        let mut pending = self.pending.lock();
        let (batch, writes) = pending
            .as_ref()
            .expect("a submitted batch must remain owned");
        let requests = writes
            .iter()
            .map(|write| TransferRequest {
                opcode: mooncake_store_rs_transport::Opcode::Write,
                source: write.source as *mut c_void,
                target_id: write.target_id,
                target_offset: write.target_offset,
                length: write.length,
            })
            .collect::<Vec<_>>();
        // The test releases native source consumption only after the caller
        // has returned and attempted reuse (or destroyed the client).
        let bytes = requests
            .iter()
            .flat_map(|request| {
                unsafe {
                    std::slice::from_raw_parts(request.source.cast::<u8>(), request.length as usize)
                }
                .iter()
                .copied()
            })
            .collect();
        self.inner.submit(*batch, &requests).unwrap();
        pending.take();
        self.defer_source.store(false, Ordering::SeqCst);
        bytes
    }

    fn pause_once(&self, point: DelayPoint) {
        if self.point == point
            && self.delay_calls.fetch_add(1, Ordering::SeqCst)
                == self.delay_calls_to_skip.load(Ordering::SeqCst)
            && self.armed.swap(false, Ordering::SeqCst)
        {
            self.gate.pause();
        }
    }
}

impl StoreTransport for DelayedTransport {
    fn segment_name(&self) -> Result<String> {
        self.inner.segment_name()
    }

    fn rpc_server_address(&self) -> Result<(String, u16)> {
        self.inner.rpc_server_address()
    }

    fn open_segment(&self, name: &str) -> Result<u64> {
        self.inner.open_segment(name)
    }

    fn close_segment(&self, handle: u64) -> Result<()> {
        self.inner.close_segment(handle)
    }

    fn get_segment_info(&self, handle: u64) -> Result<SegmentInfo> {
        self.inner.get_segment_info(handle)
    }

    fn allocate_memory(&self, size: usize, location: &str) -> Result<*mut c_void> {
        self.inner.allocate_memory(size, location)
    }

    fn free_memory(&self, addr: *mut c_void) -> Result<()> {
        self.inner.free_memory(addr)
    }

    fn max_registration_bytes(&self) -> Option<usize> {
        self.inner.max_registration_bytes()
    }

    fn register_memory(&self, addr: *mut c_void, size: usize) -> Result<()> {
        self.inner.register_memory(addr, size)
    }

    fn unregister_memory(&self, addr: *mut c_void, size: usize) -> Result<()> {
        self.inner.unregister_memory(addr, size)
    }

    fn allocate_batch(&self, size: usize) -> Result<u64> {
        if *self.failure.lock() == Some(FailurePoint::Allocate) {
            return Err(StoreError::Transport("injected allocation failure".into()));
        }
        self.inner.allocate_batch(size)
    }

    fn free_batch(&self, batch: u64) -> Result<()> {
        self.cleanup_calls.fetch_add(1, Ordering::SeqCst);
        self.pause_once(DelayPoint::Free);
        self.inner.free_batch(batch)?;
        if *self.failure.lock() == Some(FailurePoint::Free) {
            return Err(StoreError::Transport("injected cleanup failure".into()));
        }
        Ok(())
    }

    fn submit(&self, batch: u64, requests: &[TransferRequest]) -> Result<()> {
        // Consume the source only after another PUT has had a chance to stage
        // its payload. The default TestTransport copies synchronously and
        // otherwise hides reuse of a released scratch reservation.
        self.pause_once(DelayPoint::Submit);
        if self.defer_source.load(Ordering::SeqCst) {
            let mut pending = self.pending.lock();
            assert!(pending.is_none());
            *pending = Some((
                batch,
                requests
                    .iter()
                    .map(|request| SavedWrite {
                        source: request.source as usize,
                        target_id: request.target_id,
                        target_offset: request.target_offset,
                        length: request.length,
                    })
                    .collect(),
            ));
            if *self.failure.lock() == Some(FailurePoint::Submit) {
                return Err(StoreError::Transport(
                    "injected submit failure after acceptance".into(),
                ));
            }
            return Ok(());
        }
        if *self.failure.lock() == Some(FailurePoint::Submit) {
            return Err(StoreError::Transport("injected submit failure".into()));
        }
        self.inner.submit(batch, requests)
    }

    fn task_status(&self, batch: u64, task: usize) -> Result<TransferProgress> {
        if self.pending.lock().is_some() {
            return Ok(TransferProgress {
                status: if task < self.completed_prefix.load(Ordering::SeqCst) {
                    TransferStatus::Completed
                } else {
                    *self.pending_status.lock()
                },
                transferred_bytes: 0,
            });
        }
        self.inner.task_status(batch, task)
    }

    fn overall_status(&self, batch: u64) -> Result<TransferProgress> {
        self.pause_once(DelayPoint::Completion);
        match *self.failure.lock() {
            Some(FailurePoint::Poll) => {
                return Err(StoreError::Transport("injected poll failure".into()))
            }
            Some(FailurePoint::Timeout) => {
                return Ok(TransferProgress {
                    status: TransferStatus::Pending,
                    transferred_bytes: 0,
                })
            }
            _ => {}
        }
        if self.pending.lock().is_some() {
            return Ok(TransferProgress {
                status: *self.pending_status.lock(),
                transferred_bytes: 0,
            });
        }
        self.inner.overall_status(batch)
    }
}

fn clients(point: DelayPoint) -> (StoreClient, StoreClient, Arc<DelayedTransport>) {
    let metadata = Arc::new(InMemoryMetadataBackend::new());
    let base_transport = TestTransport::new("scratch-owner-segment");
    let gate = Arc::new(Gate::default());
    let transport = Arc::new(DelayedTransport {
        defer_source: AtomicBool::new(false),
        pending: Mutex::new(None),
        pending_status: Mutex::new(TransferStatus::Pending),
        completed_prefix: AtomicUsize::new(0),
        cleanup_calls: AtomicUsize::new(0),
        inner: base_transport.peer("scratch-writer-segment"),
        point,
        armed: AtomicBool::new(true),
        delay_calls: AtomicUsize::new(0),
        delay_calls_to_skip: AtomicUsize::new(0),
        gate: gate.clone(),
        failure: Mutex::new(None),
    });
    let owner = StoreClientBuilder::new(metadata.clone(), "scratch-owner")
        .state(ClientLifecycleState::Active)
        .label("storage", "true")
        .segment_name("scratch-owner-segment")
        .transport(Arc::new(base_transport))
        .local_memory(storage_config_with_bytes(4096))
        .build(test_future_expiry_ms())
        .unwrap();
    owner.register_local_memory().unwrap();
    let writer = StoreClientBuilder::new(metadata.clone(), "scratch-writer")
        .state(ClientLifecycleState::Active)
        .label("storage", "false")
        .segment_name("scratch-writer-segment")
        .transport(transport.clone())
        .local_memory(storage_config_with_layout(0, SCRATCH_BYTES, 1))
        .routed_writes(
            PlacementPlanner::new(metadata).require_label("storage", "true"),
            1,
        )
        .bandwidth_shaping(BandwidthShaping::new().max_remote_batch_burst_items(1))
        .request_timeout(Duration::from_secs(15))
        .build(test_future_expiry_ms())
        .unwrap();
    writer.register_local_memory().unwrap();
    (owner, writer, transport)
}

fn overlapping_puts(point: DelayPoint, split_transfers: bool, delay_calls_to_skip: usize) {
    let (owner, writer, transport) = clients(point);
    let gate = &transport.gate;
    transport
        .delay_calls_to_skip
        .store(delay_calls_to_skip, Ordering::SeqCst);
    // Change the request split cap after registration so the scratch pool is
    // still a single region; the 64-byte payload spans four transfer requests.
    if split_transfers {
        transport.inner.set_max_registration_bytes(Some(16));
    }
    let first = [0x31; 64];
    let second = [0xa7; 64];
    let (paused, paused_batches, reserved, first_result, second_result) =
        std::thread::scope(|scope| {
            let first_write = scope.spawn(|| writer.put("first", &first));
            let paused = gate.wait_until_paused();
            let paused_batches = transport.inner.submitted_batch_sizes().len();
            let reserved = writer
                .state
                .lock()
                .memory_ref()
                .unwrap()
                .plan_scratch(&[SCRATCH_BYTES])
                .is_err();
            let second_result = writer.put("second", &second);
            gate.release();
            (
                paused,
                paused_batches,
                reserved,
                first_write.join().unwrap(),
                second_result,
            )
        });
    assert!(paused, "first PUT must reach the controlled delay");
    first_result.expect("first PUT should complete");
    second_result.expect("second PUT should complete while the first is delayed");
    // The synthetic split cap must not change the owner's view of the memory
    // registered before the test enabled request splitting.
    transport.inner.set_max_registration_bytes(None);
    assert_eq!(owner.get("first").unwrap(), first);
    assert_eq!(owner.get("second").unwrap(), second);
    assert!(
        reserved,
        "in-flight PUT must retain its scratch reservation"
    );
    writer
        .state
        .lock()
        .memory_ref()
        .unwrap()
        .plan_scratch(&[SCRATCH_BYTES])
        .expect("completed writes must release all scratch space");
    if split_transfers {
        assert_eq!(paused_batches, delay_calls_to_skip + 1);
        assert!(transport.inner.submitted_batch_sizes().len() >= 8);
    }
}

#[test]
fn concurrent_remote_put_keeps_scratch_until_submit_consumes_it() {
    overlapping_puts(DelayPoint::Submit, false, 0);
}

#[test]
fn concurrent_remote_put_keeps_scratch_until_completion() {
    overlapping_puts(DelayPoint::Completion, false, 0);
}

#[test]
fn chunked_remote_put_keeps_scratch_through_batch_cleanup() {
    overlapping_puts(DelayPoint::Free, true, 0);
}

#[test]
fn chunked_remote_put_keeps_scratch_through_final_batch_cleanup() {
    // Four 16-byte chunks: allow the first three to finish before pausing the
    // final cleanup and trying to reuse the scratch pool from another PUT.
    overlapping_puts(DelayPoint::Free, true, 3);
}

#[test]
fn remote_put_releases_scratch_on_error_return() {
    // This transport does not leave asynchronous I/O behind: even its timeout
    // mode has already copied the payload. This checks reservation cleanup,
    // not the native engines' deferred-cleanup/timeout safety contract.
    for (failure, expected) in [
        (FailurePoint::Allocate, "injected allocation failure"),
        (FailurePoint::Submit, "injected submit failure"),
        (FailurePoint::Poll, "injected poll failure"),
        (FailurePoint::Timeout, "stalled"),
        (FailurePoint::Free, "injected cleanup failure"),
    ] {
        let (owner, mut writer, transport) = clients(DelayPoint::Submit);
        transport.armed.store(false, Ordering::SeqCst);
        writer.transfer_stall_timeout = Duration::from_millis(5);
        let target = ReplicaWriteTarget {
            storage_runtime: owner.runtime_id().clone(),
            segment_name: SegmentName::new("scratch-owner-segment"),
            transport_endpoint: None,
            target_chunks: Vec::new(),
        };
        let reservation = owner
            .allocator
            .lock()
            .reserve_any(owner.runtime_id(), 64)
            .unwrap();
        *transport.failure.lock() = Some(failure);
        let error = writer
            .write_reserved_replicas(&[target], &[reservation], &[7; 64], None)
            .expect_err("the injected transfer failure should reach the caller");
        assert!(
            matches!(&error, StoreError::Transport(message) if message.contains(expected)),
            "expected {failure:?}, got {error:?}"
        );
        *transport.failure.lock() = None;
        // An ambiguous failure must retain the handle until the reaper has
        // checked completion. TestTransport confirms synchronous consumption.
        eventually(|| {
            writer
                .state
                .lock()
                .memory_ref()
                .unwrap()
                .plan_scratch(&[SCRATCH_BYTES])
                .is_ok()
        });
        eventually(|| transport.inner.state.lock().live_batches.is_empty());
    }
}

#[test]
fn registered_remote_put_does_not_reserve_scratch() {
    let (owner, writer, transport) = clients(DelayPoint::Submit);
    transport.armed.store(false, Ordering::SeqCst);
    let scratch = writer
        .state
        .lock()
        .memory_ref()
        .unwrap()
        .plan_scratch(&[SCRATCH_BYTES])
        .unwrap();
    let mut payload = [0x53; 64];
    writer
        .register_buffer(payload.as_mut_ptr().cast(), payload.len())
        .unwrap();
    let result = writer.put_from("registered", payload.as_ptr().cast(), payload.len());
    writer
        .unregister_buffer(payload.as_mut_ptr().cast(), payload.len())
        .unwrap();
    result.expect("registered sources should work with no available scratch space");
    assert_eq!(owner.get("registered").unwrap(), payload);
    drop(scratch);
}

fn eventually(mut condition: impl FnMut() -> bool) {
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while !condition() {
        assert!(
            std::time::Instant::now() < deadline,
            "late PUT was not reclaimed"
        );
        std::thread::yield_now();
    }
}

fn asynchronous_error(
    failure: Option<FailurePoint>,
    status: TransferStatus,
    shutdown: bool,
    split: bool,
) {
    let (owner, mut writer, transport) = clients(DelayPoint::Submit);
    transport.armed.store(false, Ordering::SeqCst);
    transport.defer_source.store(true, Ordering::SeqCst);
    *transport.failure.lock() = failure;
    *transport.pending_status.lock() = status;
    writer.request_timeout_override = Some(Duration::ZERO);
    if split {
        transport.inner.set_max_registration_bytes(Some(16));
        writer.bandwidth_shaping = Some(BandwidthShaping::new().max_remote_batch_burst_items(8));
        transport.completed_prefix.store(1, Ordering::SeqCst);
    }
    let target = ReplicaWriteTarget {
        storage_runtime: owner.runtime_id().clone(),
        segment_name: SegmentName::new("scratch-owner-segment"),
        transport_endpoint: None,
        target_chunks: Vec::new(),
    };
    let reservation = owner
        .allocator
        .lock()
        .reserve_any(owner.runtime_id(), 64)
        .unwrap();
    let error = writer
        .write_reserved_replicas(&[target], &[reservation], &[7; 64], None)
        .unwrap_err();
    assert!(matches!(error, StoreError::Transport(_)));
    let source = transport.pending.lock().as_ref().unwrap().1[0].source;
    // A second full-pool allocation must fail before it can overwrite A.
    assert!(writer
        .state
        .lock()
        .memory_ref()
        .unwrap()
        .plan_scratch(&[SCRATCH_BYTES])
        .is_err());
    assert_eq!(
        transport.cleanup_calls.load(Ordering::SeqCst),
        0,
        "free_batch would invalidate the only late-completion handle"
    );
    *transport.failure.lock() = None;
    if shutdown {
        drop(writer);
        assert!(
            transport
                .inner
                .state
                .lock()
                .registered_memory
                .contains_key(&source),
            "shutdown must preserve the source registration"
        );
        assert_eq!(transport.consume_pending(), vec![7; 64]);
        eventually(|| {
            !transport
                .inner
                .state
                .lock()
                .registered_memory
                .contains_key(&source)
        });
    } else {
        writer.request_timeout_override = Some(Duration::from_secs(15));
        let replacement = [0xa7; SCRATCH_BYTES];
        assert!(writer.put("replacement", &replacement).is_err());
        assert_eq!(transport.consume_pending(), vec![7; 64]);
        eventually(|| {
            writer
                .state
                .lock()
                .memory_ref()
                .unwrap()
                .plan_scratch(&[SCRATCH_BYTES])
                .is_ok()
        });
        writer.put("replacement", &replacement).unwrap();
        transport.inner.set_max_registration_bytes(None);
        assert_eq!(owner.get("replacement").unwrap(), replacement);
    }
    eventually(|| transport.inner.state.lock().live_batches.is_empty());
}

#[test]
fn timed_out_put_retains_source_until_late_consumption() {
    asynchronous_error(None, TransferStatus::Pending, false, false);
}

#[test]
fn polling_error_retains_asynchronous_put() {
    asynchronous_error(
        Some(FailurePoint::Poll),
        TransferStatus::Pending,
        false,
        false,
    );
}

#[test]
fn partially_submitted_put_retains_source() {
    asynchronous_error(
        Some(FailurePoint::Submit),
        TransferStatus::Pending,
        false,
        false,
    );
}

#[test]
fn logical_terminal_status_does_not_release_put_source() {
    for status in [
        TransferStatus::Failed,
        TransferStatus::Canceled,
        TransferStatus::Timeout,
        TransferStatus::Invalid,
    ] {
        asynchronous_error(None, status, false, false);
    }
}

#[test]
fn one_completed_task_does_not_release_sibling_sources() {
    asynchronous_error(None, TransferStatus::Failed, false, true);
}

#[test]
fn client_shutdown_preserves_pending_put_memory_and_registration() {
    asynchronous_error(None, TransferStatus::Pending, true, false);
}
