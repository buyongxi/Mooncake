//! Opt-in native TCP/RDMA check. Submission is gated at the transport boundary
//! until after the caller's deadline; the eventual copy uses the native engine.
//! This does not simulate a posted WR timeout or a physical link outage.

use std::collections::BTreeSet;
use std::ffi::c_void;
use std::sync::Arc;
use std::time::{Duration, Instant};

use mooncake_store_core::{ClientLifecycleState, Result, SegmentName};
use mooncake_store_rs_metadata::InMemoryMetadataBackend;
use mooncake_store_rs_transport::{
    ClassicEngineConfig, ClassicTransportProtocol, Opcode, SegmentInfo, TransferProgress,
    TransferRequest, TransferStatus,
};
use parking_lot::Mutex;

use crate::{
    ClassicTeTransportFactory, MooncakeCompatibilityFacade, StoreClientBuilder, StoreTransport,
    StoreTransportFactory,
};

use super::{storage_config_with_layout, test_future_expiry_ms, ReplicaWriteTarget};

struct DeferredWrite {
    batch: u64,
    source: usize,
    target_id: u64,
    target_offset: u64,
    length: u64,
    submitted: bool,
}

struct GatedNativeTransport {
    inner: Arc<dyn StoreTransport>,
    pending: Mutex<Option<DeferredWrite>>,
    registrations: Mutex<BTreeSet<usize>>,
}

impl GatedNativeTransport {
    fn release(&self) {
        let mut pending = self.pending.lock();
        let write = pending.as_mut().unwrap();
        self.inner
            .submit(
                write.batch,
                &[TransferRequest {
                    opcode: Opcode::Write,
                    source: write.source as *mut c_void,
                    target_id: write.target_id,
                    target_offset: write.target_offset,
                    length: write.length,
                }],
            )
            .unwrap();
        write.submitted = true;
    }
}

impl StoreTransport for GatedNativeTransport {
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
    fn local_segment_descriptor(&self) -> Result<Option<String>> {
        self.inner.local_segment_descriptor()
    }
    fn register_memory(&self, addr: *mut c_void, size: usize) -> Result<()> {
        self.inner.register_memory(addr, size)?;
        self.registrations.lock().insert(addr as usize);
        Ok(())
    }
    fn unregister_memory(&self, addr: *mut c_void, size: usize) -> Result<()> {
        self.inner.unregister_memory(addr, size)?;
        self.registrations.lock().remove(&(addr as usize));
        Ok(())
    }
    fn allocate_batch(&self, size: usize) -> Result<u64> {
        self.inner.allocate_batch(size)
    }
    fn free_batch(&self, batch: u64) -> Result<()> {
        self.inner.free_batch(batch)?;
        self.pending.lock().take();
        Ok(())
    }
    fn submit(&self, batch: u64, requests: &[TransferRequest]) -> Result<()> {
        assert_eq!(requests.len(), 1);
        let request = &requests[0];
        *self.pending.lock() = Some(DeferredWrite {
            batch,
            source: request.source as usize,
            target_id: request.target_id,
            target_offset: request.target_offset,
            length: request.length,
            submitted: false,
        });
        Ok(())
    }
    fn task_status(&self, batch: u64, task: usize) -> Result<TransferProgress> {
        if self
            .pending
            .lock()
            .as_ref()
            .is_some_and(|write| !write.submitted)
        {
            return Ok(TransferProgress {
                status: TransferStatus::Pending,
                transferred_bytes: 0,
            });
        }
        self.inner.task_status(batch, task)
    }
    fn overall_status(&self, batch: u64) -> Result<TransferProgress> {
        self.task_status(batch, 0)
    }
}

#[test]
#[ignore = "requires native libraries; set MC_PUT_TEST_PROTOCOL=rdma for real RDMA"]
fn native_put_timeout_keeps_source_through_shutdown() {
    let protocol = match std::env::var("MC_PUT_TEST_PROTOCOL").as_deref() {
        Ok("rdma") => ClassicTransportProtocol::Rdma,
        Ok("tcp") | Err(_) => ClassicTransportProtocol::Tcp,
        other => panic!("unsupported native test protocol: {other:?}"),
    };
    let host = std::env::var("MC_PUT_TEST_HOST").unwrap_or_else(|_| "127.0.0.1".into());
    let factory = ClassicTeTransportFactory::new(
        ClassicEngineConfig::new("P2PHANDSHAKE", host).protocol(protocol),
    );
    let owner_transport = factory.create("put-lifetime-owner").unwrap();
    let writer_transport = Arc::new(GatedNativeTransport {
        inner: factory.create("put-lifetime-writer").unwrap(),
        pending: Mutex::new(None),
        registrations: Mutex::new(BTreeSet::new()),
    });
    let metadata = Arc::new(InMemoryMetadataBackend::default());
    let owner_segment = owner_transport.segment_name().unwrap();
    let writer_segment = writer_transport.segment_name().unwrap();
    let owner = StoreClientBuilder::new(metadata.clone(), "put-lifetime-owner")
        .state(ClientLifecycleState::Active)
        .segment_name(&owner_segment)
        .transport(owner_transport)
        .local_memory(storage_config_with_layout(4096, 4096, 1))
        .build(test_future_expiry_ms())
        .unwrap();
    owner.register_local_memory().unwrap();
    let writer = StoreClientBuilder::new(metadata, "put-lifetime-writer")
        .state(ClientLifecycleState::Active)
        .segment_name(&writer_segment)
        .transport(writer_transport.clone())
        .local_memory(storage_config_with_layout(0, 4096, 1))
        .request_timeout(Duration::ZERO)
        .build(test_future_expiry_ms())
        .unwrap();
    writer.register_local_memory().unwrap();
    let reservation = owner
        .allocator
        .lock()
        .reserve_any(owner.runtime_id(), 4096)
        .unwrap();
    let destination = owner
        .state
        .lock()
        .memory_ref()
        .unwrap()
        .storage_address(
            &SegmentName::new(&owner_segment),
            reservation.offset_bytes as usize,
        )
        .unwrap();
    let target = ReplicaWriteTarget {
        storage_runtime: owner.runtime_id().clone(),
        segment_name: SegmentName::new(owner_segment),
        transport_endpoint: None,
        target_chunks: owner.state.lock().memory_ref().unwrap().storage_segments()[0]
            .target_chunks
            .clone(),
    };
    let payload = vec![0x57; 4096];
    let error = writer
        .write_reserved_replicas(&[target], &[reservation], &payload, None)
        .unwrap_err();
    assert!(error.to_string().contains("deadline"), "{error}");
    assert!(writer
        .state
        .lock()
        .memory_ref()
        .unwrap()
        .plan_scratch(&[4096])
        .is_err());
    // Metadata recovery must preserve the engine and its retained batch so
    // the original source can still be consumed after the client exits.
    let endpoint = writer_transport.inner.rpc_server_address().unwrap();
    writer_transport.inner.republish_local_metadata().unwrap();
    assert_eq!(
        writer_transport.inner.rpc_server_address().unwrap(),
        endpoint
    );
    let source = writer_transport.pending.lock().as_ref().unwrap().source;
    assert_eq!(
        writer_transport
            .pending
            .lock()
            .as_ref()
            .unwrap()
            .target_offset,
        destination as u64
    );
    drop(writer);
    assert!(writer_transport.registrations.lock().contains(&source));
    writer_transport.release();
    let deadline = Instant::now() + Duration::from_secs(30);
    while writer_transport.registrations.lock().contains(&source) {
        assert!(
            Instant::now() < deadline,
            "native transfer did not complete and reclaim scratch"
        );
        std::thread::yield_now();
    }
    // The native transfer, not a test memcpy, populated this registered target.
    assert_eq!(
        unsafe { std::slice::from_raw_parts(destination.cast::<u8>(), payload.len()) },
        payload
    );
    assert!(writer_transport.pending.lock().is_none());
}
