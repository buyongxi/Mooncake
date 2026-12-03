//! Retain failed PUT sources until the transport proves successful consumption.
//!
//! The current transport interface has no physical-termination receipt for
//! failed/canceled tasks. Neither those statuses nor free_batch are evidence
//! that a source is reusable. Unresolved entries stay charged to their original
//! scratch pool, including after client shutdown; no replacement pool is made.

use std::sync::{Arc, OnceLock};
use std::thread;
use std::time::Duration;

use mooncake_store_rs_transport::TransferStatus;
use parking_lot::{Condvar, Mutex};

use crate::memory::ScratchReservation;
use crate::transport::StoreTransport;

struct PendingPut {
    transport: Option<Arc<dyn StoreTransport>>,
    batch: u64,
    tasks: usize,
    scratch: Option<ScratchReservation>,
}

impl PendingPut {
    fn reclaim(&mut self) -> bool {
        let transport = self.transport.as_ref().unwrap();
        // Batch FAILED may be reported while sibling tasks still run. Even an
        // individual terminal error is not a portable physical receipt.
        for task in 0..self.tasks {
            if !matches!(transport.task_status(self.batch, task), Ok(progress) if progress.status == TransferStatus::Completed)
            {
                return false;
            }
        }
        if let Err(error) = transport.free_batch(self.batch) {
            tracing::warn!(batch = self.batch, %error, "late PUT completed but batch cleanup failed");
        }
        // No more source accesses, irrespective of descriptor cleanup success.
        self.scratch.take();
        self.transport.take();
        true
    }
}

impl Drop for PendingPut {
    fn drop(&mut self) {
        // A panic in a transport poll must not turn worker unwinding into an
        // unsafe release. Normal reclamation explicitly disarms both owners.
        if let Some(scratch) = self.scratch.take() {
            tracing::error!(
                batch = self.batch,
                "PUT reaper lost completion evidence; retaining source until process exit"
            );
            std::mem::forget(scratch);
            if let Some(transport) = self.transport.take() {
                std::mem::forget(transport);
            }
        }
    }
}

#[derive(Default)]
struct Queue {
    pending: Mutex<Vec<PendingPut>>,
    changed: Condvar,
}

impl Queue {
    fn run(&self) {
        loop {
            let mut pending = {
                let mut queue = self.pending.lock();
                while queue.is_empty() {
                    self.changed.wait(&mut queue);
                }
                std::mem::take(&mut *queue)
            };
            // Transport calls and owner destruction run outside the queue lock.
            pending.retain_mut(|entry| !entry.reclaim());
            let mut queue = self.pending.lock();
            queue.extend(pending);
            if !queue.is_empty() {
                self.changed
                    .wait_for(&mut queue, Duration::from_millis(100));
            }
        }
    }
}

pub(crate) fn retain(
    transport: Arc<dyn StoreTransport>,
    batch: u64,
    tasks: usize,
    scratch: ScratchReservation,
) {
    static QUEUE: OnceLock<Arc<Queue>> = OnceLock::new();
    let queue = QUEUE.get_or_init(|| {
        let queue = Arc::new(Queue::default());
        let worker = Arc::clone(&queue);
        if let Err(error) = thread::Builder::new()
            .name("store-put-reaper".into())
            .spawn(move || worker.run())
        {
            // The static queue still owns every entry if worker creation fails.
            tracing::error!(%error, "cannot start PUT reaper; scratch remains quarantined");
        }
        queue
    });
    tracing::warn!(
        batch,
        tasks,
        "retaining PUT scratch until source consumption is confirmed"
    );
    queue.pending.lock().push(PendingPut {
        transport: Some(transport),
        batch,
        tasks,
        scratch: Some(scratch),
    });
    queue.changed.notify_one();
}
