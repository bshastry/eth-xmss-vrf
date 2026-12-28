//! Shared key generation options, cooperative cancellation, and dynamic CPU work-queue execution
//! (requires `std`).

use core::fmt;
use core::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::Error;

/// Default minimum interval between intermediate progress callbacks.
const DEFAULT_PROGRESS_INTERVAL: Duration = Duration::from_millis(50);

/// Calling-thread progress callback receiving cumulative `(done, total)` work units.
type ProgressCallback<'a> = Box<dyn FnMut(u64, u64) + 'a>;

/// Cooperative cancellation handle shared across CPU worker threads.
///
/// Cloning a `CancelToken` produces another handle to the same underlying flag. Calling
/// [`CancelToken::cancel`] signals any in-flight key generation using this token to stop at the
/// next work-unit boundary and return [`Error::Cancelled`].
#[derive(Clone, Debug, Default)]
pub struct CancelToken {
    cancelled: Arc<AtomicBool>,
}

impl CancelToken {
    /// Creates a new, uncancelled token.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Signals cancellation to all holders of this token.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    /// Returns `true` if [`Self::cancel`] has been called on this token (or any clone of it).
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<CancelToken>();
};

/// Configuration for key generation (thread count, cancellation, and progress reporting).
///
/// Start from [`KeygenOptions::new`] (or [`Default::default`]) and chain builder methods as needed.
///
/// This type is intentionally `!Send` because progress callbacks execute exclusively on the
/// calling thread, allowing callbacks to borrow local non-`Send` state without synchronization.
/// Construct it on the thread that calls `from_seed_with_options` (for example, inside a GIL-free
/// section in FFI/Python bindings).
#[derive(Default)]
pub struct KeygenOptions<'a> {
    threads: Option<NonZeroUsize>,
    cancel: Option<CancelToken>,
    on_progress: Option<ProgressCallback<'a>>,
}

impl<'a> KeygenOptions<'a> {
    /// Creates default options: use [`std::thread::available_parallelism`], no cancellation token,
    /// and no progress callback.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the maximum number of CPU worker threads to use for key generation.
    ///
    /// When omitted, defaults to [`std::thread::available_parallelism`] (falling back to `1`).
    /// Effective concurrency is clamped to the number of work units and to what the OS allows.
    /// Each active worker holds per-thread working buffers (several MiB for XMSS), so avoid
    /// passing arbitrarily large values.
    #[must_use]
    pub fn with_threads(mut self, threads: NonZeroUsize) -> Self {
        self.threads = Some(threads);
        self
    }

    /// Attaches a cooperative [`CancelToken`] checked between work units.
    #[must_use]
    pub fn with_cancel(mut self, cancel: CancelToken) -> Self {
        self.cancel = Some(cancel);
        self
    }

    /// Attaches a progress callback receiving cumulative `(done, total)` work units.
    ///
    /// The callback is serialized and invoked **only on the calling thread** (never concurrently
    /// from worker threads), throttled during execution, and always invoked with `done == total`
    /// once the key is ready upon successful completion. Replaces any previously configured
    /// progress callback.
    #[must_use]
    pub fn with_progress<F>(mut self, on_progress: F) -> Self
    where
        F: FnMut(u64, u64) + 'a,
    {
        self.on_progress = Some(Box::new(on_progress));
        self
    }
}

impl fmt::Debug for KeygenOptions<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KeygenOptions")
            .field("threads", &self.threads)
            .field("cancel", &self.cancel)
            .field("on_progress", &self.on_progress.as_ref().map(|_| ".."))
            .finish()
    }
}

/// Resolves the effective worker thread count for `work_units` units of work (`1..=work_units`).
fn effective_threads(requested: Option<NonZeroUsize>, work_units: usize) -> usize {
    let requested = requested.map_or_else(
        || std::thread::available_parallelism().map_or(1, usize::from),
        usize::from,
    );
    requested.clamp(1, work_units.max(1))
}

/// Sets an abort flag if dropped while armed (i.e. on panic unwind), so sibling workers stop
/// pulling new chunks before `std::thread::scope` joins them.
struct AbortOnDrop<'a>(&'a AtomicBool, bool);

impl Drop for AbortOnDrop<'_> {
    fn drop(&mut self) {
        if self.1 {
            self.0.store(true, Ordering::Release);
        }
    }
}

/// Allocates `count` items initialized to `init`, processes them in chunks of `chunk_size` via a
/// dynamic work queue, runs `finalize` (e.g. upper-tree folding), and emits the final `(total,
/// total)` progress callback on the calling thread.
///
/// Worker 0 runs on the calling thread so `on_progress` is strictly serialized, calling-thread
/// only, throttled, and strictly monotonic. Cancellation is checked before allocation, before each
/// chunk, around intermediate callbacks, and before/after the final callback.
pub(crate) fn run_parallel_chunks<T, R, F, G>(
    count: usize,
    init: T,
    chunk_size: usize,
    options: KeygenOptions<'_>,
    work: F,
    finalize: G,
) -> Result<R, Error>
where
    T: Copy + Send,
    F: Fn(usize, &mut [T]) + Sync,
    G: FnOnce(Vec<T>) -> R,
{
    run_parallel_chunks_with_interval(
        count,
        init,
        chunk_size,
        options,
        DEFAULT_PROGRESS_INTERVAL,
        work,
        finalize,
    )
}

fn run_parallel_chunks_with_interval<T, R, F, G>(
    count: usize,
    init: T,
    chunk_size: usize,
    options: KeygenOptions<'_>,
    min_interval: Duration,
    work: F,
    finalize: G,
) -> Result<R, Error>
where
    T: Copy + Send,
    F: Fn(usize, &mut [T]) + Sync,
    G: FnOnce(Vec<T>) -> R,
{
    assert!(chunk_size > 0);
    let KeygenOptions {
        threads,
        cancel,
        mut on_progress,
    } = options;
    let is_cancelled = || cancel.as_ref().is_some_and(CancelToken::is_cancelled);
    if is_cancelled() {
        return Err(Error::Cancelled);
    }

    let mut items = vec![init; count];
    let total = count as u64;
    let mut last_reported: Option<Instant> = None;
    let mut last_done = 0u64;

    if count > 0 {
        let threads = effective_threads(threads, count.div_ceil(chunk_size));
        let queue = Mutex::new(items.chunks_mut(chunk_size).enumerate());
        let completed = AtomicUsize::new(0);
        let abort = AtomicBool::new(false);

        let should_stop = || abort.load(Ordering::Acquire) || is_cancelled();
        let step = || -> Option<u64> {
            if should_stop() {
                return None;
            }
            // Temporary MutexGuard drops at the semicolon before `work` runs.
            let (chunk_idx, dst) = queue.lock().ok()?.next()?;
            let len = dst.len();
            work(chunk_idx, dst);
            Some((completed.fetch_add(len, Ordering::AcqRel) + len) as u64)
        };
        let (abort_ref, step_ref) = (&abort, &step);

        std::thread::scope(|scope| {
            // Arm before spawning so any panic signals already-spawned workers to stop.
            let mut caller_guard = AbortOnDrop(abort_ref, true);

            for _ in 1..threads {
                if should_stop() {
                    break;
                }
                let spawned = std::thread::Builder::new().spawn_scoped(scope, move || {
                    let mut worker_guard = AbortOnDrop(abort_ref, true);
                    while step_ref().is_some() {}
                    worker_guard.1 = false;
                });
                if spawned.is_err() {
                    // OS refused additional threads: continue with spawned workers + caller.
                    break;
                }
            }

            // Run worker 0 on the calling thread so progress callbacks never run off-thread.
            while let Some(done) = step() {
                if should_stop() {
                    break;
                }
                if let Some(cb) = on_progress.as_mut()
                    && done < total
                    && done > last_done
                {
                    let now = Instant::now();
                    if last_reported.is_none_or(|prev| now.duration_since(prev) >= min_interval) {
                        last_done = done;
                        last_reported = Some(now);
                        cb(done, total);
                    }
                }
                if should_stop() {
                    break;
                }
            }
            caller_guard.1 = false;
        });

        if should_stop() || completed.load(Ordering::Acquire) < count {
            return Err(Error::Cancelled);
        }
    }

    let out = finalize(items);
    if is_cancelled() {
        return Err(Error::Cancelled);
    }
    if let Some(cb) = on_progress.as_mut()
        && last_done < total
    {
        cb(total, total);
    }
    if is_cancelled() {
        return Err(Error::Cancelled);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::{Condvar, MutexGuard};

    use super::*;

    fn nz(n: usize) -> NonZeroUsize {
        NonZeroUsize::new(n).unwrap()
    }

    fn run_with_interval<F>(
        count: usize,
        chunk_size: usize,
        options: KeygenOptions<'_>,
        min_interval: Duration,
        work: F,
    ) -> Result<Vec<usize>, Error>
    where
        F: Fn(usize, &mut [usize]) + Sync,
    {
        run_parallel_chunks_with_interval(count, 0usize, chunk_size, options, min_interval, work, |v| v)
    }

    fn wait_while<T>(
        sync: &(Mutex<T>, Condvar),
        mut cond: impl FnMut(&mut T) -> bool,
    ) -> MutexGuard<'_, T> {
        let guard = sync.0.lock().unwrap();
        let (guard, timeout) = sync
            .1
            .wait_timeout_while(guard, Duration::from_secs(5), &mut cond)
            .unwrap();
        assert!(!timeout.timed_out(), "timed out waiting on condition");
        guard
    }

    #[test]
    fn cancel_token_and_options_builders() {
        let token = CancelToken::new();
        let clone = token.clone();
        assert!(!token.is_cancelled() && !clone.is_cancelled());

        let defaults = KeygenOptions::new();
        assert_eq!(defaults.threads, None);
        assert!(defaults.cancel.is_none());

        let opts = KeygenOptions::new()
            .with_threads(nz(8))
            .with_cancel(token.clone())
            .with_progress(|_, _| {});
        assert_eq!(opts.threads, Some(nz(8)));
        assert!(opts.cancel.is_some());
        assert_eq!(effective_threads(opts.threads, 1), 1);
        assert_eq!(effective_threads(opts.threads, 3), 3);
        assert_eq!(effective_threads(opts.threads, 8), 8);
        assert_eq!(effective_threads(opts.threads, 16), 8);
        assert!(format!("{opts:?}").contains("KeygenOptions"));

        clone.cancel();
        assert!(token.is_cancelled() && clone.is_cancelled());
    }

    #[test]
    fn parallel_chunks_do_not_hold_queue_lock_during_work() {
        let sync = (Mutex::new(0usize), Condvar::new());
        let in_flight = AtomicUsize::new(0);
        let max_in_flight = AtomicUsize::new(0);

        let items = run_parallel_chunks(
            6,
            0usize,
            1,
            KeygenOptions::new().with_threads(nz(2)),
            |idx, dst| {
                let cur = in_flight.fetch_add(1, Ordering::AcqRel) + 1;
                max_in_flight.fetch_max(cur, Ordering::AcqRel);
                if idx < 2 {
                    *sync.0.lock().unwrap() += 1;
                    sync.1.notify_all();
                    let guard = wait_while(&sync, |n| *n < 2);
                    assert!(*guard >= 2);
                }
                dst[0] = idx + 1;
                in_flight.fetch_sub(1, Ordering::AcqRel);
            },
            |v| v,
        )
        .unwrap();

        assert_eq!(items, vec![1, 2, 3, 4, 5, 6]);
        assert!(max_in_flight.load(Ordering::Acquire) >= 2);
    }

    #[test]
    fn parallel_chunks_dynamically_steals_around_slow_worker() {
        let sync = (Mutex::new(0usize), Condvar::new());

        let items = run_with_interval(
            12,
            1,
            KeygenOptions::new().with_threads(nz(2)),
            DEFAULT_PROGRESS_INTERVAL,
            |idx, dst| {
                if idx == 0 {
                    // Hold chunk 0 until the other worker steals >= 4 chunks from the front half
                    // (`idx < 6`), which would deadlock under static equal partitioning.
                    let guard = wait_while(&sync, |fast| *fast < 4);
                    assert!(*guard >= 4);
                } else if idx < 6 {
                    *sync.0.lock().unwrap() += 1;
                    sync.1.notify_all();
                }
                dst[0] = idx + 10;
            },
        )
        .unwrap();

        assert_eq!(items, (10..22).collect::<Vec<_>>());
    }

    #[test]
    fn progress_runs_on_calling_thread_monotonic_throttled_and_reaches_total() {
        let caller_tid = std::thread::current().id();
        for threads in [1, 4] {
            for min_interval in [Duration::ZERO, Duration::from_secs(60)] {
                let mut events = Vec::new();
                let opts = KeygenOptions::new()
                    .with_threads(nz(threads))
                    .with_progress(|done, total| {
                        assert_eq!(std::thread::current().id(), caller_tid);
                        events.push((done, total));
                    });
                let items = run_with_interval(17, 3, opts, min_interval, |idx, dst| {
                    for (off, slot) in dst.iter_mut().enumerate() {
                        *slot = idx * 3 + off;
                    }
                })
                .unwrap();

                assert!(!events.is_empty());
                let mut prev = 0u64;
                for &(done, total) in &events {
                    assert_eq!(total, 17);
                    assert!(done > prev && done <= total, "non-monotonic: {events:?}");
                    prev = done;
                }
                assert_eq!(events.last().copied(), Some((17, 17)));
                if min_interval == Duration::from_secs(60) {
                    assert!(events.len() <= 2, "expected throttling: {events:?}");
                }
                if threads == 1 {
                    if min_interval == Duration::ZERO {
                        assert_eq!(events.len(), 6, "expected one event per chunk: {events:?}");
                    } else {
                        assert_eq!(events, vec![(3, 17), (17, 17)]);
                    }
                }
                assert_eq!(items, (0..17).collect::<Vec<_>>());
            }
        }
    }

    #[test]
    fn external_cancel_stops_parallel_workers_early() {
        let num_threads = 3usize;
        let processed = AtomicUsize::new(0);
        let sync = Arc::new((Mutex::new((0usize, false)), Condvar::new()));
        let token = CancelToken::new();

        let sync_ext = Arc::clone(&sync);
        let token_ext = token.clone();
        let canceller = std::thread::spawn(move || {
            let mut guard = wait_while(&sync_ext, |state| state.0 < num_threads);
            // Cancel strictly before releasing in-flight workers so no further chunk is pulled.
            token_ext.cancel();
            guard.1 = true;
            sync_ext.1.notify_all();
        });

        let opts = KeygenOptions::new().with_threads(nz(num_threads)).with_cancel(token);
        let err = run_with_interval(32, 1, opts, DEFAULT_PROGRESS_INTERVAL, |idx, dst| {
            if idx < num_threads {
                sync.0.lock().unwrap().0 += 1;
                sync.1.notify_all();
                let guard = wait_while(&sync, |state| !state.1);
                assert!(guard.1);
            }
            dst[0] = 1;
            processed.fetch_add(1, Ordering::AcqRel);
        })
        .unwrap_err();

        canceller.join().unwrap();
        assert_eq!(err, Error::Cancelled);
        assert_eq!(processed.load(Ordering::Acquire), num_threads);
    }

    #[test]
    fn cancel_during_work_skips_progress_callback() {
        for threads in [1usize, 2] {
            let token = CancelToken::new();
            let token_work = token.clone();
            let mut progress_calls = 0usize;
            let opts = KeygenOptions::new()
                .with_threads(nz(threads))
                .with_cancel(token)
                .with_progress(|_, _| progress_calls += 1);
            let err = run_with_interval(8, 1, opts, Duration::ZERO, |_, dst| {
                token_work.cancel();
                dst[0] = 1;
            })
            .unwrap_err();
            assert_eq!(err, Error::Cancelled);
            assert_eq!(progress_calls, 0);
        }
    }

    #[test]
    fn cancel_pre_mid_and_final_callback() {
        // Pre-cancelled: zero work runs, zero callbacks invoked.
        for threads in [1, 4] {
            let token = CancelToken::new();
            token.cancel();
            let work_ran = AtomicUsize::new(0);
            let mut progress_calls = 0usize;
            let opts = KeygenOptions::new()
                .with_threads(nz(threads))
                .with_cancel(token)
                .with_progress(|_, _| progress_calls += 1);
            let err = run_with_interval(8, 1, opts, DEFAULT_PROGRESS_INTERVAL, |_, _| {
                work_ran.fetch_add(1, Ordering::Relaxed);
            })
            .unwrap_err();
            assert_eq!(err, Error::Cancelled);
            assert_eq!(work_ran.load(Ordering::Relaxed), 0);
            assert_eq!(progress_calls, 0);
        }

        // Mid-flight cancel from progress callback on single thread stops after 1 chunk.
        let token = CancelToken::new();
        let token_cb = token.clone();
        let processed = AtomicUsize::new(0);
        let mut events = Vec::new();
        let opts = KeygenOptions::new()
            .with_threads(nz(1))
            .with_cancel(token)
            .with_progress(|done, total| {
                events.push((done, total));
                token_cb.cancel();
            });
        let err = run_with_interval(32, 1, opts, DEFAULT_PROGRESS_INTERVAL, |_, dst| {
            dst[0] = 1;
            processed.fetch_add(1, Ordering::AcqRel);
        })
        .unwrap_err();
        assert_eq!(err, Error::Cancelled);
        assert_eq!(processed.load(Ordering::Acquire), 1);
        assert_eq!(events, vec![(1, 32)]);

        // Cancel inside final `(total, total)` callback.
        for threads in [1, 2] {
            let token = CancelToken::new();
            let token_cb = token.clone();
            let opts = KeygenOptions::new()
                .with_threads(nz(threads))
                .with_cancel(token)
                .with_progress(|done, total| {
                    if done == total {
                        token_cb.cancel();
                    }
                });
            let err = run_with_interval(4, 1, opts, Duration::from_secs(60), |_, dst| {
                dst[0] = 1;
            })
            .unwrap_err();
            assert_eq!(err, Error::Cancelled);
        }
    }

    struct SignalOnDrop<'a>(&'a (Mutex<bool>, Condvar));

    impl Drop for SignalOnDrop<'_> {
        fn drop(&mut self) {
            *self.0.0.lock().unwrap() = true;
            self.0.1.notify_all();
        }
    }

    #[test]
    fn spawned_worker_panic_aborts_caller() {
        let caller = std::thread::current().id();
        let sync = (Mutex::new(false), Condvar::new());
        let processed = AtomicUsize::new(0);

        let res = catch_unwind(AssertUnwindSafe(|| {
            let opts = KeygenOptions::new().with_threads(nz(2));
            let _ = run_with_interval(64, 1, opts, Duration::ZERO, |_, dst| {
                if std::thread::current().id() != caller {
                    let _signal = SignalOnDrop(&sync);
                    panic!("worker boom");
                }
                drop(wait_while(&sync, |done| !*done));
                std::thread::sleep(Duration::from_millis(5));
                dst[0] = 1;
                processed.fetch_add(1, Ordering::AcqRel);
            });
        }));
        assert!(res.is_err());
        assert!(processed.load(Ordering::Acquire) < 32);
    }

    #[test]
    fn progress_panic_aborts_background_workers() {
        let caller = std::thread::current().id();
        let sync = (Mutex::new(false), Condvar::new());
        let processed = AtomicUsize::new(0);

        let res = catch_unwind(AssertUnwindSafe(|| {
            let opts = KeygenOptions::new()
                .with_threads(nz(4))
                .with_progress(|_, _| {
                    let _signal = SignalOnDrop(&sync);
                    panic!("progress callback boom");
                });
            let _ = run_with_interval(100, 1, opts, Duration::ZERO, |_, dst| {
                if std::thread::current().id() != caller {
                    drop(wait_while(&sync, |done| !*done));
                    std::thread::sleep(Duration::from_millis(5));
                }
                dst[0] = 1;
                processed.fetch_add(1, Ordering::AcqRel);
            });
        }));
        assert!(res.is_err());
        assert!(processed.load(Ordering::Acquire) < 50);
    }
}
