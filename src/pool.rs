//! # The CPU thread pool
//!
//! Generating one token runs a few hundred small matrix products, one after another, each taking a
//! fraction of a millisecond. Splitting each over the CPU cores only pays if handing out the work
//! costs far less than that. A general-purpose pool (rayon was used before this file) puts idle
//! workers to sleep, and waking a sleeping thread takes the operating system about as long as one of
//! these products takes to compute. Measured on a 0.5B model, 8 threads were slower than 4.
//!
//! This pool is built for that workload only:
//!
//! ```text
//!   caller: run(n, f) --> publishes the job --> takes chunks itself --> returns when all n are done
//!                              |
//!   workers (threads - 1):     +-> each takes chunk numbers 0..n one at a time and calls f(chunk)
//!                                  then spins for a moment watching for the next job, then sleeps
//! ```
//!
//! - **Workers spin before they sleep.** After a job a worker watches for the next one in a tight
//!   loop for two milliseconds (`SPIN`), and only then sleeps. Between the products of one token the next job arrives
//!   within microseconds, so during generation no thread sleeps. When the model is idle the workers
//!   are asleep a moment later and use no CPU.
//! - **Chunks are claimed, not assigned.** A job is `n` numbered chunks; whoever is free takes the
//!   next number (they are handed out from the highest down). The caller takes chunks too, so a job never waits for a worker to wake up.
//! - **One job at a time.** `run` holds a lock for its duration. A `run` from inside a chunk (a nested
//!   job) would wait for that lock for ever, so it runs its chunks itself, in order, on the thread of the
//!   chunk that started it: a job can then split work into pieces that each call the usual parallel code,
//!   such as the experts of a mixture of experts (`Model::moe`), one piece per thread.
//!
//! - **Two widths.** A pool has its usual threads and may have more, which only take part in wide jobs: those a
//!   thread starts inside [`wide`], as the model does for a pass over several tokens. One generated token is a
//!   few hundred short jobs, and on a machine with slower cores every job waits for whichever chunk a slow core
//!   took; a prompt is long jobs of many chunks, where a slow core simply takes fewer. Measured on an Apple M6
//!   (6 faster cores, 6 efficiency cores; the fast mode, 2026-12-02): with all 12 threads a 512-token prompt
//!   runs 27 to 47% faster than with 6 (Llama-3.1-8B Q4_K_M 74 to 109 tokens/s), and a generated token of a
//!   small model slower (Qwen3.5-0.8B 7.7 to 12.5 ms). The extra threads sleep through the narrow jobs: they
//!   watch a count of the wide jobs only, and are woken by those only.
//!
//! Nothing here is part of a definition: how work is spread over threads does not change any result.
//! Each chunk computes the same values whichever thread runs it.
//!
//! ## Not covered
//!
//! - Pinning threads to cores: which core runs which thread is the operating system's choice. The threads of
//!   the narrow jobs are the busy ones, which a scheduler that tells faster cores from slower ones puts on
//!   the faster.
//! - Nested jobs spread over threads: they run on the thread of their chunk (see above).

use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

mod cores;

pub use cores::{performance_cores, physical_cores};

/// How long an idle worker watches for the next job before it sleeps. Long enough to cover the
/// single-threaded stretches between two products of one token (normalisation, attention over a
/// short context, sampling), short enough that an idle program does not visibly use the CPU.
const SPIN: Duration = Duration::from_millis(2);

/// How many low bits of [`Shared::state`] hold the count of unclaimed chunks; the rest is the job
/// number.
const CHUNK_BITS: u32 = 24;
const CHUNK_MASK: u64 = (1 << CHUNK_BITS) - 1;

/// The function of the current job. It lives on the stack of the caller of [`Pool::run`].
struct Job<'a> {
    f: &'a (dyn Fn(usize) + Sync),
}

/// What the caller and the workers share.
struct Shared {
    /// `(job number << CHUNK_BITS) | chunks not yet claimed`. Claiming a chunk is one
    /// compare-and-swap on this word, which succeeds only if neither part has changed since it was
    /// read. The count runs down to 0, so this one word says whether the job has work left; a second
    /// word for the size of the job could be read from the wrong job.
    state: AtomicU64,
    /// The current job. Only dereferenced after a chunk of that job was claimed; see `work`.
    job: AtomicPtr<()>,
    /// How many threads take part in the current job: the caller (thread 0) and the workers numbered below
    /// this. Stored before `state` shows the job, like `job`.
    width: AtomicUsize,
    /// How many wide jobs there have been: what the workers of wide jobs only watch, in place of the job number
    /// in `state`. Raised after `state` shows the job, so a worker that sees the new count finds the job.
    wide_jobs: AtomicU64,
    /// Chunks of the current job that have finished running.
    completed: AtomicUsize,
    /// The first panic of a chunk function, to be raised again in the caller.
    panic: Mutex<Option<Box<dyn Any + Send>>>,
    /// The sleeping workers of every job, and of wide jobs only.
    sleep: [Sleep; 2],
    /// Set when the pool is dropped; workers then leave their loop.
    stop: AtomicBool,
}

/// Workers of one kind that are asleep or about to be, and what wakes them.
#[derive(Default)]
struct Sleep {
    sleepers: AtomicUsize,
    lock: Mutex<()>,
    wake: Condvar,
}

impl Sleep {
    /// Wakes the sleepers, if there are any. A worker counts itself in `sleepers` before its last look at what
    /// it watches (see `worker`), so either it saw the job published before this call, or it is counted here
    /// and gets woken.
    fn wake(&self) {
        if self.sleepers.load(SeqCst) > 0 {
            let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
            self.wake.notify_all();
        }
    }
}

/// A fixed set of threads that run numbered chunks of one job at a time.
pub struct Pool {
    shared: Arc<Shared>,
    workers: Vec<thread::JoinHandle<()>>,
    /// The threads of a narrow job, the caller included.
    narrow: usize,
    /// Held for the duration of a job: one job at a time.
    running: Mutex<()>,
}

impl std::fmt::Debug for Pool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Pool").field("threads", &self.threads()).finish()
    }
}

impl Pool {
    /// A pool that computes on `threads` threads: the caller of [`Pool::run`] and `threads - 1`
    /// workers. `threads` of 0 is taken as 1, which starts no worker at all.
    ///
    /// # Panics
    ///
    /// If the operating system refuses to start a thread.
    pub fn new(threads: usize) -> Self {
        Self::with_wide(threads, threads)
    }

    /// A pool whose jobs run on `threads` threads and whose wide jobs (those started inside [`wide`]) on
    /// `wide_threads`, when that is more: the caller of [`Pool::run`] and one worker fewer than the larger
    /// count. 0 is taken as 1.
    ///
    /// # Panics
    ///
    /// If the operating system refuses to start a thread.
    pub fn with_wide(threads: usize, wide_threads: usize) -> Self {
        let narrow = threads.max(1);
        let shared = Arc::new(Shared {
            state: AtomicU64::new(0),
            job: AtomicPtr::new(std::ptr::null_mut()),
            width: AtomicUsize::new(narrow),
            wide_jobs: AtomicU64::new(0),
            completed: AtomicUsize::new(0),
            panic: Mutex::new(None),
            sleep: Default::default(),
            stop: AtomicBool::new(false),
        });
        let workers = (1..narrow.max(wide_threads))
            .map(|i| {
                let shared = Arc::clone(&shared);
                thread::Builder::new()
                    .name(format!("tensmath-{i}"))
                    .spawn(move || worker(&shared, i, i >= narrow))
                    .expect("the operating system refused to start a thread")
            })
            .collect();
        Pool { shared, workers, narrow, running: Mutex::new(()) }
    }

    /// The number of threads a job the calling thread starts now would compute on, the caller included: all
    /// of them inside [`wide`], otherwise the pool's usual count.
    pub fn threads(&self) -> usize {
        if WIDE.get() { self.wide_threads() } else { self.narrow }
    }

    /// The number of threads a wide job computes on, the caller included.
    pub fn wide_threads(&self) -> usize {
        self.workers.len() + 1
    }

    /// Calls `f(0)`, `f(1)`, ... `f(chunks - 1)`, each exactly once, spread over the pool's threads,
    /// and returns when all have finished. The order and the thread of each call are not defined.
    ///
    /// A call from inside a chunk of a job runs `f` for every chunk itself, in order (see the module header).
    ///
    /// # Panics
    ///
    /// If `f` panics, the other chunks still run, and the first panic is raised again here. Also if
    /// `chunks` does not fit in 24 bits (16 million), which no caller comes near.
    pub fn run(&self, chunks: usize, f: &(dyn Fn(usize) + Sync)) {
        if chunks == 0 {
            return;
        }
        // Not worth publishing: one chunk, or nobody to share with; or a nested job, which would wait for
        // the job it is part of.
        let width = self.threads();
        if chunks == 1 || width == 1 || IN_CHUNK.get() {
            (0..chunks).for_each(f);
            return;
        }
        assert!(chunks as u64 <= CHUNK_MASK, "too many chunks for one job");
        // A poisoned lock only means an earlier job panicked; the pool itself is in order.
        let _one_at_a_time = self.running.lock().unwrap_or_else(|e| e.into_inner());
        let shared = &*self.shared;
        let job = Job { f };

        // Publish. The job and its width are stored first and `state` last: a worker that sees the new job
        // number in `state` finds them already in place.
        shared.completed.store(0, SeqCst);
        shared.job.store((&raw const job).cast_mut().cast(), SeqCst);
        shared.width.store(width, SeqCst);
        let number = (shared.state.load(SeqCst) >> CHUNK_BITS) + 1;
        shared.state.store(number << CHUNK_BITS | chunks as u64, SeqCst);
        shared.sleep[0].wake();
        if width > self.narrow {
            // The workers of wide jobs only: their count of wide jobs after `state`, then their sleepers.
            shared.wide_jobs.fetch_add(1, SeqCst);
            shared.sleep[1].wake();
        }

        work(shared, 0);
        // Every chunk is claimed by now; some may still be running on workers. `job`, which they
        // point into, must stay alive until the last has finished.
        while shared.completed.load(SeqCst) < chunks {
            std::hint::spin_loop();
        }
        let panic = shared.panic.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(panic) = panic {
            resume_unwind(panic);
        }
    }

    /// Splits `data` into pieces of `chunk_len` values (the last may be shorter) and calls
    /// `f(index, piece)` for each, spread over the pool's threads.
    ///
    /// # Panics
    ///
    /// If `chunk_len` is 0, and as for [`Pool::run`].
    pub fn for_each_chunk_mut<T: Send>(&self, data: &mut [T], chunk_len: usize, f: impl Fn(usize, &mut [T]) + Sync) {
        assert!(chunk_len > 0, "chunk_len must not be 0");
        let (len, base) = (data.len(), SendPtr(data.as_mut_ptr()));
        self.run(len.div_ceil(chunk_len), &|index| {
            let start = index * chunk_len;
            // SAFETY: `run` calls this once for each index below ceil(len / chunk_len), so `start` is
            // below `len` and the pieces [start, start + this_len) of different calls do not overlap.
            // Each is therefore the only reference to its part of `data`, which is mutably borrowed
            // for the whole of this function. T: Send allows another thread to use the piece.
            let piece = unsafe { std::slice::from_raw_parts_mut(base.get().add(start), chunk_len.min(len - start)) };
            f(index, piece);
        });
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.stop.store(true, SeqCst);
        for sleep in &self.shared.sleep {
            let _guard = sleep.lock.lock().unwrap_or_else(|e| e.into_inner());
            sleep.wake.notify_all();
        }
        for worker in self.workers.drain(..) {
            // A worker only ends by leaving its loop; it catches the panics of chunk functions.
            let _ = worker.join();
        }
    }
}

/// A raw pointer that may be shared between the threads of one job. Each use states why it is sound.
struct SendPtr<T>(*mut T);

impl<T> SendPtr<T> {
    /// The pointer. A method, so that a closure captures the whole wrapper and not the bare pointer.
    fn get(&self) -> *mut T {
        self.0
    }
}

// SAFETY: the wrapper only carries an address across threads. `for_each_chunk_mut`, its one user,
// gives each thread a disjoint part of a slice of `T: Send`.
unsafe impl<T: Send> Send for SendPtr<T> {}
// SAFETY: as above; sharing the wrapper shares only the address.
unsafe impl<T: Send> Sync for SendPtr<T> {}

thread_local! {
    /// Whether this thread is running a chunk of a job: a `run` it makes then runs inline.
    static IN_CHUNK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the calling thread is running a chunk of a job, where a [`Pool::run`] runs its chunks in order on
/// this thread: a caller can then do its work in one piece instead.
pub fn in_chunk() -> bool {
    IN_CHUNK.get()
}

thread_local! {
    /// Whether the jobs this thread starts are wide ([`wide`]).
    static WIDE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` with the jobs the calling thread starts in it spread over every thread of the pool, the ones kept
/// for wide jobs too (`Pool::with_wide`, [`set_wide_threads`]): for work that is long jobs of many chunks, such as
/// a pass over several tokens. See the module header, "Two widths".
pub fn wide<R>(f: impl FnOnce() -> R) -> R {
    /// Puts the thread's setting back, also when `f` panics.
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            WIDE.set(self.0);
        }
    }
    let _restore = Restore(WIDE.replace(true));
    f()
}

/// Claims and runs chunks of the current job until none is left, as thread `index` of the pool (the caller of
/// `run` is 0); a job narrower than that is left to the others. Returns the job number looked at.
fn work(shared: &Shared, index: usize) -> u64 {
    loop {
        let seen = shared.state.load(SeqCst);
        let (number, unclaimed) = (seen >> CHUNK_BITS, (seen & CHUNK_MASK) as usize);
        if unclaimed == 0 {
            return number;
        }
        // Read after `state`: the job of `number` and its width were stored before `state` showed that number.
        // A width read from a later job (this one has then ended, with no chunk left) is no harm: either this
        // thread leaves, having nothing to do here, or its claim below fails.
        if index >= shared.width.load(SeqCst) {
            return number;
        }
        let job = shared.job.load(SeqCst);
        if shared.state.compare_exchange(seen, seen - 1, SeqCst, SeqCst).is_err() {
            // Another thread took this chunk, or the job changed. Look again.
            continue;
        }
        let chunk = unclaimed - 1;
        // The claim succeeded, so until this moment `state` held job `number` with this chunk
        // unclaimed. That job cannot have finished (it waits for this chunk), so `run` has not
        // returned and no later job has been stored: the `job` read above is that of `number`.
        //
        // SAFETY: `job` points to the `Job` on the stack of the `run` call that published job
        // `number`. That call does not return before `completed` reaches its chunk count, which needs
        // the increment below. So the `Job` and the closure it borrows are alive during this call.
        let job = unsafe { &*job.cast::<Job<'_>>() };
        IN_CHUNK.set(true);
        let result = catch_unwind(AssertUnwindSafe(|| (job.f)(chunk)));
        IN_CHUNK.set(false);
        if let Err(panic) = result {
            shared.panic.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert(panic);
        }
        shared.completed.fetch_add(1, SeqCst);
    }
}

/// The loop of worker `index`: work, spin for a while watching for a new job, sleep. A worker of wide jobs only
/// (`wide_only`) watches the count of those in place of the job number, so that the narrow jobs between them
/// neither keep it spinning nor wake it.
fn worker(shared: &Shared, index: usize, wide_only: bool) {
    let sleep = &shared.sleep[usize::from(wide_only)];
    // What this worker watches: it changes when there is a job for it.
    let watched = || match wide_only {
        true => shared.wide_jobs.load(SeqCst),
        false => shared.state.load(SeqCst) >> CHUNK_BITS,
    };
    let mut done = 0;
    while !shared.stop.load(SeqCst) {
        let now = watched();
        if now != done {
            // The job number `work` looked at last, or the count of wide jobs read before it worked: a job
            // published since then changes what is watched again.
            let number = work(shared, index);
            done = if wide_only { now } else { number };
            continue;
        }
        // Spin. The clock is read only now and then: reading it costs more than a turn of the loop.
        let since = Instant::now();
        let mut turns = 0u32;
        let found = loop {
            if watched() != done || shared.stop.load(SeqCst) {
                break true;
            }
            std::hint::spin_loop();
            turns = turns.wrapping_add(1);
            if turns.is_multiple_of(1024) && since.elapsed() > SPIN {
                break false;
            }
        };
        if found {
            continue;
        }
        // Sleep. The count goes up before the last look at what is watched, under the lock that `run` takes
        // to wake sleepers: a job published after that look is sure to find this worker counted.
        let mut guard = sleep.lock.lock().unwrap_or_else(|e| e.into_inner());
        sleep.sleepers.fetch_add(1, SeqCst);
        while watched() == done && !shared.stop.load(SeqCst) {
            guard = sleep.wake.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
        sleep.sleepers.fetch_sub(1, SeqCst);
    }
}

/// The thread count [`global`] starts with if [`set_threads`] is not called. Programs that show or choose a
/// default thread count call this, so that there is one rule:
///
/// - where the system tells its faster cores from its efficiency cores (Apple silicon, Intel's hybrid chips and ARM
///   chips with cores of several kinds on Linux: [`performance_cores`]), one thread per faster core;
/// - else where it tells how many physical cores there are (Linux: [`physical_cores`]), one thread per core;
/// - else, on x86, half the logical CPUs, rounded up (3 CPUs give 2), which on most machines is one thread per
///   physical core; on other processors, which mostly have one thread a core, every CPU.
///
/// DECISION: one thread per physical core measured faster than one per logical CPU: the
/// matrix-vector products of one token are limited by memory, not by instruction throughput.
///
/// DECISION: on Apple silicon the faster cores, not half the CPUs (it has no second thread per core, so half was a
/// guess: right on an M6 or an M1 by chance, 6 of an 8 + 4 chip's 8, and 5 for a 4 + 6 chip's 4). The efficiency
/// cores slow a token's products: on an M6, Llama-3.2-1B Q4_K_M generates at 149 tokens/s on the 6 faster cores
/// and 134 on all 12 (2026-12-02, [`performance_cores`]); its prompts gain from all of them (561 to 726 tokens/s),
/// which [`default_wide_threads`] takes up. The same rule is taken for the other chips with two kinds of core (on
/// Intel's hybrid chips, the performance cores); it has not been measured there with this library.
// Measured with llama.cpp, which takes the same rule for Intel's hybrid chips (its count of "math" cores).
pub fn default_threads() -> usize {
    let logical = thread::available_parallelism().map_or(1, |n| n.get());
    let fallback = if cfg!(any(target_arch = "x86_64", target_arch = "x86")) { logical.div_ceil(2) } else { logical };
    performance_cores().or_else(physical_cores).map_or(fallback, |cores| cores.clamp(1, logical))
}

/// The thread count of [`global`]'s wide jobs ([`wide`]: passes over several tokens) if neither [`set_threads`]
/// nor [`set_wide_threads`] is called:
///
/// - on Apple silicon, one thread per core of either kind (measured on an M6: see the module header, "Two
///   widths");
/// - elsewhere [`default_threads`]: neither a second thread per physical core nor another chip's efficiency cores
///   have been measured to help a prompt.
pub fn default_wide_threads() -> usize {
    match performance_cores() {
        Some(faster) if cfg!(target_os = "macos") => {
            thread::available_parallelism().map_or(faster, |n| n.get().max(faster))
        }
        _ => default_threads(),
    }
}

static THREADS: AtomicUsize = AtomicUsize::new(0);
static WIDE_THREADS: AtomicUsize = AtomicUsize::new(0);
static GLOBAL: OnceLock<Pool> = OnceLock::new();

/// Sets how many threads the kernels compute on; wide jobs too, unless [`set_wide_threads`] says otherwise (a
/// count somebody chose is not exceeded). Returns false, and changes nothing, if the pool has already been
/// started by a first computation; call this before loading a model.
pub fn set_threads(threads: usize) -> bool {
    THREADS.store(threads.max(1), SeqCst);
    GLOBAL.get().is_none()
}

/// Sets how many threads wide jobs compute on ([`wide`]: passes over several tokens); fewer than the usual
/// count is taken as that count. Returns false, and changes nothing, if the pool has already been started.
pub fn set_wide_threads(threads: usize) -> bool {
    WIDE_THREADS.store(threads.max(1), SeqCst);
    GLOBAL.get().is_none()
}

/// The thread counts [`global`] starts with, or has: of its usual jobs and of its wide jobs.
pub fn thread_counts() -> (usize, usize) {
    if let Some(pool) = GLOBAL.get() {
        return (pool.narrow, pool.wide_threads());
    }
    let (set, set_wide) = (THREADS.load(SeqCst), WIDE_THREADS.load(SeqCst));
    let threads = if set == 0 { default_threads() } else { set };
    let wide = match (set_wide, set) {
        (0, 0) => default_wide_threads(),
        (0, _) => threads,
        (n, _) => n,
    };
    (threads, wide.max(threads))
}

/// The pool every kernel of this library computes on, started at first use. A program built on the library does
/// well to run its own CPU work on it too, so that one set of threads serves both.
pub fn global() -> &'static Pool {
    GLOBAL.get_or_init(|| {
        let (threads, wide) = thread_counts();
        Pool::with_wide(threads, wide)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_chunk_runs_exactly_once() {
        let pool = Pool::new(4);
        assert_eq!(pool.threads(), 4);
        for chunks in [0, 1, 2, 3, 7, 100, 5000] {
            let counts: Vec<AtomicUsize> = (0..chunks).map(|_| AtomicUsize::new(0)).collect();
            pool.run(chunks, &|i| {
                counts[i].fetch_add(1, SeqCst);
            });
            assert!(counts.iter().all(|c| c.load(SeqCst) == 1), "{chunks} chunks");
        }
    }

    #[test]
    fn many_jobs_in_a_row_and_after_the_workers_slept() {
        let pool = Pool::new(3);
        let total = AtomicUsize::new(0);
        for round in 0..2000 {
            pool.run(5, &|i| {
                total.fetch_add(i + 1, SeqCst);
            });
            // Now and then, wait until the workers are asleep, so waking is exercised too.
            if round % 500 == 0 {
                thread::sleep(SPIN * 3);
            }
        }
        assert_eq!(total.load(SeqCst), 2000 * 15);
    }

    #[test]
    fn pieces_cover_the_slice_without_overlap() {
        let pool = Pool::new(4);
        let mut data = vec![0u32; 1003];
        pool.for_each_chunk_mut(&mut data, 10, |index, piece| {
            assert_eq!(piece.len(), if index == 100 { 3 } else { 10 });
            for (k, v) in piece.iter_mut().enumerate() {
                *v += (index * 10 + k) as u32 + 1;
            }
        });
        assert!(data.iter().enumerate().all(|(i, &v)| v == i as u32 + 1));
        pool.for_each_chunk_mut(&mut [] as &mut [u32], 10, |_, _| panic!("no piece of an empty slice"));
    }

    /// A job started from inside a chunk runs all its chunks on that chunk's thread, and does not wait for
    /// the outer job.
    #[test]
    fn nested_jobs_run_on_the_thread_of_their_chunk() {
        let pool = Pool::new(4);
        let total = AtomicUsize::new(0);
        pool.run(16, &|_| {
            let here = thread::current().id();
            pool.run(8, &|i| {
                assert_eq!(thread::current().id(), here);
                total.fetch_add(i + 1, SeqCst);
            });
        });
        assert_eq!(total.load(SeqCst), 16 * 36);
        // And the pool is in order afterwards, for jobs spread over threads again.
        let after = AtomicUsize::new(0);
        pool.run(100, &|_| {
            after.fetch_add(1, SeqCst);
        });
        assert_eq!(after.load(SeqCst), 100);
    }

    /// Narrow jobs run on the pool's usual threads only, wide jobs on any, and both kinds still run every chunk
    /// once when they alternate and after every worker has slept.
    #[test]
    fn wide_jobs_use_the_extra_threads_and_narrow_jobs_do_not() {
        let pool = Pool::with_wide(2, 5);
        assert_eq!((pool.threads(), pool.wide_threads()), (2, 5));
        assert_eq!(wide(|| pool.threads()), 5);
        let names = |wide_job: bool| {
            let seen = Mutex::new(std::collections::BTreeSet::new());
            let job = || {
                pool.run(400, &|_| {
                    seen.lock().unwrap().insert(thread::current().name().map(str::to_owned));
                    thread::sleep(Duration::from_micros(50));
                });
            };
            if wide_job {
                wide(job)
            } else {
                job()
            }
            seen.into_inner().unwrap()
        };
        let usual: std::collections::BTreeSet<Option<String>> =
            [thread::current().name().map(str::to_owned), Some("tensmath-1".to_owned())].into();
        for round in 0..6 {
            assert!(names(false).is_subset(&usual), "a narrow job ran on a thread kept for wide jobs");
            let all = names(true);
            assert!(all.len() > 2, "a wide job of 400 slow chunks ran on {} threads", all.len());
            if round % 2 == 0 {
                thread::sleep(SPIN * 3);
            }
        }
        // The setting ends with the closure, also after a panic in it.
        let _ = catch_unwind(|| wide(|| panic!("inside")));
        assert_eq!(pool.threads(), 2);
        // Nothing to add: a pool whose wide count is not more runs every job the same way.
        assert_eq!(Pool::with_wide(3, 1).wide_threads(), 3);
    }

    #[test]
    fn one_thread_runs_everything_on_the_caller() {
        let pool = Pool::new(1);
        let caller = thread::current().id();
        pool.run(10, &|_| assert_eq!(thread::current().id(), caller));
        assert_eq!(Pool::new(0).threads(), 1);
    }

    #[test]
    fn a_panic_in_a_chunk_reaches_the_caller_and_the_pool_survives() {
        let pool = Pool::new(4);
        let finished = AtomicUsize::new(0);
        let result = catch_unwind(AssertUnwindSafe(|| {
            pool.run(64, &|i| {
                if i == 13 {
                    panic!("chunk 13");
                }
                finished.fetch_add(1, SeqCst);
            });
        }));
        assert_eq!(*result.unwrap_err().downcast::<&str>().unwrap(), "chunk 13");
        assert_eq!(finished.load(SeqCst), 63);
        let again = AtomicUsize::new(0);
        pool.run(8, &|_| {
            again.fetch_add(1, SeqCst);
        });
        assert_eq!(again.load(SeqCst), 8);
    }
}
