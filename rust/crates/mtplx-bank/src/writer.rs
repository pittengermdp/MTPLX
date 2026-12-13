//! The SSD tier's background writer: one thread that hands opaque jobs to a
//! sink, so a save never delays a token stream. Like the Python server's
//! writer it keeps a short queue (32 jobs, 4 GiB, 128 GiB an hour), drops a
//! job rather than make anyone wait, lets the newest job of a session replace
//! a queued older one, and starts nothing while the engine serves requests
//! (for at most `busy_max_wait`).

use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::index::IndexConfig;

const HOUR: Duration = Duration::from_secs(3600);

/// What the writer needs to know about a job: its size, and the session it
/// saves (jobs of one session replace each other while queued).
pub trait Job: Send + 'static {
    /// The bytes the job writes.
    fn bytes(&self) -> u64;
    /// The session the job saves, if any.
    fn session(&self) -> Option<&str>;
}

/// The writer's limits.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WriterConfig {
    /// Jobs the queue holds.
    pub queue: usize,
    /// Bytes the queued jobs may hold together.
    pub backlog_bytes: u64,
    /// Bytes written and queued within one hour.
    pub budget_per_hour: u64,
    /// How often a busy engine is checked again.
    pub busy_poll: Duration,
    /// How long the writer defers to a busy engine before it writes anyway.
    pub busy_max_wait: Duration,
}

impl Default for WriterConfig {
    fn default() -> Self {
        Self {
            queue: 32,
            backlog_bytes: 4 << 30,
            budget_per_hour: 128 << 30,
            busy_poll: Duration::from_millis(50),
            busy_max_wait: Duration::from_secs(600),
        }
    }
}

impl WriterConfig {
    /// The defaults, with `MTPLX_SSD_WRITER_BACKLOG_BYTES` and
    /// `MTPLX_SSD_WRITE_BUDGET_PER_HOUR` when set and parsable.
    #[must_use]
    pub fn from_env() -> Self {
        Self::from_vars(|name| std::env::var(name).ok())
    }

    /// [`WriterConfig::from_env`] over the lookup `get`.
    #[must_use]
    pub fn from_vars(get: impl Fn(&str) -> Option<String>) -> Self {
        let bytes = |name: &str| get(name).and_then(|text| IndexConfig::parse_bytes(&text));
        let mut config = Self::default();
        if let Some(backlog) = bytes("MTPLX_SSD_WRITER_BACKLOG_BYTES") {
            config.backlog_bytes = backlog;
        }
        if let Some(budget) = bytes("MTPLX_SSD_WRITE_BUDGET_PER_HOUR") {
            config.budget_per_hour = budget;
        }
        config
    }
}

/// What [`Writer::submit`] did with a job.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubmitOutcome {
    /// Queued.
    Queued,
    /// Queued, replacing a queued job of the same session.
    Replaced,
    /// Not queued: `"writer_closed"`, `"writer_queue_full"`,
    /// `"writer_backlog_full"` or `"write_budget_exhausted"`.
    Dropped(&'static str),
}

/// The writer's numbers.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WriterStats {
    /// Jobs waiting.
    pub queued: usize,
    /// Their bytes.
    pub queued_bytes: u64,
    /// Jobs the sink wrote.
    pub written: u64,
    /// Their bytes.
    pub written_bytes: u64,
    /// Jobs the sink failed or panicked on.
    pub failed: u64,
    /// Jobs dropped at submission.
    pub dropped: u64,
    /// Queued jobs a newer job of their session replaced.
    pub replaced: u64,
    /// Queued jobs [`Writer::cancel`] dropped.
    pub cancelled: u64,
    /// The sink's last error (`"panic"` for a panic).
    pub last_error: Option<String>,
}

struct State<J> {
    queue: VecDeque<J>,
    queued_bytes: u64,
    window_start: Instant,
    spent: u64,
    closing: bool,
    in_flight: bool,
    stats: WriterStats,
}

impl<J> State<J> {
    /// Start a new budget window once the current one is an hour old.
    fn roll_window(&mut self) {
        if self.window_start.elapsed() >= HOUR {
            self.window_start = Instant::now();
            self.spent = 0;
        }
    }
}

struct Shared<J> {
    state: Mutex<State<J>>,
    wake: Condvar,
    busy: AtomicBool,
}

impl<J> Shared<J> {
    fn lock(&self) -> MutexGuard<'_, State<J>> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// One background thread writing jobs through a sink.
pub struct Writer<J: Job> {
    shared: Arc<Shared<J>>,
    config: WriterConfig,
    thread: Option<JoinHandle<()>>,
}

impl<J: Job> Writer<J> {
    /// Start the thread, which calls `sink` on each job in turn.
    ///
    /// # Errors
    ///
    /// When the thread cannot be started.
    pub fn spawn(
        config: WriterConfig,
        sink: impl FnMut(J) -> Result<(), String> + Send + 'static,
    ) -> std::io::Result<Self> {
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                queue: VecDeque::new(),
                queued_bytes: 0,
                window_start: Instant::now(),
                spent: 0,
                closing: false,
                in_flight: false,
                stats: WriterStats::default(),
            }),
            wake: Condvar::new(),
            busy: AtomicBool::new(false),
        });
        let thread_shared = Arc::clone(&shared);
        let thread_config = config.clone();
        let thread = std::thread::Builder::new()
            .name("mtplx-bank-writer".into())
            .spawn(move || run(&thread_shared, &thread_config, sink))?;
        Ok(Self {
            shared,
            config,
            thread: Some(thread),
        })
    }

    /// Queue `job`, unless a limit drops it; a queued job of the same
    /// session makes way for it.
    pub fn submit(&self, job: J) -> SubmitOutcome {
        let mut state = self.shared.lock();
        let outcome = self.admit(&mut state, &job);
        match outcome {
            SubmitOutcome::Dropped(_) => state.stats.dropped += 1,
            SubmitOutcome::Queued | SubmitOutcome::Replaced => {
                state.queued_bytes = state.queued_bytes.saturating_add(job.bytes());
                state.queue.push_back(job);
                self.shared.wake.notify_all();
            }
        }
        outcome
    }

    fn admit(&self, state: &mut State<J>, job: &J) -> SubmitOutcome {
        if state.closing {
            return SubmitOutcome::Dropped("writer_closed");
        }
        let mut replaced = false;
        if let Some(session) = job.session() {
            let older = state
                .queue
                .iter()
                .position(|queued| queued.session() == Some(session));
            if let Some(older) = older.and_then(|index| state.queue.remove(index)) {
                state.queued_bytes = state.queued_bytes.saturating_sub(older.bytes());
                state.stats.replaced += 1;
                replaced = true;
            }
        }
        if state.queue.len() >= self.config.queue {
            return SubmitOutcome::Dropped("writer_queue_full");
        }
        let backlog = state.queued_bytes.saturating_add(job.bytes());
        if backlog > self.config.backlog_bytes {
            return SubmitOutcome::Dropped("writer_backlog_full");
        }
        state.roll_window();
        if state.spent.saturating_add(backlog) > self.config.budget_per_hour {
            return SubmitOutcome::Dropped("write_budget_exhausted");
        }
        if replaced {
            SubmitOutcome::Replaced
        } else {
            SubmitOutcome::Queued
        }
    }

    /// Drop every queued job `cancelled` picks; the count dropped. The job
    /// being written, if any, is not queued and finishes.
    pub fn cancel(&self, cancelled: impl Fn(&J) -> bool) -> usize {
        let count = {
            let mut state = self.shared.lock();
            let before = state.queue.len();
            let mut freed = 0u64;
            state.queue.retain(|job| {
                let drop = cancelled(job);
                if drop {
                    freed = freed.saturating_add(job.bytes());
                }
                !drop
            });
            let count = before - state.queue.len();
            state.queued_bytes = state.queued_bytes.saturating_sub(freed);
            state.stats.cancelled = state
                .stats
                .cancelled
                .saturating_add(u64::try_from(count).unwrap_or(u64::MAX));
            count
        };
        if count > 0 {
            // A flush waiting on the queue may be done now.
            self.shared.wake.notify_all();
        }
        count
    }

    /// Tell the writer whether the engine is serving requests.
    pub fn set_busy(&self, busy: bool) {
        self.shared.busy.store(busy, Ordering::Release);
    }

    /// The writer's numbers now.
    #[must_use]
    pub fn stats(&self) -> WriterStats {
        let state = self.shared.lock();
        WriterStats {
            queued: state.queue.len(),
            queued_bytes: state.queued_bytes,
            ..state.stats.clone()
        }
    }

    /// Wait until the queue is empty and no job is being written; `false`
    /// when `timeout` passed first.
    #[must_use]
    pub fn flush(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let mut state = self.shared.lock();
        while !state.queue.is_empty() || state.in_flight {
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            state = self
                .shared
                .wake
                .wait_timeout(state, deadline - now)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
        true
    }
}

impl<J: Job> Drop for Writer<J> {
    fn drop(&mut self) {
        self.shared.lock().closing = true;
        self.shared.busy.store(false, Ordering::Release);
        self.shared.wake.notify_all();
        if let Some(thread) = self.thread.take() {
            // The sink runs under `catch_unwind`, so the thread does not
            // panic; a join error would leave nothing to recover anyway.
            let _ = thread.join();
        }
    }
}

/// The writer thread: take the oldest job once the engine is idle (or has
/// been busy for `busy_max_wait`), write it, count it; drain and stop once
/// closing.
fn run<J: Job>(
    shared: &Shared<J>,
    config: &WriterConfig,
    mut sink: impl FnMut(J) -> Result<(), String>,
) {
    loop {
        let job = {
            let mut busy_since: Option<Instant> = None;
            let mut state = shared.lock();
            loop {
                if state.queue.is_empty() {
                    if state.closing {
                        return;
                    }
                    busy_since = None;
                    state = shared
                        .wake
                        .wait(state)
                        .unwrap_or_else(PoisonError::into_inner);
                    continue;
                }
                let deferring = !state.closing
                    && shared.busy.load(Ordering::Acquire)
                    && busy_since.get_or_insert_with(Instant::now).elapsed() < config.busy_max_wait;
                if !deferring {
                    break;
                }
                drop(state);
                std::thread::sleep(config.busy_poll);
                state = shared.lock();
            }
            let Some(job) = state.queue.pop_front() else {
                continue;
            };
            state.queued_bytes = state.queued_bytes.saturating_sub(job.bytes());
            state.in_flight = true;
            job
        };
        let bytes = job.bytes();
        let result = catch_unwind(AssertUnwindSafe(|| sink(job)));
        let mut state = shared.lock();
        match result {
            Ok(Ok(())) => {
                state.stats.written += 1;
                state.stats.written_bytes = state.stats.written_bytes.saturating_add(bytes);
                state.roll_window();
                state.spent = state.spent.saturating_add(bytes);
            }
            Ok(Err(text)) => {
                state.stats.failed += 1;
                state.stats.last_error = Some(text);
            }
            Err(_) => {
                state.stats.failed += 1;
                state.stats.last_error = Some("panic".into());
            }
        }
        state.in_flight = false;
        shared.wake.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestJob {
        session: Option<String>,
        bytes: u64,
        tag: u32,
    }

    impl Job for TestJob {
        fn bytes(&self) -> u64 {
            self.bytes
        }

        fn session(&self) -> Option<&str> {
            self.session.as_deref()
        }
    }

    fn job(session: &str, bytes: u64, tag: u32) -> TestJob {
        TestJob {
            session: Some(session.into()),
            bytes,
            tag,
        }
    }

    type Tags = Arc<Mutex<Vec<u32>>>;

    fn recording(config: WriterConfig) -> (Writer<TestJob>, Tags) {
        let tags: Tags = Arc::default();
        let sink_tags = Arc::clone(&tags);
        let writer = Writer::spawn(config, move |job: TestJob| {
            sink_tags.lock().expect("tags").push(job.tag);
            Ok(())
        })
        .expect("spawn");
        (writer, tags)
    }

    fn written(tags: &Tags) -> Vec<u32> {
        tags.lock().expect("tags").clone()
    }

    const FLUSH: Duration = Duration::from_secs(5);

    #[test]
    fn jobs_are_written_in_order() {
        let (writer, tags) = recording(WriterConfig::default());
        for (tag, session) in [(1, "a"), (2, "b"), (3, "c")] {
            assert_eq!(writer.submit(job(session, 10, tag)), SubmitOutcome::Queued);
        }
        assert!(writer.flush(FLUSH));
        assert_eq!(written(&tags), [1, 2, 3]);
        let stats = writer.stats();
        assert_eq!((stats.written, stats.written_bytes), (3, 30));
        assert_eq!((stats.queued, stats.queued_bytes), (0, 0));
    }

    #[test]
    fn the_newest_job_of_a_session_wins() {
        let (writer, tags) = recording(WriterConfig::default());
        writer.set_busy(true);
        assert_eq!(writer.submit(job("a", 10, 11)), SubmitOutcome::Queued);
        assert_eq!(writer.submit(job("b", 10, 21)), SubmitOutcome::Queued);
        assert_eq!(writer.submit(job("a", 10, 12)), SubmitOutcome::Replaced);
        writer.set_busy(false);
        assert!(writer.flush(FLUSH));
        assert_eq!(written(&tags), [21, 12]);
        assert_eq!(writer.stats().replaced, 1);
    }

    #[test]
    fn cancel_drops_the_queued_jobs_it_picks() {
        let (writer, tags) = recording(WriterConfig::default());
        writer.set_busy(true);
        for (tag, session) in [(1, "a"), (2, "b"), (3, "c")] {
            assert_eq!(writer.submit(job(session, 10, tag)), SubmitOutcome::Queued);
        }
        assert_eq!(writer.cancel(|queued| queued.session() == Some("b")), 1);
        assert_eq!(
            writer.cancel(|queued| queued.session() == Some("nobody")),
            0
        );
        let stats = writer.stats();
        assert_eq!(
            (stats.queued, stats.queued_bytes, stats.cancelled),
            (2, 20, 1)
        );
        writer.set_busy(false);
        assert!(writer.flush(FLUSH));
        assert_eq!(written(&tags), [1, 3]);
        assert_eq!(writer.cancel(|_| true), 0);
    }

    #[test]
    fn a_full_queue_drops() {
        let (writer, _tags) = recording(WriterConfig {
            queue: 2,
            ..WriterConfig::default()
        });
        writer.set_busy(true);
        assert_eq!(writer.submit(job("a", 1, 1)), SubmitOutcome::Queued);
        assert_eq!(writer.submit(job("b", 1, 2)), SubmitOutcome::Queued);
        assert_eq!(
            writer.submit(job("c", 1, 3)),
            SubmitOutcome::Dropped("writer_queue_full")
        );
        assert_eq!(writer.stats().dropped, 1);
    }

    #[test]
    fn a_full_backlog_drops() {
        let (writer, _tags) = recording(WriterConfig {
            backlog_bytes: 100,
            ..WriterConfig::default()
        });
        writer.set_busy(true);
        assert_eq!(writer.submit(job("a", 60, 1)), SubmitOutcome::Queued);
        assert_eq!(
            writer.submit(job("b", 50, 2)),
            SubmitOutcome::Dropped("writer_backlog_full")
        );
    }

    #[test]
    fn the_hourly_budget_drops() {
        let (writer, tags) = recording(WriterConfig {
            budget_per_hour: 100,
            ..WriterConfig::default()
        });
        assert_eq!(writer.submit(job("a", 60, 1)), SubmitOutcome::Queued);
        assert!(writer.flush(FLUSH));
        assert_eq!(written(&tags), [1]);
        assert_eq!(
            writer.submit(job("b", 50, 2)),
            SubmitOutcome::Dropped("write_budget_exhausted")
        );
    }

    #[test]
    fn a_busy_engine_defers_writes_for_a_while() {
        let (writer, tags) = recording(WriterConfig {
            busy_poll: Duration::from_millis(10),
            busy_max_wait: Duration::from_secs(5),
            ..WriterConfig::default()
        });
        writer.set_busy(true);
        assert_eq!(writer.submit(job("a", 1, 1)), SubmitOutcome::Queued);
        std::thread::sleep(Duration::from_millis(100));
        assert!(written(&tags).is_empty());
        writer.set_busy(false);
        assert!(writer.flush(FLUSH));
        assert_eq!(written(&tags), [1]);

        let (impatient, tags) = recording(WriterConfig {
            busy_poll: Duration::from_millis(10),
            busy_max_wait: Duration::from_millis(50),
            ..WriterConfig::default()
        });
        impatient.set_busy(true);
        assert_eq!(impatient.submit(job("a", 1, 2)), SubmitOutcome::Queued);
        assert!(impatient.flush(Duration::from_secs(2)));
        assert_eq!(written(&tags), [2]);
    }

    #[test]
    fn sink_errors_and_panics_are_counted() {
        let writer = Writer::spawn(WriterConfig::default(), |job: TestJob| match job.tag {
            1 => Err("disk".into()),
            2 => panic!("sink"),
            _ => Ok(()),
        })
        .expect("spawn");
        for (tag, session) in [(1, "a"), (2, "b"), (3, "c")] {
            assert_eq!(writer.submit(job(session, 1, tag)), SubmitOutcome::Queued);
        }
        assert!(writer.flush(FLUSH));
        let stats = writer.stats();
        assert_eq!((stats.failed, stats.written), (2, 1));
        assert_eq!(stats.last_error.as_deref(), Some("panic"));
    }

    #[test]
    fn dropping_the_writer_drains_the_queue() {
        let (writer, tags) = recording(WriterConfig::default());
        for tag in 0..5 {
            let session = format!("s{tag}");
            assert_eq!(writer.submit(job(&session, 1, tag)), SubmitOutcome::Queued);
        }
        drop(writer);
        assert_eq!(written(&tags), [0, 1, 2, 3, 4]);
    }

    #[test]
    fn the_variables_set_the_byte_limits() {
        let config = WriterConfig::from_vars(|name| match name {
            "MTPLX_SSD_WRITER_BACKLOG_BYTES" => Some("1G".into()),
            "MTPLX_SSD_WRITE_BUDGET_PER_HOUR" => Some("plenty".into()),
            _ => None,
        });
        assert_eq!(config.backlog_bytes, 1 << 30);
        assert_eq!(
            config.budget_per_hour,
            WriterConfig::default().budget_per_hour
        );
        assert_eq!(WriterConfig::from_vars(|_| None), WriterConfig::default());
    }
}
