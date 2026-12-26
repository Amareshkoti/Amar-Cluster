//! A small persistent thread pool. A token needs hundreds of short parallel
//! sections, so workers spin briefly between them before going to sleep.

use std::{
    panic::{catch_unwind, AssertUnwindSafe},
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*},
        Arc, Condvar, Mutex,
    },
    thread::JoinHandle,
};

type Task<'a> = dyn Fn(usize) + Sync + 'a;

#[derive(Clone, Copy)]
struct Job {
    task: *const Task<'static>,
    chunks: usize,
}
// SAFETY: the pointee is Sync and `Pool::run` keeps it alive until every worker is done.
unsafe impl Send for Job {}

struct Shared {
    job: Mutex<Option<Job>>, // None asks the workers to quit
    wake: Condvar,
    generation: AtomicU64,
    next: AtomicUsize,
    busy: AtomicUsize,
    panicked: AtomicBool,
}

pub struct Pool {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
}

fn work(s: &Shared, task: &Task, chunks: usize) {
    let r = catch_unwind(AssertUnwindSafe(|| loop {
        let i = s.next.fetch_add(1, Relaxed);
        if i >= chunks {
            break;
        }
        task(i);
    }));
    if r.is_err() {
        s.panicked.store(true, Relaxed);
    }
}

fn worker(s: Arc<Shared>) {
    let mut seen = 0;
    loop {
        let mut spins = 0;
        while s.generation.load(Acquire) == seen && spins < 20_000 {
            std::hint::spin_loop();
            spins += 1;
        }
        let job = {
            let mut g = s.job.lock().unwrap();
            while s.generation.load(Acquire) == seen {
                g = s.wake.wait(g).unwrap();
            }
            seen = s.generation.load(Acquire);
            *g
        };
        let Some(job) = job else { return };
        // SAFETY: `run` does not return before `busy` reaches zero, so the task is alive.
        work(&s, unsafe { &*job.task }, job.chunks);
        s.busy.fetch_sub(1, Release);
    }
}

impl Pool {
    pub fn new(threads: usize) -> Self {
        let shared = Arc::new(Shared {
            job: Mutex::new(None),
            wake: Condvar::new(),
            generation: AtomicU64::new(0),
            next: AtomicUsize::new(0),
            busy: AtomicUsize::new(0),
            panicked: AtomicBool::new(false),
        });
        let workers = (1..threads.max(1))
            .map(|_| {
                let s = shared.clone();
                std::thread::spawn(move || worker(s))
            })
            .collect();
        Self { shared, workers }
    }

    pub fn threads(&self) -> usize {
        self.workers.len() + 1
    }

    fn publish(&self, job: Option<Job>) {
        let mut g = self.shared.job.lock().unwrap();
        *g = job;
        self.shared.generation.fetch_add(1, Release);
        self.shared.wake.notify_all();
    }

    /// Calls `task(i)` for every `i < chunks`, spread over all threads.
    /// Takes `&mut self` so that two sections can never overlap.
    pub fn run(&mut self, chunks: usize, task: &(dyn Fn(usize) + Sync)) {
        if self.workers.is_empty() || chunks <= 1 {
            return (0..chunks).for_each(task);
        }
        let s = &*self.shared;
        s.next.store(0, Relaxed);
        s.busy.store(self.workers.len(), Relaxed);
        // SAFETY: only erases the lifetime; see the wait below.
        let task_static: *const Task<'static> = unsafe { std::mem::transmute(task as *const Task<'_>) };
        self.publish(Some(Job { task: task_static, chunks }));
        work(s, task, chunks);
        let mut spins = 0u32;
        while s.busy.load(Acquire) != 0 {
            spins += 1;
            if spins < 20_000 { std::hint::spin_loop() } else { std::thread::yield_now() }
        }
        if s.panicked.swap(false, Relaxed) {
            panic!("a compute thread panicked");
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.publish(None);
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_every_chunk_exactly_once() {
        let mut pool = Pool::new(4);
        for n in 0..500 {
            let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            pool.run(n, &|i| {
                hits[i].fetch_add(1, Relaxed);
            });
            assert!(hits.iter().all(|h| h.load(Relaxed) == 1));
        }
    }

    #[test]
    fn survives_a_panicking_task() {
        let mut pool = Pool::new(3);
        let r = catch_unwind(AssertUnwindSafe(|| pool.run(8, &|i| assert!(i != 5))));
        assert!(r.is_err());
        pool.run(8, &|_| {});
    }
}
