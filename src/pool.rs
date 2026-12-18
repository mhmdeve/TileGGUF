//! Persistent worker pool for parallel matvec/FFN chunks.
//!
//! The engine issues ~140 parallel jobs per token; spawning fresh
//! scoped threads for each costs tens of ms/token. Workers here
//! spawn once and synchronize on a generation counter + condvar.
//! The calling thread participates as worker 0.

use std::sync::{Condvar, Mutex, OnceLock};

struct State {
    job: Option<JobPtr>,
    generation: u64,
    remaining: usize,
    workers: usize,
}

#[derive(Clone, Copy)]
struct JobPtr(*const (dyn Fn(usize) + Sync));
// SAFETY: the job pointer is only dereferenced while `run` blocks
// waiting for all workers to finish, so the closure outlives use.
unsafe impl Send for JobPtr {}

pub struct Pool {
    state: Mutex<State>,
    wake: Condvar,
    done: Condvar,
}

static POOL: OnceLock<&'static Pool> = OnceLock::new();

fn pool(workers: usize) -> &'static Pool {
    POOL.get_or_init(|| {
        let pool: &'static Pool = Box::leak(Box::new(Pool {
            state: Mutex::new(State {
                job: None,
                generation: 0,
                remaining: 0,
                workers,
            }),
            wake: Condvar::new(),
            done: Condvar::new(),
        }));
        for id in 1..workers {
            std::thread::spawn(move || worker_loop(pool, id));
        }
        pool
    })
}

fn worker_loop(pool: &'static Pool, id: usize) {
    let mut seen_generation = 0u64;
    loop {
        let job = {
            let mut state = pool.state.lock().unwrap();
            loop {
                if state.generation != seen_generation {
                    seen_generation = state.generation;
                    break state.job;
                }
                state = pool.wake.wait(state).unwrap();
            }
        };
        if let Some(job) = job {
            // SAFETY: see JobPtr.
            unsafe { (*job.0)(id) };
        }
        let mut state = pool.state.lock().unwrap();
        state.remaining -= 1;
        if state.remaining == 0 {
            pool.done.notify_all();
        }
    }
}

/// Run `job(worker_id)` on `threads` workers (caller is worker 0)
/// and block until all finish. Falls back to inline for 1 thread
/// or when TILEGGUF_POOL=0 (A/B testing).
pub fn parallel(threads: usize, job: &(dyn Fn(usize) + Sync)) {
    if threads <= 1 {
        job(0);
        return;
    }
    if std::env::var("TILEGGUF_POOL").is_ok_and(|v| v == "0") {
        std::thread::scope(|scope| {
            for id in 1..threads {
                scope.spawn(move || job(id));
            }
            job(0);
        });
        return;
    }
    let pool = pool(threads);
    {
        let mut state = pool.state.lock().unwrap();
        // Pool size is fixed at first use; if a later call asks for
        // more workers than exist, extra chunks run on the caller
        // after the barrier (job ids beyond workers are covered by
        // the caller's loop below).
        state.job = Some(JobPtr(
            // SAFETY: run() blocks until workers finish.
            unsafe {
                std::mem::transmute::<
                    *const (dyn Fn(usize) + Sync),
                    *const (dyn Fn(usize) + Sync + 'static),
                >(job as *const (dyn Fn(usize) + Sync))
            },
        ));
        state.generation += 1;
        state.remaining = state.workers - 1;
        pool.wake.notify_all();
    }
    job(0);
    let workers = {
        let mut state = pool.state.lock().unwrap();
        while state.remaining > 0 {
            state = pool.done.wait(state).unwrap();
        }
        state.job = None;
        state.workers
    };
    // Cover any ids beyond the fixed pool size.
    for id in workers..threads {
        job(id);
    }
}
