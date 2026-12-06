use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use bytes::Bytes;

use crate::{net::messages::c_string_bytes, stats::memory::MemoryUsage};

pub(crate) type Counter = usize;

pub(crate) fn global_name(counter: Counter) -> String {
    format!("__pgdog_{}", counter)
}

#[derive(Debug)]
pub(crate) struct CachedStmt {
    pub(crate) counter: Counter,
    pub(crate) used: AtomicUsize,
    name: Arc<str>,
    name_cstr: Bytes,
}

impl Clone for CachedStmt {
    fn clone(&self) -> Self {
        Self {
            counter: self.counter,
            used: AtomicUsize::new(self.used.load(Ordering::Relaxed)),
            name: self.name.clone(),
            name_cstr: self.name_cstr.clone(),
        }
    }
}

impl MemoryUsage for CachedStmt {
    fn memory_usage(&self) -> usize {
        self.counter.memory_usage()
            + std::mem::size_of::<AtomicUsize>()
            + self.name.len()
            + self.name_cstr.len()
    }
}

impl CachedStmt {
    pub(crate) fn new(counter: Counter, name: &str, used: usize) -> Self {
        Self {
            counter,
            used: AtomicUsize::new(used),
            name: Arc::from(name),
            name_cstr: c_string_bytes(name),
        }
    }

    #[inline]
    pub(crate) fn used(&self) -> usize {
        self.used.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn name(&self) -> String {
        self.name.to_string()
    }

    #[inline]
    pub(crate) fn name_arc(&self) -> Arc<str> {
        self.name.clone()
    }

    #[inline]
    pub(crate) fn name_str(&self) -> &str {
        &self.name
    }

    #[inline]
    pub(crate) fn name_cstr(&self) -> Bytes {
        self.name_cstr.clone()
    }
}
