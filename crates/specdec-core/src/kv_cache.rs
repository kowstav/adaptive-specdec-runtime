use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum KvPrecision {
    Fp16,
    Int8,
    Int4,
}

impl KvPrecision {
    /// Effective bytes per scalar element including group scales/zeros (group_size=16).
    pub fn bytes_per_elem(self) -> f64 {
        match self {
            KvPrecision::Fp16 => 2.0,
            KvPrecision::Int8 => 1.0 + 2.0 / 16.0, // int8 + fp16 scale per 16
            KvPrecision::Int4 => 0.5 + 4.0 / 16.0, // int4 + fp16 scale + fp16 zero per 16
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            KvPrecision::Fp16 => "fp16",
            KvPrecision::Int8 => "int8",
            KvPrecision::Int4 => "int4",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KvError {
    OutOfBlocks { needed: usize, available: usize },
    RequestAlreadyExists(u64),
    UnknownRequest(u64),
}

/// Paged KV block pool manager supporting O(1) allocation, speculative append,
/// and exact rollback of rejected draft tokens.
#[derive(Debug, Clone)]
pub struct PagedKvManager {
    total_blocks: usize,
    block_size: usize,
    bytes_per_block: usize,
    free_blocks: Vec<usize>,
    block_tables: BTreeMap<u64, Vec<usize>>,
    committed_tokens: BTreeMap<u64, usize>,
    peak_used_blocks: usize,
}

impl PagedKvManager {
    pub fn new(
        total_blocks: usize,
        block_size: usize,
        num_kv_layers: usize,
        num_kv_heads: usize,
        head_dim: usize,
        precision: KvPrecision,
    ) -> Self {
        let free_blocks: Vec<usize> = (0..total_blocks).rev().collect();
        let elems_per_block = 2 * num_kv_layers * num_kv_heads * block_size * head_dim;
        let bytes_per_block =
            ((elems_per_block as f64) * precision.bytes_per_elem()).ceil() as usize;
        Self {
            total_blocks,
            block_size,
            bytes_per_block: bytes_per_block.max(1),
            free_blocks,
            block_tables: BTreeMap::new(),
            committed_tokens: BTreeMap::new(),
            peak_used_blocks: 0,
        }
    }

    pub fn total_blocks(&self) -> usize {
        self.total_blocks
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    pub fn free_blocks(&self) -> usize {
        self.free_blocks.len()
    }

    pub fn used_blocks(&self) -> usize {
        self.total_blocks - self.free_blocks.len()
    }

    pub fn peak_used_blocks(&self) -> usize {
        self.peak_used_blocks
    }

    pub fn peak_vram_gb(&self) -> f64 {
        (self.peak_used_blocks * self.bytes_per_block) as f64 / (1024.0 * 1024.0 * 1024.0)
    }

    pub fn free_fraction(&self) -> f64 {
        if self.total_blocks == 0 {
            0.0
        } else {
            self.free_blocks.len() as f64 / self.total_blocks as f64
        }
    }

    fn blocks_for_tokens(&self, tokens: usize) -> usize {
        if tokens == 0 {
            0
        } else {
            tokens.div_ceil(self.block_size)
        }
    }

    pub fn register_request(&mut self, req_id: u64, initial_tokens: usize) -> Result<(), KvError> {
        if self.block_tables.contains_key(&req_id) {
            return Err(KvError::RequestAlreadyExists(req_id));
        }
        let needed = self.blocks_for_tokens(initial_tokens);
        if needed > self.free_blocks.len() {
            return Err(KvError::OutOfBlocks {
                needed,
                available: self.free_blocks.len(),
            });
        }
        let mut tbl = Vec::with_capacity(needed);
        for _ in 0..needed {
            let blk = self.free_blocks.pop().expect("checked capacity");
            tbl.push(blk);
        }
        self.block_tables.insert(req_id, tbl);
        self.committed_tokens.insert(req_id, initial_tokens);
        self.peak_used_blocks = self.peak_used_blocks.max(self.used_blocks());
        Ok(())
    }

    pub fn ensure_capacity_for_tokens(
        &mut self,
        req_id: u64,
        target_tokens: usize,
    ) -> Result<(), KvError> {
        let cur_blocks = self
            .block_tables
            .get(&req_id)
            .ok_or(KvError::UnknownRequest(req_id))?
            .len();
        let needed_total = self.blocks_for_tokens(target_tokens);
        if needed_total <= cur_blocks {
            return Ok(());
        }
        let delta = needed_total - cur_blocks;
        if delta > self.free_blocks.len() {
            return Err(KvError::OutOfBlocks {
                needed: delta,
                available: self.free_blocks.len(),
            });
        }
        let tbl = self
            .block_tables
            .get_mut(&req_id)
            .expect("verified request exists");
        for _ in 0..delta {
            tbl.push(self.free_blocks.pop().expect("checked capacity"));
        }
        self.peak_used_blocks = self.peak_used_blocks.max(self.used_blocks());
        Ok(())
    }

    /// Commit `new_committed_tokens` after speculative verification and immediately
    /// return any trailing draft blocks above the committed token count to the pool.
    pub fn commit_and_rollback(
        &mut self,
        req_id: u64,
        new_committed_tokens: usize,
    ) -> Result<usize, KvError> {
        let keep_blocks = self.blocks_for_tokens(new_committed_tokens);
        let tbl = self
            .block_tables
            .get_mut(&req_id)
            .ok_or(KvError::UnknownRequest(req_id))?;
        let mut rolled_back = 0usize;
        while tbl.len() > keep_blocks {
            if let Some(blk) = tbl.pop() {
                self.free_blocks.push(blk);
                rolled_back += 1;
            }
        }
        self.committed_tokens.insert(req_id, new_committed_tokens);
        Ok(rolled_back)
    }

    pub fn free_request(&mut self, req_id: u64) -> Result<(), KvError> {
        let mut tbl = self
            .block_tables
            .remove(&req_id)
            .ok_or(KvError::UnknownRequest(req_id))?;
        self.committed_tokens.remove(&req_id);
        while let Some(blk) = tbl.pop() {
            self.free_blocks.push(blk);
        }
        Ok(())
    }

    pub fn block_table(&self, req_id: u64) -> Option<&[usize]> {
        self.block_tables.get(&req_id).map(Vec::as_slice)
    }

    /// Structural non-aliasing and allocation conservation check.
    pub fn verify_invariants(&self) -> Result<(), String> {
        let mut seen = HashSet::new();
        let mut allocated = 0usize;
        for (req_id, tbl) in &self.block_tables {
            for &blk in tbl {
                if blk >= self.total_blocks {
                    return Err(format!("req {req_id} owns out-of-range block {blk}"));
                }
                if !seen.insert(blk) {
                    return Err(format!("block {blk} aliased across requests"));
                }
                allocated += 1;
            }
        }
        for &blk in &self.free_blocks {
            if !seen.insert(blk) {
                return Err(format!(
                    "free block {blk} collides with allocated or duplicate"
                ));
            }
        }
        if allocated + self.free_blocks.len() != self.total_blocks {
            return Err(format!(
                "block conservation violated: alloc={} free={} total={}",
                allocated,
                self.free_blocks.len(),
                self.total_blocks
            ));
        }
        Ok(())
    }
}
