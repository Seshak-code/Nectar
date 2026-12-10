//! Frames in datagrams, with Reed–Solomon codes over GF(256) so that losing some of them costs nothing.
//!
//! A frame is cut into shards of up to `SHARD` bytes, and the shards into blocks of up to `MOST_DATA`.
//! Each block gets parity shards: any `k` of a block's `k + m` shards give back its `k` data shards. The
//! code is a Cauchy matrix's, which any `k` rows of keep invertible. Blocks are small so that coding a
//! large frame costs a few multiplications a byte, not one for every shard of it.
//!
//! A datagram is a header, then one shard:
//!
//! ```text
//! u16 magic, u8 kind (0 a shard, 1 a hello), u8 version, u32 stream
//! u32 frame, u32 frame length, u16 block, u16 blocks, u8 shard, u8 data shards, u8 parity shards, u8 0,
//! u16 shard size, u16 0, then the shard
//! ```
//!
//! A hello is the header's first 8 bytes, then a u64 token: the borrower sends it from the socket it wants
//! frames on, which also opens the way through a router.

use std::collections::BTreeMap;

pub const MAGIC: u16 = 0x564E;
pub const VERSION: u8 = 1;
pub const KIND_SHARD: u8 = 0;
pub const KIND_HELLO: u8 = 1;
/// Bytes of a shard: a datagram of it stays under the 1,500 bytes most links carry whole
pub const SHARD: usize = 1200;
pub const HEADER: usize = 28;
pub const HELLO: usize = 16;
/// Data shards a block at most
pub const MOST_DATA: usize = 32;
/// How many frames a receiver keeps parts of while waiting for the rest
const FRAMES_KEPT: usize = 64;
/// The largest frame sent by datagram: far larger than a video frame, small enough that a forged
/// header can't make a receiver keep much
pub const MOST_FRAME: usize = 32 << 20;
/// How many frames later a frame's datagrams are counted towards the loss: long enough for late ones
/// to come, short enough that the lender soon hears of a change
const COUNTED_AFTER: u32 = 8;

// ---- GF(256), with x^8 + x^4 + x^3 + x^2 + 1 ----

struct Field {
    exp: [u8; 512],
    log: [u8; 256],
    /// product[a][b], for multiplying a run of bytes by one value with a lookup each
    product: Box<[[u8; 256]; 256]>,
    /// nibbles[a] = a times each low nibble, and a times each high one: a byte's product is the two
    /// looked up and added, sixteen or thirty-two bytes at an instruction
    nibbles: Box<[[[u8; 16]; 2]; 256]>,
}

fn field() -> &'static Field {
    static FIELD: std::sync::OnceLock<Field> = std::sync::OnceLock::new();
    FIELD.get_or_init(|| {
        let (mut exp, mut log) = ([0u8; 512], [0u8; 256]);
        let mut x = 1u16;
        for (i, slot) in exp.iter_mut().take(255).enumerate() {
            *slot = x as u8;
            log[x as usize] = i as u8;
            x <<= 1;
            if x & 0x100 != 0 {
                x ^= 0x11D;
            }
        }
        let (first, rest) = exp.split_at_mut(255);
        for (to, from) in rest.iter_mut().zip(first.iter().cycle()) {
            *to = *from;
        }
        let mut product = Box::new([[0u8; 256]; 256]);
        for a in 1..256 {
            for b in 1..256 {
                product[a][b] = exp[log[a] as usize + log[b] as usize];
            }
        }
        let mut nibbles = Box::new([[[0u8; 16]; 2]; 256]);
        for a in 0..256 {
            for n in 0..16 {
                nibbles[a][0][n] = product[a][n];
                nibbles[a][1][n] = product[a][n << 4];
            }
        }
        Field { exp, log, product, nibbles }
    })
}

fn mul(a: u8, b: u8) -> u8 {
    field().product[a as usize][b as usize]
}

fn inverse(a: u8) -> u8 {
    assert!(a != 0, "zero has no inverse");
    let field = field();
    field.exp[255 - field.log[a as usize] as usize]
}

/// `to` ^= `value` * `from`
fn add_scaled(to: &mut [u8], from: &[u8], value: u8) {
    if value == 0 {
        return;
    }
    let length = to.len().min(from.len());
    let (to, from) = (&mut to[..length], &from[..length]);
    let mut done = 0;
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has AVX2
        done = unsafe { add_scaled_avx2(to, from, &field().nibbles[value as usize]) };
    }
    let row = &field().product[value as usize];
    for (to, &from) in to[done..].iter_mut().zip(&from[done..]) {
        *to ^= row[from as usize];
    }
}

/// add_scaled 32 bytes at a time, as far as whole 32s go. Returns how far that is.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_scaled_avx2(to: &mut [u8], from: &[u8], tables: &[[u8; 16]; 2]) -> usize {
    use std::arch::x86_64::*;
    let whole = to.len().min(from.len()) / 32 * 32;
    // SAFETY: every load and store is within the first `whole` bytes of both slices
    unsafe {
        let low = _mm256_broadcastsi128_si256(_mm_loadu_si128(tables[0].as_ptr().cast()));
        let high = _mm256_broadcastsi128_si256(_mm_loadu_si128(tables[1].as_ptr().cast()));
        let mask = _mm256_set1_epi8(0x0f);
        for at in (0..whole).step_by(32) {
            let bytes = _mm256_loadu_si256(from.as_ptr().add(at).cast());
            let product = _mm256_xor_si256(
                _mm256_shuffle_epi8(low, _mm256_and_si256(bytes, mask)),
                _mm256_shuffle_epi8(high, _mm256_and_si256(_mm256_srli_epi64::<4>(bytes), mask)),
            );
            let into = to.as_mut_ptr().add(at).cast::<__m256i>();
            _mm256_storeu_si256(into, _mm256_xor_si256(_mm256_loadu_si256(into), product));
        }
    }
    whole
}

/// The Cauchy matrix's entry for parity shard `i` of a block of `k` data shards, and data shard `j`
fn cauchy(k: usize, i: usize, j: usize) -> u8 {
    inverse(((k + i) as u8) ^ (j as u8))
}

/// The parity shards of a block of data shards, all of one size
pub fn parity(data: &[&[u8]], count: usize) -> Vec<Vec<u8>> {
    let k = data.len();
    assert!(k + count <= 256 && k > 0);
    let size = data[0].len();
    (0..count)
        .map(|i| {
            let mut shard = vec![0u8; size];
            for (j, piece) in data.iter().enumerate() {
                add_scaled(&mut shard, piece, cauchy(k, i, j));
            }
            shard
        })
        .collect()
}

/// A block's data shards back from any `k` of its shards: `shards[index]` for index < k a data shard, and
/// k + i parity shard i. Returns None with fewer than k.
pub fn recover(k: usize, shards: &[Option<Vec<u8>>]) -> Option<Vec<Vec<u8>>> {
    let present: Vec<usize> = shards.iter().enumerate().filter(|(_, shard)| shard.is_some()).map(|(index, _)| index).take(k).collect();
    if present.len() < k {
        return None;
    }
    if present.iter().all(|&index| index < k) {
        return Some((0..k).map(|index| shards[index].clone().unwrap()).collect());
    }
    // The rows that made the shards there are, as a k by k matrix, inverted
    let mut matrix: Vec<Vec<u8>> = present
        .iter()
        .map(|&index| (0..k).map(|j| if index < k { (index == j) as u8 } else { cauchy(k, index - k, j) }).collect())
        .collect();
    let mut inverse_rows: Vec<Vec<u8>> = (0..k).map(|row| (0..k).map(|column| (row == column) as u8).collect()).collect();
    for column in 0..k {
        let pivot = (column..k).find(|&row| matrix[row][column] != 0)?;
        matrix.swap(column, pivot);
        inverse_rows.swap(column, pivot);
        let scale = inverse(matrix[column][column]);
        for value in matrix[column].iter_mut().chain(inverse_rows[column].iter_mut()) {
            *value = mul(*value, scale);
        }
        for row in 0..k {
            if row != column && matrix[row][column] != 0 {
                let factor = matrix[row][column];
                let (source, source_inverse) = (matrix[column].clone(), inverse_rows[column].clone());
                for (to, from) in matrix[row].iter_mut().zip(&source) {
                    *to ^= mul(factor, *from);
                }
                for (to, from) in inverse_rows[row].iter_mut().zip(&source_inverse) {
                    *to ^= mul(factor, *from);
                }
            }
        }
    }
    let size = shards[present[0]].as_ref().unwrap().len();
    let mut data = Vec::with_capacity(k);
    for (j, row) in inverse_rows.iter().enumerate() {
        if let Some(Some(shard)) = shards.get(j).filter(|_| j < k) {
            data.push(shard.clone());
            continue;
        }
        let mut shard = vec![0u8; size];
        for (position, &index) in present.iter().enumerate() {
            add_scaled(&mut shard, shards[index].as_ref().unwrap(), row[position]);
        }
        data.push(shard);
    }
    Some(data)
}

// ---- Frames into datagrams ----

/// How likely a block may be to lose more shards than its parity covers
const BLOCK_LOST: f64 = 1e-3;

/// How many parity shards a block of `k` data shards gets, for a share of shards expected lost: enough
/// that the block is lost less than once in a thousand, were losses independent. They come in bursts on
/// Wi-Fi, so the share counts half as much again.
pub fn parity_count(k: usize, loss: f64) -> usize {
    let p = (loss * 1.5).clamp(0.001, 0.3);
    let most = (256 - k).min(2 * k + 2);
    for m in 1..most {
        // The chance of more than m of the k + m lost
        let n = k + m;
        let mut term = (1.0 - p).powi(n as i32);
        let mut kept = term;
        for i in 0..m {
            term *= (n - i) as f64 / (i + 1) as f64 * p / (1.0 - p);
            kept += term;
        }
        if 1.0 - kept < BLOCK_LOST {
            return m;
        }
    }
    most
}

/// The datagrams of one frame
/// How a frame of `length` bytes is split: its blocks, and block `block`'s data shards and their size,
/// or None if it has no such block
fn split(length: usize, block: usize) -> Option<(usize, usize, usize)> {
    let shards = length.div_ceil(SHARD).max(1);
    let blocks = shards.div_ceil(MOST_DATA);
    let first = block * MOST_DATA;
    // Every shard of a block the size of its first, the last padded with zeros
    (block < blocks).then(|| (blocks, (shards - first).min(MOST_DATA), SHARD.min(length.saturating_sub(first * SHARD)).max(1)))
}

pub fn datagrams(stream: u32, frame: u32, bytes: &[u8], loss: f64) -> Vec<Vec<u8>> {
    assert!(bytes.len() <= MOST_FRAME, "a frame of {} bytes is too large to send by datagram", bytes.len());
    let blocks = split(bytes.len(), 0).map_or(1, |(blocks, _, _)| blocks);
    let mut out = Vec::new();
    for block in 0..blocks {
        let first = block * MOST_DATA;
        let (_, k, size) = split(bytes.len(), block).unwrap();
        let data: Vec<Vec<u8>> = (0..k)
            .map(|index| {
                let start = (first + index) * SHARD;
                let end = (start + size).min(bytes.len());
                let mut shard = bytes.get(start..end).unwrap_or(&[]).to_vec();
                shard.resize(size, 0);
                shard
            })
            .collect();
        let m = parity_count(k, loss);
        let parity = parity(&data.iter().map(Vec::as_slice).collect::<Vec<_>>(), m);
        for (index, shard) in data.iter().chain(&parity).enumerate() {
            let mut datagram = Vec::with_capacity(HEADER + size);
            datagram.extend_from_slice(&MAGIC.to_le_bytes());
            datagram.extend_from_slice(&[KIND_SHARD, VERSION]);
            datagram.extend_from_slice(&stream.to_le_bytes());
            datagram.extend_from_slice(&frame.to_le_bytes());
            datagram.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
            datagram.extend_from_slice(&(block as u16).to_le_bytes());
            datagram.extend_from_slice(&(blocks as u16).to_le_bytes());
            datagram.extend_from_slice(&[index as u8, k as u8, m as u8, 0]);
            datagram.extend_from_slice(&(size as u16).to_le_bytes());
            datagram.extend_from_slice(&[0, 0]);
            datagram.extend_from_slice(shard);
            out.push(datagram);
        }
    }
    out
}

pub fn hello(stream: u32, token: u64) -> [u8; HELLO] {
    let mut out = [0u8; HELLO];
    out[..2].copy_from_slice(&MAGIC.to_le_bytes());
    out[2] = KIND_HELLO;
    out[3] = VERSION;
    out[4..8].copy_from_slice(&stream.to_le_bytes());
    out[8..16].copy_from_slice(&token.to_le_bytes());
    out
}

/// A hello's stream and token
pub fn read_hello(datagram: &[u8]) -> Option<(u32, u64)> {
    if datagram.len() != HELLO || u16::from_le_bytes([datagram[0], datagram[1]]) != MAGIC || datagram[2] != KIND_HELLO || datagram[3] != VERSION {
        return None;
    }
    Some((u32::from_le_bytes(datagram[4..8].try_into().ok()?), u64::from_le_bytes(datagram[8..16].try_into().ok()?)))
}

struct Block {
    k: usize,
    /// Data and parity shards
    n: usize,
    shards: Vec<Option<Vec<u8>>>,
    have: usize,
    data: Option<Vec<Vec<u8>>>,
}

struct Partial {
    length: usize,
    blocks: Vec<Option<Block>>,
    done: usize,
    seen: u32,
}

/// A frame's datagrams: those that came, and those sent
#[derive(Clone, Copy)]
struct Tally {
    seen: u32,
    sent: u32,
}

impl Partial {
    /// What was sent of it: blocks never seen are taken to be as large as the length leaves them, with
    /// parity in the share the others had
    fn tally(&self) -> Tally {
        let (mut data, mut all, mut sent) = (0usize, 0usize, 0usize);
        for block in self.blocks.iter().flatten() {
            data += block.k;
            all += block.n;
            sent += block.n;
        }
        let total_data = self.length.div_ceil(SHARD).max(1);
        if data < total_data && data > 0 {
            sent += (total_data - data) * all / data;
        }
        Tally { seen: self.seen, sent: sent as u32 }
    }
}

/// Puts frames back together from their datagrams, in whatever order they come and with some missing
pub struct Receiver {
    stream: u32,
    frames: BTreeMap<u32, Partial>,
    /// Frames given out, or given up on, which later datagrams of are only counted
    finished: BTreeMap<u32, Tally>,
    /// Datagrams lost and sent, of frames long finished, fading
    lost: f64,
    sent: f64,
}

impl Receiver {
    pub fn new(stream: u32) -> Self {
        Receiver { stream, frames: BTreeMap::new(), finished: BTreeMap::new(), lost: 0.0, sent: 0.0 }
    }

    /// The share of datagrams lost lately, once there's anything to go by
    pub fn loss(&self) -> Option<f64> {
        (self.sent >= 100.0).then(|| self.lost / self.sent)
    }

    /// Takes a datagram in. Returns a frame, once it has enough of it.
    pub fn take(&mut self, datagram: &[u8]) -> Option<(u32, Vec<u8>)> {
        if datagram.len() < HEADER || u16::from_le_bytes([datagram[0], datagram[1]]) != MAGIC || datagram[2] != KIND_SHARD || datagram[3] != VERSION {
            return None;
        }
        let word = |at: usize| u32::from_le_bytes(datagram[at..at + 4].try_into().unwrap());
        let half = |at: usize| u16::from_le_bytes([datagram[at], datagram[at + 1]]) as usize;
        if word(4) != self.stream {
            return None;
        }
        let (frame, length, block, blocks) = (word(8), word(12) as usize, half(16), half(18));
        let (index, k, m, size) = (datagram[20] as usize, datagram[21] as usize, datagram[22] as usize, half(24));
        let shard = &datagram[HEADER..];
        if let Some(tally) = self.finished.get_mut(&frame) {
            tally.seen += 1;
            return None;
        }
        // Everything but the parity count follows from the frame's length, as `datagrams` splits it, so
        // a datagram saying otherwise is no part of a frame: never more than 256 shards a block, which
        // the Cauchy matrix needs, nor shards of different sizes
        if length > MOST_FRAME || shard.len() != size || index >= k + m || k + m > 256 || Some((blocks, k, size)) != split(length, block) {
            return None;
        }
        let partial = self.frames.entry(frame).or_insert_with(|| Partial { length, blocks: (0..blocks).map(|_| None).collect(), done: 0, seen: 0 });
        if partial.length != length || partial.blocks.len() != blocks {
            return None;
        }
        partial.seen += 1;
        let entry = partial.blocks[block].get_or_insert_with(|| Block { k, n: k + m, shards: vec![None; k + m], have: 0, data: None });
        if entry.k != k || entry.n != k + m {
            return None;
        }
        if entry.data.is_some() || entry.shards[index].is_some() {
            return None;
        }
        entry.shards[index] = Some(shard.to_vec());
        entry.have += 1;
        if entry.have >= k {
            entry.data = recover(k, &entry.shards);
            entry.shards = Vec::new();
            partial.done += 1;
        }
        if partial.done < blocks {
            self.forget_old(frame);
            return None;
        }
        let partial = self.frames.remove(&frame)?;
        let tally = partial.tally();
        let mut bytes = Vec::with_capacity(partial.length);
        for block in partial.blocks.into_iter().flatten() {
            for shard in block.data.into_iter().flatten() {
                bytes.extend_from_slice(&shard);
            }
        }
        // A block's shards are its first shard's size; the frame is the length it says
        // Blocks other than the last are whole shards, and the last's padding goes here
        bytes.truncate(partial.length);
        self.finish(frame, Some(tally));
        Some((frame, bytes))
    }

    /// Gives up on a frame: its parts go, and later ones are only counted
    pub fn give_up(&mut self, frame: u32) {
        let tally = self.frames.remove(&frame).map(|partial| partial.tally());
        self.finish(frame, tally);
    }

    /// A frame of nothing that came isn't counted: how much was sent of it isn't known
    fn finish(&mut self, frame: u32, tally: Option<Tally>) {
        self.finished.insert(frame, tally.unwrap_or(Tally { seen: 0, sent: 0 }));
        // Counted once, and then left with nothing sent
        for tally in self.finished.range_mut(..frame.saturating_sub(COUNTED_AFTER)).map(|(_, tally)| tally) {
            if tally.sent > 0 {
                // Over the last thousand datagrams or so
                let fade = 0.999f64.powi(tally.sent as i32);
                self.lost = self.lost * fade + tally.sent.saturating_sub(tally.seen) as f64;
                self.sent = self.sent * fade + tally.sent as f64;
                tally.sent = 0;
            }
        }
        while self.finished.len() > FRAMES_KEPT {
            self.finished.pop_first();
        }
    }

    /// Frames far older than one arriving are given up on
    fn forget_old(&mut self, newest: u32) {
        while self.frames.len() > FRAMES_KEPT {
            let Some((&oldest, _)) = self.frames.first_key_value() else { break };
            if oldest >= newest {
                break;
            }
            self.give_up(oldest);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(seed: u64, length: usize) -> Vec<u8> {
        let mut state = seed | 1;
        (0..length)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state as u8
            })
            .collect()
    }

    #[test]
    fn the_field_is_a_field() {
        for a in 1..=255u8 {
            assert_eq!(mul(a, inverse(a)), 1);
            assert_eq!(mul(a, 1), a);
        }
        assert_eq!(mul(3, 7), mul(7, 3));
        assert_eq!(mul(mul(3, 7), 11), mul(3, mul(7, 11)));
    }

    #[test]
    fn runs_of_bytes_multiply_as_single_ones_do() {
        for length in [0, 1, 31, 32, 33, 100, 1200] {
            let from = noise(length as u64 + 5, length);
            for value in [0u8, 1, 2, 0x53, 0xff] {
                let mut to = noise(length as u64 + 9, length);
                let expected: Vec<u8> = to.iter().zip(&from).map(|(&to, &from)| to ^ mul(value, from)).collect();
                add_scaled(&mut to, &from, value);
                assert_eq!(to, expected, "{length} bytes by {value}");
            }
        }
    }

    #[test]
    fn any_k_shards_give_the_data_back() {
        let k = 6;
        let data: Vec<Vec<u8>> = (0..k).map(|index| noise(index as u64 + 1, 100)).collect();
        let parity = parity(&data.iter().map(Vec::as_slice).collect::<Vec<_>>(), 3);
        let all: Vec<Vec<u8>> = data.iter().chain(&parity).cloned().collect();
        // Every way of losing 3 of the 9
        for a in 0..9 {
            for b in a + 1..9 {
                for c in b + 1..9 {
                    let shards: Vec<Option<Vec<u8>>> = (0..9).map(|index| (![a, b, c].contains(&index)).then(|| all[index].clone())).collect();
                    assert_eq!(recover(k, &shards).unwrap(), data, "losing {a}, {b} and {c}");
                }
            }
        }
        let too_few: Vec<Option<Vec<u8>>> = (0..9).map(|index| (index < 5).then(|| all[index].clone())).collect();
        assert!(recover(k, &too_few).is_none());
    }

    #[test]
    fn frames_come_back_whole_in_any_order_with_shards_lost() {
        for length in [1, 1199, 1200, 1201, 5000, 38_400, 38_401, 300_000] {
            let bytes = noise(length as u64, length);
            let mut datagrams = datagrams(7, 42, &bytes, 0.05);
            // Backwards, and every tenth lost: no block loses more than its parity covers
            datagrams.reverse();
            let mut receiver = Receiver::new(7);
            let mut got = None;
            for (index, datagram) in datagrams.iter().enumerate() {
                if index % 10 == 3 {
                    continue;
                }
                if let Some(frame) = receiver.take(datagram) {
                    got = Some(frame);
                }
            }
            assert_eq!(got, Some((42, bytes)), "{length} bytes");
        }
    }

    #[test]
    fn a_frame_too_damaged_never_comes_and_others_still_do() {
        let first = noise(1, 10_000);
        let mut receiver = Receiver::new(1);
        let lost = datagrams(1, 1, &first, 0.0);
        // Half of the first frame
        for datagram in lost.iter().step_by(2) {
            assert!(receiver.take(datagram).is_none());
        }
        let second = noise(2, 3000);
        let mut got = None;
        for datagram in datagrams(1, 2, &second, 0.0) {
            got = got.or(receiver.take(&datagram));
        }
        assert_eq!(got, Some((2, second)));
        receiver.give_up(1);
        for datagram in lost.iter().skip(1).step_by(2) {
            assert!(receiver.take(datagram).is_none());
        }
    }

    #[test]
    fn forged_and_damaged_datagrams_never_make_a_frame_or_a_panic() {
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let picture: Vec<u8> = (0..100_000u32).map(|at| (at * 7 % 251) as u8).collect();
        let good = datagrams(5, 3, &picture, 0.05);
        let mut receiver = Receiver::new(5);
        // Headers with each field changed at random, and a few bytes of the shards
        for _ in 0..200_000 {
            let mut datagram = good[next() as usize % good.len()].clone();
            for _ in 0..1 + next() % 3 {
                let at = next() as usize % datagram.len().min(HEADER + 8);
                datagram[at] = next() as u8;
            }
            if next() % 8 == 0 {
                datagram.truncate(next() as usize % datagram.len());
            }
            if let Some((frame, bytes)) = receiver.take(&datagram) {
                // Only the real frame can come whole, and then only with its own length
                assert_eq!(frame, 3);
                assert_eq!(bytes.len(), picture.len());
                receiver = Receiver::new(5);
            }
        }
        // Headers that are wholly made up
        for _ in 0..50_000 {
            let mut datagram: Vec<u8> = (0..HEADER + (next() as usize % 1300)).map(|_| next() as u8).collect();
            datagram[..2].copy_from_slice(&MAGIC.to_le_bytes());
            datagram[2] = KIND_SHARD;
            datagram[3] = VERSION;
            datagram[4..8].copy_from_slice(&5u32.to_le_bytes());
            assert_eq!(receiver.take(&datagram), None);
        }
        // And the real frame still comes through after all that
        let mut receiver = Receiver::new(5);
        let whole = good.iter().find_map(|datagram| receiver.take(datagram));
        assert_eq!(whole, Some((3, picture)));
        // The largest claim a datagram can make is refused
        let mut huge = good[0].clone();
        huge[12..16].copy_from_slice(&((MOST_FRAME + 1) as u32).to_le_bytes());
        huge[18..20].copy_from_slice(&u16::MAX.to_le_bytes());
        assert_eq!(Receiver::new(5).take(&huge), None);
    }

    #[test]
    fn strangers_and_other_streams_are_ignored() {
        let mut receiver = Receiver::new(3);
        assert!(receiver.take(&[0u8; 40]).is_none());
        for datagram in datagrams(4, 1, b"not this stream", 0.0) {
            assert!(receiver.take(&datagram).is_none());
        }
        assert_eq!(read_hello(&hello(3, 0xABCD)), Some((3, 0xABCD)));
        assert!(read_hello(&[0u8; HELLO]).is_none());
    }

    #[test]
    fn parity_grows_with_the_loss_expected() {
        assert_eq!(parity_count(1, 0.0), 1);
        assert_eq!(parity_count(32, 0.0), 1);
        let (small, large) = (parity_count(32, 0.01), parity_count(32, 0.05));
        assert!((2..=5).contains(&small) && (6..=12).contains(&large) && small < large, "{small} {large}");
        // Two shards lose one of their datagrams at 5% too often for one parity shard
        assert!(parity_count(2, 0.05) >= 2);
        assert!(parity_count(32, 0.9) <= 66);
    }

    #[test]
    fn the_loss_is_counted_from_what_came_of_each_frame() {
        let mut receiver = Receiver::new(1);
        assert_eq!(receiver.loss(), None);
        for frame in 0..200u32 {
            let datagrams = datagrams(1, frame, &noise(frame as u64 + 1, 6000), 0.05);
            for (index, datagram) in datagrams.iter().enumerate() {
                // One of each frame's lost
                if index != 1 {
                    receiver.take(datagram);
                }
            }
        }
        let sent = datagrams(1, 0, &noise(1, 6000), 0.05).len() as f64;
        let loss = receiver.loss().unwrap();
        assert!((loss - 1.0 / sent).abs() < 0.01, "{loss} against {}", 1.0 / sent);
    }

    /// Run with --ignored --nocapture to see how fast it is
    #[test]
    #[ignore]
    fn speed() {
        let bytes = noise(9, 300_000);
        let started = std::time::Instant::now();
        let datagrams = datagrams(1, 1, &bytes, 0.05);
        let coding = started.elapsed();
        let mut receiver = Receiver::new(1);
        let started = std::time::Instant::now();
        let mut got = None;
        for (index, datagram) in datagrams.iter().enumerate() {
            if index % 12 == 0 {
                continue;
            }
            got = got.or(receiver.take(datagram));
        }
        let decoding = started.elapsed();
        assert!(got.is_some());
        println!("300 KB: coding {coding:?}, putting back with every 12th lost {decoding:?}, {} datagrams", datagrams.len());
    }
}
