//! Fast compression for a stream of calls: an LZ whose window spans blocks, so a frame's commands
//! are copied from the frame before's, which are nearly the same. Blocks are at most BLOCK long.
//!
//! A packed block is sequences of: a token (the high 4 bits the literal count, the low 4 bits the
//! match length less MIN_MATCH, 15 in either meaning the rest follows as a little-endian base-128
//! number), the literals, then, unless the block ended, the match's offset as a base-128 number too.
//! Offsets 0 to 3 mean one of the last four of the block's matches, the latest first, and any other is
//! the offset plus 3. Calls change a few values and keep the rest, so the same few offsets come up
//! again and again, and they're tried first. Matches long enough to need more than 15 are often far
//! longer, a frame's commands copied whole, which bytes of 255 at a time spent a byte on every 255 of.
//!
//! In a capture of The Witcher 3 (mostly its World Map, 1,074 MB), offsets were 46% of what was
//! packed and runs of 255 another 24%, before both changed: 17% of matches were at one of the four
//! offsets before the last, which was tried alone.
//!
//! The window is a ring, so nothing ever has to slide, which would stop the stream for as long as it took
//! to copy. A block that wouldn't fit before the ring's end goes at its start, and what's above it is
//! still there to copy from, until a later block is written over it. An offset counts back around the
//! ring: a match never runs past the ring's end, nor into the block being written.
//!
//! The window is long as games write a lot. The Witcher 3 writes about 9 MB a frame, with its foliage
//! coming back in other orders, and much of it repeats from further back than a second or so: 64 MiB
//! brought 385 MB of that to 100 MB, and 256 MiB to 64 MB.
//!
//! Blocks are packed several at a time, on several threads, as compressing was the longest wait in a
//! frame of The Witcher 3's. All of a batch's bytes go in the ring first, and it's only read until they're
//! packed. A block can copy from anything before it, in the batch or not, as the other end unpacks in
//! order, but not from a block after it, which the other end won't have. The threads share one table of
//! where things were seen, without locking: an entry that one overwrites is only a match another
//! misses, and what an entry points at is always compared before it's used.
//!
//! Bytes that don't compress go as they are, into both ends' windows all the same, as a later block in
//! the batch may have found them. Unpacking checks its bounds: what comes off the network can only read
//! this stream's own window.
//!
//! Then each batch's packed blocks are Huffman-coded, with codes of the batch's own (huffman.rs): a block
//! splits into four streams, its tokens, literals, offsets and longer counts, and each is coded on its
//! own, as tokens and offsets take few values most of the time and a byte each spends too much on them.
//! In the capture above that took 15.9 MB to about 11.7. A batch goes uncoded where that saves nothing.
//!
//! On a stream, each piece is a u32 of its length times four plus its kind, then its bytes (Writer and
//! Reader): a packed block, a block as it is, a batch's codes, or a packed block coded with them.

use std::io::{self, Read, Write};
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use crate::huffman::{self, Code};
use crate::pool::Pool;

/// The most one block holds
pub const BLOCK: usize = 1 << 16;
/// How far back a match can reach: the size of the ring, which each end only uses as it's reached
const WINDOW: usize = 256 << 20;
const MIN_MATCH: usize = 4;
/// A match that isn't at the last offset costs more than a few bytes are worth
const FAR_LEAST: usize = 8;
const TABLE_BITS: u32 = 20;
/// The most packed at once: this many blocks go out together when they're waiting
const BATCH: usize = 32;
/// Threads compressing, this one among them. They take from the game's cores, so not all of them.
/// NECTAR_PACK_THREADS says how many.
const MOST_THREADS: usize = 4;
static PACKING: Pool = Pool::new();

fn threads() -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| {
        std::env::var("NECTAR_PACK_THREADS").ok().and_then(|value| value.parse().ok()).unwrap_or_else(|| {
            std::thread::available_parallelism().map_or(1, |count| count.get() / 2).clamp(1, MOST_THREADS)
        })
    })
}
/// Bytes tried before a block that hasn't shrunk is given up on
const TRIAL: usize = 4 << 10;
/// How far apart positions inside a match are remembered
const SKIP: usize = 32;

fn bad() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "a packed block doesn't unpack")
}

/// # Safety
/// `at + 4` must be within `bytes`.
#[inline(always)]
unsafe fn word(bytes: &[u8], at: usize) -> u32 {
    debug_assert!(at + 4 <= bytes.len());
    unsafe { (bytes.as_ptr().add(at) as *const u32).read_unaligned() }
}

/// # Safety
/// `at + 8` must be within `bytes`.
#[inline(always)]
unsafe fn long_word(bytes: &[u8], at: usize) -> u64 {
    debug_assert!(at + 8 <= bytes.len());
    unsafe { (bytes.as_ptr().add(at) as *const u64).read_unaligned() }
}

/// # Safety
/// `at + 8` must be within `bytes`.
#[inline(always)]
unsafe fn slot(bytes: &[u8], at: usize) -> usize {
    let value = unsafe { long_word(bytes, at) };
    (value.wrapping_mul(0x9E37_79B1_85EB_CA87) >> (64 - TABLE_BITS)) as usize
}

/// How far `a` and `b` agree, up to `limit` bytes
#[inline(always)]
fn agree(bytes: &[u8], a: usize, b: usize, limit: usize) -> usize {
    debug_assert!(a.max(b) + limit <= bytes.len());
    let mut length = 0;
    while length + 8 <= limit {
        // Within `limit` of both
        let difference = unsafe { long_word(bytes, a + length) ^ long_word(bytes, b + length) };
        if difference != 0 {
            return length + (difference.trailing_zeros() / 8) as usize;
        }
        length += 8;
    }
    while length < limit && bytes[a + length] == bytes[b + length] {
        length += 1;
    }
    length
}

/// Where a match at `at` with this offset reads from, around a ring of `window` bytes
#[inline(always)]
fn source_of(at: usize, offset: usize, window: usize) -> usize {
    if offset <= at { at - offset } else { at + window - offset }
}

/// Offsets that mean one of the recent ones
const RECENT: usize = 4;

#[inline(always)]
fn base128(out: &mut Vec<u8>, mut value: usize) {
    while value >= 0x80 {
        out.push(value as u8 | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

/// The recent offsets, after a match at `offset`, which was recent[index] if it was one: it goes first
#[inline(always)]
fn remember(recent: &mut [usize; RECENT], index: Option<usize>, offset: usize) {
    let index = index.unwrap_or(RECENT - 1);
    recent.copy_within(0..index, 1);
    recent[0] = offset;
}

/// Literals, then a match of this length and written offset, if the block hasn't ended
#[inline(always)]
fn sequence(out: &mut Vec<u8>, literals: &[u8], matched: Option<(usize, usize)>) {
    let long = matched.map_or(0, |(length, _)| length - MIN_MATCH);
    out.push(((literals.len().min(15) as u8) << 4) | long.min(15) as u8);
    if literals.len() >= 15 {
        base128(out, literals.len() - 15);
    }
    out.extend_from_slice(literals);
    if let Some((_, written)) = matched {
        base128(out, written);
        if long >= 15 {
            base128(out, long - 15);
        }
    }
}

/// One direction's packing end
pub struct Packer {
    history: Vec<u8>,
    at: usize,
    /// The ring has gone round, so what's above `at` is old bytes rather than nothing
    round: bool,
    table: Vec<AtomicU32>,
    /// Each block of a batch, packed, and whether that came out smaller
    coded: Vec<Mutex<(Vec<u8>, bool)>>,
}

impl Default for Packer {
    fn default() -> Self {
        Self::sized(WINDOW)
    }
}

/// The ring and the table, as all the threads see them
struct Shared<'a> {
    history: &'a [u8],
    table: &'a [AtomicU32],
    round: bool,
    /// The end of the batch: what's above it, on a ring that's gone round, is the same at both ends
    frontier: usize,
}

impl Shared<'_> {
    /// How much a match at `scan` from `source` may be, or 0 if it can't be there at all
    #[inline(always)]
    fn room(&self, source: usize, scan: usize, end: usize) -> usize {
        if source < scan {
            end - scan
        } else if self.round && source >= self.frontier {
            (end - scan).min(self.history.len() - source)
        } else {
            0
        }
    }

    /// Packs the block at start..end into `out`, and returns false if it should go as it is
    fn pack(&self, start: usize, end: usize, out: &mut Vec<u8>) -> bool {
        out.clear();
        let (bytes, window) = (self.history, self.history.len());
        let last_start = end.saturating_sub(12);
        let (mut scan, mut anchor, mut misses) = (start, start, 0usize);
        let mut recent = [0usize; RECENT];
        let mut tried = false;
        while scan < last_start {
            if !tried && scan - start >= TRIAL {
                tried = true;
                if out.len() * 8 > (scan - start) * 7 {
                    return false;
                }
            }
            // scan is below last_start, 12 before the end
            let wanted = unsafe { word(bytes, scan) };
            // The match, as (offset, which recent one it is, length)
            let mut found = None;
            for (index, &offset) in recent.iter().enumerate() {
                if offset == 0 {
                    break;
                }
                let source = source_of(scan, offset, window);
                let room = self.room(source, scan, end);
                if room >= MIN_MATCH && unsafe { word(bytes, source) } == wanted {
                    found = Some((offset, Some(index), agree(bytes, source, scan, room)));
                    break;
                }
            }
            if found.is_none() {
                let entry = &self.table[unsafe { slot(bytes, scan) }];
                let candidate = entry.load(Ordering::Relaxed) as usize;
                let room = self.room(candidate, scan, end);
                if room >= FAR_LEAST && unsafe { word(bytes, candidate) } == wanted {
                    let length = agree(bytes, candidate, scan, room);
                    if length >= FAR_LEAST {
                        let offset = if candidate < scan { scan - candidate } else { scan + window - candidate };
                        found = Some((offset, None, length));
                    }
                }
                entry.store(scan as u32, Ordering::Relaxed);
            }
            let Some((offset, index, length)) = found else {
                misses += 1;
                scan += 1 + (misses >> 5);
                continue;
            };
            misses = 0;
            let written = index.unwrap_or(offset + RECENT - 1);
            sequence(out, &bytes[anchor..scan], Some((length, written)));
            // A few of those passed over, so a later block can find them: only so many, as copying a
            // long match should cost little
            let stop = (scan + length).min(last_start);
            let mut skipped = scan + 1;
            while skipped < stop {
                self.table[unsafe { slot(bytes, skipped) }].store(skipped as u32, Ordering::Relaxed);
                skipped += SKIP;
            }
            remember(&mut recent, index, offset);
            scan += length;
            anchor = scan;
        }
        sequence(out, &bytes[anchor..end], None);
        out.len() < end - start
    }
}

impl Packer {
    fn sized(window: usize) -> Self {
        let table = (0..1usize << TABLE_BITS).map(|_| AtomicU32::new(0)).collect();
        let coded = (0..BATCH).map(|_| Mutex::new((Vec::new(), false))).collect();
        Self { history: vec![0; window], at: 0, round: false, table, coded }
    }

    /// Packs these bytes into blocks, each given to `emit` in order with whether it's packed: if not, it goes
    /// as it is.
    pub fn pack_all(&mut self, bytes: &[u8], mut emit: impl FnMut(&[u8], bool) -> io::Result<()>) -> io::Result<()> {
        let window = self.history.len();
        let mut blocks = bytes.chunks(BLOCK).peekable();
        while blocks.peek().is_some() {
            if self.at + BLOCK > window {
                self.at = 0;
                self.round = true;
            }
            // As many as go in one piece, before the end of the ring
            let mut places = Vec::with_capacity(BATCH);
            while places.len() < BATCH && self.at + BLOCK <= window {
                let Some(block) = blocks.next() else { break };
                let start = self.at;
                self.at = start + block.len();
                self.history[start..self.at].copy_from_slice(block);
                places.push((start, self.at));
            }
            let shared = Shared { history: &self.history, table: &self.table, round: self.round, frontier: self.at };
            let (next, coded, places_ref) = (AtomicUsize::new(0), &self.coded, &places);
            let work = || {
                loop {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&(start, end)) = places_ref.get(index) else { return };
                    let mut slot = coded[index].lock().unwrap_or_else(|p| p.into_inner());
                    let slot = &mut *slot;
                    slot.1 = shared.pack(start, end, &mut slot.0);
                }
            };
            PACKING.run(threads().min(places.len()).saturating_sub(1), &work);
            for (index, &(start, end)) in places.iter().enumerate() {
                let slot = coded[index].lock().unwrap_or_else(|p| p.into_inner());
                if slot.1 {
                    emit(&slot.0, true)?;
                } else {
                    emit(&self.history[start..end], false)?;
                }
            }
        }
        Ok(())
    }
}

/// A packed block's four streams
const STREAMS: usize = 4;
const TOKENS: usize = 0;
const LITERALS: usize = 1;
const OFFSETS: usize = 2;
const COUNTS: usize = 3;

/// What a piece on the stream is: the low two bits of its head
const PACKED: u32 = 0;
const RAW: u32 = 1;
const CODES: u32 = 2;
const CODED: u32 = 3;

/// Order-0 entropy, in bits, of what these counts describe: what no code could beat
fn entropy_bits(counts: &[u64; 256]) -> f64 {
    let total: u64 = counts.iter().sum();
    counts.iter().filter(|&&count| count > 0).map(|&count| count as f64 * (total as f64 / count as f64).log2()).sum()
}

/// A packed block's bytes, split into its streams, which are cleared first
fn split(coded: &[u8], streams: &mut [Vec<u8>; STREAMS]) -> io::Result<()> {
    streams.iter_mut().for_each(Vec::clear);
    let mut at = 0;
    let count = |at: &mut usize, value: usize, counts: &mut Vec<u8>| -> io::Result<usize> {
        if value < 15 {
            return Ok(value);
        }
        let before = *at;
        let more = read_base128(coded, at)?;
        counts.extend_from_slice(&coded[before..*at]);
        Ok(15 + more)
    };
    loop {
        let token = *coded.get(at).ok_or_else(bad)?;
        at += 1;
        streams[TOKENS].push(token);
        let literals = count(&mut at, (token >> 4) as usize, &mut streams[COUNTS])?;
        streams[LITERALS].extend_from_slice(coded.get(at..at + literals).ok_or_else(bad)?);
        at += literals;
        if at == coded.len() {
            return Ok(());
        }
        let start = at;
        read_base128(coded, &mut at)?;
        streams[OFFSETS].extend_from_slice(&coded[start..at]);
        count(&mut at, (token & 15) as usize, &mut streams[COUNTS])?;
    }
}

/// The packed block that `split` made these streams of, appended to `out`; every stream must be used up
fn join(streams: &[Vec<u8>; STREAMS], out: &mut Vec<u8>) -> io::Result<()> {
    let [tokens, literals, offsets, counts] = streams;
    let (mut literal, mut offset, mut count) = (0usize, 0usize, 0usize);
    // A base-128 number's bytes, from one of the streams
    let copy = |from: &[u8], at: &mut usize, out: &mut Vec<u8>| -> io::Result<usize> {
        let start = *at;
        let value = read_base128(from, at)?;
        out.extend_from_slice(&from[start..*at]);
        Ok(value)
    };
    for (index, &token) in tokens.iter().enumerate() {
        out.push(token);
        let mut length = (token >> 4) as usize;
        if length == 15 {
            length = 15 + copy(counts, &mut count, out)?;
        }
        out.extend_from_slice(literals.get(literal..literal.checked_add(length).ok_or_else(bad)?).ok_or_else(bad)?);
        literal += length;
        // The last sequence ends the block, with no match
        if index + 1 < tokens.len() {
            copy(offsets, &mut offset, out)?;
            if token & 15 == 15 {
                copy(counts, &mut count, out)?;
            }
        }
    }
    if tokens.is_empty() || literal != literals.len() || offset != offsets.len() || count != counts.len() {
        return Err(bad());
    }
    Ok(())
}

/// The codes in use, one for each stream, or none for a stream that goes as it is. Both ends keep them
/// from batch to batch, and a batch changes only those that it says.
#[derive(Default)]
struct Codes([Option<Code>; STREAMS]);

/// What a batch does to a stream's code: on the stream, 0, 1 and its table, or 2
enum Change {
    Raw,
    New(Box<Code>),
    Keep,
}

impl Codes {
    fn write(changes: &[Change; STREAMS], out: &mut Vec<u8>) {
        for change in changes {
            match change {
                Change::Raw => out.push(0),
                Change::New(code) => {
                    out.push(1);
                    code.write(out);
                }
                Change::Keep => out.push(2),
            }
        }
    }

    fn change(&mut self, changes: [Change; STREAMS]) {
        for (code, change) in self.0.iter_mut().zip(changes) {
            match change {
                Change::Raw => *code = None,
                Change::New(new) => *code = Some(*new),
                Change::Keep => {}
            }
        }
    }

    fn read(&mut self, bytes: &[u8]) -> io::Result<()> {
        let mut at = 0;
        for code in self.0.iter_mut() {
            let kind = *bytes.get(at).ok_or_else(bad)?;
            at += 1;
            match kind {
                0 => *code = None,
                1 => {
                    *code = Some(Code::read(bytes.get(at..).ok_or_else(bad)?)?);
                    at += huffman::TABLE;
                }
                2 => {}
                _ => return Err(bad()),
            }
        }
        if at != bytes.len() {
            return Err(bad());
        }
        Ok(())
    }

    /// A block's streams, each as a base-128 count of its bytes, then, if it's coded, a base-128 count of
    /// the coded bytes, then those bytes
    fn encode(&self, streams: &[Vec<u8>; STREAMS], out: &mut Vec<u8>) {
        for (code, stream) in self.0.iter().zip(streams) {
            base128(out, stream.len());
            match code {
                Some(code) => {
                    let mut coded = Vec::with_capacity(stream.len());
                    code.encode(stream, &mut coded);
                    base128(out, coded.len());
                    out.extend_from_slice(&coded);
                }
                None => out.extend_from_slice(stream),
            }
        }
    }

    fn decode(&self, coded: &[u8], streams: &mut [Vec<u8>; STREAMS]) -> io::Result<()> {
        let mut at = 0;
        for (code, stream) in self.0.iter().zip(streams.iter_mut()) {
            stream.clear();
            let count = read_base128(coded, &mut at)?;
            // No stream of a block is longer than a block's bytes, which bounds what a count can make it take
            if count > 2 * BLOCK {
                return Err(bad());
            }
            let length = match code {
                Some(_) => read_base128(coded, &mut at)?,
                None => count,
            };
            let bytes = coded.get(at..at.checked_add(length).ok_or_else(bad)?).ok_or_else(bad)?;
            at += length;
            match code {
                Some(code) => code.decode(bytes, count, stream)?,
                None => stream.extend_from_slice(bytes),
            }
        }
        if at != coded.len() {
            return Err(bad());
        }
        Ok(())
    }
}

/// A batch's pieces, Huffman-coded if that saves anything: any change to the codes, then each piece, as
/// (kind, bytes). Pieces are (bytes, whether they're packed). `codes` are those the other end has.
fn code_batch(codes: &mut Codes, pieces: &[(Vec<u8>, bool)]) -> Option<Vec<(u32, Vec<u8>)>> {
    let mut split_pieces = Vec::with_capacity(pieces.len());
    let mut counts = [[0u64; 256]; STREAMS];
    let mut before = 0u64;
    for (bytes, packed) in pieces {
        if !packed {
            split_pieces.push(None);
            continue;
        }
        let mut streams: [Vec<u8>; STREAMS] = Default::default();
        split(bytes, &mut streams).ok()?;
        for (stream, counts) in streams.iter().zip(counts.iter_mut()) {
            for &byte in stream {
                counts[byte as usize] += 1;
            }
        }
        before += bytes.len() as u64;
        split_pieces.push(Some(streams));
    }
    if before == 0 {
        return None;
    }
    // Each stream's cheapest: the code it has, as it is, or a new code, table and all. A new code is
    // built only when the kept one is a sixteenth or more over what the counts alone would cost.
    let mut changes = [Change::Keep, Change::Keep, Change::Keep, Change::Keep];
    let mut after = 0u64;
    for ((change, code), counts) in changes.iter_mut().zip(&codes.0).zip(&counts) {
        let raw: u64 = counts.iter().sum();
        let kept = match code {
            Some(code) => code.covers(counts).then(|| code.cost(counts)),
            None => Some(raw),
        };
        let ideal = (entropy_bits(counts) / 8.0) as u64;
        let mut best = kept.unwrap_or(u64::MAX);
        if best > ideal + ideal / 16 + huffman::TABLE as u64
            && let Some(new) = Code::build(counts)
        {
            let cost = new.cost(counts) + huffman::TABLE as u64;
            if cost < best {
                best = cost;
                *change = Change::New(Box::new(new));
            }
        }
        if raw + 1 < best {
            best = raw;
            *change = if code.is_none() { Change::Keep } else { Change::Raw };
        }
        after += best;
    }
    let changed = changes.iter().any(|change| !matches!(change, Change::Keep));
    // The pieces' own counts come to a few bytes each
    if after + 8 * pieces.len() as u64 + if changed { 4 + 4 * huffman::TABLE as u64 } else { 0 } >= before {
        return None;
    }
    let mut out = Vec::with_capacity(pieces.len() + 1);
    if changed {
        let mut table = Vec::new();
        Codes::write(&changes, &mut table);
        out.push((CODES, table));
        codes.change(changes);
    }
    for ((bytes, _), streams) in pieces.iter().zip(&split_pieces) {
        match streams {
            Some(streams) => {
                let mut coded = Vec::with_capacity(bytes.len());
                codes.encode(streams, &mut coded);
                out.push((CODED, coded));
            }
            None => out.push((RAW, bytes.clone())),
        }
    }
    Some(out)
}

/// The reading end of `code_batch`: the codes in use, and what a coded block is put back into
#[derive(Default)]
struct Decoding {
    codes: Codes,
    streams: [Vec<u8>; STREAMS],
    packed: Vec<u8>,
}

impl Decoding {
    fn codes(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.codes.read(bytes)
    }

    /// A coded block, as the packed block it was
    fn block(&mut self, coded: &[u8]) -> io::Result<&[u8]> {
        self.codes.decode(coded, &mut self.streams)?;
        self.packed.clear();
        join(&self.streams, &mut self.packed)?;
        Ok(&self.packed)
    }
}

/// One direction's unpacking end
pub struct Unpacker {
    history: Vec<u8>,
    at: usize,
    round: bool,
}

impl Default for Unpacker {
    fn default() -> Self {
        Self::sized(WINDOW)
    }
}

impl Unpacker {
    fn sized(window: usize) -> Self {
        Self { history: vec![0; window], at: 0, round: false }
    }
}

/// A base-128 number, of at most 35 bits
#[inline(always)]
fn read_base128(coded: &[u8], from: &mut usize) -> io::Result<usize> {
    let (mut value, mut shift) = (0usize, 0);
    loop {
        let byte = *coded.get(*from).ok_or_else(bad)?;
        *from += 1;
        value |= ((byte & 0x7F) as usize) << shift;
        if byte < 0x80 {
            return Ok(value);
        }
        shift += 7;
        if shift > 28 {
            return Err(bad());
        }
    }
}

impl Unpacker {
    /// A block that went as it is
    pub fn raw(&mut self, block: &[u8]) -> io::Result<()> {
        if block.len() > BLOCK {
            return Err(bad());
        }
        if self.at + BLOCK > self.history.len() {
            self.at = 0;
            self.round = true;
        }
        self.history[self.at..self.at + block.len()].copy_from_slice(block);
        self.at += block.len();
        Ok(())
    }

    /// Unpacks a block
    pub fn unpack(&mut self, coded: &[u8]) -> io::Result<&[u8]> {
        let mut recent = [0usize; RECENT];
        let window = self.history.len();
        if self.at + BLOCK > window {
            self.at = 0;
            self.round = true;
        }
        let start = self.at;
        let limit = start + BLOCK;
        let (mut from, mut to) = (0, start);
        loop {
            let token = *coded.get(from).ok_or_else(bad)?;
            from += 1;
            let mut literals = (token >> 4) as usize;
            if literals == 15 {
                literals = 15 + read_base128(coded, &mut from)?;
            }
            let source = coded.get(from..from.checked_add(literals).ok_or_else(bad)?).ok_or_else(bad)?;
            if to + literals > limit {
                return Err(bad());
            }
            self.history[to..to + literals].copy_from_slice(source);
            from += literals;
            to += literals;
            if from == coded.len() {
                break;
            }
            let written = read_base128(coded, &mut from)?;
            let index = (written < RECENT).then_some(written);
            let offset = match index {
                Some(index) => recent[index],
                None => written - (RECENT - 1),
            };
            let mut length = (token & 15) as usize;
            if length == 15 {
                length = 15 + read_base128(coded, &mut from)?;
            }
            length = length.checked_add(MIN_MATCH).ok_or_else(bad)?;
            if offset == 0 || offset >= window || length > BLOCK || to + length > limit || (offset > to && !self.round) {
                return Err(bad());
            }
            remember(&mut recent, index, offset);
            let source = source_of(to, offset, window);
            if source < to {
                if offset >= length {
                    self.history.copy_within(source..source + length, to);
                } else {
                    for index in to..to + length {
                        self.history[index] = self.history[index - offset];
                    }
                }
            } else {
                // From the last time round: not what's being written, and not past the end
                if source < to + length || source + length > window {
                    return Err(bad());
                }
                self.history.copy_within(source..source + length, to);
            }
            to += length;
        }
        self.at = to;
        Ok(&self.history[start..to])
    }
}

/// Packs what's written into blocks: when one is full, and on flush. Until `start` it passes
/// everything through as it is.
pub struct PackedWriter<W: Write> {
    inner: W,
    packer: Option<Box<Packer>>,
    /// The codes the other end has
    codes: Codes,
    pending: Vec<u8>,
    /// Bytes that went out in blocks
    pub wrote: u64,
    /// Time spent packing them, in nanoseconds
    pub packing: u64,
    /// Where what's packed is also kept as it was, how many more bytes of it, and from when: for working
    /// on the packer with what a real program writes. Each lot that's packed together goes as a u32 of
    /// its length, then its bytes.
    capture: Option<(std::fs::File, u64, std::time::Instant)>,
}

impl<W: Write> PackedWriter<W> {
    pub fn new(inner: W) -> Self {
        Self { inner, packer: None, codes: Codes::default(), pending: Vec::new(), wrote: 0, packing: 0, capture: None }
    }

    /// Keeps the first `most` bytes of what's packed from `from` on in `file`, as they were
    pub fn capture(&mut self, file: std::fs::File, most: u64, from: std::time::Instant) {
        self.capture = Some((file, most, from));
    }

    /// From here on, blocks. What's been written so far goes first, as it is.
    pub fn start(&mut self) -> io::Result<()> {
        self.inner.flush()?;
        self.packer = Some(Box::default());
        self.pending = Vec::with_capacity(BATCH * BLOCK);
        Ok(())
    }

    fn send_blocks(&mut self) -> io::Result<()> {
        let Some(packer) = &mut self.packer else { return Ok(()) };
        if self.pending.is_empty() {
            return Ok(());
        }
        if let Some((file, left, _)) = self.capture.as_mut().filter(|(_, _, from)| *from <= std::time::Instant::now()) {
            let kept = file.write_all(&(self.pending.len() as u32).to_le_bytes()).and_then(|()| file.write_all(&self.pending));
            *left = left.saturating_sub(self.pending.len() as u64 + 4);
            if kept.is_err() || *left == 0 {
                self.capture = None;
            }
        }
        let started = std::time::Instant::now();
        let mut pieces = Vec::with_capacity(BATCH);
        packer.pack_all(&self.pending, |body, packed| {
            pieces.push((body.to_vec(), packed));
            Ok(())
        })?;
        // Off unless NECTAR_PACK_HUFFMAN=1: it codes at only about 34 MB/s of packed bytes so far
        static HUFFMAN: OnceLock<bool> = OnceLock::new();
        let huffman = *HUFFMAN.get_or_init(|| std::env::var("NECTAR_PACK_HUFFMAN").is_ok_and(|value| value == "1"));
        let coded = if huffman { code_batch(&mut self.codes, &pieces) } else { None };
        self.packing += started.elapsed().as_nanos() as u64;
        let plain = || pieces.iter().map(|(bytes, packed)| (if *packed { PACKED } else { RAW }, bytes));
        let mut write = |kind: u32, body: &[u8]| -> io::Result<()> {
            let head = (body.len() as u32) << 2 | kind;
            self.inner.write_all(&head.to_le_bytes())?;
            self.inner.write_all(body)?;
            self.wrote += body.len() as u64 + 4;
            Ok(())
        };
        match &coded {
            Some(coded) => coded.iter().try_for_each(|(kind, body)| write(*kind, body))?,
            None => plain().try_for_each(|(kind, body)| write(kind, body))?,
        }
        self.pending.clear();
        Ok(())
    }
}

impl<W: Write> Write for PackedWriter<W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if self.packer.is_none() {
            return self.inner.write(bytes);
        }
        let take = bytes.len().min(BATCH * BLOCK - self.pending.len());
        self.pending.extend_from_slice(&bytes[..take]);
        if self.pending.len() == BATCH * BLOCK {
            self.send_blocks()?;
        }
        Ok(take)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.send_blocks()?;
        self.inner.flush()
    }
}

/// Unpacks a PackedWriter's stream. Until `start` it passes everything through as it is.
pub struct PackedReader<R: Read> {
    inner: R,
    unpacker: Option<Box<Unpacker>>,
    decoding: Decoding,
    block: Vec<u8>,
    at: usize,
    coded: Vec<u8>,
    /// Bytes that came in blocks, and what they became
    pub came: u64,
    pub became: u64,
}

impl<R: Read> PackedReader<R> {
    pub fn new(inner: R) -> Self {
        Self { inner, unpacker: None, decoding: Decoding::default(), block: Vec::new(), at: 0, coded: Vec::new(), came: 0, became: 0 }
    }

    pub fn start(&mut self) {
        self.unpacker = Some(Box::default());
    }

    pub fn inner(&self) -> &R {
        &self.inner
    }

    /// Whether all it has read so far has been handed on
    pub fn drained(&self) -> bool {
        self.at == self.block.len()
    }
}

impl<R: Read> Read for PackedReader<R> {
    fn read(&mut self, target: &mut [u8]) -> io::Result<usize> {
        let Some(unpacker) = &mut self.unpacker else { return self.inner.read(target) };
        while self.at == self.block.len() {
            let mut head = [0u8; 4];
            self.inner.read_exact(&mut head)?;
            let head = u32::from_le_bytes(head);
            let length = (head >> 2) as usize;
            if length > 2 * BLOCK {
                return Err(bad());
            }
            self.coded.resize(length, 0);
            self.inner.read_exact(&mut self.coded)?;
            self.block.clear();
            match head & 3 {
                RAW => {
                    unpacker.raw(&self.coded)?;
                    self.block.extend_from_slice(&self.coded);
                }
                PACKED => self.block.extend_from_slice(unpacker.unpack(&self.coded)?),
                CODES => self.decoding.codes(&self.coded)?,
                _ => {
                    let packed = self.decoding.block(&self.coded)?;
                    self.block.extend_from_slice(unpacker.unpack(packed)?);
                }
            }
            self.at = 0;
            self.came += length as u64 + 4;
            self.became += self.block.len() as u64;
        }
        let take = target.len().min(self.block.len() - self.at);
        target[..take].copy_from_slice(&self.block[self.at..self.at + take]);
        self.at += take;
        Ok(take)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whats_packed_can_be_kept_as_it_was() {
        let path = std::env::temp_dir().join(format!("nectar-capture-test-{}", std::process::id()));
        let mut writer = PackedWriter::new(Vec::new());
        writer.start().unwrap();
        writer.capture(std::fs::File::create(&path).unwrap(), 24, std::time::Instant::now());
        for lot in [&b"the first lot"[..], b"the second", b"past the most that's kept"] {
            writer.write_all(lot).unwrap();
            writer.flush().unwrap();
        }
        let kept = std::fs::read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let mut expected = Vec::new();
        for lot in [&b"the first lot"[..], b"the second"] {
            expected.extend_from_slice(&(lot.len() as u32).to_le_bytes());
            expected.extend_from_slice(lot);
        }
        assert_eq!(kept, expected);
    }

    #[test]
    fn a_stream_comes_back_the_same() {
        let mut writer = PackedWriter::new(Vec::new());
        writer.write_all(b"before").unwrap();
        writer.start().unwrap();
        let mut sent = Vec::new();
        for frame in 0..40 {
            let frame_bytes = commands(frame);
            writer.write_all(&frame_bytes).unwrap();
            sent.extend_from_slice(&frame_bytes);
            // More than a block at once, of what won't compress
            let bytes = noise(frame as u64, BLOCK * 2 + 17);
            writer.write_all(&bytes).unwrap();
            sent.extend_from_slice(&bytes);
            writer.flush().unwrap();
        }
        writer.flush().unwrap();
        let mut reader = PackedReader::new(&writer.inner[..]);
        let mut before = [0u8; 6];
        reader.read_exact(&mut before).unwrap();
        assert_eq!(&before, b"before");
        reader.start();
        let mut came = vec![0u8; sent.len()];
        reader.read_exact(&mut came).unwrap();
        assert!(came == sent);
        assert!(reader.drained());
        assert!(reader.read(&mut before).is_err(), "the stream has ended");
    }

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

    /// Goes through both ends, however many blocks it makes; returns the bytes it took
    fn through(packer: &mut Packer, unpacker: &mut Unpacker, bytes: &[u8]) -> usize {
        let mut came = Vec::new();
        let mut cost = 0;
        packer
            .pack_all(bytes, |body, packed| {
                cost += body.len();
                if packed {
                    came.extend_from_slice(unpacker.unpack(body).unwrap());
                } else {
                    unpacker.raw(body).unwrap();
                    came.extend_from_slice(body);
                }
                Ok(())
            })
            .unwrap();
        assert!(came == bytes);
        assert_eq!(packer.at, unpacker.at);
        cost
    }

    /// Something like a frame's commands: records with a value or two different each time
    fn commands(frame: u32) -> Vec<u8> {
        let mut bytes = Vec::new();
        for draw in 0..800u32 {
            bytes.extend_from_slice(&0x1234_5678u32.to_le_bytes());
            bytes.extend_from_slice(&draw.to_le_bytes());
            bytes.extend_from_slice(&[7u8; 24]);
            bytes.extend_from_slice(&(draw.wrapping_mul(2654435761) ^ frame).to_le_bytes());
            bytes.extend_from_slice(&0xDEAD_BEEF_u32.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn blocks_come_back_the_same() {
        let (mut packer, mut unpacker) = (Packer::sized(BLOCK * 8), Unpacker::sized(BLOCK * 8));
        for block in [vec![], vec![1u8], vec![9u8; 11], vec![0u8; BLOCK], b"abcdabcdabcdabcdabcdabcdabcd".repeat(100), commands(1)] {
            through(&mut packer, &mut unpacker, &block);
        }
    }

    #[test]
    fn the_next_frame_costs_little() {
        let (mut packer, mut unpacker) = (Packer::default(), Unpacker::default());
        let first = commands(1);
        let cost = through(&mut packer, &mut unpacker, &first);
        let next = through(&mut packer, &mut unpacker, &commands(2));
        assert!(next <= cost, "{cost} then {next}");
        assert!(next * 4 < first.len(), "{next} of {}", first.len());
    }

    #[test]
    fn noise_goes_as_it_is_and_both_ends_keep_it() {
        let (mut packer, mut unpacker) = (Packer::sized(BLOCK * 8), Unpacker::sized(BLOCK * 8));
        let block = noise(5, BLOCK);
        assert_eq!(through(&mut packer, &mut unpacker, &block), BLOCK);
        assert_eq!(packer.at, BLOCK);
        // Seen once, even as it was, it's found again
        assert!(through(&mut packer, &mut unpacker, &block) < 400);
        for frame in 0..3 {
            through(&mut packer, &mut unpacker, &commands(frame));
            let mixed: Vec<u8> = noise(frame as u64 + 9, 200).into_iter().chain(commands(frame)).take(BLOCK).collect();
            through(&mut packer, &mut unpacker, &mixed);
        }
    }

    #[test]
    fn a_batch_copies_only_from_what_comes_before_it() {
        // Few enough different blocks that each is found again, in the batch, before it and after it, on a
        // ring small enough that what's above is often the same as a block still to come. A copy from a
        // block further on in the batch would come out as what used to be there.
        const RING: usize = BLOCK * 40;
        let palette: Vec<Vec<u8>> = (0..6).map(|seed| noise(seed, BLOCK)).collect();
        let (mut packer, mut unpacker) = (Packer::sized(RING), Unpacker::sized(RING));
        let mut state = 0x1234_5678_9abc_def1u64;
        let mut pick = move |limit: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state as usize % limit
        };
        let mut rounds = 0;
        for _ in 0..120 {
            let mut bytes = Vec::new();
            for _ in 0..pick(BATCH * 2) + 1 {
                let block = &palette[pick(palette.len())];
                // Some shifted, so that matches don't all line up with blocks
                bytes.extend_from_slice(&block[pick(4096)..]);
            }
            through(&mut packer, &mut unpacker, &bytes);
            rounds += packer.round as usize;
        }
        assert!(rounds > 0, "the ring went round");
    }

    #[test]
    fn however_many_threads_it_comes_back_the_same_size_or_near_it() {
        // One stream, in batches and one block at a time
        let mut frames = Vec::new();
        for frame in 0..30 {
            frames.extend_from_slice(&commands(frame % 3).repeat(8));
        }
        let (mut packer, mut unpacker) = (Packer::sized(BLOCK * 64), Unpacker::sized(BLOCK * 64));
        let batched = through(&mut packer, &mut unpacker, &frames);
        let (mut packer, mut unpacker) = (Packer::sized(BLOCK * 64), Unpacker::sized(BLOCK * 64));
        let one_at_a_time: usize = frames.chunks(BLOCK).map(|block| through(&mut packer, &mut unpacker, block)).sum();
        assert!(batched < one_at_a_time * 2, "{batched} in batches and {one_at_a_time} one at a time");
    }

    #[test]
    fn the_window_goes_round() {
        // A ring small enough to go round many times, of what repeats from a few blocks back and so often
        // from across its end
        const RING: usize = BLOCK * 8;
        let (mut packer, mut unpacker) = (Packer::sized(RING), Unpacker::sized(RING));
        let blocks: Vec<Vec<u8>> = (0..5).map(|seed| noise(seed, BLOCK / 2)).collect();
        let (mut small, mut raw) = (0, 0);
        for frame in 0..400 {
            // Noise goes as it is unless it's after something that compresses, as a trial would see
            let mut block = commands(frame as u32).repeat(2);
            block.truncate(BLOCK / 2);
            block.extend_from_slice(&blocks[frame % blocks.len()]);
            let cost = through(&mut packer, &mut unpacker, &block);
            if cost < BLOCK / 4 {
                small += 1;
            }
            // Now and then one that goes as it is
            if frame % 17 == 0 {
                let bytes = noise(frame as u64 + 5000, BLOCK);
                if through(&mut packer, &mut unpacker, &bytes) == BLOCK {
                    raw += 1;
                }
            }
        }
        assert!(packer.round && unpacker.round);
        assert!(small > 380, "{small} of 400 found what they repeat");
        assert!(raw > 10);
    }

    #[test]
    fn a_match_can_reach_back_across_the_end_of_the_ring() {
        const RING: usize = BLOCK * 4;
        let (mut packer, mut unpacker) = (Packer::sized(RING), Unpacker::sized(RING));
        for frame in 0..3 {
            through(&mut packer, &mut unpacker, &vec![frame as u8 + 1; BLOCK]);
        }
        // At the top of the ring
        let mut top = vec![7u8; 8192];
        top.extend_from_slice(&noise(1, BLOCK - 8192));
        through(&mut packer, &mut unpacker, &top);
        assert_eq!(packer.at, RING);
        assert!(!packer.round);
        // Back at the bottom, and the only other copy of this is above where it's going
        let cost = through(&mut packer, &mut unpacker, &top);
        assert!(packer.round && unpacker.round);
        assert!(cost * 8 < BLOCK, "{cost} for what's still in the ring");
    }

    #[test]
    fn what_comes_off_the_network_cant_read_outside_the_window() {
        let cases: &[&[u8]] = &[
            // A match before anything was written
            &[0x04, 1, 2, 3, 4, 0x7F],
            // A match with no last offset to repeat
            &[0x04, 1, 2, 3, 4, 0],
            // Cut short
            &[0xF0],
            &[0x50, 1, 2],
            // Far too long
            &[0x1F, 1, 1, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            // An offset that never ends
            &[0x10, 1, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF],
        ];
        for case in cases {
            assert!(Unpacker::sized(BLOCK * 2).unpack(case).is_err(), "{case:?}");
        }
        // Once it's gone round: a match mustn't run past the end, nor into what's being written
        let mut unpacker = Unpacker::sized(BLOCK * 2);
        unpacker.round = true;
        unpacker.at = 0;
        // Offset 2 from 0 is the ring's last 2 bytes, and 8 bytes won't fit there
        assert!(unpacker.unpack(&[0x04, 2]).is_err());
        // Offset nearly all the way round is what's just ahead, which isn't written yet
        let around = BLOCK * 2 - 1;
        let coded = [0x04, (around & 0x7F) as u8 | 0x80, ((around >> 7) & 0x7F) as u8 | 0x80, (around >> 14) as u8];
        assert!(unpacker.unpack(&coded).is_err());
        // An offset of the whole ring is nothing
        let whole = BLOCK * 2;
        let coded = [0x04, (whole & 0x7F) as u8 | 0x80, ((whole >> 7) & 0x7F) as u8 | 0x80, (whole >> 14) as u8];
        assert!(unpacker.unpack(&coded).is_err());
    }

    /// Run with --ignored --nocapture to see how fast it is
    /// What a packed block's bytes went on: tokens, literals, offsets new and repeated, and longer counts
    #[derive(Default)]
    struct Spent {
        tokens: usize,
        literals: usize,
        offsets: usize,
        repeats: usize,
        matches: usize,
        counts: usize,
        literal_bytes: Vec<u64>,
        token_bytes: Vec<u64>,
        /// Offsets by how many bytes they took
        offset_sizes: [usize; 6],
        /// Offsets the same as one of the three before the last
        recent: usize,
    }

    impl Spent {
        fn walk(&mut self, coded: &[u8]) {
            if self.literal_bytes.is_empty() {
                self.literal_bytes = vec![0; 256];
                self.token_bytes = vec![0; 256];
            }
            let mut at = 0;
            let count = |at: &mut usize, value: usize, spent: &mut usize| {
                if value < 15 {
                    return value;
                }
                let before = *at;
                let more = read_base128(coded, at).unwrap();
                *spent += *at - before;
                15 + more
            };
            while at < coded.len() {
                let token = coded[at];
                at += 1;
                self.tokens += 1;
                self.token_bytes[token as usize] += 1;
                let literals = count(&mut at, (token >> 4) as usize, &mut self.counts);
                for &byte in &coded[at..at + literals] {
                    self.literal_bytes[byte as usize] += 1;
                }
                self.literals += literals;
                at += literals;
                if at >= coded.len() {
                    break;
                }
                let start = at;
                let written = read_base128(coded, &mut at).unwrap();
                self.matches += 1;
                self.offsets += at - start;
                self.offset_sizes[(at - start).min(5)] += 1;
                match written {
                    0 => self.repeats += 1,
                    1..RECENT => self.recent += 1,
                    _ => {}
                }
                count(&mut at, (token & 15) as usize, &mut self.counts);
            }
        }
    }

    /// Order-0 entropy, in bytes, of what these counts describe
    fn entropy(counts: &[u64]) -> f64 {
        let total: u64 = counts.iter().sum();
        counts.iter().filter(|&&count| count > 0).map(|&count| count as f64 * (total as f64 / count as f64).log2()).sum::<f64>() / 8.0
    }

    /// A capture from NECTAR_VK_CAPTURE, packed as the borrower would, with where the bytes went. Run with
    /// NECTAR_PACK_CAPTURE=<file> and --ignored --nocapture.
    #[test]
    #[ignore]
    fn capture() {
        let Some(path) = std::env::var_os("NECTAR_PACK_CAPTURE") else { return };
        let mut file = std::io::BufReader::new(std::fs::File::open(path).unwrap());
        let (mut packer, mut unpacker) = (Packer::default(), Unpacker::default());
        let (mut total, mut coded, mut packing, mut raw) = (0usize, 0usize, 0.0, 0usize);
        let mut spent = Spent::default();
        // What order-0 coding with a batch's own tables would come to: each stream's entropy in the
        // batch, plus 160 bytes a stream used for its table
        let (mut estimate, mut streams_total) = (0.0f64, [0usize; 4]);
        let (mut coding, mut decoding_time, mut entropy_coded, mut decoding) = (0.0, 0.0, 0usize, Decoding::default());
        let mut test_codes = Codes::default();
        let mut length = [0u8; 4];
        while file.read_exact(&mut length).is_ok() {
            let mut batch = vec![0u8; u32::from_le_bytes(length) as usize];
            file.read_exact(&mut batch).unwrap();
            let mut blocks = Vec::new();
            let timer = std::time::Instant::now();
            packer.pack_all(&batch, |body, packed| {
                blocks.push((body.to_vec(), packed));
                Ok(())
            }).unwrap();
            packing += timer.elapsed().as_secs_f64();
            let timer = std::time::Instant::now();
            let batch_coded = code_batch(&mut test_codes, &blocks);
            coding += timer.elapsed().as_secs_f64();
            match &batch_coded {
                Some(pieces) => {
                    let timer = std::time::Instant::now();
                    let mut packed_blocks = blocks.iter().filter(|(_, packed)| *packed);
                    for (kind, body) in pieces {
                        entropy_coded += body.len() + 4;
                        match *kind {
                            CODES => decoding.codes(body).unwrap(),
                            CODED => assert!(decoding.block(body).unwrap() == packed_blocks.next().unwrap().0, "a coded block didn't decode"),
                            _ => {}
                        }
                    }
                    decoding_time += timer.elapsed().as_secs_f64();
                }
                None => entropy_coded += blocks.iter().map(|(body, _)| body.len() + 4).sum::<usize>(),
            }
            let mut back = Vec::with_capacity(batch.len());
            let mut counts = vec![[0u64; 256]; 4];
            for (body, packed) in &blocks {
                if *packed {
                    for (stream, bytes) in streams(body).iter().enumerate() {
                        for &byte in bytes {
                            counts[stream][byte as usize] += 1;
                        }
                        streams_total[stream] += bytes.len();
                    }
                } else {
                    estimate += body.len() as f64;
                }
            }
            for stream in &counts {
                let raw: u64 = stream.iter().sum();
                if raw > 0 {
                    estimate += (entropy(stream) + 160.0).min(raw as f64);
                }
            }
            for (body, packed) in &blocks {
                coded += body.len();
                if *packed {
                    spent.walk(body);
                    back.extend_from_slice(unpacker.unpack(body).unwrap());
                } else {
                    raw += body.len();
                    unpacker.raw(body).unwrap();
                    back.extend_from_slice(body);
                }
            }
            assert!(back == batch, "a batch didn't come back the same");
            // Each 64 MB on its own, to tell one part of a capture from another
            if (total + batch.len()) >> 26 != total >> 26 {
                println!("  to {:4.0} MB: {:5.2} MB packed so far", (total + batch.len()) as f64 / 1e6, coded as f64 / 1e6);
            }
            total += batch.len();
        }
        let mb = |bytes: usize| bytes as f64 / 1e6;
        println!("{:.0} MB to {:.1} MB ({:.1}%), packing at {:.0} MB/s; {:.1} MB went as it was", mb(total), mb(coded), coded as f64 * 100.0 / total as f64, mb(total) / packing, mb(raw));
        println!(
            "tokens {:.1} MB (order-0 {:.1}), literals {:.1} MB (order-0 {:.1}), offsets {:.1} MB, longer counts {:.1} MB",
            mb(spent.tokens),
            entropy(&spent.token_bytes) / 1e6,
            mb(spent.literals),
            entropy(&spent.literal_bytes) / 1e6,
            mb(spent.offsets),
            mb(spent.counts)
        );
        println!(
            "{} matches, {} at the last offset, {} at one of the three before; offsets of 1 to 5 bytes: {:?}",
            spent.matches, spent.repeats, spent.recent, &spent.offset_sizes[1..]
        );
        println!(
            "streams: tokens {:.1} MB, literals {:.1} MB, offsets {:.1} MB, counts {:.1} MB; with each batch's own order-0 tables about {:.1} MB",
            mb(streams_total[0]),
            mb(streams_total[1]),
            mb(streams_total[2]),
            mb(streams_total[3]),
            estimate / 1e6
        );
        println!(
            "Huffman-coded by batch: {:.1} MB, coding at {:.0} MB/s and decoding at {:.0} MB/s of what was packed",
            mb(entropy_coded),
            mb(coded) / coding,
            mb(coded) / decoding_time
        );
    }

    fn streams(coded: &[u8]) -> [Vec<u8>; 4] {
        let mut streams: [Vec<u8>; STREAMS] = Default::default();
        split(coded, &mut streams).unwrap();
        streams
    }

    #[test]
    #[ignore]
    fn speed() {
        let frames: Vec<Vec<u8>> = (0..64).map(|frame| commands(frame).repeat(2)).collect();
        for (name, frames) in [("commands", frames), ("noise", (0..64).map(|seed| noise(seed, BLOCK)).collect())] {
            let (mut packer, mut unpacker) = (Packer::default(), Unpacker::default());
            let (mut coded, mut total, mut packing, mut unpacking) = (0, 0, 0.0, 0.0);
            let bytes: Vec<u8> = frames.concat();
            for _ in 0..10 {
                let mut blocks = Vec::new();
                let timer = std::time::Instant::now();
                packer
                    .pack_all(&bytes, |body, packed| {
                        blocks.push((body.to_vec(), packed));
                        Ok(())
                    })
                    .unwrap();
                packing += timer.elapsed().as_secs_f64();
                total += bytes.len();
                let timer = std::time::Instant::now();
                for (body, packed) in &blocks {
                    coded += body.len();
                    if *packed {
                        unpacker.unpack(body).unwrap();
                    } else {
                        unpacker.raw(body).unwrap();
                    }
                }
                unpacking += timer.elapsed().as_secs_f64();
            }
            println!(
                "{name}: {:.1}% of {:.0} MB; packs at {:.0} MB/s, unpacks at {:.0} MB/s",
                coded as f64 * 100.0 / total as f64,
                total as f64 / 1e6,
                total as f64 / 1e6 / packing,
                total as f64 / 1e6 / unpacking
            );
        }
    }
}
