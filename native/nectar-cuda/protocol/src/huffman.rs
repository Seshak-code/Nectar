//! Huffman coding of byte streams, for what pack.rs's LZ leaves: its tokens, offsets and counts take few
//! values most of the time, which a byte each spends too much on.
//!
//! Codes are canonical and at most LIMIT bits, so a table of 2^LIMIT entries decodes a symbol in one
//! look. Bits go least significant first. A table is sent as each symbol's code length, 4 bits each.
//!
//! Decoding checks everything: a table whose lengths don't make a code, or bits that aren't one of its
//! codes, or that run out, are an error, never a read out of bounds.

use std::io;

/// The longest code
pub const LIMIT: u32 = 11;
/// A table's bytes on the stream
pub const TABLE: usize = 128;

fn bad() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "Huffman-coded bytes don't decode")
}

/// A code for the 256 byte values
#[derive(Clone)]
pub struct Code {
    /// Each symbol's code length, 0 if it never comes
    lengths: [u8; 256],
    /// Each symbol's code, bits reversed for writing least significant first
    codes: [u16; 256],
    /// By the next LIMIT bits: the symbol, and the code's length above it (bits 8 to 11); 0 where no code is.
    /// Only a code that was read has one: the end that builds codes only encodes.
    decode: Vec<u16>,
}

impl Code {
    /// The code that spends least on bytes counted as these, within LIMIT bits. None if nothing was counted.
    pub fn build(counts: &[u64; 256]) -> Option<Code> {
        let mut counts = *counts;
        if counts.iter().all(|&count| count == 0) {
            return None;
        }
        loop {
            let lengths = lengths(&counts);
            if lengths.iter().all(|&length| length as u32 <= LIMIT) {
                return Code::from_lengths(lengths, false);
            }
            // Flatter counts make shorter longest codes; what never came still never does
            for count in counts.iter_mut().filter(|count| **count > 0) {
                *count = (*count >> 1) | 1;
            }
        }
    }

    /// The code these lengths make, if they make one: every bit pattern decodes, or there's a single symbol
    fn from_lengths(lengths: [u8; 256], table: bool) -> Option<Code> {
        let used = lengths.iter().filter(|&&length| length > 0).count();
        if used == 0 || lengths.iter().any(|&length| length as u32 > LIMIT) {
            return None;
        }
        // Kraft's sum, in units of 2^-LIMIT: exactly whole, or half for a lone symbol's one-bit code
        let sum: u32 = lengths.iter().filter(|&&length| length > 0).map(|&length| 1 << (LIMIT - length as u32)).sum();
        if sum != 1 << LIMIT && !(used == 1 && sum == 1 << (LIMIT - 1)) {
            return None;
        }
        let mut codes = [0u16; 256];
        let mut next = 0u32;
        let mut previous = 0u32;
        let mut order: Vec<usize> = (0..256).filter(|&symbol| lengths[symbol] > 0).collect();
        order.sort_by_key(|&symbol| (lengths[symbol], symbol));
        let mut decode = if table { vec![0u16; 1 << LIMIT] } else { Vec::new() };
        for symbol in order {
            let length = lengths[symbol] as u32;
            next <<= length - previous;
            previous = length;
            let reversed = (next.reverse_bits() >> (32 - length)) as u16;
            codes[symbol] = reversed;
            if table {
                let entry = symbol as u16 | (length as u16) << 8;
                for fill in (reversed as usize..1 << LIMIT).step_by(1 << length) {
                    decode[fill] = entry;
                }
            }
            next += 1;
        }
        Some(Code { lengths, codes, decode })
    }

    /// The bytes `counts` would take coded with this, rounded up
    pub fn cost(&self, counts: &[u64; 256]) -> u64 {
        let bits: u64 = counts.iter().zip(&self.lengths).map(|(&count, &length)| count * length as u64).sum();
        bits.div_ceil(8)
    }

    /// Whether every byte in `counts` has a code
    pub fn covers(&self, counts: &[u64; 256]) -> bool {
        counts.iter().zip(&self.lengths).all(|(&count, &length)| count == 0 || length > 0)
    }

    pub fn write(&self, out: &mut Vec<u8>) {
        for pair in self.lengths.chunks(2) {
            out.push(pair[0] | pair[1] << 4);
        }
    }

    pub fn read(bytes: &[u8]) -> io::Result<Code> {
        let bytes = bytes.get(..TABLE).ok_or_else(bad)?;
        let mut lengths = [0u8; 256];
        for (pair, &byte) in lengths.chunks_mut(2).zip(bytes) {
            pair[0] = byte & 15;
            pair[1] = byte >> 4;
        }
        Code::from_lengths(lengths, true).ok_or_else(bad)
    }

    /// Appends `bytes`, coded. Every one of them must have a code.
    pub fn encode(&self, bytes: &[u8], out: &mut Vec<u8>) {
        let (mut bits, mut count) = (0u64, 0u32);
        for &byte in bytes {
            let length = self.lengths[byte as usize] as u32;
            debug_assert!(length > 0, "no code for {byte}");
            bits |= (self.codes[byte as usize] as u64) << count;
            count += length;
            if count >= 32 {
                out.extend_from_slice(&(bits as u32).to_le_bytes());
                bits >>= 32;
                count -= 32;
            }
        }
        let tail = count.div_ceil(8) as usize;
        out.extend_from_slice(&bits.to_le_bytes()[..tail]);
    }

    /// Decodes `count` bytes from `coded` into `out`
    pub fn decode(&self, coded: &[u8], count: usize, out: &mut Vec<u8>) -> io::Result<()> {
        if self.decode.is_empty() {
            return Err(bad());
        }
        out.reserve(count);
        let (mut bits, mut have, mut at) = (0u64, 0u32, 0usize);
        let mask = (1u64 << LIMIT) - 1;
        for _ in 0..count {
            if have < LIMIT {
                // As many whole bytes as fit, eight read at once while there are eight; only bits below
                // `have` are ever set, so the next bytes can go above them
                if let Some(chunk) = coded.get(at..at + 8) {
                    let take = (63 - have) / 8;
                    let word = u64::from_le_bytes(chunk.try_into().unwrap()) & ((1u64 << (take * 8)) - 1);
                    bits |= word << have;
                    at += take as usize;
                    have += take * 8;
                } else {
                    while have <= 56 && at < coded.len() {
                        bits |= (coded[at] as u64) << have;
                        at += 1;
                        have += 8;
                    }
                }
            }
            let entry = self.decode[(bits & mask) as usize];
            let length = (entry >> 8) as u32;
            if length == 0 || length > have {
                return Err(bad());
            }
            out.push(entry as u8);
            bits >>= length;
            have -= length;
        }
        Ok(())
    }
}

/// Code lengths from counts, by Huffman's method: unbounded, which `Code::build` then bounds
fn lengths(counts: &[u64; 256]) -> [u8; 256] {
    let mut lengths = [0u8; 256];
    let symbols: Vec<usize> = (0..256).filter(|&symbol| counts[symbol] > 0).collect();
    if symbols.len() == 1 {
        lengths[symbols[0]] = 1;
        return lengths;
    }
    // Nodes: the leaves, then what joining makes; each node's parent
    let mut weight: Vec<u64> = symbols.iter().map(|&symbol| counts[symbol]).collect();
    let mut parent = vec![usize::MAX; symbols.len()];
    let mut heap: std::collections::BinaryHeap<std::cmp::Reverse<(u64, usize)>> =
        weight.iter().enumerate().map(|(node, &weight)| std::cmp::Reverse((weight, node))).collect();
    while heap.len() > 1 {
        let std::cmp::Reverse((first, a)) = heap.pop().unwrap();
        let std::cmp::Reverse((second, b)) = heap.pop().unwrap();
        let joined = weight.len();
        weight.push(first + second);
        parent.push(usize::MAX);
        parent[a] = joined;
        parent[b] = joined;
        heap.push(std::cmp::Reverse((first + second, joined)));
    }
    for (leaf, &symbol) in symbols.iter().enumerate() {
        let (mut node, mut depth) = (leaf, 0u8);
        while parent[node] != usize::MAX {
            node = parent[node];
            depth = depth.saturating_add(1);
        }
        lengths[symbol] = depth;
    }
    lengths
}

#[cfg(test)]
mod tests {
    use super::*;

    fn counts(bytes: &[u8]) -> [u64; 256] {
        let mut counts = [0u64; 256];
        for &byte in bytes {
            counts[byte as usize] += 1;
        }
        counts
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

    fn round_trip(bytes: &[u8]) -> usize {
        let code = Code::build(&counts(bytes)).unwrap();
        let mut table = Vec::new();
        code.write(&mut table);
        assert_eq!(table.len(), TABLE);
        let code = Code::read(&table).unwrap();
        let mut coded = Vec::new();
        code.encode(bytes, &mut coded);
        assert_eq!(coded.len() as u64, code.cost(&counts(bytes)));
        let mut back = Vec::new();
        code.decode(&coded, bytes.len(), &mut back).unwrap();
        assert!(back == bytes);
        coded.len()
    }

    #[test]
    fn bytes_come_back_the_same() {
        round_trip(b"a");
        round_trip(&[7u8; 1000]);
        round_trip(b"abracadabra, abracadabra");
        round_trip(&noise(3, 10_000));
        let all: Vec<u8> = (0..=255u8).collect();
        round_trip(&all);
    }

    #[test]
    fn few_values_take_few_bits() {
        // Mostly one value, as a block's tokens are
        let mut bytes = vec![0x0Fu8; 9000];
        bytes.extend((0..1000).map(|at| (at % 7) as u8));
        let coded = round_trip(&bytes);
        assert!(coded < bytes.len() / 5, "{coded} of {}", bytes.len());
        // Noise can't shrink, and barely grows
        let noise = noise(9, 50_000);
        let coded = round_trip(&noise);
        assert!(coded <= noise.len() + noise.len() / 50, "{coded} of {}", noise.len());
    }

    #[test]
    fn skewed_counts_stay_within_the_longest_code() {
        // Fibonacci counts make the deepest unbounded tree there is
        let mut counts = [0u64; 256];
        let (mut a, mut b) = (1u64, 1u64);
        for count in counts.iter_mut().take(40) {
            *count = a;
            (a, b) = (b, a + b);
        }
        let code = Code::build(&counts).unwrap();
        assert!(code.lengths.iter().all(|&length| length as u32 <= LIMIT));
        let mut table = Vec::new();
        code.write(&mut table);
        let code = Code::read(&table).unwrap();
        let bytes: Vec<u8> = (0..40u8).flat_map(|symbol| std::iter::repeat_n(symbol, 1 + symbol as usize)).collect();
        let mut coded = Vec::new();
        code.encode(&bytes, &mut coded);
        let mut back = Vec::new();
        code.decode(&coded, bytes.len(), &mut back).unwrap();
        assert!(back == bytes);
    }

    #[test]
    fn what_isnt_a_code_is_refused() {
        // Lengths that leave patterns undecodable, or overfill
        let mut table = [0u8; TABLE];
        table[0] = 2 | 2 << 4;
        assert!(Code::read(&table).is_err());
        table[1] = 1 | 1 << 4;
        assert!(Code::read(&table).is_err());
        assert!(Code::read(&table[..10]).is_err());
        // Bits that run out, and damaged bits, never read past what's there
        let bytes = noise(4, 5000);
        let code = Code::build(&counts(&bytes)).unwrap();
        let mut coded = Vec::new();
        code.encode(&bytes, &mut coded);
        let mut out = Vec::new();
        assert!(code.decode(&coded[..coded.len() / 2], bytes.len(), &mut out).is_err());
        for seed in 0..200u64 {
            let mut damaged = coded.clone();
            let at = (seed as usize * 7919) % damaged.len();
            damaged[at] ^= 1 << (seed % 8);
            out.clear();
            let _ = code.decode(&damaged, bytes.len(), &mut out);
        }
    }
}
