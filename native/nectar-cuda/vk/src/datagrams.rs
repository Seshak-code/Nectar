//! Video frames by datagram: each frame comes as shards with Reed–Solomon parity (nectar_cuda_protocol::fec),
//! so a lost packet costs nothing while a block has parity to spare, and never holds up the stream behind it
//! as it would over TCP, where everything waits for the one packet sent again.
//!
//! The borrower's socket says hello to the lender's, which listens beside its TCP port, with a token the
//! lender was given over TCP: the lender sends a stream's frames only to whoever proved they hold it, and
//! the hello, sent again every quarter of a second, keeps a router's way back open.

use std::collections::HashMap;
use std::io;
use std::net::{SocketAddr, UdpSocket};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use nectar_cuda_protocol::fec::{self, Receiver};

/// How often the hello goes again
const HELLO_EVERY: Duration = Duration::from_millis(250);
/// Frames put back together and not yet asked for, at most
const KEPT: usize = 32;

pub(crate) struct Frames {
    pub tag: u32,
    pub token: u64,
    /// Frames put back together, with how long they took to cross: from their first datagram to the one
    /// that made them whole
    done: Mutex<HashMap<u32, (Vec<u8>, Duration)>>,
    receiver: Mutex<Receiver>,
    arrived: Condvar,
    closed: AtomicBool,
    /// Datagrams taken in, for the log
    pub datagrams: AtomicU64,
}

impl Frames {
    /// A socket for frames from `lender`, saying hello to it from now on
    pub(crate) fn open(lender: SocketAddr) -> io::Result<Arc<Frames>> {
        let socket = UdpSocket::bind(if lender.is_ipv4() { "0.0.0.0:0" } else { "[::]:0" })?;
        socket.set_read_timeout(Some(HELLO_EVERY))?;
        set_buffers(&socket);
        let random: [u8; 12] = nectar_lending::crypto::random();
        let tag = u32::from_le_bytes(random[..4].try_into().unwrap());
        let token = u64::from_le_bytes(random[4..].try_into().unwrap());
        let frames = Arc::new(Frames {
            tag,
            token,
            done: Mutex::new(HashMap::new()),
            receiver: Mutex::new(Receiver::new(tag)),
            arrived: Condvar::new(),
            closed: AtomicBool::new(false),
            datagrams: AtomicU64::new(0),
        });
        let hello = fec::hello(tag, token);
        socket.send_to(&hello, lender)?;
        let weak = Arc::downgrade(&frames);
        thread::spawn(move || {
            let mut buffer = vec![0u8; 65536];
            let mut said = Instant::now();
            // When each frame's first datagram came
            let mut first: HashMap<u32, Instant> = HashMap::new();
            while let Some(frames) = weak.upgrade() {
                if frames.closed.load(Ordering::Relaxed) {
                    break;
                }
                if said.elapsed() >= HELLO_EVERY {
                    let _ = socket.send_to(&hello, lender);
                    said = Instant::now();
                }
                // Drop the strong one while waiting, so closing never waits on a read
                drop(frames);
                let Ok((count, from)) = socket.recv_from(&mut buffer) else { continue };
                let Some(frames) = weak.upgrade() else { break };
                if from != lender {
                    continue;
                }
                frames.datagrams.fetch_add(1, Ordering::Relaxed);
                if count >= fec::HEADER && buffer[2] == fec::KIND_SHARD {
                    let frame = u32::from_le_bytes(buffer[8..12].try_into().unwrap());
                    first.entry(frame).or_insert_with(Instant::now);
                    if first.len() > 2 * KEPT {
                        let oldest = *first.keys().min().unwrap();
                        first.remove(&oldest);
                    }
                }
                let complete = frames.receiver.lock().unwrap_or_else(|p| p.into_inner()).take(&buffer[..count]);
                if let Some((frame, bytes)) = complete {
                    let crossing = first.remove(&frame).map_or(Duration::ZERO, |first| first.elapsed());
                    let mut done = frames.done.lock().unwrap_or_else(|p| p.into_inner());
                    if done.len() >= KEPT {
                        let oldest = *done.keys().min().unwrap();
                        done.remove(&oldest);
                    }
                    done.insert(frame, (bytes, crossing));
                    frames.arrived.notify_all();
                }
            }
        });
        Ok(frames)
    }

    /// The frame, once it's whole, with how long it took to cross, or None by `until`: it's then given up
    /// on, and its later datagrams ignored
    pub(crate) fn wait(&self, frame: u32, until: Instant) -> Option<(Vec<u8>, Duration)> {
        let mut done = self.done.lock().unwrap_or_else(|p| p.into_inner());
        loop {
            if let Some(whole) = done.remove(&frame) {
                return Some(whole);
            }
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() {
                drop(done);
                self.receiver.lock().unwrap_or_else(|p| p.into_inner()).give_up(frame);
                return None;
            }
            done = self.arrived.wait_timeout(done, left).unwrap_or_else(|p| p.into_inner()).0;
        }
    }

    /// The share of datagrams lost lately, in ten-thousandths, or u16::MAX before there's anything to go by
    pub(crate) fn loss(&self) -> u16 {
        let loss = self.receiver.lock().unwrap_or_else(|p| p.into_inner()).loss();
        loss.map_or(u16::MAX, |loss| (loss * 10_000.0).round().min(10_000.0) as u16)
    }

    pub(crate) fn close(&self) {
        self.closed.store(true, Ordering::Relaxed);
    }
}

/// Room for a frame's datagrams at a time
fn set_buffers(socket: &UdpSocket) {
    #[cfg(windows)]
    {
        use std::os::windows::io::AsRawSocket;
        use windows_sys::Win32::Networking::WinSock::{SO_RCVBUF, SOL_SOCKET, setsockopt};
        let size: i32 = 8 << 20;
        unsafe { setsockopt(socket.as_raw_socket() as usize, SOL_SOCKET, SO_RCVBUF, (&raw const size).cast(), 4) };
    }
    #[cfg(unix)]
    {
        use std::os::unix::io::AsRawFd;
        let size: libc::c_int = 8 << 20;
        unsafe { libc::setsockopt(socket.as_raw_fd(), libc::SOL_SOCKET, libc::SO_RCVBUF, (&raw const size).cast(), 4) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A lender of one stream on loopback: answers the hello's address with frames, some datagrams lost
    #[test]
    fn frames_come_whole_through_a_socket_with_datagrams_lost() {
        let lender = UdpSocket::bind("127.0.0.1:0").unwrap();
        lender.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let frames = Frames::open(lender.local_addr().unwrap()).unwrap();
        let mut buffer = [0u8; 64];
        let (count, borrower) = lender.recv_from(&mut buffer).unwrap();
        assert_eq!(fec::read_hello(&buffer[..count]), Some((frames.tag, frames.token)));
        let picture: Vec<u8> = (0..50_000u32).map(|index| (index * 7 % 251) as u8).collect();
        for (index, datagram) in fec::datagrams(frames.tag, 9, &picture, 0.05).iter().enumerate() {
            if index % 9 != 4 {
                lender.send_to(datagram, borrower).unwrap();
            }
        }
        let (bytes, crossing) = frames.wait(9, Instant::now() + Duration::from_secs(5)).unwrap();
        assert_eq!(bytes, picture);
        assert!(crossing < Duration::from_secs(5));
        // One never sent is given up on in time
        let started = Instant::now();
        assert_eq!(frames.wait(10, Instant::now() + Duration::from_millis(50)), None);
        assert!(started.elapsed() < Duration::from_secs(1));
        frames.close();
    }
}
