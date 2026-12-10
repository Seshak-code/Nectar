//! Video frames by datagram, on a UDP socket beside the TCP listener (nectar_cuda_protocol::fec).
//!
//! A borrower names a stream in VIDEO_OPEN with a tag and a token, then says hello with both from the socket
//! it wants frames on. Until a hello has come, or if no socket could be had, frames go on the connection.

use std::collections::HashMap;
use std::net::{SocketAddr, UdpSocket};
use std::sync::{Mutex, OnceLock};
use std::thread;

use nectar_cuda_protocol::fec;

/// The share of datagrams a frame's parity is sized for until the borrower says how many it loses, and
/// the least after (NECTAR_UDP_PARITY_PERCENT to keep to one)
const EXPECTED_LOSS: (f64, f64) = (0.02, 0.005);

struct Stream {
    token: u64,
    to: Option<SocketAddr>,
}

struct Datagrams {
    socket: UdpSocket,
    streams: Mutex<HashMap<u32, Stream>>,
    /// Fixed, if NECTAR_UDP_PARITY_PERCENT says
    loss: Option<f64>,
}

static DATAGRAMS: OnceLock<Datagrams> = OnceLock::new();

/// Listens for hellos at the TCP listener's address. Frames go on the connection if it can't.
pub fn start(listen: &str) {
    let socket = match UdpSocket::bind(listen) {
        Ok(socket) => socket,
        Err(error) => {
            eprintln!("nectar-server: video frames go on the connection, as there's no datagram socket at {listen}: {error}");
            return;
        }
    };
    set_buffers(&socket);
    let loss = std::env::var("NECTAR_UDP_PARITY_PERCENT").ok().and_then(|value| value.parse::<f64>().ok()).map(|percent| percent / 100.0);
    let Ok(receiving) = socket.try_clone() else { return };
    if DATAGRAMS.set(Datagrams { socket, streams: Mutex::new(HashMap::new()), loss }).is_err() {
        return;
    }
    thread::spawn(move || {
        let mut buffer = [0u8; 2048];
        loop {
            let Ok((count, from)) = receiving.recv_from(&mut buffer) else { continue };
            let Some((tag, token)) = fec::read_hello(&buffer[..count]) else { continue };
            let Some(datagrams) = DATAGRAMS.get() else { continue };
            let mut streams = datagrams.streams.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(stream) = streams.get_mut(&tag).filter(|stream| stream.token == token) {
                stream.to = Some(from);
            }
        }
    });
}

/// Whether frames can go by datagram at all
pub fn available() -> bool {
    DATAGRAMS.get().is_some()
}

/// A stream frames may go by datagram on, once its hello comes
pub fn register(tag: u32, token: u64) {
    if let Some(datagrams) = DATAGRAMS.get() {
        datagrams.streams.lock().unwrap_or_else(|p| p.into_inner()).insert(tag, Stream { token, to: None });
    }
}

pub fn unregister(tag: u32) {
    if let Some(datagrams) = DATAGRAMS.get() {
        datagrams.streams.lock().unwrap_or_else(|p| p.into_inner()).remove(&tag);
    }
}

/// Sends a frame by datagram, with parity for the share of datagrams the borrower says it loses. Returns
/// false if it can't go that way yet, for it to go on the connection.
pub fn send(tag: u32, frame: u32, bytes: &[u8], reported: Option<f64>, key: bool) -> bool {
    let Some(datagrams) = DATAGRAMS.get() else { return false };
    // Far past any video frame: it goes on the connection
    if bytes.len() > fec::MOST_FRAME {
        return false;
    }
    let Some(to) = datagrams.streams.lock().unwrap_or_else(|p| p.into_inner()).get(&tag).and_then(|stream| stream.to) else {
        return false;
    };
    let loss = datagrams.loss.unwrap_or_else(|| reported.map_or(EXPECTED_LOSS.0, |loss| loss.max(EXPECTED_LOSS.1)));
    // A key frame is the largest, and comes when one was lost: it gets twice the parity
    let loss = if key { loss * 2.0 } else { loss };
    for datagram in fec::datagrams(tag, frame, bytes, loss) {
        // A full buffer loses this one, which the parity is there for
        let _ = datagrams.socket.send_to(&datagram, to);
    }
    true
}

/// Room for several frames' datagrams at a time
fn set_buffers(socket: &UdpSocket) {
    #[cfg(windows)]
    {
        use std::os::windows::io::AsRawSocket;
        use windows_sys::Win32::Networking::WinSock::{SO_RCVBUF, SO_SNDBUF, SOL_SOCKET, setsockopt};
        let size: i32 = 8 << 20;
        for option in [SO_RCVBUF, SO_SNDBUF] {
            unsafe { setsockopt(socket.as_raw_socket() as usize, SOL_SOCKET, option, (&raw const size).cast(), 4) };
        }
    }
    #[cfg(unix)]
    {
        use std::os::unix::io::AsRawFd;
        let size: libc::c_int = 8 << 20;
        for option in [libc::SO_RCVBUF, libc::SO_SNDBUF] {
            unsafe { libc::setsockopt(socket.as_raw_fd(), libc::SOL_SOCKET, option, (&raw const size).cast(), 4) };
        }
    }
}
