//! nectar-netsim: a simulated Wi-Fi link on one computer. It sits between a borrower and a lender
//! as a TCP proxy, and holds each direction's bytes back as a link would: limited rate, delay,
//! jitter, the stalls that lost packets cause, and a signal that weakens and fades. It works the
//! same on Windows and on Linux, and needs no administrator (WSL's `tc` would).
//!
//!   nectar-netsim --listen 127.0.0.1:43300 --to 127.0.0.1:43212 --profile measured
//!   nectar-netsim --to ... --profile measured --attenuation-db 15 --fade 8,10
//!   nectar-netsim check 127.0.0.1:43300     measures it as a borrower would
//!   nectar-netsim profiles                  lists the profiles
//!
//! Datagrams to --listen go to the same port of --to, and the lender's answers back to whoever sent the
//! last, through the same air: frames as video go that way. --udp-loss <percent> loses that many more.
//!
//! Point a program at --listen with NECTAR_VK_SERVER or NECTAR_CUDA_SERVER. Nectar treats loopback
//! as no network, so give it NECTAR_VK_KEEP_UPLOADS=1, NECTAR_VK_PACK=1 and NECTAR_CUDA_KEEP_UPLOADS=1 to act as it
//! does over Wi-Fi.
//!
//! This is a model, not a radio. `measured` is what the real laptop and desktop measured; the other
//! profiles and the effect of attenuation are estimates (model.rs).

mod model;

use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, UdpSocket};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};
use std::{env, process, thread};

use model::{Air, Link, Rng};

/// Bytes handled as one packet on the air
const PACKET: usize = 16 << 10;
/// The most waiting to go in one direction, as a card's and a router's queues hold
const QUEUE_LIMIT: usize = 4 << 20;

/// One direction's queue: packets with the time they arrive
#[derive(Default)]
struct Queue {
    packets: VecDeque<(Instant, Vec<u8>)>,
    bytes: usize,
    closed: bool,
}

struct Channel {
    queue: Mutex<Queue>,
    changed: Condvar,
}

/// Waits until `when`: sleeps most of the way, and yields for the last of it, as a sleep can
/// overrun by a millisecond even with the system's timer at its finest
fn wait_until(when: Instant) {
    loop {
        let now = Instant::now();
        if now >= when {
            return;
        }
        let left = when - now;
        if left > Duration::from_millis(2) {
            thread::sleep(left - Duration::from_millis(2));
        } else {
            thread::yield_now();
        }
    }
}

/// Reads from `from`, and schedules each packet on the air
fn read_side(mut from: TcpStream, channel: Arc<Channel>, air: Arc<Air>, up: bool) {
    let mut buffer = vec![0u8; PACKET];
    let mut rng = Rng::new(if up { 0x1234_5678 } else { 0x8765_4321 } ^ std::process::id() as u64);
    loop {
        let count = match from.read(&mut buffer) {
            Ok(0) | Err(_) => break,
            Ok(count) => count,
        };
        let due = air.schedule(up, count, Instant::now(), &mut rng);
        let mut queue = channel.queue.lock().unwrap_or_else(|p| p.into_inner());
        while queue.bytes > QUEUE_LIMIT && !queue.closed {
            queue = channel.changed.wait(queue).unwrap_or_else(|p| p.into_inner());
        }
        if queue.closed {
            break;
        }
        queue.bytes += count;
        queue.packets.push_back((due, buffer[..count].to_vec()));
        channel.changed.notify_all();
    }
    channel.queue.lock().unwrap_or_else(|p| p.into_inner()).closed = true;
    channel.changed.notify_all();
}

/// Writes each packet out when it arrives
fn write_side(mut to: TcpStream, channel: Arc<Channel>) {
    loop {
        let (due, packet) = {
            let mut queue = channel.queue.lock().unwrap_or_else(|p| p.into_inner());
            loop {
                if let Some(next) = queue.packets.pop_front() {
                    queue.bytes -= next.1.len();
                    channel.changed.notify_all();
                    break next;
                }
                if queue.closed {
                    let _ = to.shutdown(std::net::Shutdown::Write);
                    return;
                }
                queue = channel.changed.wait(queue).unwrap_or_else(|p| p.into_inner());
            }
        };
        wait_until(due);
        if to.write_all(&packet).is_err() {
            let mut queue = channel.queue.lock().unwrap_or_else(|p| p.into_inner());
            queue.closed = true;
            channel.changed.notify_all();
            return;
        }
    }
}

fn direction(from: TcpStream, to: TcpStream, air: &Arc<Air>, up: bool) {
    let channel = Arc::new(Channel { queue: Mutex::new(Queue::default()), changed: Condvar::new() });
    let (reading, writing) = (Arc::clone(&channel), channel);
    let air = Arc::clone(air);
    thread::spawn(move || read_side(from, reading, air, up));
    thread::spawn(move || write_side(to, writing));
}

/// Datagrams waiting to arrive: when, which way, and the bytes
type Due = Reverse<(Instant, bool, Vec<u8>)>;

/// Relays datagrams both ways through the air: up to `target` from whoever last sent to `listen`, down to them
fn relay(listen: &str, target: &str, air: Arc<Air>, extra_loss: f64) -> std::io::Result<()> {
    let front = Arc::new(UdpSocket::bind(listen)?);
    let back = Arc::new(UdpSocket::bind(if target.starts_with('[') { "[::]:0" } else { "0.0.0.0:0" })?);
    for socket in [&front, &back] {
        set_buffers(socket);
    }
    let target: SocketAddr = target.parse().map_err(|_| std::io::Error::other("--to isn't an address and port"))?;
    let client: Arc<Mutex<Option<SocketAddr>>> = Arc::new(Mutex::new(None));
    let due: Arc<(Mutex<BinaryHeap<Due>>, Condvar)> = Arc::new((Mutex::new(BinaryHeap::new()), Condvar::new()));
    // Each way in
    for up in [true, false] {
        let (socket, air, client, due) = (Arc::clone(if up { &front } else { &back }), Arc::clone(&air), Arc::clone(&client), Arc::clone(&due));
        thread::spawn(move || {
            let mut rng = Rng::new(if up { 0x1357_9bdf } else { 0x2468_ace0 } ^ std::process::id() as u64);
            let mut buffer = vec![0u8; 65536];
            loop {
                let Ok((count, from)) = socket.recv_from(&mut buffer) else { continue };
                if up {
                    *client.lock().unwrap_or_else(|p| p.into_inner()) = Some(from);
                } else if from != target {
                    continue;
                }
                // UDP and IP headers too
                let Some(when) = air.schedule_datagram(up, count + 28, Instant::now(), extra_loss, &mut rng) else { continue };
                let (queue, changed) = &*due;
                queue.lock().unwrap_or_else(|p| p.into_inner()).push(Reverse((when, up, buffer[..count].to_vec())));
                changed.notify_all();
            }
        });
    }
    // Out, each when it arrives
    thread::spawn(move || {
        let (queue, changed) = &*due;
        loop {
            let (when, up, bytes) = {
                let mut queue = queue.lock().unwrap_or_else(|p| p.into_inner());
                loop {
                    match queue.peek() {
                        Some(Reverse((when, _, _))) if *when <= Instant::now() => break queue.pop().unwrap().0,
                        Some(Reverse((when, _, _))) => {
                            let left = when.saturating_duration_since(Instant::now());
                            queue = changed.wait_timeout(queue, left).unwrap_or_else(|p| p.into_inner()).0;
                        }
                        None => queue = changed.wait(queue).unwrap_or_else(|p| p.into_inner()),
                    }
                }
            };
            let _ = when;
            if up {
                let _ = back.send_to(&bytes, target);
            } else if let Some(client) = *client.lock().unwrap_or_else(|p| p.into_inner()) {
                let _ = front.send_to(&bytes, client);
            }
        }
    });
    Ok(())
}

/// Room for a frame's datagrams at a time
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

fn proxy(listen: &str, target: &str, air: Arc<Air>, extra_loss: f64) -> std::io::Result<()> {
    if let Err(error) = relay(listen, target, Arc::clone(&air), extra_loss) {
        eprintln!("nectar-netsim: no datagrams: {error}");
    }
    let listener = TcpListener::bind(listen)?;
    eprintln!("nectar-netsim: {listen} to {target}, {}", air.describe());
    for borrower in listener.incoming() {
        let Ok(borrower) = borrower else { continue };
        let lender = match TcpStream::connect(target) {
            Ok(lender) => lender,
            Err(error) => {
                eprintln!("nectar-netsim: cannot reach {target}: {error}");
                continue;
            }
        };
        let _ = borrower.set_nodelay(true);
        let _ = lender.set_nodelay(true);
        direction(borrower.try_clone()?, lender.try_clone()?, &air, true);
        direction(lender, borrower, &air, false);
    }
    Ok(())
}

fn usage() -> ! {
    eprintln!(
        "usage: nectar-netsim --to <lender> [--listen <address>] [--profile <name>] [--attenuation-db <dB>] [--fade <seconds>,<dB>] [--udp-loss <percent>]\n       \
         nectar-netsim check <address>\n       nectar-netsim profiles"
    );
    process::exit(2);
}

/// Measures a link as a borrower does
fn check(address: &str) {
    match nectar_lending::link::check(address, "", nectar_lending::Profile::Ai) {
        Ok(report) => {
            for line in report.lines().iter().take(3) {
                println!("{line}");
            }
        }
        Err(error) => {
            eprintln!("nectar-netsim: {error}");
            process::exit(1);
        }
    }
}

fn main() {
    #[cfg(windows)]
    {
        // For this process only, so that short sleeps are short
        unsafe { windows_sys::Win32::Media::timeBeginPeriod(1) };
    }
    let args: Vec<String> = env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("profiles") => {
            for link in Link::ALL {
                println!("{:<14} {}", link.name, link.about());
            }
            return;
        }
        Some("check") => {
            let Some(address) = args.get(1) else { usage() };
            check(address);
            return;
        }
        _ => {}
    }
    let mut listen = "127.0.0.1:43300".to_string();
    let mut target = None;
    let mut link = Link::by_name("measured").expect("the measured profile");
    let (mut attenuation, mut fade, mut udp_loss) = (0.0, None, 0.0);
    let mut rest = args.iter();
    while let Some(flag) = rest.next() {
        let Some(value) = rest.next() else { usage() };
        match flag.as_str() {
            "--listen" => listen = value.clone(),
            "--to" => target = Some(value.clone()),
            "--profile" => link = Link::by_name(value).unwrap_or_else(|| usage()),
            "--attenuation-db" => attenuation = value.parse().unwrap_or_else(|_| usage()),
            "--udp-loss" => udp_loss = value.parse::<f64>().unwrap_or_else(|_| usage()) / 100.0,
            "--fade" => {
                let Some((period, depth)) = value.split_once(',') else { usage() };
                fade = Some((period.parse().unwrap_or_else(|_| usage()), depth.parse().unwrap_or_else(|_| usage())));
            }
            _ => usage(),
        }
    }
    let Some(target) = target else { usage() };
    if let Err(error) = proxy(&listen, &target, Arc::new(Air::new(link, attenuation, fade)), udp_loss) {
        eprintln!("nectar-netsim: {error}");
        process::exit(1);
    }
}
