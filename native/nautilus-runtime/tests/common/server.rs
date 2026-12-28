//! A web server on this machine whose answers arrive in any order.

use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use bytes::Bytes;
use nautilus_core::{Error, ReadRange, Result};

use super::mix;

/// An object that is answered after a random time of up to `delay_us`. Its bytes follow from its name.
pub fn address(delay_us: u64, rank: usize, part: u64) -> Arc<str> {
    static PORT: OnceLock<u16> = OnceLock::new();
    let port = PORT.get_or_init(|| {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            for connection in listener.incoming().flatten() {
                // A client that has gone away is no fault.
                std::thread::spawn(move || drop(serve(connection)));
            }
        });
        port
    });
    format!("http://127.0.0.1:{port}/{delay_us}/{rank}/{part}").into()
}

/// An object that is never answered.
pub fn stalled() -> Arc<str> {
    address(u64::MAX, 0, 0)
}

fn byte(path: &str, at: u64) -> u8 {
    path.bytes().fold(at as u8, |all, b| all.wrapping_mul(31).wrapping_add(b))
}

/// An object whose server says once that it is busy.
pub fn busy_once() -> Arc<str> {
    format!("{}/busy", address(0, 0, 0)).into()
}

fn serve(mut connection: TcpStream) -> std::io::Result<()> {
    let mut lines = BufReader::new(connection.try_clone()?).lines();
    let mut asked = 0;
    while let Some(first) = lines.next() {
        let first = first?;
        let path = first.split(' ').nth(1).unwrap_or_default().to_string();
        let mut range = 0..0;
        for line in lines.by_ref() {
            let line = line?;
            if line.is_empty() {
                break;
            }
            if let Some((start, end)) =
                line.to_lowercase().strip_prefix("range: bytes=").and_then(|r| r.split_once('-'))
            {
                range = start.parse().unwrap()..end.parse::<u64>().unwrap() + 1;
            }
        }
        asked += 1;
        let delay_us: u64 = path.split('/').nth(1).and_then(|part| part.parse().ok()).unwrap_or(0);
        if delay_us > 0 {
            let random = mix(&[range.start, range.end, asked]) % delay_us;
            std::thread::sleep(Duration::from_micros(random));
        }
        if path.ends_with("/missing") {
            write!(connection, "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n")?;
            continue;
        }
        static WAS_BUSY: AtomicBool = AtomicBool::new(false);
        if path.ends_with("/busy") && !WAS_BUSY.swap(true, Relaxed) {
            write!(connection, "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\n\r\n")?;
            continue;
        }
        let (start, end) = (range.start, range.end);
        let mut answer = format!(
            "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {start}-{}/1000000\r\n\r\n",
            end - start,
            end - 1
        )
        .into_bytes();
        answer.extend(range.map(|at| byte(&path, at)));
        connection.write_all(&answer)?;
    }
    Ok(())
}

/// Whether the bytes of a split are what was asked for, in the order asked for.
pub fn check(reads: &[ReadRange], bytes: &[Bytes]) -> Result<()> {
    let is_right = |(read, bytes): (&ReadRange, &Bytes)| {
        let path = &read.object[read.object[7..].find('/').unwrap() + 7..];
        read.range.clone().unwrap().map(|at| byte(path, at)).eq(bytes.iter().copied())
    };
    if reads.len() == bytes.len() && reads.iter().zip(bytes).all(is_right) {
        return Ok(());
    }
    Err(Error::internal(format!("{reads:?} got other bytes")))
}
