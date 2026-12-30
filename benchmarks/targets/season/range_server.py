"""Serve the season's files the way an object store does: ranged GETs, each with a fixed delay.

    range_server.py MIRROR DELAY_MS [HOST:PORT]

listens on a free port of 127.0.0.1, or at ``HOST:PORT`` for programs on other machines, and prints its address
as JSON. A file is at /sentinel-cogs/<key>, the path-style address an S3 client with a
custom endpoint uses. As in S3, a request for several ranges at once is answered with the whole file, and a
missing file with 404. Listing is not supported. /_report returns the counters.

The delay is slept, not spent, so any number of requests wait at the same time: it models latency and
leaves bandwidth unlimited. The mirror holds only the header and the window's tiles of each file. Its other
bytes are zeros, and a request that reaches them is counted in ``uncovered_bytes``.
"""

from __future__ import annotations

import asyncio
import bisect
import email.utils
import json
import mimetypes
import multiprocessing
import pathlib
import re
import signal
import socket
import sys
import time

#: With one process, 64 requests at a time took 40 ms each instead of 32, and a fast program measured the server.
PROCESSES = 4
_FORK = multiprocessing.get_context("fork")

PREFIX = "/sentinel-cogs/"
REASONS = {
    200: "OK",
    206: "Partial Content",
    400: "Bad Request",
    404: "Not Found",
    405: "Method Not Allowed",
    416: "Range Not Satisfiable",
}


class Counters:
    """Totals of all serving processes, in memory that they share."""

    def __init__(self) -> None:
        self._lock = _FORK.Lock()
        # Requests, bytes, uncovered bytes, requests in flight now, and the most there were.
        self._totals = _FORK.RawArray("q", 5)
        self._by_status = _FORK.RawArray("q", 600)
        self._cpu = _FORK.RawArray("d", PROCESSES)

    def begin(self) -> None:
        with self._lock:
            self._totals[3] += 1
            self._totals[4] = max(self._totals[3], self._totals[4])

    def end(self, process: int) -> None:
        self._cpu[process] = time.process_time()
        with self._lock:
            self._totals[3] -= 1

    def add(self, status: int, sent: int = 0, uncovered: int = 0) -> None:
        with self._lock:
            self._totals[0] += 1
            self._totals[1] += sent
            self._totals[2] += uncovered
            self._by_status[status] += 1

    def report(self) -> dict:
        requests, sent, uncovered, _, most = self._totals
        return {
            "requests": requests,
            "bytes": sent,
            "uncovered_bytes": uncovered,
            "max_in_flight": most,
            "by_status": {status: n for status, n in enumerate(self._by_status) if n},
            "server_cpu_seconds": sum(self._cpu),
        }


def missing_from_mirror(ranges: list[list[int]], start: int, end: int) -> int:
    """Count the bytes of [start, end) that were never downloaded and would be served as zeros."""
    present = 0
    for low, high in ranges[max(0, bisect.bisect_right(ranges, [start, sys.maxsize]) - 1) :]:
        if low >= end:
            break
        present += max(0, min(high, end) - max(low, start))
    return end - start - present


class RangeServer:
    def __init__(self, root: pathlib.Path, delay: float, counters: Counters, process: int) -> None:
        self.root = root
        self.delay = delay
        self.counters = counters
        self.process = process
        self.coverage = json.loads((root / "coverage.json").read_text())

    async def connection(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while True:
                head = await reader.readuntil(b"\r\n\r\n")
                lines = head.decode("latin-1").split("\r\n")
                method, target, _ = lines[0].split(" ", 2)
                headers = {
                    k.strip().lower(): v.strip()
                    for k, _, v in (x.partition(":") for x in lines[1:] if x)
                }
                await self.answer(method, target.partition("?")[0], headers, writer)
                if headers.get("connection", "").lower() == "close":
                    break
        except (asyncio.IncompleteReadError, ConnectionError, ValueError):
            pass
        finally:
            writer.close()

    async def answer(
        self, method: str, path: str, headers: dict, writer: asyncio.StreamWriter
    ) -> None:
        if path == "/_report":
            await self.send_small(writer, 200, json.dumps(self.counters.report()).encode())
            return
        self.counters.begin()
        try:
            await asyncio.sleep(self.delay)
            await self.object(method, path, headers.get("range", ""), writer)
        finally:
            self.counters.end(self.process)

    async def send_small(
        self, writer: asyncio.StreamWriter, status: int, body: bytes, extra: str = ""
    ) -> None:
        writer.write(
            f"HTTP/1.1 {status} {REASONS[status]}\r\nContent-Length: {len(body)}\r\n{extra}\r\n".encode()
            + body
        )
        await writer.drain()

    async def object(self, method: str, path: str, span: str, writer: asyncio.StreamWriter) -> None:
        key = path.removeprefix(PREFIX)
        known = path.startswith(PREFIX) and key in self.coverage
        if method not in ("GET", "HEAD") or not known:
            status = 404 if method in ("GET", "HEAD") else 405
            self.counters.add(status)
            await self.send_small(writer, status, b"")
            return
        file = self.root / key
        stat = file.stat()
        size = stat.st_size
        start, end, status = 0, size, 200
        match = re.fullmatch(r"bytes=(\d*)-(\d*)", span)
        if match and (match[1] or match[2]):
            status = 206
            if match[1]:
                start = int(match[1])
                end = min(size, int(match[2]) + 1) if match[2] else size
            else:
                start = max(0, size - int(match[2]))
            if start >= end:
                self.counters.add(416)
                await self.send_small(writer, 416, b"", f"Content-Range: bytes */{size}\r\n")
                return
        kind = mimetypes.guess_type(key)[0] or "application/octet-stream"
        lines = [
            f"HTTP/1.1 {status} {REASONS[status]}",
            f"Content-Length: {end - start}",
            f"Content-Type: {kind}",
            "Accept-Ranges: bytes",
            f'ETag: "{size:x}-{stat.st_mtime_ns:x}"',
            f"Last-Modified: {email.utils.formatdate(stat.st_mtime, usegmt=True)}",
        ]
        if status == 206:
            lines.append(f"Content-Range: bytes {start}-{end - 1}/{size}")
        writer.write(("\r\n".join(lines) + "\r\n\r\n").encode())
        sent = 0
        try:
            await writer.drain()
            if method == "GET":
                with open(file, "rb") as source:  # noqa: ASYNC230 (a local file opens at once)
                    loop = asyncio.get_running_loop()
                    try:
                        sent = await loop.sendfile(writer.transport, source, start, end - start)
                    except (ConnectionError, RuntimeError):
                        # The client hung up part way. sendfile leaves the file position where it stopped.
                        sent = max(0, source.tell() - start)
                        raise ConnectionError from None
        finally:
            uncovered = (
                missing_from_mirror(self.coverage[key], start, end) if method == "GET" else 0
            )
            self.counters.add(status, sent, uncovered)


async def serve(server: RangeServer, listener: socket.socket) -> None:
    # With 1, a process takes few connections at a time and leaves the rest of a burst to the others.
    serving = await asyncio.start_server(server.connection, sock=listener, backlog=1)
    listener.listen(
        1024
    )  # a client opens its connections in one burst; a short queue would drop some
    async with serving:
        await serving.serve_forever()


def main() -> None:
    root, delay = pathlib.Path(sys.argv[1]), float(sys.argv[2]) / 1000
    host, _, port = (sys.argv[3] if len(sys.argv) > 3 else "127.0.0.1:0").rpartition(":")
    listener = socket.create_server((host, int(port)))
    listener.setblocking(False)
    counters = Counters()

    def process(i: int) -> None:
        asyncio.run(serve(RangeServer(root, delay, counters, i), listener))

    # Daemons end with this process.
    others = [_FORK.Process(target=process, args=(i,), daemon=True) for i in range(1, PROCESSES)]
    for other in others:
        other.start()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit())
    print(json.dumps({"base_url": f"http://{host}:{listener.getsockname()[1]}"}), flush=True)
    process(0)


if __name__ == "__main__":
    main()
