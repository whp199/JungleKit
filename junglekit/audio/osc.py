# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pure-stdlib OSC 1.0 codec and UDP SuperDirt ``/dirt/play`` bridge.

Supports OSC messages, timestamped OSC ``#bundle`` packets, and flat key-value
``/dirt/play`` payloads compatible with TidalCycles and SuperDirt.
"""
from __future__ import annotations

import socket
import struct
import time
from typing import Any, Mapping, Sequence

_NTP_EPOCH_DELTA = 2_208_988_800  # Seconds between 1900-01-01 and 1970-01-01
_INT32_MIN = -(1 << 31)
_INT32_MAX = (1 << 31) - 1
_BUNDLE_HEADER = b"#bundle\x00"


# ---------------------------------------------------------------------------
# OSC 1.0 low-level encoding / decoding
# ---------------------------------------------------------------------------

def _encode_osc_str(text: str) -> bytes:
    raw = text.encode("utf-8") + b"\x00"
    pad = (-len(raw)) & 3
    return raw + (b"\x00" * pad) if pad else raw


def _decode_osc_str(data: bytes, offset: int) -> tuple[str, int]:
    nul = data.find(b"\x00", offset)
    if nul < 0:
        raise ValueError(f"Unterminated OSC string at offset {offset}")
    text = data[offset:nul].decode("utf-8")
    nxt = (nul + 4) & ~3
    if nxt > len(data):
        raise ValueError(f"Truncated OSC string padding at offset {offset}")
    return text, nxt


def _unix_to_ntp(unix_time: float | None) -> tuple[int, int]:
    if unix_time is None:
        return 0, 1  # Immediate execution timetag
    ntp = float(unix_time) + _NTP_EPOCH_DELTA
    if ntp <= 0.0:
        return 0, 1
    secs = int(ntp)
    frac = int((ntp - secs) * (1 << 32)) & 0xFFFFFFFF
    return secs & 0xFFFFFFFF, frac


def _ntp_to_unix(secs: int, frac: int) -> float | None:
    if secs == 0 and frac <= 1:
        return None
    return (secs - _NTP_EPOCH_DELTA) + (frac / float(1 << 32))


def encode_osc(address: str, args: Sequence[Any] | Any = (), *extra: Any) -> bytes:
    """Encode a single OSC 1.0 message into 4-byte-aligned bytes.

    Accepts either ``encode_osc("/dirt/play", ["s", "amen", "n", 0])`` or
    varargs ``encode_osc("/dirt/play", "s", "amen", "n", 0)``.
    """
    if not isinstance(address, str) or not address.startswith("/"):
        raise ValueError(f"OSC address must start with '/', got {address!r}")

    if extra:
        arg_list: list[Any] = [args, *extra]
    elif isinstance(args, (list, tuple)):
        arg_list = list(args)
    else:
        arg_list = [args]

    tags = [","]
    payload: list[bytes] = []
    for val in arg_list:
        if isinstance(val, bool):
            tags.append("T" if val else "F")
        elif val is None:
            tags.append("N")
        elif isinstance(val, int):
            if _INT32_MIN <= val <= _INT32_MAX:
                tags.append("i")
                payload.append(struct.pack(">i", val))
            else:
                tags.append("h")
                payload.append(struct.pack(">q", val))
        elif isinstance(val, float):
            tags.append("f")
            payload.append(struct.pack(">f", val))
        elif isinstance(val, str):
            tags.append("s")
            payload.append(_encode_osc_str(val))
        elif isinstance(val, (bytes, bytearray, memoryview)):
            blob = bytes(val)
            tags.append("b")
            pad = (-len(blob)) & 3
            payload.append(struct.pack(">i", len(blob)) + blob + (b"\x00" * pad))
        else:
            # Coerce exotic numeric/rational types (e.g. Fraction) cleanly to float32
            try:
                f_val = float(val)
                tags.append("f")
                payload.append(struct.pack(">f", f_val))
            except Exception as exc:
                raise TypeError(f"Unsupported OSC argument type: {type(val).__name__}") from exc

    return _encode_osc_str(address) + _encode_osc_str("".join(tags)) + b"".join(payload)


def decode_osc(data: bytes | bytearray | memoryview) -> tuple[str, list[Any]]:
    """Decode a single OSC 1.0 message into ``(address, args)``."""
    raw = bytes(data)
    if len(raw) < 4 or (len(raw) & 3) != 0:
        raise ValueError(f"Invalid OSC packet length: {len(raw)}")
    if raw.startswith(_BUNDLE_HEADER):
        raise ValueError("Packet is an OSC #bundle; use decode_bundle() or decode_osc_packet()")

    address, pos = _decode_osc_str(raw, 0)
    if not address.startswith("/"):
        raise ValueError(f"Invalid OSC address: {address!r}")
    if pos >= len(raw):
        return address, []

    typetag, pos = _decode_osc_str(raw, pos)
    if not typetag.startswith(","):
        raise ValueError(f"Invalid OSC typetag string: {typetag!r}")

    args: list[Any] = []
    for tag in typetag[1:]:
        if tag == "i":
            if pos + 4 > len(raw):
                raise ValueError("Truncated OSC int32")
            args.append(struct.unpack_from(">i", raw, pos)[0])
            pos += 4
        elif tag == "f":
            if pos + 4 > len(raw):
                raise ValueError("Truncated OSC float32")
            args.append(struct.unpack_from(">f", raw, pos)[0])
            pos += 4
        elif tag == "s" or tag == "S":
            val, pos = _decode_osc_str(raw, pos)
            args.append(val)
        elif tag == "b":
            if pos + 4 > len(raw):
                raise ValueError("Truncated OSC blob length")
            blen = struct.unpack_from(">i", raw, pos)[0]
            pos += 4
            if blen < 0 or pos + blen > len(raw):
                raise ValueError("Truncated OSC blob data")
            args.append(raw[pos : pos + blen])
            pos = (pos + blen + 3) & ~3
        elif tag == "h":
            if pos + 8 > len(raw):
                raise ValueError("Truncated OSC int64")
            args.append(struct.unpack_from(">q", raw, pos)[0])
            pos += 8
        elif tag == "d":
            if pos + 8 > len(raw):
                raise ValueError("Truncated OSC float64")
            args.append(struct.unpack_from(">d", raw, pos)[0])
            pos += 8
        elif tag == "t":
            if pos + 8 > len(raw):
                raise ValueError("Truncated OSC timetag")
            secs, frac = struct.unpack_from(">II", raw, pos)
            args.append(_ntp_to_unix(secs, frac))
            pos += 8
        elif tag == "T":
            args.append(True)
        elif tag == "F":
            args.append(False)
        elif tag == "N" or tag == "I":
            args.append(None)
        elif tag == "c":
            if pos + 4 > len(raw):
                raise ValueError("Truncated OSC char")
            args.append(chr(struct.unpack_from(">I", raw, pos)[0]))
            pos += 4
        else:
            raise ValueError(f"Unsupported OSC type tag: {tag!r}")
    return address, args


def encode_bundle(timetag: float | None, elements: Sequence[bytes]) -> bytes:
    """Wrap encoded OSC message/bundle elements in an OSC ``#bundle`` packet."""
    secs, frac = _unix_to_ntp(timetag)
    chunks = [_BUNDLE_HEADER, struct.pack(">II", secs, frac)]
    for elem in elements:
        chunks.append(struct.pack(">i", len(elem)))
        chunks.append(elem)
    return b"".join(chunks)


def decode_bundle(data: bytes | bytearray | memoryview) -> tuple[float | None, list[tuple[str, list[Any]]]]:
    """Decode an OSC ``#bundle`` into ``(unix_timetag_or_None, [(address, args), ...])``."""
    raw = bytes(data)
    if len(raw) < 16 or not raw.startswith(_BUNDLE_HEADER):
        raise ValueError("Not a valid OSC #bundle packet")
    secs, frac = struct.unpack_from(">II", raw, 8)
    ts = _ntp_to_unix(secs, frac)
    pos = 16
    messages: list[tuple[str, list[Any]]] = []
    while pos < len(raw):
        if pos + 4 > len(raw):
            raise ValueError("Truncated OSC bundle element size")
        elen = struct.unpack_from(">i", raw, pos)[0]
        pos += 4
        if elen <= 0 or pos + elen > len(raw):
            raise ValueError(f"Invalid OSC bundle element size {elen}")
        elem = raw[pos : pos + elen]
        pos += elen
        if elem.startswith(_BUNDLE_HEADER):
            _, nested = decode_bundle(elem)
            messages.extend(nested)
        else:
            messages.append(decode_osc(elem))
    return ts, messages


def decode_osc_packet(data: bytes | bytearray | memoryview) -> list[tuple[str, list[Any]]]:
    """Decode either a single OSC message or a ``#bundle`` into a list of ``(address, args)``."""
    raw = bytes(data)
    if raw.startswith(_BUNDLE_HEADER):
        _, msgs = decode_bundle(raw)
        return msgs
    return [decode_osc(raw)]


# ---------------------------------------------------------------------------
# SuperDirt /dirt/play ControlMap <-> flat OSC args conversion
# ---------------------------------------------------------------------------

def controls_to_play_args(controls: Mapping[str, Any]) -> list[Any]:
    """Serialize a Tidal ``ControlMap`` into SuperDirt's flat alternating key/value args."""
    args: list[Any] = []
    for key, val in controls.items():
        if val is None or not isinstance(key, str):
            continue
        # Skip non-scalar Python collections (e.g. chord 'notes'/'intervals' tuples)
        if isinstance(val, (tuple, list, dict, set)):
            continue
        if isinstance(val, bool):
            val = 1 if val else 0
        args.append(key)
        args.append(val)
    return args


def play_args_to_controls(args: Sequence[Any]) -> dict[str, Any]:
    """Parse SuperDirt's flat alternating ``[key, val, ...]`` args into a ``ControlMap``."""
    out: dict[str, Any] = {}
    i = 0
    n_len = len(args) - 1
    while i < n_len:
        key = args[i]
        val = args[i + 1]
        if isinstance(key, str):
            out[key] = val
        i += 2
    return out


# ---------------------------------------------------------------------------
# UDP SuperDirt Sender & Receiver
# ---------------------------------------------------------------------------

class SuperDirtSender:
    """Non-blocking UDP sender for SuperDirt ``/dirt/play`` OSC messages/bundles."""

    def __init__(self, host: str = "127.0.0.1", port: int = 57120, latency: float = 0.05) -> None:
        self.host = str(host)
        self.port = int(port)
        self.latency = float(latency)
        self.last_error: str | None = None
        self.sock: socket.socket | None = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setblocking(False)

    def send_event(
        self,
        event_or_controls: Any,
        *,
        cps: float | None = None,
        cycle: float | None = None,
        delta: float | None = None,
        orbit: int | None = None,
        timestamp: float | None = None,
    ) -> bytes:
        """Send a ``tidal.Event`` or ``ControlMap`` dict as a SuperDirt ``/dirt/play`` packet."""
        if hasattr(event_or_controls, "value") and isinstance(event_or_controls.value, Mapping):
            controls: dict[str, Any] = dict(event_or_controls.value)
            if cycle is None and getattr(event_or_controls, "whole", None) is not None:
                cycle = float(event_or_controls.whole.start)
        elif isinstance(event_or_controls, Mapping):
            controls = dict(event_or_controls)
        else:
            raise TypeError(f"Expected ControlMap or Event, got {type(event_or_controls).__name__}")

        if cps is not None and "cps" not in controls:
            controls["cps"] = float(cps)
        if cycle is not None and "cycle" not in controls:
            controls["cycle"] = float(cycle)
        if delta is not None and "delta" not in controls:
            controls["delta"] = float(delta)
        if orbit is not None and "orbit" not in controls:
            controls["orbit"] = int(orbit)

        msg = encode_osc("/dirt/play", controls_to_play_args(controls))
        pkt = encode_bundle(timestamp + self.latency, [msg]) if timestamp is not None else msg
        self._send_bytes(pkt)
        return pkt

    send = send_event
    send_play = send_event

    def send_raw(self, address: str, args: Sequence[Any] = ()) -> bytes:
        pkt = encode_osc(address, args)
        self._send_bytes(pkt)
        return pkt

    def _send_bytes(self, pkt: bytes) -> None:
        if self.sock is None:
            return
        try:
            self.sock.sendto(pkt, (self.host, self.port))
            self.last_error = None
        except OSError as exc:
            self.last_error = str(exc)

    def close(self) -> None:
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None

    def __enter__(self) -> SuperDirtSender:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


class SuperDirtReceiver:
    """Non-blocking UDP receiver for incoming TidalCycles / SuperDirt OSC packets."""

    def __init__(self, port: int = 57120, host: str = "127.0.0.1") -> None:
        self.host = str(host)
        self.last_error: str | None = None
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self.host, int(port)))
        sock.setblocking(False)
        self.sock: socket.socket | None = sock
        self.port: int = int(sock.getsockname()[1])

    def poll_raw(self, max_packets: int = 64) -> list[tuple[str, list[Any]]]:
        """Drain up to ``max_packets`` UDP datagrams into decoded ``(address, args)`` pairs."""
        if self.sock is None:
            return []
        out: list[tuple[str, list[Any]]] = []
        for _ in range(max_packets):
            try:
                data, _addr = self.sock.recvfrom(65535)
            except BlockingIOError:
                break
            except OSError as exc:
                self.last_error = str(exc)
                break
            try:
                out.extend(decode_osc_packet(data))
            except ValueError as exc:
                self.last_error = str(exc)
        return out

    def poll(self, max_packets: int = 64) -> list[dict[str, Any]]:
        """Drain incoming ``/dirt/play`` packets as ``ControlMap`` dictionaries."""
        events: list[dict[str, Any]] = []
        for address, args in self.poll_raw(max_packets=max_packets):
            if address in ("/dirt/play", "/play2", "/junglekit/play"):
                ctrl = play_args_to_controls(args)
                if ctrl:
                    ctrl["_osc_time"] = time.monotonic()
                    events.append(ctrl)
        return events

    def close(self) -> None:
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None

    stop = close

    def __enter__(self) -> SuperDirtReceiver:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


__all__ = [
    "encode_osc",
    "decode_osc",
    "encode_bundle",
    "decode_bundle",
    "decode_osc_packet",
    "controls_to_play_args",
    "play_args_to_controls",
    "SuperDirtSender",
    "SuperDirtReceiver",
]
