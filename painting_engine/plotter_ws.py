from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Awaitable, Callable
from typing import Any

import websockets
from websockets.exceptions import ConnectionClosed

MessageCallback = Callable[[dict[str, Any]], Awaitable[None] | None]


class PlotterProtocolError(RuntimeError):
    pass


class GRBLPlotterWSClient:
    """Client for the GRBL plotter server WebSocket protocol (`/ws`)."""

    def __init__(
        self,
        url: str,
        *,
        status_poll_interval_s: float = 0.35,
        queue_status_stale_s: float = 1.5,
    ) -> None:
        self.url = url
        self.status_poll_interval_s = max(0.1, status_poll_interval_s)
        self.queue_status_stale_s = max(0.2, queue_status_stale_s)

        self._ws: websockets.WebSocketClientProtocol | None = None
        self._recv_task: asyncio.Task[None] | None = None
        self._callbacks: list[MessageCallback] = []
        self._closed = False

        self.capabilities: dict[str, Any] = {}
        self.last_status: dict[str, Any] = {}
        self.last_status_ts: float = 0.0
        self.last_message_ts: float = 0.0

        self.remote_mode: bool = False
        self.external_queue_size: int = 0
        self.online: bool = False
        self.grbl_state: str = "Unknown"

        self.last_external_error: str | None = None
        self.last_external_rejected: str | None = None

    def add_callback(self, callback: MessageCallback) -> None:
        self._callbacks.append(callback)

    async def connect(self) -> None:
        self._ws = await websockets.connect(self.url, max_queue=None, ping_interval=20, ping_timeout=20)
        self._recv_task = asyncio.create_task(self._recv_loop())

        await self.send({"type": "get_capabilities"})
        await self.send({"type": "get_status"})
        await self.wait_for_status(timeout=4.0)

    async def close(self) -> None:
        self._closed = True

        if self._recv_task is not None:
            self._recv_task.cancel()
            try:
                await self._recv_task
            except asyncio.CancelledError:
                pass

        if self._ws is not None:
            await self._ws.close()
            self._ws = None

    async def send(self, payload: dict[str, Any]) -> None:
        if self._ws is None:
            raise RuntimeError("WebSocket is not connected")
        await self._ws.send(json.dumps(payload))

    async def wait_for_status(self, timeout: float = 5.0) -> None:
        start = time.monotonic()
        while time.monotonic() - start < timeout:
            if self.last_status:
                return
            await asyncio.sleep(0.05)
        raise TimeoutError("Timed out waiting for initial status from plotter server")

    async def ensure_remote_mode(self, enabled: bool, timeout: float = 6.0) -> None:
        if self.remote_mode == enabled:
            return

        await self.send({"type": "toggle_remote_mode", "enabled": enabled})
        start = time.monotonic()
        while time.monotonic() - start < timeout:
            if self.remote_mode == enabled:
                return
            await self.send({"type": "get_status"})
            await asyncio.sleep(0.15)

        state = "enabled" if enabled else "disabled"
        raise TimeoutError(f"Timed out waiting for remote mode to be {state}")

    async def wait_for_queue_below(self, max_size: int, timeout: float = 45.0) -> None:
        max_size = max(0, int(max_size))
        start = time.monotonic()

        while time.monotonic() - start < timeout:
            stale = (time.monotonic() - self.last_status_ts) > self.queue_status_stale_s
            if stale:
                await self.send({"type": "get_status"})

            if self.external_queue_size <= max_size:
                return
            await asyncio.sleep(self.status_poll_interval_s)

        raise TimeoutError(
            f"Timed out waiting for external queue <= {max_size}. Current={self.external_queue_size}"
        )

    async def wait_for_queue_empty(self, timeout: float = 240.0) -> None:
        await self.wait_for_queue_below(0, timeout=timeout)

    async def enqueue_external_command(
        self,
        command: str,
        *,
        queue_high_water: int = 80,
        throttle_timeout: float = 60.0,
    ) -> None:
        cmd = (command or "").strip()
        if not cmd:
            return

        if not self.remote_mode:
            raise PlotterProtocolError("Cannot enqueue command: remote mode is disabled")

        await self.wait_for_queue_below(max_size=queue_high_water, timeout=throttle_timeout)
        await self.send({"type": "external_command", "command": cmd})

    async def _recv_loop(self) -> None:
        assert self._ws is not None

        while not self._closed:
            try:
                raw = await self._ws.recv()
            except asyncio.CancelledError:
                raise
            except ConnectionClosed:
                break

            self.last_message_ts = time.monotonic()

            try:
                message = json.loads(raw)
            except Exception:
                continue

            self._update_status(message)

            for callback in self._callbacks:
                try:
                    result = callback(message)
                    if asyncio.iscoroutine(result):
                        await result
                except Exception:
                    # Callback failures should not break transport.
                    continue

    def _update_status(self, message: dict[str, Any]) -> None:
        mtype = message.get("type")

        if mtype == "hello":
            capabilities = message.get("capabilities")
            if isinstance(capabilities, dict):
                self.capabilities = capabilities

        elif mtype == "capabilities":
            capabilities = message.get("capabilities")
            if isinstance(capabilities, dict):
                self.capabilities = capabilities

        elif mtype == "status":
            self.last_status = message
            self.last_status_ts = time.monotonic()
            self.remote_mode = bool(message.get("remote_mode", self.remote_mode))
            self.external_queue_size = int(message.get("external_queue_size", self.external_queue_size))
            self.online = bool(message.get("online", self.online))
            self.grbl_state = str(message.get("grbl_state", self.grbl_state))

        elif mtype == "remote_mode_changed":
            self.remote_mode = bool(message.get("remote_mode", self.remote_mode))

        elif mtype == "external_command_rejected":
            reason = message.get("reason") or "rejected"
            command = message.get("command") or ""
            self.last_external_rejected = f"{reason}: {command}".strip()

        elif mtype == "external_error":
            error = message.get("error") or "unknown external error"
            command = message.get("command") or ""
            self.last_external_error = f"{error}: {command}".strip()

        elif mtype == "error":
            err = message.get("message") or "plotter server error"
            self.last_external_error = str(err)
