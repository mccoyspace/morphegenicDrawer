from __future__ import annotations

import hashlib
import json
import math
import random
import urllib.request
from dataclasses import dataclass
from typing import Literal, Protocol

RNGSource = Literal["local", "entropy-auto", "entropy-only"]


@dataclass(frozen=True)
class RNGConfig:
    source: RNGSource = "local"
    seed: int = 42
    entropy_latest_url: str = "http://192.168.1.194:8080/latest"
    entropy_timeout_s: float = 0.8
    entropy_refresh_draws: int = 96


class RandomLike(Protocol):
    def random(self) -> float: ...

    def uniform(self, a: float, b: float) -> float: ...

    def randint(self, a: int, b: int) -> int: ...

    def gauss(self, mu: float, sigma: float) -> float: ...

    def getrandbits(self, k: int) -> int: ...


class EntropyUnavailableError(RuntimeError):
    pass


class LocalRandom:
    """Small adapter with a stable info() method."""

    def __init__(self, seed: int) -> None:
        self._rng = random.Random(seed)
        self.seed = seed

    def random(self) -> float:
        return self._rng.random()

    def uniform(self, a: float, b: float) -> float:
        return self._rng.uniform(a, b)

    def randint(self, a: int, b: int) -> int:
        return self._rng.randint(a, b)

    def gauss(self, mu: float, sigma: float) -> float:
        return self._rng.gauss(mu, sigma)

    def getrandbits(self, k: int) -> int:
        return self._rng.getrandbits(k)

    def info(self) -> dict[str, object]:
        return {
            "type": "local",
            "seed": self.seed,
        }


class EntropyHubRandom:
    """Hybrid RNG that periodically mixes entropy-hub payloads into a local DRBG state.

    - `entropy-auto`: attempts hub fetches, falls back to local source if unavailable.
    - `entropy-only`: raises if hub fetches fail after initialization.
    """

    def __init__(self, config: RNGConfig) -> None:
        self.config = config
        self._fallback = random.Random(config.seed)

        seed_bytes = f"seed:{config.seed}".encode("utf-8")
        self._state = hashlib.sha256(seed_bytes).digest()
        self._counter = 0
        self._draws_since_mix = config.entropy_refresh_draws

        self._gauss_cache: float | None = None

        self.last_entropy_seq: int | None = None
        self.last_entropy_ts_ms: int | None = None
        self.last_error: str | None = None
        self.success_count = 0
        self.failure_count = 0
        self.fallback_mix_count = 0

        self.active_source: str = "local"
        self.initialized_with_entropy = False

        # Try an eager mix once; in auto mode failure is tolerated.
        self._mix_entropy(force=True)

    def _fetch_latest(self) -> dict[str, object]:
        req = urllib.request.Request(self.config.entropy_latest_url, method="GET")
        with urllib.request.urlopen(req, timeout=self.config.entropy_timeout_s) as resp:
            raw = resp.read()

        payload = json.loads(raw.decode("utf-8"))
        if not isinstance(payload, dict):
            raise EntropyUnavailableError("Entropy payload is not a JSON object")
        return payload

    def _entropy_material(self, payload: dict[str, object]) -> bytes:
        hex_value = str(payload.get("hex", "")).strip()
        if len(hex_value) < 16:
            raise EntropyUnavailableError("Entropy payload has short hex field")

        try:
            entropy_bytes = bytes.fromhex(hex_value)
        except ValueError as exc:
            raise EntropyUnavailableError("Entropy payload has invalid hex") from exc

        seq_obj = payload.get("seq")
        ts_obj = payload.get("ts_ms")
        rssi_obj = payload.get("rssi")

        seq = int(seq_obj) if seq_obj is not None else -1
        ts_ms = int(ts_obj) if ts_obj is not None else -1
        rssi = float(rssi_obj) if rssi_obj is not None else 0.0

        self.last_entropy_seq = seq if seq >= 0 else None
        self.last_entropy_ts_ms = ts_ms if ts_ms >= 0 else None

        meta = f"seq={seq}|ts={ts_ms}|rssi={rssi:.8f}".encode("utf-8")
        return hashlib.sha256(entropy_bytes + meta).digest()

    def _mix_entropy(self, force: bool = False) -> bool:
        if self.config.source == "local":
            return False

        if not force and self._draws_since_mix < self.config.entropy_refresh_draws:
            return False

        try:
            payload = self._fetch_latest()
            material = self._entropy_material(payload)
            self._state = hashlib.sha256(self._state + material).digest()
            self._draws_since_mix = 0
            self.success_count += 1
            self.active_source = "entropy_hub"
            self.last_error = None
            self.initialized_with_entropy = True
            return True

        except Exception as exc:
            self.failure_count += 1
            self.last_error = str(exc)

            if self.config.source == "entropy-only":
                if not self.initialized_with_entropy:
                    raise EntropyUnavailableError(
                        f"Entropy hub unavailable during initialization: {exc}"
                    )
                raise EntropyUnavailableError(f"Entropy hub unavailable: {exc}")

            # Auto-mode fallback: keep DRBG state moving with local bits.
            local_bits = self._fallback.getrandbits(256).to_bytes(32, "big")
            self._state = hashlib.sha256(self._state + local_bits).digest()
            self._draws_since_mix = 0
            self.fallback_mix_count += 1
            self.active_source = "local-fallback"
            return False

    def _next_block(self) -> bytes:
        self._mix_entropy(force=False)

        ctr = self._counter.to_bytes(16, "big")
        block = hashlib.sha256(self._state + ctr).digest()

        self._counter += 1
        self._state = hashlib.sha256(self._state + block).digest()
        self._draws_since_mix += 1

        return block

    def getrandbits(self, k: int) -> int:
        if k <= 0:
            return 0

        out = 0
        bits = 0
        while bits < k:
            block = self._next_block()
            chunk = int.from_bytes(block, "big")
            out = (out << 256) | chunk
            bits += 256

        extra = bits - k
        if extra > 0:
            out >>= extra
        return out

    def random(self) -> float:
        # Use 53 bits to match Python's random.Random precision.
        return self.getrandbits(53) / float(1 << 53)

    def uniform(self, a: float, b: float) -> float:
        return a + (b - a) * self.random()

    def randint(self, a: int, b: int) -> int:
        if b < a:
            raise ValueError("b must be >= a")
        span = b - a + 1
        bits = max(1, span.bit_length())

        while True:
            value = self.getrandbits(bits)
            if value < span:
                return a + value

    def gauss(self, mu: float, sigma: float) -> float:
        if self._gauss_cache is not None:
            z = self._gauss_cache
            self._gauss_cache = None
            return mu + z * sigma

        # Box-Muller transform
        u1 = max(1e-12, self.random())
        u2 = self.random()
        mag = math.sqrt(-2.0 * math.log(u1))
        z0 = mag * math.cos(2.0 * math.pi * u2)
        z1 = mag * math.sin(2.0 * math.pi * u2)
        self._gauss_cache = z1
        return mu + z0 * sigma

    def info(self) -> dict[str, object]:
        return {
            "type": "entropy_hub",
            "mode": self.config.source,
            "seed": self.config.seed,
            "entropy_latest_url": self.config.entropy_latest_url,
            "entropy_timeout_s": self.config.entropy_timeout_s,
            "entropy_refresh_draws": self.config.entropy_refresh_draws,
            "active_source": self.active_source,
            "success_count": self.success_count,
            "failure_count": self.failure_count,
            "fallback_mix_count": self.fallback_mix_count,
            "last_entropy_seq": self.last_entropy_seq,
            "last_entropy_ts_ms": self.last_entropy_ts_ms,
            "last_error": self.last_error,
        }


def build_rng(config: RNGConfig) -> RandomLike:
    if config.source == "local":
        return LocalRandom(seed=config.seed)
    return EntropyHubRandom(config=config)
