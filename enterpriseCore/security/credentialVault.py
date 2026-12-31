"""
Encrypted Credential Vault for SNMPv3, Router APIs, and SIEM Secrets.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
from typing import Any, Dict, Optional


class EncryptedCredentialVault:
    """Authenticated symmetric encryption vault for infrastructure credentials."""

    def __init__(self, master_key: Optional[str] = None) -> None:
        raw_key = (master_key or os.environ.get("P22_VAULT_KEY", "p22-enterprise-vault-key")).encode("utf-8")
        self._enc_key = hashlib.sha256(b"enc:" + raw_key).digest()
        self._mac_key = hashlib.sha256(b"mac:" + raw_key).digest()
        self._store: Dict[str, str] = {}

    def _xor_stream(self, data: bytes, nonce: bytes) -> bytes:
        out = bytearray(len(data))
        counter = 0
        idx = 0
        while idx < len(data):
            block = hashlib.sha256(self._enc_key + nonce + counter.to_bytes(4, "big")).digest()
            for b in block:
                if idx >= len(data):
                    break
                out[idx] = data[idx] ^ b
                idx += 1
            counter += 1
        return bytes(out)

    def store_secret(self, name: str, secret_obj: Dict[str, Any]) -> str:
        nonce = os.urandom(16)
        plaintext = json.dumps(secret_obj).encode("utf-8")
        ciphertext = self._xor_stream(plaintext, nonce)
        mac = hmac.new(self._mac_key, nonce + ciphertext, hashlib.sha256).digest()
        token = base64.urlsafe_b64encode(nonce + mac + ciphertext).decode("ascii")
        self._store[name] = token
        return token

    def get_secret(self, name: str) -> Dict[str, Any]:
        token = self._store.get(name)
        if not token:
            raise KeyError(f"Secret '{name}' not found")
        raw = base64.urlsafe_b64decode(token.encode("ascii"))
        nonce, mac, ciphertext = raw[:16], raw[16:48], raw[48:]
        expected_mac = hmac.new(self._mac_key, nonce + ciphertext, hashlib.sha256).digest()
        if not hmac.compare_digest(mac, expected_mac):
            raise ValueError("Credential vault integrity check failed")
        plaintext = self._xor_stream(ciphertext, nonce)
        return json.loads(plaintext.decode("utf-8"))
