import json
import sys
import tempfile
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from auth import UnifiedAuthService
from syncEngine import DeltaSyncService, SQLiteDeltaStore
from api.ndr_server import NDRRequestHandler


class TestHybridDesktopAndSync(unittest.TestCase):
    def test_unified_auth_refresh_and_deeplink(self):
        auth = UnifiedAuthService()
        s1 = auth.login("analyst_1", role="SOC-Tier2", tenant_id="corp-1")
        self.assertTrue(s1.access_token)
        self.assertTrue(s1.refresh_token.startswith("rt_"))

        # Rotating refresh token
        s2 = auth.refresh_session(s1.refresh_token)
        self.assertNotEqual(s2.refresh_token, s1.refresh_token)
        with self.assertRaises(ValueError):
            auth.refresh_session(s1.refresh_token)

        # Browser SSO -> Desktop deep-link exchange
        dl_url = auth.create_deeplink_callback("analyst_1", role="IncidentResponder", tenant_id="corp-1")
        self.assertTrue(dl_url.startswith("p22ndr://auth/callback?code="))
        code = parse_qs(urlparse(dl_url).query)["code"][0]
        s3 = auth.exchange_deeplink_code(code)
        self.assertEqual(s3.role, "IncidentResponder")
        self.assertEqual(s3.provider, "oidc_deeplink")

    def test_delta_sync_conflict_resolution_and_tombstones(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = SQLiteDeltaStore(Path(tmpdir) / "sync.db")
            sync = DeltaSyncService(store)

            # Web online edit at T2
            sync.push_deltas([{
                "id": "note_1",
                "user_id": "analyst_1",
                "entity_type": "analyst_note",
                "payload": {"severity": "high", "web_tag": "confirmed"},
                "updated_at": "2026-12-02T15:00:10+00:00",
                "version": 1,
            }])

            # Desktop offline edit from earlier T1 (adds desktop_note, older severity)
            res = sync.push_deltas([{
                "id": "note_1",
                "user_id": "analyst_1",
                "entity_type": "analyst_note",
                "payload": {"severity": "medium", "desktop_note": "investigated offline"},
                "updated_at": "2020-01-01T00:00:00+00:00",
                "version": 1,
            }])
            self.assertEqual(len(res["conflicts"]), 1)
            merged = res["applied"][0]["payload"]
            self.assertEqual(merged["severity"], "high")  # Server LWW wins on conflicting key
            self.assertEqual(merged["desktop_note"], "investigated offline")  # Field-level merge preserved
            self.assertEqual(res["applied"][0]["version"], 2)

            # Soft-delete tombstone
            sync.push_deltas([{
                "id": "note_1",
                "user_id": "analyst_1",
                "entity_type": "analyst_note",
                "payload": {},
                "updated_at": "2026-12-02T16:00:00+00:00",
                "version": 3,
                "is_deleted": True,
            }])
            pulled = sync.pull_deltas(user_id="analyst_1")
            self.assertTrue(pulled["deltas"][0]["is_deleted"])
            store.close()

    def test_http_auth_and_sync_endpoints(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), NDRRequestHandler)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            req_login = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/v1/auth/login",
                data=json.dumps({"user_id": "u1", "role": "SOC-Tier2"}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_login) as resp:
                sess = json.loads(resp.read().decode())
                self.assertIn("access_token", sess)

            req_push = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/v1/sync/push",
                data=json.dumps({"changes": [{"id": "inc_note_7", "user_id": "u1", "payload": {"status": "triaged"}}]}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_push) as resp:
                pushed = json.loads(resp.read().decode())
                self.assertEqual(len(pushed["applied"]), 1)

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/v1/sync/pull?user_id=u1") as resp:
                pulled = json.loads(resp.read().decode())
                self.assertGreaterEqual(pulled["count"], 1)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
