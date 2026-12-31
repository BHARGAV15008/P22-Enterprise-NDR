import base64
import io
import ipaddress
import json
import struct
import sys
import threading
import unittest
import urllib.request
import zipfile
from http.server import ThreadingHTTPServer
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from encryptedTrafficIDS.analytics.fileAnalyzer import TrafficFileAnalyzer
from api.ndr_server import NDRRequestHandler


def _make_minimal_xlsx_bytes() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="xml" ContentType="application/xml"/></Types>',
        )
        zf.writestr(
            "xl/sharedStrings.xml",
            '<?xml version="1.0" encoding="UTF-8"?><sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            '<si><t>src_ip</t></si><si><t>dst_ip</t></si><si><t>dst_port</t></si><si><t>label</t></si>'
            '<si><t>10.50.1.12</t></si><si><t>10.20.1.10</t></si><si><t>ATTACK</t></si>'
            '</sst>',
        )
        zf.writestr(
            "xl/worksheets/sheet1.xml",
            '<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
            '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c><c r="C1" t="s"><v>2</v></c><c r="D1" t="s"><v>3</v></c></row>'
            '<row r="2"><c r="A2" t="s"><v>4</v></c><c r="B2" t="s"><v>5</v></c><c r="C2"><v>445</v></c><c r="D2" t="s"><v>6</v></c></row>'
            '</sheetData></worksheet>',
        )
    return buf.getvalue()


def _make_minimal_pcap_bytes() -> bytes:
    ghdr = struct.pack("<IHHIIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1)
    eth = b"\x00" * 12 + struct.pack("!H", 0x0800)
    ip = struct.pack(
        "!BBHHHBBH4s4s",
        0x45, 0, 40, 1, 0, 64, 6, 0,
        ipaddress.IPv4Address("10.50.1.12").packed,
        ipaddress.IPv4Address("10.20.1.10").packed,
    )
    tcp = struct.pack("!HH", 51234, 445) + b"\x00" * 16
    frame = eth + ip + tcp
    phdr = struct.pack("<IIII", 1700000000, 0, len(frame), len(frame))
    return ghdr + phdr + frame


class TestFileUploadAnalyzer(unittest.TestCase):
    def test_csv_xlsx_pcap_analysis_and_http_upload(self):
        analyzer = TrafficFileAnalyzer()

        # 1. CSV
        csv_bytes = b"src_ip,dst_ip,dst_port,protocol,total_bytes,label\n10.50.1.12,10.20.1.10,445,TCP,12000,ATTACK\n"
        r_csv = analyzer.analyze_bytes("sample.csv", csv_bytes)
        self.assertEqual(r_csv["file_type"], "csv")
        self.assertEqual(r_csv["records_parsed"], 1)
        self.assertEqual(r_csv["zone_violations_count"], 1)
        self.assertIn("P22 NDR File Analysis Report", r_csv["report_markdown"])

        # 2. Excel (.xlsx)
        r_xlsx = analyzer.analyze_bytes("flows.xlsx", _make_minimal_xlsx_bytes())
        self.assertEqual(r_xlsx["file_type"], "excel")
        self.assertEqual(r_xlsx["records_parsed"], 1)
        self.assertEqual(r_xlsx["zone_violations_count"], 1)

        # 3. PCAP (.pcap)
        pcap_bytes = _make_minimal_pcap_bytes()
        r_pcap = analyzer.analyze_bytes("capture.pcap", pcap_bytes)
        self.assertEqual(r_pcap["file_type"], "pcap")
        self.assertEqual(r_pcap["records_parsed"], 1)
        self.assertEqual(r_pcap["zone_violations_count"], 1)

        # 4. Live HTTP POST /ndr/upload-analyze
        srv = ThreadingHTTPServer(("127.0.0.1", 0), NDRRequestHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/ndr/upload-analyze",
                data=json.dumps({
                    "filename": "capture.pcap",
                    "content_base64": base64.b64encode(pcap_bytes).decode("ascii"),
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req) as resp:
                self.assertEqual(resp.status, 200)
                body = json.loads(resp.read().decode())
                self.assertEqual(body["file_type"], "pcap")
                self.assertEqual(body["records_parsed"], 1)
                self.assertIn("report_markdown", body)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
