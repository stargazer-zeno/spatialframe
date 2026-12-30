"""Use synthetic ZIP headers to exercise the offline parts of the MQ153 catalog inspection."""
from pathlib import Path
import struct
import sys
import unittest
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import mq153_catalog as catalog


def sample(member):
    name = member.encode("ascii")
    data = b'{"categories":[{"name":"hand"}],"images":[{"width":2}],"annotations":[{"area":3},'
    compressor = zlib.compressobj(wbits=-15)
    prefix = b'PK\x03\x04'+bytes(22)+struct.pack("<HH", len(name), 0)+name
    return (prefix+compressor.compress(data)+compressor.flush()).ljust(32768, b"\0")


class Catalog(unittest.TestCase):
    def test_partial_document_does_not_report_rows(self):
        text = catalog.prefix(sample(catalog.FILE))
        self.assertEqual(catalog.inspect(text), dict(categories=["hand"], first_image_fields=["width"],
                                                   first_annotation_fields=["area"]))

    def test_other_members_do_not_unpack(self):
        with self.assertRaisesRegex(ValueError, "training member"):
            catalog.prefix(sample(catalog.FOLDER+"unknown.json"))
        with self.assertRaisesRegex(ValueError, "header"):
            catalog.prefix(b"")

    def test_incomplete_header_not_treated_as_absent_category(self):
        with self.assertRaises(ValueError):
            catalog.inspect('{"categories":[{"name":"hand"')
        with self.assertRaisesRegex(ValueError, "range budget"):
            catalog.fetch(0, 32769)
