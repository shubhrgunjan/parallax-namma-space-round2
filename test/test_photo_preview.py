from pathlib import Path
import io
import json
import struct
import sys
import tempfile
import unittest
from PIL import Image
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from server.photo_preview import update_preview

class PreviewTest(unittest.TestCase):
    def test_incremental_native_image_reader_waits_for_partial_records(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);log=root/'logs';log.mkdir();file=log/'events.out.tfevents.test';buffer=io.BytesIO();Image.new('RGB',(20,10),'red').save(buffer,format='PNG')
            event=Event(step=1000,summary=Summary(value=[Summary.Value(tag='Eval Images/img',image=Summary.Image(encoded_image_string=buffer.getvalue(),width=20,height=10))]))
            payload=event.SerializeToString();record=struct.pack('<Q',len(payload))+b'\0'*4+payload+b'\0'*4;state={};file.write_bytes(record[:20]);update_preview(log,root/'preview',state);self.assertFalse((root/'preview/train.jpg').exists())
            file.write_bytes(record);update_preview(log,root/'preview',state);self.assertEqual(json.loads((root/'preview/train.json').read_text())['step'],1000)
            before=(root/'preview/train.jpg').stat().st_mtime_ns;update_preview(log,root/'preview',state);self.assertEqual((root/'preview/train.jpg').stat().st_mtime_ns,before)
