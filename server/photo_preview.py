"""Read native TensorBoard image records into the job preview, without GPU work."""
from contextlib import contextmanager
import io
import json
import os
from pathlib import Path
import struct
import threading
import time

from PIL import Image
from tensorboard.compat.proto.event_pb2 import Event


def update_preview(log_dir, preview, state):
    preview = Path(preview)
    preview.mkdir(parents=True, exist_ok=True)
    offsets = state.setdefault('offsets', {})
    for path in sorted(Path(log_dir).rglob('events.out.tfevents.*')):
        size = path.stat().st_size
        with path.open('rb') as stream:
            stream.seek(offsets.get(str(path), 0))
            while stream.tell() + 12 <= size:
                start = stream.tell()
                header = stream.read(12)
                length = struct.unpack('<Q', header[:8])[0]
                if start + 12 + length + 4 > size:
                    stream.seek(start)
                    break
                if length > 32 * 1024 * 1024:
                    stream.seek(length + 4, 1)
                    continue
                record = stream.read(length)
                stream.read(4)
                event = Event.FromString(record)
                for value in event.summary.value:
                    if value.tag != 'Eval Images/img' or not value.HasField('image') or event.step <= state.get('step', -1):
                        continue
                    with Image.open(io.BytesIO(value.image.encoded_image_string)) as image:
                        image = image.convert('RGB')
                        image.thumbnail((1600, 900))
                        temporary = preview / f'.train-{os.getpid()}.jpg'
                        image.save(temporary, quality=90)
                    temporary.replace(preview / 'train.jpg')
                    info = dict(kind='training-preview', step=int(event.step), updatedAt=time.time())
                    temporary = preview / f'.train-{os.getpid()}.json'
                    temporary.write_text(json.dumps(info));temporary.replace(preview / 'train.json')
                    state['step'] = int(event.step)
            offsets[str(path)] = stream.tell()


@contextmanager
def preview_monitor(log_dir):
    stop = threading.Event()
    state = {}
    def watch():
        while not stop.is_set():
            try:
                update_preview(log_dir, Path(log_dir).parent / 'preview', state)
            except Exception as error:
                print(f'[photo-preview] {type(error).__name__}: preview unavailable; training continues', flush=True)
            stop.wait(10)
    thread = threading.Thread(target=watch, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set();thread.join(timeout=3)
        try:
            update_preview(log_dir, Path(log_dir).parent / 'preview', state)
        except Exception:
            pass
