from pathlib import Path
import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from server.photo_source import prepare_source, image_size


class SourceUpgradeTest(unittest.TestCase):
    def fixture(self, root, mismatch=False):
        data, source = root / 'data', root / 'higher'
        (data / 'images').mkdir(parents=True);source.mkdir()
        rng = np.random.default_rng(1)
        frames = []
        for i in range(2):
            name = f'frame_{i+1:05d}.png';pixels=rng.integers(0,256,(8,16,3),dtype=np.uint8)
            Image.fromarray(pixels).save(data/'images'/name)
            high=np.repeat(np.repeat(pixels,2,axis=0),2,axis=1)
            if mismatch:high[:]=0
            Image.fromarray(high).save(source/name)
            frames.append({'file_path':'images/'+name,'transform_matrix':np.eye(4).tolist()})
        meta={'w':16,'h':8,'fl_x':12.,'fl_y':12.,'cx':8.,'cy':4.,'frames':frames}
        (data/'transforms.json').write_text(json.dumps(meta));(data/'photo_options.json').write_text(json.dumps({'upgradeFrames':str(source)}))
        return data,source,meta

    def test_intrinsics_scale_and_poses_stay_unchanged_and_resume_is_idempotent(self):
        with tempfile.TemporaryDirectory() as folder:
            data,source,original=self.fixture(Path(folder));prepare_source(data);meta=json.loads((data/'transforms.json').read_text())
            self.assertEqual((meta['w'],meta['h'],meta['fl_x'],meta['cx']),(32,16,24.,16.))
            self.assertEqual(meta['frames'][0]['transform_matrix'],original['frames'][0]['transform_matrix'])
            self.assertEqual((data/'images/frame_00001.png').stat().st_ino,(source/'frame_00001.png').stat().st_ino)
            prepare_source(data);self.assertEqual(json.loads((data/'transforms.json').read_text())['fl_x'],24.)

    def test_wrong_source_is_rejected_before_replacing_images(self):
        with tempfile.TemporaryDirectory() as folder:
            data,_,_=self.fixture(Path(folder),mismatch=True)
            with self.assertRaisesRegex(ValueError,'do not align'):prepare_source(data)
            self.assertEqual(image_size(data/'images/frame_00001.png'),(16,8))

    def test_interrupted_install_resumes_without_double_scaling(self):
        with tempfile.TemporaryDirectory() as folder:
            data,_,_=self.fixture(Path(folder));real_link=os.link
            def interrupted(source,target):
                if Path(source).name=='frame_00002.png':raise OSError('simulated interruption')
                return real_link(source,target)
            with patch('server.photo_source.os.link',side_effect=interrupted):
                with self.assertRaises(OSError):prepare_source(data)
            prepare_source(data);meta=json.loads((data/'transforms.json').read_text())
            self.assertEqual(meta['fl_x'],24.);self.assertEqual(image_size(data/'images/frame_00002.png'),(32,16))
            self.assertFalse(list((data/'images').glob('*.upgrade')))
