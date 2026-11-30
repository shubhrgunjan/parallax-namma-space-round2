"""Public status exposes only allowlisted jobs, redacted data and image previews."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock, Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from server import public_progress


class PublicProgressTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)
        (self.root / 'token').write_text('private-backend-token')
        self.root_patch = patch.object(public_progress, 'ROOT', self.root)
        self.allowed_patch = patch.object(public_progress, 'ALLOWED', {'shared-build'})
        self.root_patch.start(); self.allowed_patch.start()
        app = FastAPI(); app.include_router(public_progress.router)
        self.client = TestClient(app)

    def tearDown(self):
        self.client.close(); self.root_patch.stop(); self.allowed_patch.stop(); self.folder.cleanup()

    def test_status_redacts_nested_secrets_and_paths_and_selects_fields(self):
        response = Mock()
        response.json.return_value = {'name': 'Shared build', 'privateField': 'not public',
            'job': {'state': 'running', 'stages': {'train': {'detail': 'private-backend-token'}},
                    'log': [f'{self.root}/training private-backend-token'], 'privateField': 'not public'}}
        context = AsyncMock()
        context.__aenter__.return_value.get.return_value = response
        with patch.object(public_progress.httpx, 'AsyncClient', return_value=context):
            result = self.client.get('/public/jobs/shared-build')
        self.assertEqual(result.status_code, 200)
        self.assertNotIn('private-backend-token', result.text)
        self.assertNotIn(str(self.root), result.text)
        self.assertNotIn('privateField', result.text)
        self.assertIn('[redacted]', result.text)
        self.assertIn('no-store', result.headers['cache-control'])

    def test_unshared_jobs_and_writes_are_denied(self):
        self.assertEqual(self.client.get('/public/jobs/other-build').status_code, 404)
        self.assertEqual(self.client.post('/public/jobs/shared-build').status_code, 405)
        self.assertEqual(self.client.post('/api/spaces/shared-build/cancel').status_code, 404)

    def test_only_allowlisted_preview_images_can_be_read(self):
        self.assertEqual(self.client.get('/public/jobs/shared-build/preview/config.yml').status_code, 404)
        preview = self.root / 'work/shared-build/preview'
        preview.mkdir(parents=True)
        (preview / 'frames.jpg').write_bytes(b'preview')
        result = self.client.get('/public/jobs/shared-build/preview/frames.jpg')
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.content, b'preview')


if __name__ == '__main__':
    unittest.main()
