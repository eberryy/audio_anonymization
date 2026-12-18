"""Local web UI using Python's standard library; GPU imports live in workers."""
import base64
import binascii
import io
import json
import mimetypes
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from .core import REPO, demo_catalog, load_config, read_json, resolve_under, wav_info, write_json
from .pipeline import run_pipeline
from . import downstream


class ReviewServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, config_path, output):
        super().__init__(address, Handler)
        self.config_path, self.output = config_path, Path(output).resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.jobs, self.lock = {}, threading.Lock()

    def start_job(self, payload):
        if not self.lock.acquire(blocking=False):
            raise ValueError('An inference job is already running; wait for it to finish')
        try:
            mode = payload.get('mode')
            if mode not in ('f3va', 'seca', 'f3va_seca', 'all', 'asr', 'tts'):
                raise ValueError('Unknown mode')
            text = payload.get('text', '')
            if not isinstance(text, str) or len(text) > 3000:
                raise ValueError('Transcript must be text, up to 3000 characters')
            request = None
            if mode in ('asr', 'tts'):
                if not isinstance(payload.get('cpu_only', False), bool):
                    raise ValueError('cpu_only must be boolean')
                request = downstream.inputs(mode, text, payload.get('target', ''),
                                            payload.get('duration_scale', 1.0))
            elif mode != 'f3va' and not text.strip():
                raise ValueError('SECA requires the matching English transcript')
            audio = base64.b64decode(payload['audio'], validate=True)
            if not 44 <= len(audio) <= 12 * 1024 * 1024:
                raise ValueError('Upload a WAV smaller than 12 MiB')
            wav_info(io.BytesIO(audio), allow_stereo=True)
            uid = uuid.uuid4().hex
            job = self.output / uid
            job.mkdir()
            (job / 'input.wav').write_bytes(audio)
            self.jobs[uid] = {'id': uid, 'status': 'running', 'stage': 'queued', 'started': time.time()}
        except Exception:
            self.lock.release()
            raise

        def worker():
            def notify(stage):
                self.jobs[uid]['stage'] = stage
            try:
                if request:
                    result = downstream.run_job(job, self.config_path, request, notify,
                                                cpu_only=payload.get('cpu_only', False))
                else:
                    result = run_pipeline(job / 'input.wav', text, mode, job,
                                          self.config_path, notify=notify)
                self.jobs[uid].update(status='completed', result=result)
            except Exception as error:
                self.jobs[uid].update(status='failed', error=str(error),
                                      detail='Review pipeline.log in this job directory; no fallback sample was substituted.')
            finally:
                try:
                    write_json(job / 'status.json', self.jobs[uid])
                finally:
                    self.lock.release()
        threading.Thread(target=worker, daemon=True).start()
        return uid


class Handler(BaseHTTPRequestHandler):
    def json_response(self, value, status=200):
        body = json.dumps(value, ensure_ascii=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        try:
            path = unquote(urlparse(self.path).path)
            if path == '/api/catalog':
                return self.json_response(demo_catalog())
            if path == '/api/results':
                return self.json_response(read_json(REPO / 'results/published.json'))
            if path == '/api/status':
                # CPU-only readiness; full model imports remain isolated.
                config = Path(self.server.config_path)
                try:
                    cfg = load_config(config)
                    root = Path(cfg['asset_root']).parent / 'downstream'
                    manifest = read_json(root / 'manifest.json')
                    ready = all(resolve_under(root, n).stat().st_size == f['bytes']
                                for n, f in manifest['files'].items()) and len(manifest['models']) == 8
                    device = cfg['device']
                except (KeyError, OSError, TypeError, ValueError):
                    device, ready = None, False
                return self.json_response({'browse_ready': True, 'config_present': config.is_file(),
                                           'downstream_present': ready, 'device': device})
            if path.startswith('/api/jobs/'):
                uid = path.removeprefix('/api/jobs/')
                if uid not in self.server.jobs:
                    return self.json_response({'error': 'Job not found'}, 404)
                return self.json_response(self.server.jobs[uid])
            if path in ('/', '/index.html'):
                file = REPO / 'submission_app/web/index.html'
            elif path.startswith('/static/'):
                file = resolve_under(REPO / 'submission_app/web', path.removeprefix('/static/'))
            elif path.startswith('/examples/'):
                file = resolve_under(REPO / 'examples', path.removeprefix('/examples/'))
                if file.suffix.lower() not in ('.wav', '.json', '.txt'):
                    raise ValueError('Unsupported sample resource')
            elif path.startswith('/jobs/'):
                pieces = path.removeprefix('/jobs/').split('/')
                if len(pieces) != 2 or pieces[0] not in self.server.jobs or pieces[1] not in (
                        'original.wav','f3va.wav','seca.wav','f3va_seca.wav','result.json','result.zip','pipeline.log'):
                    raise ValueError('Unknown job resource')
                file = resolve_under(self.server.output, '/'.join(pieces))
            else:
                return self.json_response({'error': 'Not found'}, 404)
            if not file.is_file():
                return self.json_response({'error': 'File not found'}, 404)
            body = file.read_bytes()
            self.send_response(200)
            mime = 'audio/wav' if file.suffix == '.wav' else mimetypes.guess_type(file.name)[0] or 'application/octet-stream'
            self.send_header('Content-Type', mime + ('; charset=utf-8' if mime.startswith('text/') else ''))
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)
        except ConnectionError:
            # Browsers cancel in-flight audio requests when switching inputs.
            return
        except (ValueError, OSError) as error:
            self.json_response({'error': str(error)}, 400)

    def do_POST(self):
        try:
            origin = self.headers.get('Origin')
            if origin and urlparse(origin).netloc != self.headers.get('Host'):
                raise ValueError('Use this page on the same host as the inference service')
            if urlparse(self.path).path != '/api/infer':
                return self.json_response({'error': 'Not found'}, 404)
            if self.headers.get('Content-Type', '').split(';')[0] != 'application/json':
                raise ValueError('Expected JSON request')
            length = int(self.headers.get('Content-Length', 0))
            if not 0 < length <= 17 * 1024 * 1024:
                raise ValueError('Request exceeds 17 MiB')
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError('Expected an object')
            uid = self.server.start_job(payload)
            self.json_response({'id': uid}, 202)
        except (ValueError, OSError, KeyError, TypeError, binascii.Error) as error:
            self.log_error('Inference request rejected: %s', error)
            self.json_response({'error': str(error)}, 400)


def serve(host, port, config_path, output):
    server = ReviewServer((host, port), config_path, output)
    print(f'Audio anonymization review UI: http://{host}:{server.server_port}', flush=True)
    print('Bundled examples and reported results use no GPU. Live inference requires configured assets.', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
