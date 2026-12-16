import argparse
import json
import sys
import subprocess
from pathlib import Path

from .core import DEFAULT_CONFIG, REPO, doctor, verify_bundle, verify_demo


def main():
    parser = argparse.ArgumentParser(description='F3-VA + SECA reproducible submission interface')
    commands = parser.add_subparsers(dest='command', required=True)
    ui = commands.add_parser('serve', help='Launch sample browser and inference UI (no UI dependencies)')
    ui.add_argument('--host', default='127.0.0.1')
    ui.add_argument('--port', type=int, default=7860)
    ui.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    ui.add_argument('--output', type=Path, default=REPO / 'runs/submission')
    check = commands.add_parser('doctor', help='Check demo/config/asset checksums')
    check.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    check.add_argument('--probe', action='store_true', help='Also import torch/torchaudio and check CUDA in both model environments')
    commands.add_parser('verify-demo', help='Check the bundled four-condition WAVs')
    bundle = commands.add_parser('verify-assets', help='Check all runtime asset checksums')
    bundle.add_argument('directory', type=Path)
    infer = commands.add_parser('infer', help='Run actual GPU preprocessing; does not use cached examples')
    infer.add_argument('--audio', type=Path, required=True)
    infer.add_argument('--text', default='')
    infer.add_argument('--mode', choices=('f3va','seca','f3va_seca','all'), default='all')
    infer.add_argument('--output', type=Path, required=True)
    infer.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    try:
        if args.command == 'serve':
            from .server import serve
            serve(args.host, args.port, args.config, args.output)
        elif args.command == 'doctor':
            result = doctor(args.config, probe=args.probe)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0 if result['inference_ready'] else 2
        elif args.command == 'verify-demo':
            print(json.dumps(verify_demo(), indent=2))
        elif args.command == 'verify-assets':
            result = verify_bundle(args.directory)
            print(f'Verified {len(result["files"])} runtime assets')
        else:
            from .pipeline import run_pipeline
            result = run_pipeline(args.audio, args.text, args.mode, args.output, args.config,
                                  notify=lambda stage: print(stage, flush=True))
            print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (ValueError, OSError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
        print(f'Error: {error}', file=sys.stderr)
        if args.command == 'infer':
            print(f'Inspect stage log: {args.output / "pipeline.log"}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
