from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))
import _bootstrap_env
from config import PATHS, TRAINING, EVALUATION

RED = '\x1b[31m'
GREEN = '\x1b[32m'
YELLOW = '\x1b[33m'
BLUE = '\x1b[34m'
RESET = '\x1b[0m'

STEPS = [
    (1, 'Prepare Dataset', 'Chuẩn hóa dataset -> metadata.csv + ảnh resize 224x224'),
    (2, 'Extract All Embeddings', 'Trích xuất embedding (3 ảnh + 3 text) -> .npy'),
    (3, 'Build Embedding Manifest', 'Tạo SHA-256 fingerprint, version info -> embedding_manifest.json'),
    (4, 'Build Ground Truth', 'Rule-based GT + query ngắn EN/VI + chia val/test -> ground_truth.pkl'),
    (5, 'Tune Fusion Alpha', 'Quét alpha trên tập val -> alpha_sweep.csv + best_alpha.json'),
    (6, 'Evaluate All Methods', 'Đánh giá full/short/short_vi + test split -> metrics*.csv + biểu đồ PNG'),
    (7, 'Run Error Analysis', 'Phân tích 25 trường hợp lỗi -> 25 PNG + error_analysis.md'),
]
AVAILABLE_STEP_COUNT = len(STEPS)


def _parse_steps(value: str) -> set[int]:
    parts = [v.strip() for v in value.split(',')]
    valid = {str(step) for step, _, _ in STEPS}
    if any(part not in valid for part in parts):
        raise argparse.ArgumentTypeError(f'Dùng các số từ 1 đến {AVAILABLE_STEP_COUNT}, ví dụ: 1,2,3.')
    return {int(part) for part in parts}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description='Master Rebuild Pipeline: chạy các bước từ chuẩn bị dataset -> đánh giá -> phân tích lỗi')
    ap.add_argument('--dataset-format', '-f', choices=['A', 'B', 'C'], default='C', help='Dataset format: A=folder-per-category, B=CSV+images, C=flat folder auto-predict (default: C)')
    ap.add_argument('--dataset-path', '-p', type=str, default='data/raw/images', help='Path to raw dataset (default: data/raw/images)')
    ap.add_argument('--batch-size', type=int, default=TRAINING.BATCH_SIZE, help=f'Batch size cho embedding extraction (default: {TRAINING.BATCH_SIZE})')
    ap.add_argument('--seed', type=int, default=42, help='Random seed (default: 42)')
    ap.add_argument('--garment-mode', '-g', choices=['auto', 'filename', 'clip', 'off'], default='auto', help='How to tag garment_type in step 1: auto=filename then CLIP zero-shot (default), filename=keywords only, clip=CLIP only, off=skip')
    ap.add_argument('--only-steps', type=_parse_steps, default=None, help=f'Chỉ chạy các bước được chỉ định, ví dụ: --only-steps 1,2,3. Mặc định chạy 1–6. Bước 7 (phân tích lỗi) chỉ chạy khi chọn rõ.')
    ap.add_argument('--force', action='store_true', help='Tính lại embedding và kết quả đánh giá ở những bước được chọn.')
    ap.add_argument('--dry-run', action='store_true', help='Chỉ in lệnh, không chạy các bước hoặc tạo dữ liệu.')
    return ap.parse_args()


def _st_print(color: str, msg: str) -> None:
    print(f'{color}{msg}{RESET}')


def run_step(step_num: int, step_name: str, description: str, cmds: list[list[str]]) -> bool:
    print()
    _st_print(BLUE, '=' * 72)
    _st_print(BLUE, f'[STEP {step_num}/{AVAILABLE_STEP_COUNT}] {step_name}')
    _st_print(BLUE, f'         {description}')
    for cmd in cmds:
        _st_print(BLUE, f"         CMD: {' '.join(cmd)}")
    _st_print(BLUE, '=' * 72)
    t0 = time.time()
    for cmd in cmds:
        result = subprocess.run(cmd, cwd=str(PROJECT_ROOT), capture_output=False, text=True, check=False)
        if result.returncode != 0:
            _st_print(RED, f'[ERROR Step {step_num}] FAILED with code {result.returncode}. Abort pipeline.')
            _st_print(RED, f'         Elapsed: {time.time() - t0:.1f}s')
            return False
    _st_print(GREEN, f'[OK Step {step_num}] COMPLETED in {time.time() - t0:.1f}s.')
    return True


def _commands(args: argparse.Namespace) -> dict[int, list[list[str]]]:
    top_k_max = max(EVALUATION.K_LIST)
    evaluate = 'scripts/05_evaluate_all.py'
    skip = [] if args.force else ['--skip-existing']
    common = [*skip, '--top-k-max', str(top_k_max)]
    return {
        1: [[sys.executable, 'scripts/01_prepare_dataset.py', '--dataset-format', args.dataset_format, '--dataset-path', args.dataset_path, '--seed', str(args.seed), '--garment-mode', args.garment_mode]],
        2: [[sys.executable, 'scripts/02_extract_all_embeddings.py', '--type', 'all', *skip, '--batch-size', str(args.batch_size)]],
        3: [[sys.executable, 'scripts/03_build_embedding_manifest.py']],
        4: [[sys.executable, 'scripts/04_build_ground_truth.py']],
        5: [[sys.executable, 'scripts/07_tune_alpha.py', '--query-type', 'full']],
        6: [
            [sys.executable, evaluate, *common],
            [sys.executable, evaluate, *common, '--query-type', 'short', '--suffix', '_short'],
            [sys.executable, evaluate, *common, '--query-type', 'short_vi', '--suffix', '_short_vi'],
            [sys.executable, evaluate, *common, '--query-type', 'full', '--split', 'test', '--suffix', '_test'],
        ],
        7: [[sys.executable, 'scripts/06_error_analysis.py']],
    }


def main() -> int:
    args = parse_args()
    only_steps = args.only_steps if args.only_steps is not None else {1, 2, 3, 4, 5, 6}
    commands = _commands(args)
    if args.dry_run:
        print('Chỉ xem lệnh. Không chạy script hoặc ghi dữ liệu.')
        for number, _, _ in STEPS:
            if only_steps is None or number in only_steps:
                for cmd in commands[number]:
                    print(f'{number:02}: {subprocess.list2cmdline(cmd)}')
        return 0
    PATHS.ensure_all()

    print()
    print('=' * 72)
    print('  🔥 MASTER REBUILD PIPELINE 🔥')
    print('=' * 72)
    print(f'   Dataset format   : {args.dataset_format}')
    print(f'   Dataset path     : {args.dataset_path}')
    print(f'   Batch size       : {args.batch_size}')
    print(f'   Seed             : {args.seed}')
    if only_steps:
        print(f'   Only steps       : {sorted(only_steps)}')
    print('=' * 72)
    print()

    steps_run_count = 0
    t_start = time.time()
    for step_num, step_name, description in STEPS:
        if only_steps and step_num not in only_steps:
            continue
        if not run_step(step_num, step_name, description, commands[step_num]):
            return 1
        steps_run_count += 1

    print()
    print('=' * 72)
    print('  🏁 REBUILD COMPLETE. You can now run: streamlit run app.py')
    print('=' * 72)
    print(f'   Total steps run : {steps_run_count}/{AVAILABLE_STEP_COUNT}')
    print(f'   Total elapsed   : {time.time() - t_start:.1f} seconds')
    print('=' * 72)
    return 0


if __name__ == '__main__':
    sys.exit(main())
