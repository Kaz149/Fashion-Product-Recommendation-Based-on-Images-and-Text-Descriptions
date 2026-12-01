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

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description='Chạy các script chuẩn bị dữ liệu, tạo vector và đánh giá.')
    ap.add_argument('--dataset-format', '-f', choices=['A', 'B', 'C'], default='C', help='Dataset format: A=folder-per-category, B=CSV+images, C=flat folder auto-predict (default: C)')
    ap.add_argument('--dataset-path', '-p', type=str, default='data/raw/images', help='Path to raw dataset (default: data/raw/images)')
    ap.add_argument('--batch-size-dummy', type=int, default=TRAINING.EPOCHS, help=f'Tùy chọn cũ, không được dùng trong quy trình hiện tại.')
    ap.add_argument('--batch-size', type=int, default=TRAINING.BATCH_SIZE, help=f'Batch size cho training và embedding (default: {TRAINING.BATCH_SIZE})')
    ap.add_argument('--lr', type=float, default=TRAINING.LEARNING_RATE, help=f'Tùy chọn cũ, không được dùng trong quy trình hiện tại.')
    ap.add_argument('--seed', type=int, default=42, help='Random seed (default: 42)')
    ap.add_argument('--force', action='store_true', help='Tính lại vector (03) và điểm đánh giá (06) dù đã có kết quả.')
    ap.add_argument('--dry-run', action='store_true', help='Chỉ in các lệnh sẽ chạy; không tạo hoặc ghi dữ liệu.')
    ap.add_argument('--skip-train', action='store_true', help='Tùy chọn tương thích; quy trình hiện tại không có bước huấn luyện.')
    ap.add_argument('--only-steps', type=str, default='', help='Chọn số script, cách nhau bằng dấu phẩy: 1,3,4,5,6,7.')
    return ap.parse_args()

def main() -> int:
    args = parse_args()
    reuse_flags = [] if args.force else ['--skip-existing']
    jobs = [
        (1, 'Chuẩn bị dữ liệu', ['scripts/01_prepare_dataset.py', '--dataset-format',
             args.dataset_format, '--dataset-path', args.dataset_path, '--seed', str(args.seed)]),
        (3, 'Tạo vector ảnh và văn bản', ['scripts/03_extract_all_embeddings.py', '--type',
             'all', *reuse_flags, '--batch-size', str(args.batch_size)]),
        (4, 'Ghi manifest', ['scripts/04_build_embedding_manifest.py']),
        (5, 'Tạo tập đối chiếu', ['scripts/05_build_ground_truth.py']),
        (6, 'Đánh giá truy xuất', ['scripts/06_evaluate_all.py', *reuse_flags,
             '--top-k-max', str(max(EVALUATION.K_LIST))]),
        (7, 'Phân tích lỗi', ['scripts/07_error_analysis.py']),
    ]
    if args.only_steps.strip():
        valid = {str(number) for number, _, _ in jobs}
        chosen = {token.strip() for token in args.only_steps.split(',')}
        if not chosen <= valid:
            print('Số script hợp lệ: ' + ', '.join(sorted(valid)), file=sys.stderr)
            return 2
        jobs = [job for job in jobs if str(job[0]) in chosen]
    if args.dry_run:
        print('Chỉ xem lệnh. Không chạy script hoặc ghi dữ liệu.')
        for number, _, command in jobs:
            print(f'{number:02d}: {subprocess.list2cmdline([sys.executable, *command])}')
        return 0
    PATHS.ensure_all()
    started = time.monotonic()
    for i, (number, label, command) in enumerate(jobs, 1):
        print(f'[{i}/{len(jobs)}] {label} ({command[0]})', flush=True)
        result = subprocess.run([sys.executable, *command], cwd=PROJECT_ROOT, check=False)
        if result.returncode:
            print(f'Script {number:02d} dừng với mã lỗi {result.returncode}.', file=sys.stderr)
            return 1
    print(f'Đã chạy xong {len(jobs)} bước trong {time.monotonic() - started:.1f} giây.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
