"""Compare the original and updated training sets using the frozen 256-pixel validation data."""

import argparse
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image

from train_256_ab import SmallUNet, evaluate, save_scores, step, training_sample, write_rows


ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / 'splits_v2'
SEED = 42
BATCH_SIZE = 8
LEARNING_RATE = 1e-4
START_MAE = 19.156162534136072
START_SHA256 = 'bd3d814a665a9cc7b24dc7e864525d3883e3a54d8d4cd172e3563cac6620833a'
POOL_NAMES = ('original_290', 'updated_389')


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def pack(original_bundle, checkpoint_bundle, output):
    rows = read_csv(SPLITS / 'manifest.csv')
    current = [row for row in rows if row['split'] == 'train']
    if len(current) != 389 or [r['file'] for r in current] != (SPLITS / 'train.txt').read_text().splitlines():
        raise ValueError('The comparison requires the current 389 photographs and a matching training list.')
    fixed = [r for r in read_csv(SPLITS / 'fixed_masks.csv') if r['split'] == 'val']
    held_out = {r['sha1'] for r in rows if r['split'] in ('val', 'test')}
    with zipfile.ZipFile(checkpoint_bundle) as archive:
        checkpoint = archive.read('best.pt')
    if hashlib.sha256(checkpoint).hexdigest() != START_SHA256:
        raise ValueError('The result archive does not contain the original epoch-93 checkpoint.')
    with original_bundle.open('rb') as handle:
        original_sha = hashlib.file_digest(handle, 'sha256').hexdigest()

    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f'Choose an unused output path: {output}')
    with TemporaryDirectory(prefix='.training-data-', dir=output.parent) as staging:
        temporary = Path(staging) / 'inputs.zip'
        with zipfile.ZipFile(original_bundle) as old, zipfile.ZipFile(temporary, 'x') as new:
            meta = json.loads(old.read('metadata.json'))
            validation = meta['validation']
            original = [row for row in meta['images'] if row['split'] == 'train']
            val_images = [row for row in meta['images'] if row['split'] == 'val']
            if (len(original), len(val_images), len(fixed)) != (290, 61, 610):
                raise ValueError('Unexpected original training or validation count.')
            if fixed != [{k: row[k] for k in fixed[0]} for row in validation]:
                raise ValueError('The original archive and frozen validation masks disagree.')
            if (SPLITS / 'val.txt').read_text().splitlines() != [row['file'] for row in val_images]:
                raise ValueError('The original validation photographs and the validation list disagree.')
            written = set()
            held_out.update(row['sha1'] for row in val_images)
            for row in meta['images']:
                key = row['sha1']
                new.writestr(f'{key}.png', old.read(f'{key}.png'))
                written.add(key)

            updated = []
            updated_keys = set()
            for row in current:
                source = SPLITS / 'photos' / 'train' / row['city'] / Path(row['file']).name
                raw = source.read_bytes()
                key = hashlib.sha1(raw).hexdigest()
                if key in updated_keys or key in held_out:
                    raise ValueError(f'Duplicate or held-out image in current training data: {source}')
                updated_keys.add(key)
                with Image.open(io.BytesIO(raw)) as photo:
                    rgb = photo.convert('RGB')
                    scale = 256 / min(rgb.size)
                    if key not in written:
                        resized = rgb.resize(tuple(round(n * scale) for n in rgb.size), Image.Resampling.BICUBIC)
                        buffer = io.BytesIO()
                        resized.save(buffer, format='PNG')
                        new.writestr(f'{key}.png', buffer.getvalue())
                        written.add(key)
                updated.append({**{k: row[k] for k in ('file', 'city', 'split')}, 'sha1': key,
                                'manifest_sha1': row['sha1'], 'width': rgb.width, 'height': rgb.height})

            new.writestr('epoch93.pt', checkpoint)
            new.writestr('metadata.json', json.dumps({
                'pools': dict(zip(POOL_NAMES, (original, updated))), 'val_images': val_images,
                'validation': validation, 'checkpoint_sha256': START_SHA256,
                'original_archive_sha256': original_sha,
            }, ensure_ascii=False))
        output.hardlink_to(temporary)
    refreshed = sum(row['sha1'] != row['manifest_sha1'] for row in updated)
    print(f'Packed 290 original and 389 updated training photos, 61 frozen validation photos; '
          f'{refreshed} updated training fingerprints recorded in the experiment bundle.', flush=True)


def load_bundle(bundle):
    with zipfile.ZipFile(bundle) as archive:
        meta = json.loads(archive.read('metadata.json'))
        pools, val = meta['pools'], meta['val_images']
        cases = meta['validation']
        key_set = {row['sha1'] for row in val}
        if len(key_set) != 61 or len(cases) != 610 or key_set != {r['sha1'] for r in cases}:
            raise ValueError('Invalid frozen validation data.')
        if [len(pools[name]) for name in POOL_NAMES] != [290, 389]:
            raise ValueError('The comparison requires 290 original and 389 updated training photos.')
        keys = key_set | {r['sha1'] for name in POOL_NAMES for r in pools[name]}
        images = {}
        for key in keys:
            with Image.open(io.BytesIO(archive.read(f'{key}.png'))) as image:
                if min(image.size) != 256 or (key in key_set and image.size != (256, 256)):
                    raise ValueError(f'Invalid image dimensions for {key}')
                images[key] = np.array(image.convert('RGB'))
        weight = archive.read('epoch93.pt')
    if hashlib.sha256(weight).hexdigest() != START_SHA256:
        raise ValueError('The experiment input contains the wrong checkpoint.')
    return pools, cases, images, weight


def index_batches(size, steps, rng):
    pending = []
    for _ in range(steps):
        if len(pending) < BATCH_SIZE:
            pending.extend(rng.permutation(size).tolist())
        yield pending[:BATCH_SIZE]
        del pending[:BATCH_SIZE]


def score_row(name, steps, evaluation):
    small, large = [row['unet_mae'] for row in evaluation[2]]
    return dict(arm=name, optimizer_steps=steps, mae_32=small, mae_64=large, macro_mae=(small+large)/2)


def run(bundle, output, steps, device_name, threads):
    device = torch.device(device_name)
    if device.type == 'cpu':
        torch.set_num_threads(threads)
    torch.manual_seed(SEED)
    pools, cases, images, weight = load_bundle(bundle)
    initial = torch.load(io.BytesIO(weight), map_location='cpu', weights_only=True)
    if initial['epoch'] != 93:
        raise ValueError('Unexpected starting epoch.')
    model = SmallUNet().to(device, memory_format=torch.channels_last)
    model.load_state_dict(initial['state_dict'])
    start_eval = evaluate(model, cases, images, device)
    start = score_row('epoch93_before_training', 0, start_eval)
    if abs(start['macro_mae'] - START_MAE) > 0.02:
        raise ValueError(f'Could not reproduce the historical validation MAE: {start}')
    output.mkdir(parents=True, exist_ok=False)
    history = [start]
    write_rows(output / 'comparison.csv', history)
    print(f'Common checkpoint MAE {start["macro_mae"]:.4f} on {len(cases)} frozen validation holes.', flush=True)

    for name in POOL_NAMES:
        model.load_state_dict(initial['state_dict'])
        model.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
        order_rng = np.random.default_rng(SEED + 1)
        sample_rng = np.random.default_rng(SEED)
        pool = pools[name]
        losses = []
        for n, indices in enumerate(index_batches(len(pool), steps, order_rng), 1):
            samples = [training_sample(pool[i], images, sample_rng) for i in indices]
            losses.append(step(model, optimizer, samples, device)['train_mae'])
            if n % 48 == 0 or n == steps:
                print(f'{name}: {n}/{steps} steps; recent training MAE {mean(losses[-48:]):.3f}', flush=True)
        evaluation = evaluate(model, cases, images, device)
        arm_dir = output / name
        arm_dir.mkdir()
        save_scores(arm_dir, evaluation)
        state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        torch.save(dict(optimizer_steps=steps, start_epoch=93, seed=SEED, state_dict=state), arm_dir / 'final.pt')
        history.append(score_row(name, steps, evaluation))
        write_rows(output / 'comparison.csv', history)
        print(f'{name}: validation MAE {history[-1]["macro_mae"]:.4f}', flush=True)

    with bundle.open('rb') as handle:
        bundle_sha = hashlib.file_digest(handle, 'sha256').hexdigest()
    info = dict(device=str(device), torch=str(torch.__version__), source_checkpoint_sha256=START_SHA256,
                input_sha256=bundle_sha, steps_per_arm=steps, batch_size=BATCH_SIZE,
                training_draws_per_arm=steps*BATCH_SIZE, seed=SEED, learning_rate=LEARNING_RATE,
                optimizer='fresh Adam in each arm', validation_photos=61, validation_holes=len(cases),
                selection='fixed final optimizer step', scores=history)
    (output / 'run.json').write_text(json.dumps(info, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    pack_args = commands.add_parser('pack')
    pack_args.add_argument('original_bundle', type=Path)
    pack_args.add_argument('checkpoint_bundle', type=Path)
    pack_args.add_argument('output', type=Path)
    run_args = commands.add_parser('run')
    run_args.add_argument('bundle', type=Path)
    run_args.add_argument('output', type=Path)
    run_args.add_argument('--steps', type=int, default=192)
    run_args.add_argument('--device', default='cpu')
    run_args.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    if args.command == 'pack':
        pack(args.original_bundle, args.checkpoint_bundle, args.output)
    else:
        if args.steps < 1 or args.threads < 1:
            parser.error('steps and threads must be positive')
        run(args.bundle, args.output, args.steps, args.device, args.threads)


if __name__ == '__main__':
    main()
