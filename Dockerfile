# Build and push from the infra/direct_upstream context directory:
#   DOCKER_BUILDKIT=1 BUILDX_NO_DEFAULT_ATTESTATIONS=1 docker buildx build \
#     --platform linux/amd64 --provenance=false --sbom=false \
#     --output type=image,name=ghcr.io/zealous2020/minimax-h3-denomix-runtime:cu130-slim-zstd-v2,push=true,compression=zstd,compression-level=11,force-compression=true,oci-mediatypes=true \
#     -f denomix/Dockerfile .
FROM docker.io/pytorch/pytorch@sha256:60f22fb80755fd0b470fb47928dbd55816aa9f847edd95cf43c93253507a9ddf

LABEL org.opencontainers.image.source="https://github.com/zealous2020/minimax-h3-denomix-runtime"
LABEL org.opencontainers.image.description="Prebaked open-source ComfyUI + PyTorch cu130 runtime archive for MiniMax H3 DenoMix"
LABEL org.opencontainers.image.licenses="MIT"

RUN --mount=type=bind,source=.,target=/mnt/buildctx,readonly <<'DOCKER_PREBAKE_SH'
set -eux

export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y --no-install-recommends \
    libxcb1 \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libice6 \
    libxext6 \
    libxrender1 \
    libfontconfig1 \
    ffmpeg \
    build-essential
apt-get clean
rm -rf /var/lib/apt/lists/*

python3 -B - <<'PY'
import ctypes
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

CTX = Path('/mnt/buildctx')
TARGET_ROOT = Path('/workspace/h3-experiment')
STAGE_DIR = Path('/tmp/denomix-prebake-stage')
PREBAKE_DIR = Path('/opt/minimax-denomix-prebake')

SYSTEM_LIBRARIES = (
    ('libxcb.so.1', 'libxcb1'),
    ('libGL.so.1', 'libgl1'),
    ('libglib-2.0.so.0', 'libglib2.0-0'),
    ('libSM.so.6', 'libsm6'),
    ('libICE.so.6', 'libice6'),
    ('libXext.so.6', 'libxext6'),
    ('libXrender.so.1', 'libxrender1'),
    ('libfontconfig.so.1', 'libfontconfig1'),
)

HOOK_SOURCE_PINS = {
    'nodes.py': '1af4a41e1d844550a836cf1d1b00fad85d3d0aefaf435743431a8f1598643e22',
    'server.py': '2118a18b95583869491fbf1ae33b3a279d92d64af23a244ec254ee5f2150957c',
    'execution.py': 'c9ef8ea11b8cb7aa80d05f670ca457211869d27623991b66d0014fb9b33fb246',
    'comfy/sd.py': 'ffbd956e375ad62ad00a21418f2974bcb111513929f5b70569a31ab58ad7d470',
    'comfy/model_patcher.py': '7855cc60d3e2860315e9967e869c3aaa5d7d715be994b2834e52145678b7101f',
    'comfy/sampler_helpers.py': '53c82235bfea0c4edf3cd5219f080c44c45ac1c9a6c3171f2aae151e18b56b91',
    'comfy_extras/nodes_custom_sampler.py': 'b0ba1521c72475e06fed15db004274ed7c8bb2bf73f1d58849faf6f9f9d264fe',
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def download_verified(url: str, dest: Path, expected_bytes: int, expected_sha256: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_err = None
    for attempt in range(1, 5):
        tmp = dest.with_name(f'{dest.name}.part.{attempt}')
        if tmp.exists():
            tmp.unlink()
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'minimax-denomix-prebake/1.0'})
            with urllib.request.urlopen(req, timeout=120) as resp, tmp.open('wb') as out:
                total = 0
                h = hashlib.sha256()
                while True:
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > expected_bytes:
                        raise ValueError(f'oversized download for {url}: {total} > {expected_bytes}')
                    out.write(chunk)
                    h.update(chunk)
            if total != expected_bytes:
                raise ValueError(f'size mismatch for {url}: {total} != {expected_bytes}')
            digest = h.hexdigest()
            if digest != expected_sha256:
                raise ValueError(f'sha256 mismatch for {url}: {digest} != {expected_sha256}')
            tmp.replace(dest)
            return
        except (OSError, urllib.error.URLError, ValueError) as err:
            last_err = err
            if tmp.exists():
                tmp.unlink()
            if attempt == 4:
                raise
            time.sleep(2 * attempt)
    raise RuntimeError(f'unreachable download failure: {last_err}')


def project_wheels(manifest: dict) -> dict:
    wheels = {}
    for name, pin in manifest['wheels'].items():
        if type(pin) is str:
            wheels[name] = pin
        elif type(pin) is dict and type(pin.get('url')) is str and type(pin.get('sha256')) is str:
            wheels[name] = pin['url'] + '#sha256=' + pin['sha256']
        else:
            raise ValueError(f'invalid wheel pin: {name}')
    return wheels


def verify_system_prereqs() -> str:
    if sys.version_info[:2] != (3, 11) or not sys.platform.startswith('linux'):
        raise RuntimeError(f'expected Linux Python 3.11, got {sys.platform} {sys.version}')
    print(f'[prebake] python3={sys.executable} version={sys.version.split()[0]}', flush=True)
    for soname, pkg in SYSTEM_LIBRARIES:
        ctypes.CDLL(soname)
    for tool in ('ffmpeg', 'ffprobe'):
        if not shutil.which(tool):
            raise RuntimeError(f'missing required tool: {tool}')
    found_cc = shutil.which('gcc') or shutil.which('clang')
    if not found_cc:
        raise RuntimeError('missing C compiler')
    cc = str(Path(found_cc).resolve(strict=True))
    with tempfile.TemporaryDirectory(prefix='cc-probe-') as d:
        src = Path(d) / 'probe.c'
        exe = Path(d) / 'probe'
        src.write_text('int main(void) { return 0; }\n', encoding='utf-8')
        subprocess.run([cc, str(src), '-o', str(exe)], check=True)
        subprocess.run([str(exe)], check=True)
    return cc


def extract_comfy_source(archive: Path, root: Path, revision: str, critical: dict) -> None:
    prefix = 'ComfyUI-' + revision
    with zipfile.ZipFile(archive) as zf:
        seen = set()
        for entry in zf.infolist():
            name = entry.filename
            parts = name.split('/')
            mode = entry.external_attr >> 16
            if (
                not name
                or name.startswith('/')
                or '\\' in name
                or parts[0] != prefix
                or any(p in ('.', '..') for p in parts)
                or name in seen
                or stat.S_ISLNK(mode)
                or (mode and stat.S_IFMT(mode) not in (0, stat.S_IFREG, stat.S_IFDIR))
            ):
                raise ValueError(f'unsafe ComfyUI zip entry: {name}')
            seen.add(name)
        for entry in zf.infolist():
            zf.extract(entry, root)
    extracted = root / prefix
    extracted.rename(root / 'ComfyUI')
    verify_comfy_pins(root / 'ComfyUI', critical)


def verify_comfy_pins(comfy_dir: Path, critical: dict) -> None:
    for rel, expected in {**critical, **HOOK_SOURCE_PINS}.items():
        p = comfy_dir / rel
        if not p.is_file() or p.is_symlink() or not p.resolve(strict=True).is_relative_to(comfy_dir.resolve(strict=True)):
            raise ValueError(f'missing or unsafe critical file: {rel}')
        actual = sha256_file(p)
        if actual != expected:
            raise ValueError(f'critical sha256 mismatch for {rel}: {actual} != {expected}')


def build_wheelhouse(wheelhouse: Path, dm_artifacts: list, pins: dict) -> None:
    wheelhouse.mkdir(parents=True, exist_ok=True)
    by_sha = {}
    for row in dm_artifacts:
        if row.get('kind') == 'wheel' and row.get('destination', '').startswith('wheelhouse/'):
            by_sha[row['sha256']] = {
                'filename': row['destination'].split('/', 1)[1],
                'url': row['url'],
                'sha256': row['sha256'],
                'bytes': row['bytes'],
                'transport': 'catalog_download',
            }
    for item in pins['extension_artifacts']:
        by_sha[item['sha256']] = {
            'filename': item['filename'],
            'url': item['url'],
            'sha256': item['sha256'],
            'bytes': item['bytes'],
            'transport': item['transport'],
        }
    fetched = set()
    for node_name, reqs in pins['requirements_by_node'].items():
        for line in reqs:
            _, sha = line.split(' --hash=sha256:')
            if sha in fetched:
                continue
            if sha not in by_sha:
                raise ValueError(f'missing wheel catalog entry for {node_name}: {line}')
            spec = by_sha[sha]
            dest = wheelhouse / spec['filename']
            if spec['transport'] == 'session_upload_payload':
                src = CTX / 'denomix/assets' / spec['filename']
                shutil.copyfile(src, dest)
                if dest.stat().st_size != spec['bytes'] or sha256_file(dest) != spec['sha256']:
                    raise ValueError(f'local wheel integrity mismatch: {spec["filename"]}')
            else:
                download_verified(spec['url'], dest, spec['bytes'], spec['sha256'])
            fetched.add(sha)
    print(f'[prebake] populated wheelhouse with {len(fetched)} hash-verified wheels', flush=True)


def install_custom_nodes(comfy_dir: Path, venv_py: Path, wheelhouse: Path, manifest: dict, pins: dict, env: dict) -> None:
    custom_root = comfy_dir / 'custom_nodes'
    if custom_root.is_symlink() or not custom_root.is_dir():
        raise ValueError('ComfyUI/custom_nodes missing or unsafe')
    for row in manifest['custom_nodes']:
        name = row['name']
        repo = row['repository']
        rev = row['source_revision']
        url = f'{repo}/archive/{rev}.zip'
        archive = STAGE_DIR / f'denomix-{rev}.zip'
        print(f'[prebake] downloading custom node {name} @ {rev[:12]}', flush=True)
        download_verified(url, archive, row['archive_bytes'], row['archive_sha256'])
        dest = custom_root / name
        if dest.exists() or dest.is_symlink():
            raise ValueError(f'custom node destination already exists: {dest}')
        with zipfile.ZipFile(archive) as zf:
            entries = zf.infolist()
            if len(entries) > 10000 or sum(i.file_size for i in entries) > 1024**3:
                raise ValueError(f'oversized custom node archive: {name}')
            seen = set()
            prefix = None
            for item in entries:
                ename = item.filename
                parts = ename.rstrip('/').split('/')
                mode = item.external_attr >> 16
                if (
                    not ename
                    or ename.startswith('/')
                    or '\\' in ename
                    or any(p in ('', '.', '..') for p in parts)
                    or stat.S_ISLNK(mode)
                    or (mode and stat.S_IFMT(mode) not in (0, stat.S_IFREG, stat.S_IFDIR))
                    or ename in seen
                ):
                    raise ValueError(f'unsafe entry in {name}: {ename}')
                seen.add(ename)
                prefix = prefix or parts[0]
                if parts[0] != prefix:
                    raise ValueError(f'inconsistent prefix in {name}: {ename}')
            dest.mkdir(mode=0o700)
            sources = set()
            for item in entries:
                parts = item.filename.rstrip('/').split('/')[1:]
                if not parts:
                    continue
                rel = Path(*parts)
                out_path = dest / rel
                if item.is_dir():
                    out_path.mkdir(parents=True, exist_ok=True)
                    continue
                out_path.parent.mkdir(parents=True, exist_ok=True)
                raw = zf.read(item)
                with out_path.open('xb') as f:
                    f.write(raw)
                if sha256_file(out_path) != hashlib.sha256(raw).hexdigest():
                    raise ValueError(f'extracted hash mismatch: {out_path}')
                sources.add(rel)
            if any(p.relative_to(dest) not in sources for p in dest.rglob('*.py')):
                raise ValueError(f'unpinned .py in {name}')
        reqs = pins['requirements_by_node'].get(name)
        if reqs is None:
            raise ValueError(f'missing requirements_by_node for {name}')
        if reqs:
            lockfile = STAGE_DIR / f'denomix-{name}-requirements.lock.txt'
            lockfile.write_text(''.join(r + '\n' for r in reqs), encoding='utf-8')
            subprocess.run(
                [
                    str(venv_py), '-m', 'pip', 'install',
                    '--no-cache-dir', '--disable-pip-version-check', '--no-input',
                    '--no-index', '--require-hashes',
                    '--find-links', str(wheelhouse),
                    '-r', str(lockfile),
                ],
                check=True,
                env=env,
            )


NON_CUDA_SMOKE = r'''
import importlib.machinery
import importlib.metadata as m
import json
import sys
from pathlib import Path

import comfy_aimdo
import comfy_kitchen
import color_matcher
import cv2
import imageio_ffmpeg
import matplotlib
import numba
import tiktoken
import torch
import torchaudio
import torchvision
import triton
import websocket
import whisper

v = Path(sys.prefix).resolve(strict=True)
assert v == Path('/workspace/h3-experiment/venv'), f'unexpected sys.prefix: {v}'
for mod in (torch, triton, comfy_kitchen, comfy_aimdo, torchvision, torchaudio, whisper, tiktoken, numba, cv2):
    p = getattr(mod, '__file__', None)
    if p is None:
        spec = getattr(mod, '__spec__', None)
        paths = list(getattr(mod, '__path__', []))
        if (
            spec is None
            or not isinstance(spec.loader, importlib.machinery.NamespaceLoader)
            or spec.origin is not None
            or paths != list(spec.submodule_search_locations or [])
            or not paths
        ):
            raise RuntimeError(f'invalid namespace for {mod}')
    else:
        paths = [p]
    if any(not Path(x).resolve(strict=True).is_relative_to(v) for x in paths):
        raise RuntimeError(f'nonprivate module {mod}: {paths}')

info = {
    'torch': torch.__version__,
    'cuda': torch.version.cuda,
    'kitchen': m.version('comfy-kitchen'),
    'aimdo': m.version('comfy-aimdo'),
}
expected = {
    'torch': '2.13.0+cu130',
    'cuda': '13.0',
    'kitchen': '0.2.35',
    'aimdo': '0.5.5',
}
if info != expected:
    raise RuntimeError(f'smoke version mismatch: {info} != {expected}')
print(json.dumps(info))
'''


def verify_tree_invariants(comfy_dir: Path, venv_dir: Path) -> None:
    lib64 = venv_dir / 'lib64'
    if lib64.is_symlink():
        lib64.unlink()
    cfg = venv_dir / 'pyvenv.cfg'
    if cfg.is_symlink() or not cfg.is_file():
        raise RuntimeError('missing venv/pyvenv.cfg')
    settings = {}
    for line in cfg.read_text(encoding='utf-8').splitlines():
        k, sep, v = line.partition('=')
        if sep:
            settings[k.strip()] = v.strip()
    if settings.get('include-system-site-packages', '').lower() != 'false':
        raise RuntimeError(f'unexpected pyvenv.cfg settings: {settings}')
    home = Path(settings['home'])
    ver_match = re.fullmatch(r'(\d+\.\d+)\.\d+(?:[a-z0-9.+-]*)', settings.get('version', ''))
    if not home.is_absolute() or ver_match is None:
        raise RuntimeError(f'invalid pyvenv.cfg home/version: {settings}')
    stdlib = (home.resolve(strict=True).parent / 'lib' / ('python' + ver_match[1])).resolve(strict=True)
    if not stdlib.is_dir():
        raise RuntimeError(f'missing stdlib dir: {stdlib}')

    total_entries = 0
    code_suffixes = ('.py', '.pyw', '.pyc', '.pyo', '.pth', '.so', '.pyd', '.zip', '.egg', '.dll', '.dylib')

    for root_dir, label in ((comfy_dir, 'ComfyUI'), (venv_dir, 'venv')):
        for dirpath, dirnames, filenames in os.walk(root_dir, followlinks=False):
            dp = Path(dirpath)
            total_entries += 1 + len(dirnames) + len(filenames)
            for name in list(dirnames) + list(filenames):
                p = dp / name
                st = p.lstat()
                rel = p.relative_to(TARGET_ROOT).as_posix()
                if stat.S_ISLNK(st.st_mode):
                    if label == 'ComfyUI':
                        raise RuntimeError(f'forbidden symlink in ComfyUI: {rel}')
                    if re.fullmatch(r'venv/bin/python[0-9.]*', rel) is None:
                        raise RuntimeError(f'unexpected symlink in venv: {rel} -> {os.readlink(p)}')
                    resolved = p.resolve(strict=True)
                    if not resolved.is_file():
                        raise RuntimeError(f'broken python symlink: {rel} -> {resolved}')
                elif stat.S_ISREG(st.st_mode):
                    if label == 'ComfyUI':
                        rel_comfy = p.relative_to(comfy_dir)
                        if rel_comfy.parts[0] in ('input', 'output', 'temp', 'models') and p.name.endswith(code_suffixes):
                            raise RuntimeError(f'forbidden code file in media dir: {rel}')
                    if label == 'venv' and p.suffix == '.pth':
                        for line in p.read_text(encoding='utf-8').splitlines():
                            if not line.strip() or line.startswith('#'):
                                continue
                            if line.startswith(('import ', 'import\t')):
                                if p.name != 'distutils-precedence.pth' or '_distutils_hack' not in line:
                                    raise RuntimeError(f'unexpected import .pth in venv: {rel}: {line}')
                            elif not (p.parent / line).resolve().is_relative_to(venv_dir.resolve()):
                                raise RuntimeError(f'external .pth entry in venv: {rel}: {line}')
                elif not stat.S_ISDIR(st.st_mode):
                    raise RuntimeError(f'unsupported special file: {rel}')
    if total_entries >= 140000:
        raise RuntimeError(f'tree entry count too close to proof limit: {total_entries}')
    print(f'[prebake] verified tree invariants across {total_entries} entries', flush=True)


def create_and_verify_tar(tar_path: Path) -> tuple[str, int]:
    PREBAKE_DIR.mkdir(parents=True, exist_ok=True)
    os.chmod(PREBAKE_DIR, 0o755)

    def add_path_recursive(tf: tarfile.TarFile, fs_path: Path, arcname: str) -> None:
        st = fs_path.lstat()
        ti = tarfile.TarInfo(arcname)
        ti.mtime = int(st.st_mtime)
        ti.uid = 0
        ti.gid = 0
        ti.uname = 'root'
        ti.gname = 'root'
        if stat.S_ISDIR(st.st_mode):
            ti.type = tarfile.DIRTYPE
            ti.mode = stat.S_IMODE(st.st_mode)
            ti.size = 0
            tf.addfile(ti)
            for child in sorted(os.listdir(fs_path)):
                add_path_recursive(tf, fs_path / child, f'{arcname}/{child}')
        elif stat.S_ISLNK(st.st_mode):
            ti.type = tarfile.SYMTYPE
            ti.linkname = os.readlink(fs_path)
            ti.mode = 0o777
            ti.size = 0
            tf.addfile(ti)
        elif stat.S_ISREG(st.st_mode):
            ti.type = tarfile.REGTYPE
            ti.mode = stat.S_IMODE(st.st_mode)
            ti.size = st.st_size
            with fs_path.open('rb') as f:
                tf.addfile(ti, f)
        else:
            raise RuntimeError(f'cannot archive special file: {fs_path}')

    with tarfile.open(tar_path, mode='w', format=tarfile.PAX_FORMAT) as tf:
        add_path_recursive(tf, TARGET_ROOT / 'ComfyUI', 'ComfyUI')
        add_path_recursive(tf, TARGET_ROOT / 'venv', 'venv')

    os.chmod(tar_path, 0o644)

    seen = set()
    symlinks = []
    with tarfile.open(tar_path, mode='r:') as tf:
        for member in tf:
            name = member.name
            parts = name.split('/')
            if (
                not name
                or name.startswith('/')
                or '\\' in name
                or any(p in ('', '.', '..') for p in parts)
                or parts[0] not in ('ComfyUI', 'venv')
                or name in seen
            ):
                raise RuntimeError(f'invalid tar member path: {name}')
            seen.add(name)
            if member.issym():
                if parts[0] != 'venv' or re.fullmatch(r'venv/bin/python[0-9.]*', name) is None:
                    raise RuntimeError(f'invalid tar symlink: {name} -> {member.linkname}')
                symlinks.append((name, member.linkname))
            elif not (member.isdir() or member.isfile()):
                raise RuntimeError(f'forbidden tar member type for {name}: {member.type}')

    digest = sha256_file(tar_path)
    size = tar_path.stat().st_size
    print(f'[prebake] runtime-tree.tar members={len(seen)} symlinks={symlinks} bytes={size} sha256={digest}', flush=True)
    return digest, size


def main() -> None:
    cc = verify_system_prereqs()
    runtime_manifest = json.loads((CTX / 'denomix/denomix-runtime-manifest.json').read_text(encoding='utf-8'))
    wheelhouse_pins = json.loads((CTX / 'denomix/denomix-wheelhouse-pins.json').read_text(encoding='utf-8'))
    core_critical = json.loads((CTX / 'denomix/denomix-core-critical.json').read_text(encoding='utf-8'))
    dm_catalog = json.loads((CTX / 'download-manifest.json').read_text(encoding='utf-8'))['artifacts']

    if TARGET_ROOT.exists():
        shutil.rmtree(TARGET_ROOT)
    if STAGE_DIR.exists():
        shutil.rmtree(STAGE_DIR)
    if PREBAKE_DIR.exists():
        shutil.rmtree(PREBAKE_DIR)

    TARGET_ROOT.mkdir(parents=True, mode=0o700)
    STAGE_DIR.mkdir(parents=True, mode=0o700)
    cache_dir = STAGE_DIR / 'cache'
    (cache_dir / 'triton').mkdir(parents=True, mode=0o700)

    env = dict(
        os.environ,
        CC=cc,
        XDG_CACHE_HOME=str(cache_dir),
        TRITON_CACHE_DIR=str(cache_dir / 'triton'),
        PIP_NO_CACHE_DIR='1',
        PIP_DISABLE_PIP_VERSION_CHECK='1',
    )

    src = runtime_manifest['source']
    comfy_zip = STAGE_DIR / 'comfy-source.zip'
    print(f'[prebake] downloading ComfyUI @ {src["revision"][:12]}', flush=True)
    download_verified(src['url'], comfy_zip, src['bytes'], src['sha256'])
    extract_comfy_source(comfy_zip, TARGET_ROOT, src['revision'], core_critical)
    comfy_zip.unlink()

    venv_dir = TARGET_ROOT / 'venv'
    print('[prebake] creating /workspace/h3-experiment/venv', flush=True)
    subprocess.run([sys.executable, '-m', 'venv', str(venv_dir)], check=True, env=env)
    venv_py = venv_dir / 'bin/python'

    wheels = project_wheels(runtime_manifest)
    constraints = STAGE_DIR / 'constraints.txt'
    constraints.write_text('torch==2.13.0+cu130\ncomfy-kitchen==0.2.35\ncomfy-aimdo==0.5.5\n', encoding='utf-8')

    pip_base = [
        str(venv_py), '-m', 'pip', 'install',
        '--no-cache-dir', '--disable-pip-version-check', '--no-input',
        '--retries', '5', '--timeout', '60',
    ]
    for step_args in (
        [
            '--index-url', 'https://download.pytorch.org/whl/cu130',
            '--extra-index-url', 'https://pypi.org/simple',
            wheels['torch'], wheels['torchvision'], wheels['torchaudio'],
        ],
        [wheels['kitchen'], wheels['aimdo']],
        ['-c', str(constraints), '-r', str(TARGET_ROOT / 'ComfyUI/requirements.txt'), 'websocket-client'],
    ):
        print(f'[prebake] pip install step: {step_args[:3]}...', flush=True)
        subprocess.run(pip_base + step_args, check=True, env=env)

    wheelhouse = STAGE_DIR / 'wheelhouse'
    build_wheelhouse(wheelhouse, dm_catalog, wheelhouse_pins)
    install_custom_nodes(TARGET_ROOT / 'ComfyUI', venv_py, wheelhouse, runtime_manifest, wheelhouse_pins, env)

    shutil.rmtree(STAGE_DIR)

    verify_tree_invariants(TARGET_ROOT / 'ComfyUI', venv_dir)
    verify_comfy_pins(TARGET_ROOT / 'ComfyUI', core_critical)
    for p in ('/tmp/smoke-home', '/tmp/smoke-cache', '/tmp/smoke-mpl'):
        Path(p).mkdir(parents=True, exist_ok=True)
    smoke_env = {
        'PATH': os.environ.get('PATH', ''),
        'LD_LIBRARY_PATH': os.environ.get('LD_LIBRARY_PATH', ''),
        'PYTHONNOUSERSITE': '1',
        'HOME': '/tmp/smoke-home',
        'XDG_CACHE_HOME': '/tmp/smoke-cache',
        'MPLCONFIGDIR': '/tmp/smoke-mpl',
    }
    smoke_out = subprocess.run(
        [str(venv_py), '-B', '-s', '-c', NON_CUDA_SMOKE],
        check=True,
        capture_output=True,
        text=True,
        env=smoke_env,
    ).stdout.strip()
    print(f'[prebake] non-CUDA smoke passed: {smoke_out}', flush=True)
    verify_tree_invariants(TARGET_ROOT / 'ComfyUI', venv_dir)
    verify_comfy_pins(TARGET_ROOT / 'ComfyUI', core_critical)

    tar_path = PREBAKE_DIR / 'runtime-tree.tar'
    tar_sha256, tar_bytes = create_and_verify_tar(tar_path)

    custom_nodes_out = [
        {
            'name': row['name'],
            'repository': row['repository'],
            'version': row['version'],
            'source_revision': row['source_revision'],
            'archive_sha256': row['archive_sha256'],
            'archive_bytes': row['archive_bytes'],
        }
        for row in runtime_manifest['custom_nodes']
    ]
    if custom_nodes_out != runtime_manifest['custom_nodes']:
        raise RuntimeError('custom_nodes projection mismatch')

    prebake_manifest = {
        'schema': 1,
        'bundle': 'denomix',
        'profile': 'modern-cu130-v1',
        'target_root': '/workspace/h3-experiment',
        'source_revision': src['revision'],
        'source_sha256': src['sha256'],
        'torch_wheel': wheels['torch'],
        'kitchen_version': runtime_manifest['wheels']['kitchen']['version'],
        'aimdo_wheel': wheels['aimdo'],
        'custom_nodes': custom_nodes_out,
        'runtime_tar_sha256': tar_sha256,
        'runtime_tar_bytes': tar_bytes,
    }
    manifest_path = PREBAKE_DIR / 'manifest.json'
    manifest_path.write_text(json.dumps(prebake_manifest, indent=2) + '\n', encoding='utf-8')
    os.chmod(manifest_path, 0o644)
    os.chmod(PREBAKE_DIR, 0o755)

    shutil.rmtree(TARGET_ROOT)
    assert not TARGET_ROOT.exists()
    assert sorted(os.listdir(PREBAKE_DIR)) == ['manifest.json', 'runtime-tree.tar']
    print('[prebake] manifest.json:', json.dumps(prebake_manifest, indent=2), flush=True)


if __name__ == '__main__':
    main()
PY

rm -rf /workspace/h3-experiment /tmp/denomix-prebake-stage /root/.cache /tmp/* /var/tmp/*
DOCKER_PREBAKE_SH

# Prune ~5.3 GB of unused duplicate PyTorch/CUDA conda packages from /opt/conda
# while preserving the exact Python 3.11 interpreter, stdlib, C headers, SSL
# certs, shared libs, and pip/venv bootstrap referenced by venv/pyvenv.cfg.
RUN <<'DOCKER_PRUNE_CONDA_SH'
set -eux

python3 -B - <<'PRUNE_PY'
import shutil
from pathlib import Path


def rm_any(p: Path) -> None:
    if p.is_symlink() or p.is_file():
        p.unlink()
    elif p.is_dir():
        shutil.rmtree(p)


conda = Path('/opt/conda')
for rel in ('pkgs', '_conda', 'conda-meta'):
    rm_any(conda / rel)

for exe in (
    'uv', 'uvx', 'lintrunner', 'mamba', 'mamba-package',
    'conda', 'conda-build', 'conda-convert', 'conda-debug', 'conda-develop',
    'conda-env', 'conda-index', 'conda-inspect', 'conda-metapackage',
    'conda-render', 'conda-skeleton',
):
    rm_any(conda / 'bin' / exe)

for pattern in ('libopenblas*', 'libgfortran*', 'libquadmath*', 'libmamba*', 'libLIEF*', '*.a'):
    for p in list((conda / 'lib').glob(pattern)):
        rm_any(p)

keep_prefixes = (
    'pip',
    'setuptools',
    'wheel',
    'certifi',
    '_distutils_hack',
    'distutils-precedence.pth',
    'pkg_resources',
)
sp = conda / 'lib/python3.11/site-packages'
for entry in list(sp.iterdir()):
    if any(
        entry.name == k or entry.name.startswith(k + '-') or entry.name.startswith(k + '.')
        for k in keep_prefixes
    ):
        continue
    rm_any(entry)
PRUNE_PY

rm -rf /root/.cache /tmp/* /var/tmp/*
DOCKER_PRUNE_CONDA_SH

# Stage 2: clean Ubuntu 22.04 runtime image without the 3.07 GB compressed
# base /opt/conda PyTorch+CUDA layer.
FROM docker.io/library/ubuntu@sha256:b682e31336cc8e0a73ed91ab32b7a95e32591c5ff09994490a20accf9b3600f9

LABEL com.nvidia.volumes.needed="nvidia_driver"
LABEL org.opencontainers.image.source="https://github.com/zealous2020/minimax-h3-denomix-runtime"
LABEL org.opencontainers.image.description="Prebaked open-source ComfyUI + PyTorch cu130 runtime archive for MiniMax H3 DenoMix"
LABEL org.opencontainers.image.licenses="MIT"

ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64 \
    PATH=/usr/local/nvidia/bin:/usr/local/cuda/bin:/opt/conda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

RUN <<'DOCKER_RUNTIME_OS_SH'
set -eux

export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    procps \
    openssh-server \
    xz-utils \
    libjpeg-dev \
    libpng-dev \
    libxcb1 \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libice6 \
    libxext6 \
    libxrender1 \
    libfontconfig1 \
    ffmpeg \
    build-essential
mkdir -p /run/sshd /workspace
rm -f /etc/ssh/ssh_host_*
apt-get clean
rm -rf /var/lib/apt/lists/* /tmp/* /var/tmp/*
DOCKER_RUNTIME_OS_SH

COPY --from=0 /opt/conda /opt/conda

RUN <<'DOCKER_RUNTIME_VERIFY_SH'
set -eux

for bin_name in bash tar sha256sum pgrep curl ffmpeg ffprobe gcc g++ sshd ssh-keygen; do
    command -v "${bin_name}" >/dev/null
done
for hostkey in /etc/ssh/ssh_host_*; do
    if [ -e "${hostkey}" ]; then
        echo "unexpected baked SSH host keys in public runtime image: ${hostkey}" >&2
        exit 1
    fi
done

python3 -B -s - <<'VERIFY_PY'
import bz2
import ctypes
import ensurepip
import hashlib
import json
import lzma
import shutil
import sqlite3
import ssl
import subprocess
import sys
import sysconfig
import tarfile
import tempfile
import urllib.request
import uuid
import venv
import zipfile
import zlib
from pathlib import Path

assert sys.version_info[:2] == (3, 11), sys.version
assert Path(sys.executable).resolve(strict=True) == Path('/opt/conda/bin/python3.11'), sys.executable

for soname in (
    'libxcb.so.1',
    'libGL.so.1',
    'libglib-2.0.so.0',
    'libSM.so.6',
    'libICE.so.6',
    'libXext.so.6',
    'libXrender.so.1',
    'libfontconfig.so.1',
):
    ctypes.CDLL(soname)

vp = ssl.get_default_verify_paths()
assert vp.cafile and Path(vp.cafile).is_file(), vp
ssl.create_default_context()

inc = Path(sysconfig.get_paths()['include'])
assert (inc / 'Python.h').is_file(), inc
cc = str(Path(shutil.which('gcc')).resolve(strict=True))
with tempfile.TemporaryDirectory(prefix='pyext-probe-') as d:
    c_src = Path(d) / 'extprobe.c'
    so_out = Path(d) / 'extprobe.so'
    c_src.write_text(
        '#include <Python.h>\n'
        'static PyMethodDef M[] = {{NULL, NULL, 0, NULL}};\n'
        'static struct PyModuleDef D = {PyModuleDef_HEAD_INIT, "extprobe", NULL, -1, M};\n'
        'PyMODINIT_FUNC PyInit_extprobe(void) { return PyModule_Create(&D); }\n',
        encoding='utf-8',
    )
    subprocess.run([cc, '-shared', '-fPIC', f'-I{inc}', str(c_src), '-o', str(so_out)], check=True)
    assert so_out.is_file()
VERIFY_PY

rm -rf /root/.cache /tmp/* /var/tmp/*
DOCKER_RUNTIME_VERIFY_SH

WORKDIR /workspace

COPY --from=0 /opt/minimax-denomix-prebake /opt/minimax-denomix-prebake

CMD ["/bin/bash"]
