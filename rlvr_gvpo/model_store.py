"""Pinned local Qwen snapshots. Network access requires an explicit --download.

The 7B SHA-256 values were checked against Hugging Face revision metadata
(LFS digests, small files checked against Git blob IDs, 2026-12-17).
Only allowlisted model data are fetched. No remote Python or HF token use.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.client import HTTPException
import os
from pathlib import Path
import time
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from uuid import uuid4

from filelock import FileLock

from llm_backend import snapshot as base


HOME = base.HOME
MODEL = {"3b": base.MODEL, "7b":"Qwen/Qwen2.5-Coder-7B-Instruct"}
REVISION = {"3b": base.REVISION, "7b":"c03e6d358207e414f1eca0bb1891e29f1db0e242"}
SHA256 = {"3b":base.SHA256, "7b":{
    "model-00001-of-00004.safetensors":"0b6f069918b07c064cbba8ae4f00f529aa9bbf84b7cdfcb7fc2694a40f6aa8ef",
    "model-00002-of-00004.safetensors":"c3d46733e7aa054ea7b063fbccd0a5a08446e7bd1814bef26936c5aa1331da62",
    "model-00003-of-00004.safetensors":"9fe45dacee087385b3d2d6dd27a7413a8a56d95f145772facc148fa86fc73446",
    "model-00004-of-00004.safetensors":"5aa6e5cbe642377fd441fb4e60e83cca96b2bcd9820e245b9ea06d94653f17f2",
    "config.json":"c0242402ad6a13b331ea320feea8c7e3776ffb7a4eff0757b9cd667e116d9a28",
    "generation_config.json":"1a628a5775bc69cde01c6749a531150ca4d3189652c618a174f7077923acf3b1",
    "merges.txt":"599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3",
    "model.safetensors.index.json":"998a078123ffc97763690de7f2a677eb89168af5eaf8a5e12e6bc24d18e25bdb",
    "tokenizer.json":"c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "tokenizer_config.json":"959e7f1d9a1b7641a6d6ce05ca97b75c7894fcb66cbe5a040406458fb1128ee4",
    "vocab.json":"ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    "LICENSE":"832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e",
}}
_TOKENIZER = {"merges.txt":1671839, "tokenizer.json":7031645,
              "tokenizer_config.json":7305, "vocab.json":2776833}
SIZES = {
    "3b":_TOKENIZER | {
        "model-00001-of-00002.safetensors":4957560304,
        "model-00002-of-00002.safetensors":1214366696,
        "config.json":661, "generation_config.json":243,
        "model.safetensors.index.json":35581, "LICENSE":7388,
    },
    "7b":_TOKENIZER | {
        "model-00001-of-00004.safetensors":4877660776,
        "model-00002-of-00004.safetensors":4932751008,
        "model-00003-of-00004.safetensors":4330865200,
        "model-00004-of-00004.safetensors":1089994880,
        "config.json":663, "generation_config.json":242,
        "model.safetensors.index.json":27752, "LICENSE":11343,
    },
}
_CHUNK = 32 * 1024**2


def _allow(url):
    loc = urlsplit(url)
    if (loc.scheme != "https" or loc.username is not None or loc.port not in (443,None)
            or not loc.hostname or not any(loc.hostname == host or loc.hostname.endswith("."+host)
                                           for host in ("huggingface.co","hf.co","modelscope.cn"))):
        raise ValueError("Unapproved model download location")


class _Redirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _allow(newurl)
        return super().redirect_request(req,fp,code,msg,headers,newurl)


def _read_range(url, start, end, size):
    _allow(url)
    deadline = time.monotonic()+45
    req = Request(url, headers={"Range":f"bytes={start}-{end}", "Accept-Encoding":"identity"})
    with build_opener(_Redirect()).open(req, timeout=15) as resp:
        _allow(resp.url)
        partial = resp.status == 206 and resp.headers.get("Content-Range") == f"bytes {start}-{end}/{size}"
        if not partial and not (resp.status == 200 and start == 0 and end+1 == size):
            raise OSError("Unexpected byte range")
        data = bytearray()
        while len(data) < end-start+2:
            part = resp.read1(min(1024**2, end-start+2-len(data)))
            if time.monotonic() > deadline:
                raise TimeoutError("Chunk deadline")
            if not part:
                break
            data.extend(part)
        if len(data) != end-start+1:
            raise OSError("Wrong byte count")
        return data


def _verify(file, size, expected):
    if file.stat().st_size != size:
        raise ValueError(f"Invalid byte count for {file.name}")
    with file.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest() != expected:
            raise ValueError(f"Digest mismatch for {file.name}")


def _obtain(scale, folder, name):
    model = MODEL[scale]
    path = folder/name
    tmp = folder/(name+".part")
    size = SIZES[scale][name]
    if path.exists():
        return
    if tmp.exists() and (not tmp.is_file() or tmp.stat().st_nlink != 1 or tmp.stat().st_size > size):
        raise ValueError("Unexpected partial file")
    sources = (f"https://modelscope.cn/models/{model}/resolve/master/{name}",
               f"https://huggingface.co/{model}/resolve/{REVISION[scale]}/{name}")
    with tmp.open("ab") as f:
        while f.tell() < size:
            start = f.tell()
            end = min(size, start+_CHUNK)-1
            for i in range(5):
                try:
                    data = _read_range(sources[i%2], start, end, size)
                    break
                except (OSError, HTTPException) as exc:
                    if i == 4:
                        raise OSError(f"Could not retrieve {name} at offset {start}, {type(exc).__name__}") from None
                    time.sleep(2**i)
            f.write(data)
            f.flush()
        os.fsync(f.fileno())
    try:
        _verify(tmp,size,SHA256[scale][name])
    except ValueError:
        # Preserve corrupt bytes outside the snapshot. A later run can start
        # this member afresh without touching any previously verified files.
        tmp.rename(folder.parent/f"{folder.name}.{name}.rejected-{uuid4().hex}")
        raise
    tmp.rename(path)


def _check_members(folder, expected):
    for member in folder.iterdir():
        if (not member.is_file() or member.is_symlink()
                or member.name.removesuffix(".part") not in expected):
            raise ValueError("Unexpected snapshot content")


def resolve(scale: str, *, download=False) -> Path:
    """Verify every file, including local hits. Missing weights are offline by default."""
    if type(scale) is not str or scale not in MODEL or type(download) is not bool:
        raise ValueError("Expected 3b or 7b and a boolean download switch")
    folder = HOME/MODEL[scale].split("/")[-1]/REVISION[scale]
    if folder.resolve() != folder.absolute():
        raise ValueError("Snapshot must be inside the project, with no redirected directories")
    if download:
        folder.mkdir(parents=True, exist_ok=True)
        with FileLock(folder.with_suffix(".lock"), timeout=15):
            _check_members(folder,SHA256[scale])
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(lambda name:_obtain(scale,folder,name),SHA256[scale]))
    _check_members(folder,SHA256[scale])
    for name, sha in SHA256[scale].items():
        _verify(folder/name, SIZES[scale][name], sha)
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scale", choices=MODEL)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    print(resolve(args.scale, download=args.download))
