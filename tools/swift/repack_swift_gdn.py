#!/usr/bin/env python3
"""Losslessly repack Swift-Qwen4-35B-A3B NVFP4 shards so all 30 GDN layers satisfy
Nibbler's canonical contiguous [in_proj_a; in_proj_b; in_proj_qkv; in_proj_z] layout.

Why this is needed:
  In Nibbler's `src/engine/core.cpp`, each Gated DeltaNet (GDN) layer is marked `g.fused`
  only when its four input projection weights `[in_proj_a, in_proj_b, in_proj_qkv, in_proj_z]`
  are contiguous in memory, and `kStageGdn` is disabled for ALL 30 GDN layers if even a
  single layer is split across safetensors shards (`all_fused` guard).

  Some 11-shard exports (such as `TheUnderscore/Swift-Qwen4-35B-A3B-NVFP4`) split several
  GDN layers across shards 09/10/11, disabling `kStageGdn` and adding ~1.01 GB of extra
  BF16 reads per decode step.

  This script symlinks untouched shards and losslessly rewrites only the shards containing
  GDN `in_proj_*` tensors so all 30 x 4 = 120 tensors sit contiguously at the beginning
  of the last touched shard in canonical `[a; b; qkv; z]` order. Tensor bytes are never
  modified.

Usage:
  # Verify an existing checkpoint directory (read-only)
  python3 tools/swift/repack_swift_gdn.py --verify /path/to/Swift-Qwen4-35B-A3B-NVFP4

  # Create a losslessly repacked directory (untouched shards are symlinked)
  python3 tools/swift/repack_swift_gdn.py \\
      --src /path/to/Swift-Qwen4-35B-A3B-NVFP4 \\
      --dst /path/to/Swift-Qwen4-35B-A3B-NVFP4-Fused
"""

from __future__ import annotations

import argparse
import json
import os
import re
import struct
import sys
from pathlib import Path
from typing import Dict, List, Tuple

GDN_ORDER = ("in_proj_a", "in_proj_b", "in_proj_qkv", "in_proj_z")
GDN_RE = re.compile(
    r"^(.*layers\.(\d+)\.linear_attn)\.(in_proj_a|in_proj_b|in_proj_qkv|in_proj_z)\.weight$"
)
CHUNK_BYTES = 16 * 1024 * 1024


def read_safetensors_header(path: Path) -> Tuple[dict, int]:
    with path.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
    return hdr, 8 + hlen


def verify_checkpoint(model_dir: Path) -> bool:
    idx_path = model_dir / "model.safetensors.index.json"
    if not idx_path.is_file():
        print(f"ERROR: missing {idx_path}", file=sys.stderr)
        return False

    weight_map: Dict[str, str] = json.loads(idx_path.read_text("utf-8"))["weight_map"]
    layers: Dict[int, Dict[str, Tuple[str, str]]] = {}
    for k, shard in weight_map.items():
        m = GDN_RE.match(k)
        if m:
            layer_id = int(m.group(2))
            proj = m.group(3)
            layers.setdefault(layer_id, {})[proj] = (k, shard)

    if not layers:
        print("ERROR: no GDN linear_attn.in_proj_* tensors found", file=sys.stderr)
        return False

    headers: Dict[str, dict] = {}
    ok = True
    split_layers: List[int] = []
    non_contig_layers: List[int] = []

    for lid in sorted(layers):
        group = layers[lid]
        missing = [p for p in GDN_ORDER if p not in group]
        if missing:
            print(f"ERROR: layer {lid} missing projections: {missing}", file=sys.stderr)
            ok = False
            continue

        shards = {group[p][1] for p in GDN_ORDER}
        if len(shards) != 1:
            split_layers.append(lid)
            ok = False
            continue

        shard = next(iter(shards))
        if shard not in headers:
            headers[shard], _ = read_safetensors_header(model_dir / shard)
        hdr = headers[shard]

        offsets = [hdr[group[p][0]]["data_offsets"] for p in GDN_ORDER]
        contiguous = all(offsets[i][1] == offsets[i + 1][0] for i in range(3))
        if not contiguous:
            non_contig_layers.append(lid)
            ok = False

    print(f"Checked {len(layers)} GDN layers in {model_dir}:")
    if split_layers:
        print(f"  FAIL: {len(split_layers)} layers split across shards: {split_layers}")
    if non_contig_layers:
        print(f"  FAIL: {len(non_contig_layers)} layers not contiguous [a;b;qkv;z]: {non_contig_layers}")
    if ok:
        print("  PASS: all GDN layers are single-shard and strictly contiguous [a; b; qkv; z].")
    return ok


def write_shard(
    dst_path: Path,
    entries: List[Tuple[str, Path, int, dict]],
    metadata: dict | None,
) -> None:
    """Stream tensors from source safetensors files into dst_path with exact byte fidelity."""
    out_header: dict = {}
    if metadata:
        out_header["__metadata__"] = metadata

    cursor = 0
    for key, _src_file, _data_base, meta in entries:
        start, end = meta["data_offsets"]
        nbytes = end - start
        out_header[key] = {
            "dtype": meta["dtype"],
            "shape": meta["shape"],
            "data_offsets": [cursor, cursor + nbytes],
        }
        cursor += nbytes

    hdr_bytes = json.dumps(out_header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    if pad:
        hdr_bytes += b" " * pad

    open_files: Dict[Path, object] = {}
    try:
        with dst_path.open("wb") as out:
            out.write(struct.pack("<Q", len(hdr_bytes)))
            out.write(hdr_bytes)
            for _key, src_file, data_base, meta in entries:
                f = open_files.get(src_file)
                if f is None:
                    f = src_file.open("rb")
                    open_files[src_file] = f
                start, end = meta["data_offsets"]
                remaining = end - start
                f.seek(data_base + start)
                while remaining > 0:
                    buf = f.read(min(CHUNK_BYTES, remaining))
                    if not buf:
                        raise IOError(f"Unexpected EOF reading {src_file}")
                    out.write(buf)
                    remaining -= len(buf)
    finally:
        for f in open_files.values():
            f.close()


def repack_checkpoint(src_dir: Path, dst_dir: Path) -> None:
    src_dir = src_dir.resolve()
    dst_dir = dst_dir.resolve()
    if src_dir == dst_dir:
        raise SystemExit("ERROR: --src and --dst must be different directories")

    idx_path = src_dir / "model.safetensors.index.json"
    if not idx_path.is_file():
        raise SystemExit(f"ERROR: missing {idx_path}")

    index = json.loads(idx_path.read_text("utf-8"))
    weight_map: Dict[str, str] = index["weight_map"]

    # Identify all GDN in_proj_* keys and which shards contain them.
    gdn_by_layer: Dict[int, Dict[str, str]] = {}
    touched_shards: set[str] = set()
    for key, shard in weight_map.items():
        m = GDN_RE.match(key)
        if m:
            lid = int(m.group(2))
            gdn_by_layer.setdefault(lid, {})[m.group(3)] = key
            touched_shards.add(shard)

    if not gdn_by_layer:
        raise SystemExit("ERROR: no GDN in_proj_* tensors found in source checkpoint")

    touched_sorted = sorted(touched_shards)
    target_shard = touched_sorted[-1]
    print(f"Source: {src_dir}")
    print(f"Destination: {dst_dir}")
    print(f"Touched shards ({len(touched_sorted)}): {touched_sorted} -> GDN target shard: {target_shard}")

    # Load headers of touched shards only.
    shard_headers: Dict[str, Tuple[dict, int]] = {}
    shard_meta: Dict[str, dict | None] = {}
    for sh in touched_sorted:
        hdr, base = read_safetensors_header(src_dir / sh)
        shard_meta[sh] = hdr.get("__metadata__")
        shard_headers[sh] = (hdr, base)

    # Canonical ordered list of all 30 x 4 GDN tensors -> placed first in target_shard.
    gdn_keys_ordered: List[str] = []
    gdn_key_set: set[str] = set()
    for lid in sorted(gdn_by_layer):
        for proj in GDN_ORDER:
            k = gdn_by_layer[lid][proj]
            gdn_keys_ordered.append(k)
            gdn_key_set.add(k)

    # Build entry lists for every touched shard.
    new_shard_entries: Dict[str, List[Tuple[str, Path, int, dict]]] = {sh: [] for sh in touched_sorted}
    new_weight_map = dict(weight_map)

    for k in gdn_keys_ordered:
        orig_sh = weight_map[k]
        hdr, base = shard_headers[orig_sh]
        new_shard_entries[target_shard].append((k, src_dir / orig_sh, base, hdr[k]))
        new_weight_map[k] = target_shard

    # Preserve all remaining tensors in their original touched shards, ordered by original offset.
    for sh in touched_sorted:
        hdr, base = shard_headers[sh]
        rest = [
            (meta["data_offsets"][0], k, meta)
            for k, meta in hdr.items()
            if k != "__metadata__" and k not in gdn_key_set
        ]
        rest.sort(key=lambda x: x[0])
        for _off, k, meta in rest:
            new_shard_entries[sh].append((k, src_dir / sh, base, meta))

    dst_dir.mkdir(parents=True, exist_ok=True)

    # Symlink all untouched files (configs, tokenizers, untouched shards).
    skip_names = set(touched_sorted) | {"model.safetensors.index.json"}
    for item in sorted(src_dir.iterdir()):
        if item.name in skip_names:
            continue
        link_path = dst_dir / item.name
        if link_path.exists() or link_path.is_symlink():
            link_path.unlink()
        os.symlink(item, link_path)

    # Write repacked touched shards.
    for sh in touched_sorted:
        out_path = dst_dir / sh
        entries = new_shard_entries[sh]
        total_bytes = sum(m["data_offsets"][1] - m["data_offsets"][0] for _, _, _, m in entries)
        print(f"Writing {sh}: {len(entries)} tensors, {total_bytes / 1e9:.2f} GB ...")
        write_shard(out_path, entries, shard_meta[sh])

    # Write updated index.
    new_index = dict(index)
    new_index["weight_map"] = new_weight_map
    (dst_dir / "model.safetensors.index.json").write_text(
        json.dumps(new_index, indent=2) + "\n", encoding="utf-8"
    )
    print("Updated model.safetensors.index.json.")

    if not verify_checkpoint(dst_dir):
        raise SystemExit("ERROR: verification failed after repacking!")


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify or losslessly repack Swift-Qwen4 GDN shards for Nibbler.")
    ap.add_argument("--verify", type=Path, help="Read-only check of an existing checkpoint directory")
    ap.add_argument("--src", type=Path, help="Source Swift-Qwen4 NVFP4 checkpoint directory")
    ap.add_argument("--dst", type=Path, help="Destination repacked checkpoint directory")
    args = ap.parse_args()

    if args.verify:
        sys.exit(0 if verify_checkpoint(args.verify) else 1)
    if args.src and args.dst:
        repack_checkpoint(args.src, args.dst)
        return
    ap.error("Specify either --verify DIR or both --src DIR and --dst DIR")


if __name__ == "__main__":
    main()
