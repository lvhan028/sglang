from typing import Optional, Sequence

import torch
import triton
import triton.language as tl


@triton.jit
def _copy_mla_rows_into_pack_kernel(
    src_metadata,
    row_indices,
    pack,
    num_rows,
    PAGE_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    ELEM_BYTES: tl.constexpr,
    SCALE_PACK_OFFSET: tl.constexpr = False,
):
    layer_id = tl.program_id(0)
    block_id = tl.program_id(1)
    metadata_offset = layer_id * 6
    row_elems = tl.load(src_metadata + metadata_offset + 1) // ELEM_BYTES
    layer_elems = row_elems * num_rows
    block_start = block_id.to(tl.int64) * BLOCK_SIZE
    if block_start >= layer_elems:
        return

    src = tl.load(src_metadata + metadata_offset).to(pack.dtype)
    raw_pack_offset = tl.load(src_metadata + metadata_offset + 2)
    if SCALE_PACK_OFFSET:
        pack_elem_offset = (raw_pack_offset * num_rows) // ELEM_BYTES
    else:
        pack_elem_offset = raw_pack_offset // ELEM_BYTES
    src_row_elem_stride = tl.load(src_metadata + metadata_offset + 3) // ELEM_BYTES

    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < layer_elems
    row = offsets // row_elems
    elem = offsets % row_elems
    src_row = tl.load(row_indices + row, mask=mask, other=0)
    if PAGE_SIZE > 0:
        page_elems = tl.load(src_metadata + metadata_offset + 4) // ELEM_BYTES
        in_page_elem_offset = tl.load(src_metadata + metadata_offset + 5) // ELEM_BYTES
        if page_elems > 0:
            src_elem = (
                (src_row // PAGE_SIZE) * page_elems
                + in_page_elem_offset
                + (src_row % PAGE_SIZE) * src_row_elem_stride
                + elem
            )
        else:
            src_elem = src_row * src_row_elem_stride + elem
    else:
        src_elem = src_row * src_row_elem_stride + elem
    values = tl.load(src + src_elem, mask=mask)
    tl.store(pack + pack_elem_offset + offsets, values, mask=mask)


def build_mla_pack_metadata(
    kv_data_ptrs: Sequence[int],
    num_rows: int,
    token_item_lens: Sequence[int],
    src_token_item_lens: Optional[Sequence[int]] = None,
    src_page_bytes: Optional[Sequence[int]] = None,
    src_in_page_offsets: Optional[Sequence[int]] = None,
) -> list[int]:
    if src_token_item_lens is None:
        src_token_item_lens = token_item_lens
    if not (len(kv_data_ptrs) == len(token_item_lens) == len(src_token_item_lens)):
        raise ValueError(
            "KV pointers, copy widths, and source strides length mismatch: "
            f"{len(kv_data_ptrs)}, {len(token_item_lens)}, {len(src_token_item_lens)}"
        )
    if src_page_bytes is not None and len(src_page_bytes) != len(kv_data_ptrs):
        raise ValueError(
            "KV pointers and src_page_bytes length mismatch: "
            f"{len(kv_data_ptrs)}, {len(src_page_bytes)}"
        )
    if src_in_page_offsets is not None and len(src_in_page_offsets) != len(
        kv_data_ptrs
    ):
        raise ValueError(
            "KV pointers and src_in_page_offsets length mismatch: "
            f"{len(kv_data_ptrs)}, {len(src_in_page_offsets)}"
        )

    metadata: list[int] = []
    offset = 0
    for idx, (ptr, item_len, src_item_len) in enumerate(
        zip(kv_data_ptrs, token_item_lens, src_token_item_lens)
    ):
        item_len = int(item_len)
        if item_len <= 0:
            raise ValueError(f"MLA token item length must be positive, got {item_len}")
        pb = int(src_page_bytes[idx]) if src_page_bytes is not None else 0
        ipo = int(src_in_page_offsets[idx]) if src_in_page_offsets is not None else 0
        metadata.extend((int(ptr), item_len, offset, int(src_item_len), pb, ipo))
        offset += num_rows * item_len
    return metadata


def copy_mla_rows_into_pack(
    kv_data_ptrs: Sequence[int],
    row_indices: torch.Tensor,
    pack: torch.Tensor,
    token_item_lens: Sequence[int],
    src_token_item_lens: Optional[Sequence[int]] = None,
    *,
    page_size: int = 0,
    src_page_bytes: Optional[Sequence[int]] = None,
    src_in_page_offsets: Optional[Sequence[int]] = None,
    src_metadata: Optional[torch.Tensor] = None,
    scale_pack_offset: bool = False,
    max_item_len: Optional[int] = None,
    has_paged: Optional[bool] = None,
    use_i32: Optional[bool] = None,
) -> None:
    if not kv_data_ptrs:
        return

    n = int(row_indices.numel())
    if n == 0:
        return
    if src_metadata is None:
        metadata = build_mla_pack_metadata(
            kv_data_ptrs,
            1 if scale_pack_offset else n,
            token_item_lens,
            src_token_item_lens,
            src_page_bytes=src_page_bytes,
            src_in_page_offsets=src_in_page_offsets,
        )
        src_metadata = torch.tensor(metadata, dtype=torch.int64, device=pack.device)
    if max_item_len is None:
        max_item_len = max(int(item_len) for item_len in token_item_lens)
    if has_paged is None:
        has_paged = (
            page_size > 0
            and src_page_bytes is not None
            and any(int(pb) > 0 for pb in src_page_bytes)
        )
    if use_i32 is None:
        use_i32 = (
            pack.dtype == torch.uint8
            and pack.is_contiguous()
            and (pack.data_ptr() & 3) == 0
            and (pack.numel() & 3) == 0
            and all((int(p) & 3) == 0 for p in kv_data_ptrs)
            and all((int(item_len) & 3) == 0 for item_len in token_item_lens)
            and (
                src_token_item_lens is None
                or all((int(item_len) & 3) == 0 for item_len in src_token_item_lens)
            )
            and (
                src_page_bytes is None
                or all((int(pb) & 3) == 0 for pb in src_page_bytes)
            )
            and (
                src_in_page_offsets is None
                or all((int(off) & 3) == 0 for off in src_in_page_offsets)
            )
        )
    if use_i32:
        pack_view = pack.view(torch.int32)
        elem_bytes = 4
        grid = (len(kv_data_ptrs), triton.cdiv(n * (max_item_len // 4), 1024))
    else:
        pack_view = pack
        elem_bytes = 1
        grid = (len(kv_data_ptrs), triton.cdiv(n * max_item_len, 1024))
    _copy_mla_rows_into_pack_kernel[grid](
        src_metadata,
        row_indices,
        pack_view,
        n,
        PAGE_SIZE=page_size if has_paged else 0,
        BLOCK_SIZE=1024,
        ELEM_BYTES=elem_bytes,
        SCALE_PACK_OFFSET=scale_pack_offset,
    )
