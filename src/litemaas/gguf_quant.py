"""Torch reference decoding for the GGML weight blocks used by Qwen4 Q4_K_M."""

import torch


# (logical values, bytes on disk) per block.
BLOCK_LAYOUTS = {
    0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 8: (32, 34),
    12: (256, 144), 13: (256, 176), 14: (256, 210), 20: (32, 18), 30: (1, 2),
}
_IQ4_NL_LEVELS = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)


def _half(blocks: torch.Tensor, offset: int) -> torch.Tensor:
    return blocks[:, offset:offset + 2].contiguous().view(torch.float16).float()


def _unpack_nibbles(values: torch.Tensor) -> torch.Tensor:
    return torch.cat((values & 15, values >> 4), dim=-1)


def _unpack_k_scales(data: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scale_hi = ((data[:, :4] >> 6) << 4) | (data[:, 8:12] & 15)
    min_hi = ((data[:, 4:8] >> 6) << 4) | (data[:, 8:12] >> 4)
    return (torch.cat((data[:, :4] & 63, scale_hi), dim=1),
            torch.cat((data[:, 4:8] & 63, min_hi), dim=1))


def _decode_q4_q5_k(blocks: torch.Tensor, has_fifth_bit: bool) -> torch.Tensor:
    # [two half factors][12 packed group scales][optional high bits][128 low bytes]
    scale, minimum = _unpack_k_scales(blocks[:, 4:16])
    low = blocks[:, 48 if has_fifth_bit else 16:].reshape(-1, 4, 32)
    codes = _unpack_nibbles(low).reshape(-1, 8, 32)
    if has_fifth_bit:
        shifts = torch.arange(8, device=blocks.device, dtype=torch.uint8)[None, :, None]
        high = (blocks[:, None, 16:48] >> shifts) & 1
        codes = codes | (high << 4)
    return (_half(blocks, 0) * scale).unsqueeze(-1) * codes - (
        _half(blocks, 2) * minimum
    ).unsqueeze(-1)


def _decode_q6_k(blocks: torch.Tensor) -> torch.Tensor:
    # Two groups of 128 values. Each high byte contributes 2 bits to four values.
    low = blocks[:, :128].reshape(-1, 2, 2, 32)
    low = torch.cat((low & 15, low >> 4), dim=2)
    high = blocks[:, 128:192].reshape(-1, 2, 1, 32)
    shifts = torch.arange(0, 8, 2, device=blocks.device, dtype=torch.uint8)[None, None, :, None]
    codes = (low | (((high >> shifts) & 3) << 4)).to(torch.int16) - 32
    scales = blocks[:, 192:208].contiguous().view(torch.int8).float()
    return (_half(blocks, 208) * scales).unsqueeze(-1) * codes.reshape(-1, 16, 16)


def decode_blocks(data: torch.Tensor, type_id: int, *, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Decode complete contiguous blocks in little-endian GGML order on the input device."""
    if (data.dtype != torch.uint8 or not data.is_contiguous()
            or type_id not in BLOCK_LAYOUTS or data.numel() % BLOCK_LAYOUTS[type_id][1]):
        raise ValueError("invalid GGML packed weight buffer")
    if type_id in (0, 1, 30):
        native = {0: torch.float32, 1: torch.float16, 30: torch.bfloat16}[type_id]
        return data.reshape(-1).view(native).to(dtype)
    blocks = data.reshape(-1, BLOCK_LAYOUTS[type_id][1])
    if type_id in (12, 13):
        result = _decode_q4_q5_k(blocks, type_id == 13)
    elif type_id == 14:
        result = _decode_q6_k(blocks)
    elif type_id == 8:
        result = _half(blocks, 0) * blocks[:, 2:].contiguous().view(torch.int8)
    elif type_id == 20:
        codes = _unpack_nibbles(blocks[:, 2:]).long()
        levels = torch.tensor(_IQ4_NL_LEVELS, device=blocks.device, dtype=torch.float32)
        result = _half(blocks, 0) * levels[codes]
    elif type_id == 2:
        codes = _unpack_nibbles(blocks[:, 2:]).to(torch.int16) - 8
        result = _half(blocks, 0) * codes
    else:
        codes = _unpack_nibbles(blocks[:, 4:])
        result = _half(blocks, 0) * codes + _half(blocks, 2)
    return result.flatten().to(dtype)
