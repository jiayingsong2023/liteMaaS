import random
import struct

import pytest
import torch

from mini_pd_engine.gguf_quant import BLOCK_LAYOUTS, decode_blocks


def scalar_reference(block: bytes, kind: int) -> list[float]:
    half = lambda offset: struct.unpack_from("<e", block, offset)[0]
    if kind in (0, 1):
        return [struct.unpack("<f" if kind == 0 else "<e", block)[0]]
    if kind == 30:
        return [struct.unpack("<f", b"\0\0" + block)[0]]
    if kind == 8:
        return [half(0) * q for q in struct.unpack("32b", block[2:])]
    if kind in (2, 3, 20):
        offset = 4 if kind == 3 else 2
        lookup = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]
        codes = [(block[offset + n % 16] >> (4 * (n // 16))) & 15 for n in range(32)]
        if kind == 20:
            return [half(0) * lookup[q] for q in codes]
        return [half(0) * (q - 8 if kind == 2 else q) + (half(2) if kind == 3 else 0) for q in codes]
    if kind == 14:
        output = []
        for n in range(256):
            half_block, offset = divmod(n, 128)
            lane, column = divmod(offset, 32)
            byte = block[64 * half_block + 32 * (lane % 2) + column]
            low = (byte >> (4 * (lane // 2))) & 15
            high = (block[128 + 32 * half_block + column] >> (2 * lane)) & 3
            scale = struct.unpack_from("b", block, 192 + n // 16)[0]
            output.append(half(208) * scale * ((low | (high << 4)) - 32))
        return output
    output = []
    for n in range(256):
        group, col = divmod(n, 32)
        if group < 4:
            scale, minimum = block[4 + group] & 63, block[8 + group] & 63
        else:
            tail = block[8 + group]
            scale = (tail & 15) + 16 * (block[group] >> 6)
            minimum = (tail >> 4) + 16 * (block[group + 4] >> 6)
        code = (block[(48 if kind == 13 else 16) + 32 * (group // 2) + col] >> (4 * (group % 2))) & 15
        if kind == 13:
            code += 16 * ((block[16 + col] >> group) & 1)
        output.append(half(0) * scale * code - half(2) * minimum)
    return output


@pytest.mark.parametrize("kind", sorted(BLOCK_LAYOUTS))
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires GPU",
))])
def test_ggml_blocks_match_scalar_reference(kind: int, device: str) -> None:
    expected = []
    data = bytearray()
    rng = random.Random(49)
    for _ in range(3):
        block = bytearray(rng.randbytes(BLOCK_LAYOUTS[kind][1]))
        if kind in (0, 1, 30):
            block = bytearray(struct.pack("<f" if kind == 0 else "<e", 1.0))
            if kind == 30:
                block = bytearray(b"\x80\x3f")
        else:
            struct.pack_into("<e", block, 208 if kind == 14 else 0, 0.5)
            if kind in (3, 12, 13):
                struct.pack_into("<e", block, 2, 0.125)
        expected.extend(scalar_reference(block, kind))
        data.extend(block)
    decoded = decode_blocks(torch.frombuffer(data, dtype=torch.uint8).to(device), kind)
    torch.testing.assert_close(decoded.cpu(), torch.tensor(expected), atol=0, rtol=0)


def test_incomplete_or_unknown_blocks_are_rejected() -> None:
    with pytest.raises(ValueError):
        decode_blocks(torch.zeros(143, dtype=torch.uint8), 12)
    with pytest.raises(ValueError):
        decode_blocks(torch.zeros(144, dtype=torch.uint8), 999)
