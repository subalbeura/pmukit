"""CRC-CCITT as required for the CHK word of every C37.118.2 frame."""


def crc_ccitt(data: bytes) -> int:
    """CRC-CCITT: polynomial 0x1021, initial value 0xFFFF, no reflection, no final XOR."""
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) if crc & 0x8000 else (crc << 1)
            crc &= 0xFFFF
    return crc
