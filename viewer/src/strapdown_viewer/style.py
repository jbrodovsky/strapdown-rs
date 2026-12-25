"""The colours, which are those of the plots that `strapdown replay` draws."""

TRUTH = 0x257DE0FF
ESTIMATES = [0x00B894FF, 0xEE7FACFF, 0x6A4CE2FF, 0x008A17FF, 0xEC4647FF]
BAND = 0x9A9A9AFF
FIX = 0xF2A600FF
WANTED = 0xF47230FF
GOOD = 0x00B894FF
NEUTRAL = 0x9A9A9AFF
WARNING = 0xF2A600FF
BAD = 0xEC4647FF
SERIES = [0x257DE0FF, 0xF47230FF, 0x00B894FF, 0xF2A600FF, 0xEE7FACFF, 0x008A17FF, 0x6A4CE2FF, 0xEC4647FF]
CALM = [0x257DE0FF, 0x6A4CE2FF, 0x008A17FF, 0x5B7083FF, 0x00809AFF, 0x9C5BB5FF]
"""For states that are neither good nor bad."""

OUTCOMES = {
    "accepted": ("used", GOOD),
    "forced": ("used although it didn't fit", WARNING),
    "rejected": ("rejected", BAD),
    "unused": ("not used", NEUTRAL),
}
"""What an estimator can do with a measurement, in words."""
