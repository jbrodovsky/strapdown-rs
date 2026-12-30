"""Turns the runs of measure.sh into footprint.json and footprint.md, and compares them with baseline.json.

For each firmware, the folder of the runs has its ELF file and what it wrote on the emulated Cortex-M7. The sizes of the
flash and of the static RAM are read from the ELF file, and the rest from what the firmware measured itself.

    report.py RUNS OUT              fails if a number is off the baseline by more than the tolerance
    report.py RUNS OUT --baseline   writes the baseline anew
"""

import json
import struct
import sys
from collections import Counter
from pathlib import Path

# An STM32H743 at 480 MHz, with a loop at 250 Hz.
BUDGET = {
    "flash_bytes": 2 * 1024 * 1024,
    # Its largest block of RAM. All blocks together are 1 MB.
    "ram_bytes": 512 * 1024,
    "cycles_per_step": 1_920_000,
}
# QEMU's mps2-an500 moves SysTick on once in this many instructions. Another number means that the loop of known
# length isn't what the firmware takes it for.
INSTRUCTIONS_PER_TICK = 40
# What a change may not make worse without saying so. The counts of instructions repeat exactly from one computer to
# another, and the sizes nearly, so the counts get the smaller tolerance.
BASELINE = Path(__file__).with_name("baseline.json")
COMPARED = {
    "instructions_mean": "the mean step",
    "instructions_worst": "the worst step",
    "flash_bytes_of_the_navigation": "the flash",
    "navigation_bytes": "the navigation",
    "stack_bytes_held_for_the_navigation": "what is held",
    "stack_bytes_to_start": "the stack to start",
    "stack_bytes_to_step": "the stack to step",
}
# By how much a number may differ from the baseline, as a share of it.
TOLERANCE_OF_INSTRUCTIONS = 0.01
TOLERANCE_OF_BYTES = 0.03
# The firmware without navigation: what it needs is the measurement itself.
NOTHING = "none"
FLASH_SECTIONS = (".vector_table", ".text", ".rodata", ".data")
ORDER = [
    f"{imus}-{number}-{history}-{fixes}"
    for imus in ("one", "two", "three")
    for number in ("f64", "f32")
    for history in ("on-time", "delayed-horizon")
    for fixes in ("at-once", "spread")
    if imus != "one" or fixes == "at-once"
]
SECTION_HAS_BYTES_OF_PROGRAM = 0x2
SYMBOL_IS_OBJECT_OR_FUNCTION = (1, 2)


def read_elf(path):
    """The sizes of the sections that take memory, and the symbols with a size, of a 32-bit little-endian ELF file."""
    data = path.read_bytes()
    if data[:6] != b"\x7fELF\x01\x01":
        raise ValueError(f"{path} is no 32-bit little-endian ELF file")
    (table,) = struct.unpack_from("<I", data, 0x20)
    entry_size, count, names_index = struct.unpack_from("<HHH", data, 0x2E)
    headers = [struct.unpack_from("<10I", data, table + index * entry_size) for index in range(count)]

    def text(strings, offset):
        start = strings[4] + offset
        return data[start : data.index(b"\0", start)].decode()

    names = [text(headers[names_index], header[0]) for header in headers]
    sections = {
        name: header[5] for name, header in zip(names, headers) if header[2] & SECTION_HAS_BYTES_OF_PROGRAM and header[5]
    }
    symbols = []
    for header in headers:
        if header[1] != 2:
            continue
        for index in range(header[5] // 16):
            name, _, size, info, _, section = struct.unpack_from("<IIIBBH", data, header[4] + index * 16)
            if size and info & 0xF in SYMBOL_IS_OBJECT_OR_FUNCTION and section < count:
                symbols.append((text(headers[header[6]], name), size, names[section]))
    return sections, symbols


def identifiers(symbol):
    """The crates of a symbol that rustc mangled, and the names of its path up to the first generic argument.

    This reads enough of the mangling to say where a symbol is from. It is no demangler.
    """
    if not symbol.startswith("_R"):
        return [], [symbol]
    crates, path, names, index, in_path = [], [], [], 2, True
    while index < len(symbol):
        letter = symbol[index]
        if letter.isdigit():
            end = index
            while end < len(symbol) and symbol[end].isdigit():
                end += 1
            length = int(symbol[index:end])
            end += symbol[end : end + 1] == "_"
            name = symbol[end : end + length]
            if symbol[index - 1] == "_" and "Cs" in symbol[max(0, index - 16) : index]:
                crates.append(name)
            names.append(name)
            if in_path:
                path.append(name)
            index = end + length
        elif letter in "sB" or symbol.startswith("Cs", index) or (letter == "K" and not symbol.startswith("KB", index)):
            # A number that tells two of a name apart, a reference to an earlier part, the hash of a crate, or a constant.
            end = symbol.find("_", index)
            index = len(symbol) if end < 0 else end + 1
        else:
            if letter == "I" and path:
                in_path = False
            index += 1
    # A method of an impl for a generic type has its name after the type, before the crate that put it together.
    rest = names[len(path) :]
    if len(crates) > 1 and rest and rest[-1] == crates[-1]:
        rest = rest[:-1]
    is_impl = symbol.startswith(("_RNvX", "_RNvM", "_RINvX", "_RINvM"))
    if is_impl and rest and rest[-1] not in path:
        path += ["..", rest[-1]]
    return crates, path


def owner(symbol):
    """The crate that a symbol is counted for: where its code was written, not where it was put together."""
    crates, _ = identifiers(symbol)
    return crates[0] if crates else "other"


def short(symbol):
    return "::".join(identifiers(symbol)[1])


def read_run(path):
    """What a firmware wrote: lines of a name and numbers."""
    run = {}
    for line in path.read_text().splitlines():
        words = line.split()
        if len(words) < 2:
            continue
        if words[0] == "configuration":
            run["imus"], run["number"], run["history"], run["fixes"] = int(words[1]), *words[2:5]
        elif words[0] in ("bytes", "stack", "ticks"):
            run[f"{words[0]}_{words[1]}"] = [int(word) for word in words[2:]]
        elif words[0] in ("clock", "fused"):
            run[words[0]] = [int(word) for word in words[1:]]
    return run


def measure(folder, name):
    sections, symbols = read_elf(folder / f"{name}.elf")
    run = read_run(folder / f"{name}.txt")
    clock_ticks, clock_instructions = run["clock"]
    per_tick = clock_instructions / clock_ticks
    if round(per_tick) != INSTRUCTIONS_PER_TICK:
        sys.exit(
            f"{name}: a tick of the clock is {per_tick:.1f} instructions and not {INSTRUCTIONS_PER_TICK}. "
            "The loop that calibrates it has changed, so no count can be trusted."
        )
    steps, total, most = run["ticks_all"]
    fixes, fix_total, _ = run["ticks_fix"]
    by_crate = Counter()
    for symbol, size, section in symbols:
        if section in FLASH_SECTIONS:
            by_crate[owner(symbol)] += size
    flash = sum(sections.get(section, 0) for section in FLASH_SECTIONS)
    largest = sorted(symbols, key=lambda symbol: -symbol[1])[:10]
    return {
        "name": name,
        "imus": run["imus"],
        "number": run["number"],
        "history": run["history"],
        "fixes": run["fixes"],
        "flash_bytes": flash,
        "sections": sections,
        "flash_bytes_by_crate": dict(by_crate.most_common()),
        "largest_symbols": [{"name": short(symbol), "bytes": size} for symbol, size, _ in largest],
        "static_ram_bytes": sections.get(".data", 0) + sections.get(".bss", 0),
        "ins_bytes": run["bytes_ins"][0],
        "navigation_bytes": run["bytes_navigation"][0],
        "stack_bytes_held": run["stack_held"][0],
        "stack_bytes_to_start": run["stack_start"][0],
        "stack_bytes_to_step": run["stack_step"][0],
        "steps": steps,
        "steps_with_a_fix": fixes,
        "instructions_mean": round(total / steps * per_tick),
        "instructions_with_a_fix_mean": round(fix_total / fixes * per_tick),
        "instructions_worst": round(most * per_tick),
        "instructions_of_the_clock": round(per_tick),
        "fused": dict(zip(("gnss_position", "gnss_velocity", "baro", "mag"), run["fused"])),
    }


def kilobytes(number):
    return f"{number / 1024:.1f}"


def share(number, budget):
    return f"{100 * number / budget:.0f} %"


def markdown(nothing, runs):
    lines = [
        "# What the navigation costs on a Cortex-M7",
        "",
        "A vehicle at rest for 5 s, with a GNSS receiver at 5 Hz, a barometer at 25 Hz and a magnetometer at 10 Hz. Each",
        "INS is an EKF with 19 states. The budget is an STM32H743 at 480 MHz with a step of 4 ms: "
        f"{BUDGET['flash_bytes'] // 1024} kB of flash,",
        f"{BUDGET['ram_bytes'] // 1024} kB in its largest block of RAM, and {BUDGET['cycles_per_step'] / 1e6:.2f} million "
        "cycles for a step. QEMU counts",
        "instructions, not cycles.",
        "",
        "## Time",
        "",
        "Instructions for all that the sensors measured in one step of 4 ms. The worst step has a fix, a pressure and a",
        "magnetic field. Several INS take in a fix all at once, or spread over as many steps.",
        "",
        "| INS | Numbers | History | Fixes | Mean step | Mean step with a fix | Worst step | Of the budget |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for run in runs:
        lines.append(
            f"| {run['imus']} | {run['number']} | {run['history']} | {run['fixes']} | {run['instructions_mean']:,} | "
            f"{run['instructions_with_a_fix_mean']:,} | {run['instructions_worst']:,} | "
            f"{share(run['instructions_worst'], BUDGET['cycles_per_step'])} |"
        )
    lines += [
        "",
        "## Memory",
        "",
        f"The flash is that of the firmware less the {kilobytes(nothing['flash_bytes'])} kB of one without navigation. "
        "The navigation is what a firmware",
        "keeps in a static. Held is the stack of the function that keeps the navigation, less that of the firmware without",
        "navigation: the slots of the INS, and what chooses between them. The two stacks are what was",
        "used below that. The last column is what is held and the deeper of the two stacks.",
        "",
        "| INS | Numbers | History | Fixes | Flash, kB | Navigation, kB | Held, kB | Stack to start, kB "
        "| Stack to step, kB | RAM of the budget |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for run in runs:
        lines.append(
            f"| {run['imus']} | {run['number']} | {run['history']} | {run['fixes']} | "
            f"{kilobytes(run['flash_bytes_of_the_navigation'])} | "
            f"{kilobytes(run['navigation_bytes'])} | {kilobytes(run['stack_bytes_held_for_the_navigation'])} | "
            f"{kilobytes(run['stack_bytes_to_start'])} | "
            f"{kilobytes(run['stack_bytes_to_step'])} | {share(run['ram_bytes'], BUDGET['ram_bytes'])} |"
        )
    for run in (runs[0], runs[-1]):
        lines += ["", f"## Flash of {run['name']}", "", "All of the firmware, with the measurement.", ""]
        lines += ["| Crate | kB |", "| --- | ---: |"]
        lines += [f"| `{crate}` | {kilobytes(size)} |" for crate, size in list(run["flash_bytes_by_crate"].items())[:8]]
        lines += ["", "| Largest symbols | kB |", "| --- | ---: |"]
        lines += [f"| `{symbol['name']}` | {kilobytes(symbol['bytes'])} |" for symbol in run["largest_symbols"]]
    return "\n".join(lines) + "\n"


def baseline_of(runs):
    """The numbers of each run that are compared from one change to the next."""
    return {run["name"]: {key: run[key] for key in COMPARED} for run in runs}


def tolerance_of(key):
    """By how much the number with this key may differ from the baseline, as a share of it."""
    return TOLERANCE_OF_INSTRUCTIONS if key.startswith("instructions") else TOLERANCE_OF_BYTES


def change_from(was, now):
    """In words how far `now` is from `was`. A baseline of zero has no share to state."""
    if was == 0:
        return f"{now:,}, and was 0 in the baseline"
    change = f"{abs(now - was) / abs(was):.1%} {'more' if now > was else 'less'}"
    return f"{now:,}, {change} than the {was:,} of the baseline"


def off_the_baseline(runs, baseline):
    """A line for each number that is off the baseline by more than its tolerance, and for each run without one."""
    lines = []
    for name in sorted(baseline.keys() - {run["name"] for run in runs}):
        lines.append(f"{name}: is in the baseline and was not measured.")
    for run in runs:
        before = baseline.get(run["name"])
        if before is None:
            lines.append(f"{run['name']}: has no baseline.")
            continue
        for key, words in COMPARED.items():
            was, now = before.get(key), run[key]
            if was is None:
                lines.append(f"{run['name']}: {words} has no baseline.")
            elif abs(now - was) > tolerance_of(key) * abs(was):
                lines.append(f"{run['name']}: {words} is {change_from(was, now)}.")
    return lines


def over_the_budget(runs):
    """What to say if a run needs more than the chip has, or nothing."""
    too_slow = [run["name"] for run in runs if run["instructions_worst"] > BUDGET["cycles_per_step"]]
    if too_slow:
        return f"The worst step is over the budget of {BUDGET['cycles_per_step']} instructions: {', '.join(too_slow)}"
    too_large = [run["name"] for run in runs if run["ram_bytes"] > BUDGET["ram_bytes"]]
    if too_large:
        return f"What is held and the stack are over the budget of {BUDGET['ram_bytes']} bytes: {', '.join(too_large)}"
    return None


def main():
    folder, out = Path(sys.argv[1]), Path(sys.argv[2])
    nothing = measure(folder, NOTHING)
    runs = [measure(folder, name) for name in ORDER]
    for run in runs:
        run["flash_bytes_of_the_navigation"] = run["flash_bytes"] - nothing["flash_bytes"]
        held = run["stack_bytes_held"] - nothing["stack_bytes_held"]
        run["stack_bytes_held_for_the_navigation"] = held
        run["ram_bytes"] = held + max(run["stack_bytes_to_start"], run["stack_bytes_to_step"])
    report = {
        "target": "thumbv7em-none-eabihf with target-cpu=cortex-m7, in QEMU's mps2-an500",
        "budget": BUDGET,
        "without_navigation": nothing,
        "runs": runs,
    }
    (out / "footprint.json").write_text(json.dumps(report, indent=2) + "\n")
    (out / "footprint.md").write_text(markdown(nothing, runs))
    if over := over_the_budget(runs):
        sys.exit(over)
    if sys.argv[3:] == ["--baseline"]:
        BASELINE.write_text(json.dumps(baseline_of(runs), indent=2) + "\n")
        return
    off = off_the_baseline(runs, json.loads(BASELINE.read_text()))
    if off:
        hint = "If that is meant, write a new baseline with `just footprint-baseline`, and bring docs/extending/firmware.md up to date."
        sys.exit("\n".join([*off, hint]))


if __name__ == "__main__":
    main()
