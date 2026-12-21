#!/usr/bin/env python3
"""Zero-dependency Ascend ELF64 ABI + launch-script hygiene gate (`ascend_elf_abi_gate.py`).

Prevents two silent production killers on Atlas 800T A3 / Ascend 910C containers:
1. Cross-distro ELF64 ABI drift (e.g., Ubuntu 24.04 GCC 13 emitting GLIBC_2.38 / GLIBCXX_3.4.32 /
   live `_ZSt21ios_base_library_initv` relocs / host RPATH that trigger silent `dlopen` fallback
   on Ubuntu 22.04 GLIBC 2.35 or openEuler GLIBC 2.34 containers).
2. Shell launch-script CRLF line endings or soft-default (`:-`) overrides defeated by base-image
   presets (such as `TASK_QUEUE_ENABLE=1`).

Pure Python stdlib (zero `readelf` dependency; runs identically on Windows and Linux aarch64).

Examples:
    python3 ascend_elf_abi_gate.py --so-dir /path/to/native --max-glibc 2.34 --max-glibcxx 3.4.29
    python3 ascend_elf_abi_gate.py --check-script /path/to/start.sh --require-hard TASK_QUEUE_ENABLE
"""
from __future__ import annotations

import argparse
import pathlib
import re
import struct
import sys
from typing import Any

DEFAULT_DT_NEEDED_PREFIXES = (
    "ld-linux",
    "libc.so",
    "libm.so",
    "libdl.so",
    "librt.so",
    "libpthread.so",
    "libstdc++.so",
    "libgcc_s.so",
    "libtorch.so",
    "libtorch_cpu.so",
    "libtorch_npu.so",
    "libc10.so",
    "libascendcl.so",
    "libascend_dump.so",
    "libruntime.so",
    "libprofapi.so",
    "liberror_manager.so",
    "libmmpa.so",
    "libc_sec.so",
    "libunified_dlog.so",
)


def _ver_tuple(ver_str: str, prefix: str) -> tuple[int, ...] | None:
    if not ver_str.startswith(prefix):
        return None
    parts = ver_str[len(prefix) :].split(".")
    if not parts or not all(p.isdigit() for p in parts):
        return None
    return tuple(int(p) for p in parts)


def inspect_elf64_so(path: pathlib.Path) -> dict[str, Any]:
    b = path.read_bytes()
    if len(b) < 64 or b[:4] != b"\x7fELF" or b[4] != 2 or b[5] != 1:
        raise ValueError(f"{path}: not a 64-bit little-endian ELF binary")

    e_type, e_machine = struct.unpack_from("<HH", b, 16)
    e_shoff = struct.unpack_from("<Q", b, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", b, 58)
    shdrs = [struct.unpack_from("<IIQQQQIIQQ", b, e_shoff + i * e_shentsize) for i in range(e_shnum)]
    shstr_off = shdrs[e_shstrndx][4]

    def get_str(tab_off: int, idx: int) -> str:
        end = b.find(b"\x00", tab_off + idx)
        return "" if end < 0 else b[tab_off + idx : end].decode("latin1", "replace")

    sec = {get_str(shstr_off, s[0]): s for s in shdrs}
    needed: list[str] = []
    rpath: list[str] = []
    runpath: list[str] = []
    for s in shdrs:
        if s[1] == 6:  # SHT_DYNAMIC
            str_off = shdrs[s[6]][4]
            entsz = s[9] or 16
            for pos in range(s[4], s[4] + s[5], entsz):
                tag, val = struct.unpack_from("<qQ", b, pos)
                if tag == 0:
                    break
                if tag == 1:
                    needed.append(get_str(str_off, val))
                elif tag == 15:
                    rpath.append(get_str(str_off, val))
                elif tag == 29:
                    runpath.append(get_str(str_off, val))

    ver_map: dict[int, tuple[str, str]] = {}
    if ".gnu.version_r" in sec and ".dynstr" in sec:
        dynstr = sec[".dynstr"][4]
        vr = sec[".gnu.version_r"]
        pos, end = vr[4], vr[4] + vr[5]
        while pos < end:
            _, cnt, fn_off, aux, nxt = struct.unpack_from("<HHIII", b, pos)
            fn = get_str(dynstr, fn_off)
            apos = pos + aux
            for _ in range(cnt):
                _, _, vna_other, vna_name, anxt = struct.unpack_from("<IHHII", b, apos)
                ver_map[vna_other & 0x7FFF] = (fn, get_str(dynstr, vna_name))
                if anxt == 0:
                    break
                apos += anxt
            if nxt == 0:
                break
            pos += nxt

    syms_by_ver: dict[tuple[str, str], list[str]] = {}
    undef_global: set[str] = set()
    defined_exports: set[str] = set()
    dynsym_names: list[str] = []
    reloc_syms: set[str] = set()
    if ".dynsym" in sec and ".dynstr" in sec:
        ds = sec[".dynsym"]
        gv = sec.get(".gnu.version")
        dynstr = sec[".dynstr"][4]
        entsz = ds[9] or 24
        for i in range(ds[5] // entsz):
            st_name, st_info, st_other, st_shndx = struct.unpack_from("<IBBH", b, ds[4] + i * entsz)
            sname = get_str(dynstr, st_name) if st_name != 0 else ""
            dynsym_names.append(sname)
            if not sname:
                continue
            bind = st_info >> 4
            vis = st_other & 0x3
            if st_shndx == 0:
                if bind == 1:
                    undef_global.add(sname)
            elif bind in (1, 2) and vis in (0, 3):
                defined_exports.add(sname)
            if gv is not None:
                vs = struct.unpack_from("<H", b, gv[4] + i * 2)[0] & 0x7FFF
                if vs in ver_map:
                    syms_by_ver.setdefault(ver_map[vs], []).append(sname)

    for s in shdrs:
        if s[1] == 4:  # SHT_RELA
            rents = s[9] or 24
            for pos in range(s[4], s[4] + s[5], rents):
                _r_off, r_info = struct.unpack_from("<QQ", b, pos)
                sym_idx = r_info >> 32
                if 0 < sym_idx < len(dynsym_names) and dynsym_names[sym_idx]:
                    reloc_syms.add(dynsym_names[sym_idx])

    return {
        "name": path.name,
        "size": len(b),
        "e_type": e_type,
        "e_machine": e_machine,
        "needed": sorted(set(needed)),
        "rpath": rpath,
        "runpath": runpath,
        "ver_reqs": sorted(set(ver_map.values())),
        "syms_by_ver": syms_by_ver,
        "undef_global": undef_global,
        "defined_exports": defined_exports,
        "reloc_syms": reloc_syms,
    }


def collect_exports_from_libs(lib_paths: list[pathlib.Path]) -> set[str]:
    exports: set[str] = set()
    seen: set[pathlib.Path] = set()
    for lp in lib_paths:
        files = [lp] if lp.is_file() else (sorted(lp.glob("*.so*")) if lp.is_dir() else [])
        for f in files:
            try:
                rf = f.resolve()
                if rf in seen or not rf.is_file():
                    continue
                seen.add(rf)
                hdr = rf.read_bytes()[:6]
                if len(hdr) < 6 or hdr[:4] != b"\x7fELF" or hdr[4] != 2 or hdr[5] != 1:
                    continue
                exports.update(inspect_elf64_so(rf)["defined_exports"])
            except Exception:
                continue
    return exports


def audit_so_dir(
    so_dir: pathlib.Path,
    *,
    recursive: bool = False,
    max_glibc: tuple[int, ...] = (2, 34),
    max_glibcxx: tuple[int, ...] = (3, 4, 29),
    max_cxxabi: tuple[int, ...] = (1, 3, 13),
    max_gcc: tuple[int, ...] = (12, 0, 0),
    allow_needed_prefixes: tuple[str, ...] = DEFAULT_DT_NEEDED_PREFIXES,
    check_needed_whitelist: bool = True,
    verify_lib_paths: list[pathlib.Path] | None = None,
    expect_count: int | None = None,
) -> tuple[bool, int, list[str]]:
    sos = sorted(so_dir.rglob("*.so") if recursive else so_dir.glob("*.so"))
    if not sos:
        return False, 0, [f"No .so files found in {so_dir}"]
    if expect_count is not None and len(sos) != int(expect_count):
        return False, len(sos), [f"Expected {expect_count} .so files in {so_dir}, found {len(sos)}"]

    target_exports: set[str] | None = None
    if verify_lib_paths:
        target_exports = collect_exports_from_libs(verify_lib_paths)
        if not target_exports:
            return False, len(sos), [f"No exported ELF64 symbols found in --verify-libs: {verify_lib_paths}"]

    failures: list[str] = []
    for so in sos:
        info = inspect_elf64_so(so)
        errs: list[str] = []
        if info["e_machine"] != 183 or info["e_type"] != 3:
            errs.append(f"ELF mismatch (e_type={info['e_type']}!=3, e_machine={info['e_machine']}!=183/AARCH64)")
        if info["rpath"] or info["runpath"]:
            errs.append(f"RPATH/RUNPATH={info['rpath'] + info['runpath']}")
        if check_needed_whitelist:
            bad = [n for n in info["needed"] if not any(n.startswith(p) for p in allow_needed_prefixes)]
            if bad:
                errs.append(f"unexpected DT_NEEDED={bad}")
        if "_ZSt21ios_base_library_initv" in info["reloc_syms"]:
            errs.append("LIVE RELOC to _ZSt21ios_base_library_initv (absent on Ubuntu 22.04 libstdc++.so.6.0.30)")

        versioned_sys: set[str] = set()
        for (lib_fn, _v), syms in info["syms_by_ver"].items():
            if lib_fn.startswith(("libc.so", "libm.so", "libdl.so", "librt.so", "libpthread.so", "libstdc++.so", "libgcc_s.so", "ld-linux")):
                versioned_sys.update(syms)

        for lib_fn, vname in info["ver_reqs"]:
            checks = (
                ("GLIBC_", max_glibc),
                ("GLIBCXX_", max_glibcxx),
                ("CXXABI_", max_cxxabi),
                ("GCC_", max_gcc),
            )
            matched = False
            for pfx, cap in checks:
                vt = _ver_tuple(vname, pfx)
                if vt is not None:
                    matched = True
                    if vt > cap:
                        syms = info["syms_by_ver"].get((lib_fn, vname), [])
                        errs.append(f"{lib_fn}:{vname} > {pfx}{'.'.join(map(str, cap))} syms={syms[:6]}")
                    break
            if not matched:
                syms = info["syms_by_ver"].get((lib_fn, vname), [])
                errs.append(f"UNKNOWN_VER_REQ {lib_fn}:{vname} syms={syms[:6]}")

        if target_exports is not None:
            unresolved = sorted(
                s for s in info["undef_global"]
                if s not in versioned_sys
                and s not in target_exports
                and not (s == "_ZSt21ios_base_library_initv" and s not in info["reloc_syms"])
            )
            if unresolved:
                errs.append(f"UNRESOLVED_IN_TARGET_LIBS({len(unresolved)})={unresolved[:6]}")
        if errs:
            failures.append(f"FAIL {so.relative_to(so_dir)}: " + " | ".join(errs))

    return (len(failures) == 0), len(sos), failures


def audit_launch_script(
    script_path: pathlib.Path,
    *,
    require_hard: list[str] | None = None,
) -> tuple[bool, list[str], list[str]]:
    raw = script_path.read_bytes()
    errors: list[str] = []
    warnings: list[str] = []
    if b"\r" in raw:
        errors.append(f"{script_path.name}: contains CR (\\r / CRLF); must be pure LF for Linux bash")
    text = raw.decode("utf-8", errors="replace")
    lines = text.splitlines()
    if not lines or not lines[0].startswith("#!"):
        warnings.append(f"{script_path.name}: missing shebang on line 1")

    soft_pat = re.compile(r'^\s*export\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*"?\$\{\1:-')
    soft_vars: dict[str, int] = {}
    for idx, ln in enumerate(lines, 1):
        m = soft_pat.match(ln)
        if m:
            soft_vars[m.group(1)] = idx

    for var in require_hard or []:
        if var in soft_vars:
            errors.append(
                f"{script_path.name}:L{soft_vars[var]} uses soft default `:-` for {var} "
                f"(base container presets will silently override it!)"
            )
    if "TASK_QUEUE_ENABLE" in soft_vars and "TASK_QUEUE_ENABLE" not in (require_hard or []):
        warnings.append(
            f"{script_path.name}:L{soft_vars['TASK_QUEUE_ENABLE']} uses soft default `:-` for TASK_QUEUE_ENABLE "
            "(note: official vLLM-Omni containers often preset TASK_QUEUE_ENABLE=1)"
        )
    return (len(errors) == 0), errors, warnings


def main() -> int:
    ap = argparse.ArgumentParser(description="Ascend ELF64 ABI + launch-script LF/env hard gate.")
    ap.add_argument("--so-dir", type=pathlib.Path, default=None, help="Directory of .so binaries to inspect.")
    ap.add_argument("--recursive", action="store_true", help="Recursively scan --so-dir for .so files.")
    ap.add_argument("--max-glibc", default="2.34")
    ap.add_argument("--max-glibcxx", default="3.4.29")
    ap.add_argument("--max-cxxabi", default="1.3.13")
    ap.add_argument("--max-gcc", default="12.0.0")
    ap.add_argument("--no-needed-whitelist", action="store_true", help="Skip DT_NEEDED prefix whitelist check.")
    ap.add_argument("--expect-count", type=int, default=None)
    ap.add_argument("--verify-libs", nargs="*", type=pathlib.Path, default=None)
    ap.add_argument("--check-script", type=pathlib.Path, default=None, help="Shell script (e.g. start.sh) to check.")
    ap.add_argument(
        "--require-hard",
        nargs="*",
        default=None,
        help="Env vars that MUST be hard-assigned (fail if using `:-` soft default) in --check-script.",
    )
    args = ap.parse_args()

    if args.so_dir is None and args.check_script is None:
        ap.error("Provide at least one of --so-dir or --check-script")

    all_ok = True

    if args.so_dir is not None:
        ok, n_so, fails = audit_so_dir(
            args.so_dir,
            recursive=args.recursive,
            max_glibc=tuple(int(x) for x in args.max_glibc.split(".")),
            max_glibcxx=tuple(int(x) for x in args.max_glibcxx.split(".")),
            max_cxxabi=tuple(int(x) for x in args.max_cxxabi.split(".")),
            max_gcc=tuple(int(x) for x in args.max_gcc.split(".")),
            check_needed_whitelist=not args.no_needed_whitelist,
            verify_lib_paths=args.verify_libs,
            expect_count=args.expect_count,
        )
        if ok:
            print(
                f"ELF_ABI_GATE_PASS: {n_so}/{n_so} .so in {args.so_dir} "
                f"(AARCH64/ET_DYN, GLIBC<={args.max_glibc}, GLIBCXX<={args.max_glibcxx}, "
                f"CXXABI<={args.max_cxxabi}, GCC<={args.max_gcc}, ZERO_RPATH, ZERO_IOS_BASE_RELOC)"
            )
        else:
            all_ok = False
            print(f"ELF_ABI_GATE_FAIL: {len(fails)}/{n_so} failed in {args.so_dir}:")
            for f in fails:
                print(" ", f)

    if args.check_script is not None:
        ok_s, errs_s, warns_s = audit_launch_script(args.check_script, require_hard=args.require_hard)
        for w in warns_s:
            print("SCRIPT_WARN:", w)
        if ok_s:
            print(f"SCRIPT_GATE_PASS: {args.check_script} (pure LF, required hard-assign checks passed)")
        else:
            all_ok = False
            print(f"SCRIPT_GATE_FAIL: {args.check_script}:")
            for e in errs_s:
                print(" ", e)

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
