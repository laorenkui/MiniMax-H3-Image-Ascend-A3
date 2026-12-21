import os
import re
import subprocess


def _get_hcc_cpp_include(hcc):
    """Find libstdc++ headers matching CANN's AICPU cross-compiler."""
    compiler = os.path.join(hcc, "bin", "aarch64-target-linux-gnu-g++")
    try:
        version = subprocess.check_output(
            [compiler, "-dumpfullversion", "-dumpversion"],
            text=True,
            stderr=subprocess.PIPE,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError(
            f"Cannot query the HCC GCC version using {compiler}. "
            "Check ASCEND_TOOLKIT_HOME / ASCEND_HOME_PATH and the CANN HCC installation."
        ) from error
    if not re.fullmatch(r"\d+(?:\.\d+)*", version):
        raise RuntimeError(f"Unexpected HCC GCC version from {compiler}: {version!r}")

    cpp_root = os.path.join(hcc, "aarch64-target-linux-gnu", "include", "c++")
    # Some toolchains name the include directory with only the major version.
    # Prefer the full version, and never select a different installed GCC version.
    parts = version.split(".")
    while parts:
        include = os.path.join(cpp_root, ".".join(parts))
        if os.path.isfile(os.path.join(include, "cstddef")) and os.path.isfile(
            os.path.join(include, "aarch64-target-linux-gnu", "bits", "c++config.h")
        ):
            return include
        parts.pop()
    raise RuntimeError(
        f"Cannot find HCC C++ headers for GCC {version} under {cpp_root}. "
        "Check ASCEND_TOOLKIT_HOME / ASCEND_HOME_PATH and the CANN HCC installation."
    )
