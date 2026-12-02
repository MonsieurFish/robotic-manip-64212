#!/bin/bash
# Run a Python script in the python312 container with the host's Mesa EGL
# (llvmpipe, no GPU) bound in, so Drake's VTK renderer works headless:
#
#   ./render_env.sh make_collision_render.py
#
# The container has no libEGL. We bind the host's /usr/lib64 at /hostlib64 and
# put links to only the GL libraries (and their non-glibc dependencies) on
# LD_LIBRARY_PATH, so the container keeps its own glibc and libstdc++.
set -euo pipefail
cd "$(dirname "$0")"
CONTAINER=${CONTAINER:-/orcd/scratch/orcd/011/hglin/containers/python312}
LINKS=${HOSTGL_DIR:-${TMPDIR:-/tmp}/hostgl_$USER}
if ! command -v apptainer >/dev/null; then
    [ -f /etc/profile.d/modules.sh ] && source /etc/profile.d/modules.sh
    set +u; module load apptainer; set -u
fi

if [ ! -e "$LINKS/libEGL_mesa.so.0" ]; then
    mkdir -p "$LINKS"
    roots="/usr/lib64/libEGL.so.1 /usr/lib64/libEGL_mesa.so.0 /usr/lib64/libGLdispatch.so.0
           /usr/lib64/libGL.so.1 /usr/lib64/libGLX.so.0 /usr/lib64/dri/swrast_dri.so"
    for lib in $roots $(for r in $roots; do ldd "$r" | awk '$3 ~ /^\// {print $3}'; done | sort -u); do
        base=$(basename "$lib")
        case "$base" in   # leave glibc and the C++ runtime to the container
            libc.so*|libm.so*|libdl.so*|libpthread*|librt.so*|libstdc++*|libgcc_s*|ld-linux*|swrast_dri.so) continue ;;
        esac
        # keep the container's copy of anything it already has
        if apptainer exec "$CONTAINER" sh -c "[ -e /usr/lib/x86_64-linux-gnu/$base ] || [ -e /lib/x86_64-linux-gnu/$base ]" 2>/dev/null \
           && [[ "$base" != lib*GL* && "$base" != libEGL* && "$base" != libglapi* && "$base" != libgbm* ]]; then
            continue
        fi
        real=$(readlink -f "$lib")
        ln -sfn "/hostlib64/${real#/usr/lib64/}" "$LINKS/$base"
    done
    ln -sfn /hostlib64/libGL.so.1 "$LINKS/libOpenGL.so.0"   # host has no libOpenGL
fi

exec apptainer exec -B /usr/lib64:/hostlib64 -B /usr/share/glvnd:/usr/share/glvnd \
    --env "LD_LIBRARY_PATH=$LINKS,LIBGL_DRIVERS_PATH=/hostlib64/dri,__EGL_VENDOR_LIBRARY_DIRS=/usr/share/glvnd/egl_vendor.d,LP_NUM_THREADS=4" \
    "$CONTAINER" .venv/bin/python "$@"
