#!/usr/bin/env bash
# Read an archive of the test sources on stdin, see docs/DS4_TMPFS.md.
set -euo pipefail
image=${TEST_IMAGE:?set TEST_IMAGE to a local x86-64 Linux image with bash and g++}
vol=$(docker volume create --driver local --opt type=tmpfs --opt device=tmpfs --opt o=size=16m,mode=0700,nosuid,nodev)
keeper=""
cleanup_ds4_test() {
    if [ -n "$keeper" ]; then docker rm -f "$keeper" >/dev/null; fi
    docker volume rm "$vol" >/dev/null
}
trap cleanup_ds4_test EXIT
opts=(--pull=never --network none --cpus=1 --memory=384m --memory-swap=384m
      --mount "type=volume,source=$vol,target=/ram,volume-nocopy" --entrypoint bash)
keeper=$(docker run -d "${opts[@]}" "$image" -ec "sleep 180")
docker run -i --rm "${opts[@]}" "$image" -ec '
    cd /tmp
    tar xf -
    flags=(-std=c++17 -Wall -Wextra -Werror -O1 -fsanitize=undefined -fno-sanitize-recover=all -Isrc/ds4)
    g++ "${flags[@]}" tests/ds4_cache_swap_test.cpp -o /tmp/swap
    /tmp/swap
    g++ "${flags[@]}" tests/ds4_tmpfs_test.cpp -o /ram/test
    /ram/test
    mkdir -m700 /ram/cache
    /ram/test seed /ram/cache
    du -h /ram/cache'
docker run --rm "${opts[@]}" "$image" -ec '/ram/test reuse /ram/cache && echo PASS-second-container'
