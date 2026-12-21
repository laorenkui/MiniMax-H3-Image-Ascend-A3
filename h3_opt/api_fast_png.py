"""Byte-compatible stored-deflate PNG and base64 JSON for the image endpoint."""

import asyncio
import ctypes
import hashlib
import os
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

from . import config


def _resolve_png_threads() -> int:
    try:
        return max(1, min(32, int(os.environ.get("H3_PNG_THREADS", "16"))))
    except ValueError:
        return 8


_PNG_THREADS = _resolve_png_threads()
_ENCODE_LOCK = threading.Lock()
_ENCODE_SEM_LOCK = threading.Lock()
_ENCODE_SEM = None
_ENCODE_SEM_CAP = 0
_C_LIB_LOCK = threading.Lock()
_C_LIB_LOADED = False
_C_LIB = None
_SCRATCH_POOL_LOCK = threading.Lock()
_SCRATCH_POOL = []
_MAX_SCRATCH_POOL = 4
_PYBYTES_API = None
_BLOCK = 65535
_IDAT = 8 << 20
_MODES = {"L": (0, 1), "RGB": (2, 3), "RGBA": (6, 4)}

_FAST_PNG_C_SRC = r"""
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#if !defined(_WIN32)
#include <unistd.h>
#endif
#if defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

static uint32_t crc_table[256];
static pthread_once_t crc_once = PTHREAD_ONCE_INIT;

static void init_crc_table_once(void) {
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = i;
        for (int k = 0; k < 8; ++k) c = (c & 1) ? (0xEDB88320U ^ (c >> 1)) : (c >> 1);
        crc_table[i] = c;
    }
}

/* =========================================================================
 * Persistent pthread worker pool (0 pthread_create/join per image,
 * deadlock-free under concurrent callers: caller also helps drain own job).
 * ========================================================================= */
typedef void (*PoolTaskFn)(void* arg, int idx);

typedef struct PoolJob {
    PoolTaskFn fn;
    void* arg;
    int total;
    int next_idx;
    int done_count;
    pthread_mutex_t mu;
    pthread_cond_t done_cv;
    struct PoolJob* next;
} PoolJob;

static pthread_mutex_t g_pool_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_pool_cv = PTHREAD_COND_INITIALIZER;
static PoolJob* g_job_head = NULL;
static PoolJob* g_job_tail = NULL;
static int g_pool_inited = 0;
#if !defined(_WIN32)
static pid_t g_pool_pid = 0;
#endif

static void* pool_worker_main(void* unused) {
    (void)unused;
    for (;;) {
        pthread_mutex_lock(&g_pool_mu);
        while (g_job_head == NULL) {
            pthread_cond_wait(&g_pool_cv, &g_pool_mu);
        }
        PoolJob* job = g_job_head;
        int idx = job->next_idx++;
        if (job->next_idx >= job->total) {
            g_job_head = job->next;
            if (g_job_head == NULL) g_job_tail = NULL;
            job->next = NULL;
        }
        pthread_mutex_unlock(&g_pool_mu);

        job->fn(job->arg, idx);

        pthread_mutex_lock(&job->mu);
        if (++job->done_count == job->total) {
            pthread_cond_signal(&job->done_cv);
        }
        pthread_mutex_unlock(&job->mu);
    }
    return NULL;
}

static void pool_ensure_init(void) {
#if !defined(_WIN32)
    pid_t cur_pid = getpid();
    if (g_pool_inited && g_pool_pid != cur_pid) {
        pthread_mutex_init(&g_pool_mu, NULL);
        pthread_cond_init(&g_pool_cv, NULL);
        g_job_head = NULL;
        g_job_tail = NULL;
        g_pool_inited = 0;
    }
#endif
    if (g_pool_inited) return;
    pthread_mutex_lock(&g_pool_mu);
    if (!g_pool_inited) {
        int n_workers = 8;
#if !defined(_WIN32) && defined(_SC_NPROCESSORS_ONLN)
        long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
        if (ncpu > 0) {
            if (ncpu < 4) n_workers = (int)ncpu;
            else if (ncpu <= 32) n_workers = (int)ncpu;
            else n_workers = 32;
        }
#endif
        for (int i = 0; i < n_workers; ++i) {
            pthread_t th;
            if (pthread_create(&th, NULL, pool_worker_main, NULL) == 0) {
                pthread_detach(th);
            }
        }
#if !defined(_WIN32)
        g_pool_pid = cur_pid;
#endif
        g_pool_inited = 1;
    }
    pthread_mutex_unlock(&g_pool_mu);
}

static void pool_run(PoolTaskFn fn, void* arg, int count) {
    if (count <= 0) return;
    if (count == 1) {
        fn(arg, 0);
        return;
    }
    pool_ensure_init();
    PoolJob job;
    job.fn = fn;
    job.arg = arg;
    job.total = count;
    job.next_idx = 0;
    job.done_count = 0;
    job.next = NULL;
    pthread_mutex_init(&job.mu, NULL);
    pthread_cond_init(&job.done_cv, NULL);

    pthread_mutex_lock(&g_pool_mu);
    if (g_job_tail != NULL) {
        g_job_tail->next = &job;
        g_job_tail = &job;
    } else {
        g_job_head = g_job_tail = &job;
    }
    pthread_cond_broadcast(&g_pool_cv);

    for (;;) {
        int idx = -1;
        if (job.next_idx < job.total) {
            idx = job.next_idx++;
            if (job.next_idx >= job.total) {
                PoolJob** pp = &g_job_head;
                PoolJob* prev = NULL;
                while (*pp != NULL) {
                    if (*pp == &job) {
                        *pp = job.next;
                        if (g_job_tail == &job) g_job_tail = prev;
                        job.next = NULL;
                        break;
                    }
                    prev = *pp;
                    pp = &(*pp)->next;
                }
            }
        }
        pthread_mutex_unlock(&g_pool_mu);
        if (idx < 0) break;

        fn(arg, idx);

        pthread_mutex_lock(&job.mu);
        int done = ++job.done_count;
        pthread_mutex_unlock(&job.mu);
        if (done == count) break;
        pthread_mutex_lock(&g_pool_mu);
    }

    pthread_mutex_lock(&job.mu);
    while (job.done_count < count) {
        pthread_cond_wait(&job.done_cv, &job.mu);
    }
    pthread_mutex_unlock(&job.mu);

    pthread_cond_destroy(&job.done_cv);
    pthread_mutex_destroy(&job.mu);
}

static inline uint32_t hw_crc32(uint32_t crc, const uint8_t* buf, size_t len) {
    crc = ~crc;
#if defined(__ARM_FEATURE_CRC32)
    while (len >= 8 && (((uintptr_t)buf) & 7)) {
        crc = __crc32b(crc, *buf++);
        --len;
    }
    const uint64_t* p64 = (const uint64_t*)buf;
    while (len >= 32) {
        crc = __crc32d(crc, p64[0]);
        crc = __crc32d(crc, p64[1]);
        crc = __crc32d(crc, p64[2]);
        crc = __crc32d(crc, p64[3]);
        p64 += 4;
        len -= 32;
    }
    while (len >= 8) {
        crc = __crc32d(crc, *p64++);
        len -= 8;
    }
    buf = (const uint8_t*)p64;
    while (len--) crc = __crc32b(crc, *buf++);
#else
    while (len--) crc = crc_table[(crc ^ *buf++) & 0xFF] ^ (crc >> 8);
#endif
    return ~crc;
}

static inline uint32_t fast_adler32_band(const uint8_t* pixels, int h_start, int h_end, int row_bytes) {
    uint32_t s1 = 1, s2 = 0;
    const uint32_t MOD = 65521U;
    for (int y = h_start; y < h_end; ++y) {
        /* Leading 0 filter byte for each PNG scanline; 5550-byte chunks keep s2 strictly < UINT32_MAX. */
        s2 += s1;
        const uint8_t* row = pixels + (size_t)y * (size_t)row_bytes;
        int rem = row_bytes;
        while (rem > 0) {
            int n = rem > 5550 ? 5550 : rem;
            rem -= n;
#if defined(__aarch64__)
            if (n >= 16) {
                static const uint8_t W_HI[8] = {16, 15, 14, 13, 12, 11, 10, 9};
                static const uint8_t W_LO[8] = {8, 7, 6, 5, 4, 3, 2, 1};
                uint8x8_t w_hi = vld1_u8(W_HI);
                uint8x8_t w_lo = vld1_u8(W_LO);
                uint32x4_t vs1 = vdupq_n_u32(0);
                uint32x4_t vs2 = vdupq_n_u32(0);
                uint32x4_t vps = vdupq_n_u32(0);
                uint32_t m = (uint32_t)(n >> 4);
                for (uint32_t k = 0; k < m; ++k) {
                    uint8x16_t v = vld1q_u8(row);
                    vps = vaddq_u32(vps, vs1);
                    vs1 = vpadalq_u16(vs1, vpaddlq_u8(v));
                    uint16x8_t w = vaddq_u16(vmull_u8(vget_low_u8(v), w_hi), vmull_u8(vget_high_u8(v), w_lo));
                    vs2 = vpadalq_u16(vs2, w);
                    row += 16;
                }
                uint64_t b_tot = (uint64_t)vaddvq_u32(vs1);
                uint64_t w_tot = (uint64_t)vaddvq_u32(vs2);
                uint64_t p_tot = (uint64_t)vaddvq_u32(vps);
                s2 = (uint32_t)(((uint64_t)s2 + 16ULL * (uint64_t)m * (uint64_t)s1 + 16ULL * p_tot + w_tot) % MOD);
                s1 = (uint32_t)(((uint64_t)s1 + b_tot) % MOD);
                n &= 15;
            }
#else
            while (n >= 16) {
                s1 += row[0];  s2 += s1; s1 += row[1];  s2 += s1;
                s1 += row[2];  s2 += s1; s1 += row[3];  s2 += s1;
                s1 += row[4];  s2 += s1; s1 += row[5];  s2 += s1;
                s1 += row[6];  s2 += s1; s1 += row[7];  s2 += s1;
                s1 += row[8];  s2 += s1; s1 += row[9];  s2 += s1;
                s1 += row[10]; s2 += s1; s1 += row[11]; s2 += s1;
                s1 += row[12]; s2 += s1; s1 += row[13]; s2 += s1;
                s1 += row[14]; s2 += s1; s1 += row[15]; s2 += s1;
                row += 16; n -= 16;
            }
#endif
            while (n >= 4) {
                s1 += row[0]; s2 += s1; s1 += row[1]; s2 += s1;
                s1 += row[2]; s2 += s1; s1 += row[3]; s2 += s1;
                row += 4; n -= 4;
            }
            while (n--) { s1 += *row++; s2 += s1; }
            s1 %= MOD; s2 %= MOD;
        }
        if (s2 >= MOD) s2 %= MOD;
    }
    return (s2 << 16) | s1;
}

static inline uint32_t adler32_combine_c(uint32_t a1, uint32_t a2, uint64_t len2) {
    const uint32_t MOD = 65521U;
    uint32_t rem = (uint32_t)(len2 % MOD);
    uint32_t s1 = (a1 & 0xFFFFU) + (a2 & 0xFFFFU) + MOD - 1U;
    uint32_t s2 = (uint32_t)(((uint64_t)rem * (a1 & 0xFFFFU)) % MOD) + (a1 >> 16) + (a2 >> 16) + MOD - rem;
    return ((s2 % MOD) << 16) | (s1 % MOD);
}

static uint32_t gf2_matrix_times(const uint32_t* mat, uint32_t vec) {
    uint32_t sum = 0U;
    while (vec) {
        if (vec & 1U) sum ^= *mat;
        vec >>= 1;
        mat++;
    }
    return sum;
}

static void gf2_matrix_square(uint32_t* square, const uint32_t* mat) {
    for (int n = 0; n < 32; ++n) {
        square[n] = gf2_matrix_times(mat, mat[n]);
    }
}

static uint32_t crc32_combine_c(uint32_t crc1, uint32_t crc2, uint64_t len2) {
    if (len2 == 0ULL) return crc1;
    uint32_t even[32], odd[32];
    odd[0] = 0xEDB88320U;
    uint32_t row = 1U;
    for (int n = 1; n < 32; ++n) {
        odd[n] = row;
        row <<= 1;
    }
    gf2_matrix_square(even, odd);
    gf2_matrix_square(odd, even);
    do {
        gf2_matrix_square(even, odd);
        if (len2 & 1ULL) crc1 = gf2_matrix_times(even, crc1);
        len2 >>= 1;
        if (len2 == 0ULL) break;
        gf2_matrix_square(odd, even);
        if (len2 & 1ULL) crc1 = gf2_matrix_times(odd, crc1);
        len2 >>= 1;
    } while (len2 != 0ULL);
    return crc1 ^ crc2;
}

static inline uint32_t fast_adler32_bytes(uint32_t adler, const uint8_t* buf, size_t len) {
    const uint32_t MOD = 65521U;
    uint32_t s1 = adler & 0xFFFFU;
    uint32_t s2 = (adler >> 16) & 0xFFFFU;
    while (len > 0) {
        size_t n = len > 5550U ? 5550U : len;
        len -= n;
#if defined(__aarch64__)
        if (n >= 16U) {
            static const uint8_t W_HI[8] = {16, 15, 14, 13, 12, 11, 10, 9};
            static const uint8_t W_LO[8] = {8, 7, 6, 5, 4, 3, 2, 1};
            uint8x8_t w_hi = vld1_u8(W_HI);
            uint8x8_t w_lo = vld1_u8(W_LO);
            uint32x4_t vs1 = vdupq_n_u32(0);
            uint32x4_t vs2 = vdupq_n_u32(0);
            uint32x4_t vps = vdupq_n_u32(0);
            uint32_t m = (uint32_t)(n >> 4);
            for (uint32_t k = 0; k < m; ++k) {
                uint8x16_t v = vld1q_u8(buf);
                vps = vaddq_u32(vps, vs1);
                vs1 = vpadalq_u16(vs1, vpaddlq_u8(v));
                uint16x8_t w = vaddq_u16(vmull_u8(vget_low_u8(v), w_hi), vmull_u8(vget_high_u8(v), w_lo));
                vs2 = vpadalq_u16(vs2, w);
                buf += 16;
            }
            uint64_t b_tot = (uint64_t)vaddvq_u32(vs1);
            uint64_t w_tot = (uint64_t)vaddvq_u32(vs2);
            uint64_t p_tot = (uint64_t)vaddvq_u32(vps);
            s2 = (uint32_t)(((uint64_t)s2 + 16ULL * (uint64_t)m * (uint64_t)s1 + 16ULL * p_tot + w_tot) % MOD);
            s1 = (uint32_t)(((uint64_t)s1 + b_tot) % MOD);
            n &= 15U;
        }
#else
        while (n >= 16U) {
            s1 += buf[0];  s2 += s1; s1 += buf[1];  s2 += s1;
            s1 += buf[2];  s2 += s1; s1 += buf[3];  s2 += s1;
            s1 += buf[4];  s2 += s1; s1 += buf[5];  s2 += s1;
            s1 += buf[6];  s2 += s1; s1 += buf[7];  s2 += s1;
            s1 += buf[8];  s2 += s1; s1 += buf[9];  s2 += s1;
            s1 += buf[10]; s2 += s1; s1 += buf[11]; s2 += s1;
            s1 += buf[12]; s2 += s1; s1 += buf[13]; s2 += s1;
            s1 += buf[14]; s2 += s1; s1 += buf[15]; s2 += s1;
            buf += 16; n -= 16U;
        }
#endif
        while (n >= 4U) {
            s1 += buf[0]; s2 += s1; s1 += buf[1]; s2 += s1;
            s1 += buf[2]; s2 += s1; s1 += buf[3]; s2 += s1;
            buf += 4; n -= 4U;
        }
        while (n--) { s1 += *buf++; s2 += s1; }
        s1 %= MOD; s2 %= MOD;
    }
    return (s2 << 16) | s1;
}

static inline void put_be32(uint8_t* p, uint32_t v) {
    p[0] = (uint8_t)(v >> 24); p[1] = (uint8_t)(v >> 16);
    p[2] = (uint8_t)(v >> 8);  p[3] = (uint8_t)(v);
}

uint64_t png_stored_size(int w, int h, int channels) {
    uint64_t raw_size = (uint64_t)h * (uint64_t)(1 + w * channels);
    uint64_t blocks = (raw_size + 65534ULL) / 65535ULL;
    if (blocks == 0) blocks = 1;
    uint64_t stream_size = 2ULL + raw_size + 5ULL * blocks + 4ULL;
    uint64_t idat_cap = 8ULL << 20;
    uint64_t count = (stream_size + idat_cap - 1ULL) / idat_cap;
    return 8ULL + 25ULL + stream_size + 12ULL * count + 12ULL;
}

static inline void copy_raw_slice(uint8_t* dst, const uint8_t* pixels, int row_bytes, uint64_t raw_pos, uint64_t len) {
    uint64_t filt_row = (uint64_t)(row_bytes + 1);
    while (len > 0) {
        uint64_t y = raw_pos / filt_row;
        uint64_t x = raw_pos % filt_row;
        if (x == 0) { *dst++ = 0; raw_pos++; len--; }
        else {
            uint64_t avail = filt_row - x;
            uint64_t take = len < avail ? len : avail;
            memcpy(dst, pixels + y * (uint64_t)row_bytes + (x - 1), take);
            dst += take; raw_pos += take; len -= take;
        }
    }
}

static inline void fill_stream_slice(
    uint8_t* dst, const uint8_t* pixels, int row_bytes,
    uint64_t raw_size, uint64_t blocks, uint64_t trailer_at,
    const uint8_t trailer[4], uint64_t pos, uint64_t stop
) {
    uint64_t written = 0;
    while (pos < stop) {
        if (pos < 2ULL) {
            static const uint8_t hdr[2] = {0x78, 0x01};
            uint64_t take = (2ULL - pos) < (stop - pos) ? (2ULL - pos) : (stop - pos);
            memcpy(dst + written, hdr + pos, take);
            written += take; pos += take;
        } else if (pos >= trailer_at) {
            uint64_t off = pos - trailer_at;
            uint64_t take = (4ULL - off) < (stop - pos) ? (4ULL - off) : (stop - pos);
            memcpy(dst + written, trailer + off, take);
            written += take; pos += take;
        } else {
            uint64_t rel = pos - 2ULL;
            uint64_t blk = rel / 65540ULL;
            uint64_t loc = rel % 65540ULL;
            uint64_t bstart = blk * 65535ULL;
            uint64_t blen = (raw_size - bstart) < 65535ULL ? (raw_size - bstart) : 65535ULL;
            if (loc < 5ULL) {
                uint8_t bhdr[5];
                bhdr[0] = (blk == blocks - 1ULL) ? 1 : 0;
                uint16_t l16 = (uint16_t)blen;
                uint16_t nl16 = (uint16_t)(l16 ^ 0xFFFFU);
                bhdr[1] = (uint8_t)(l16 & 0xFF); bhdr[2] = (uint8_t)(l16 >> 8);
                bhdr[3] = (uint8_t)(nl16 & 0xFF); bhdr[4] = (uint8_t)(nl16 >> 8);
                uint64_t take = (5ULL - loc) < (stop - pos) ? (5ULL - loc) : (stop - pos);
                memcpy(dst + written, bhdr + loc, take);
                written += take; pos += take;
            } else {
                uint64_t rloc = loc - 5ULL;
                uint64_t take = (blen - rloc) < (stop - pos) ? (blen - rloc) : (stop - pos);
                copy_raw_slice(dst + written, pixels, row_bytes, bstart + rloc, take);
                written += take; pos += take;
            }
        }
    }
}

static inline void fill_stream_slice_adler(
    uint8_t* dst, const uint8_t* pixels, int row_bytes,
    uint64_t raw_size, uint64_t blocks, uint64_t trailer_at,
    const uint8_t trailer[4], uint64_t pos, uint64_t stop,
    uint32_t* io_adler, uint64_t* io_raw_len
) {
    uint64_t written = 0;
    uint32_t adl = *io_adler;
    uint64_t rlen = *io_raw_len;
    while (pos < stop) {
        if (pos < 2ULL) {
            static const uint8_t hdr[2] = {0x78, 0x01};
            uint64_t take = (2ULL - pos) < (stop - pos) ? (2ULL - pos) : (stop - pos);
            memcpy(dst + written, hdr + pos, take);
            written += take; pos += take;
        } else if (pos >= trailer_at) {
            uint64_t off = pos - trailer_at;
            uint64_t take = (4ULL - off) < (stop - pos) ? (4ULL - off) : (stop - pos);
            memcpy(dst + written, trailer + off, take);
            written += take; pos += take;
        } else {
            uint64_t rel = pos - 2ULL;
            uint64_t blk = rel / 65540ULL;
            uint64_t loc = rel % 65540ULL;
            uint64_t bstart = blk * 65535ULL;
            uint64_t blen = (raw_size - bstart) < 65535ULL ? (raw_size - bstart) : 65535ULL;
            if (loc < 5ULL) {
                uint8_t bhdr[5];
                bhdr[0] = (blk == blocks - 1ULL) ? 1 : 0;
                uint16_t l16 = (uint16_t)blen;
                uint16_t nl16 = (uint16_t)(l16 ^ 0xFFFFU);
                bhdr[1] = (uint8_t)(l16 & 0xFF); bhdr[2] = (uint8_t)(l16 >> 8);
                bhdr[3] = (uint8_t)(nl16 & 0xFF); bhdr[4] = (uint8_t)(nl16 >> 8);
                uint64_t take = (5ULL - loc) < (stop - pos) ? (5ULL - loc) : (stop - pos);
                memcpy(dst + written, bhdr + loc, take);
                written += take; pos += take;
            } else {
                uint64_t rloc = loc - 5ULL;
                uint64_t take = (blen - rloc) < (stop - pos) ? (blen - rloc) : (stop - pos);
                copy_raw_slice(dst + written, pixels, row_bytes, bstart + rloc, take);
                adl = fast_adler32_bytes(adl, dst + written, (size_t)take);
                rlen += take;
                written += take; pos += take;
            }
        }
    }
    *io_adler = adl;
    *io_raw_len = rlen;
}

typedef struct {
    const uint8_t* pixels;
    int h, row_bytes, nt;
    uint32_t adlers[32];
} AdlerBatch;

static void adler_task_fn(void* arg, int t) {
    AdlerBatch* b = (AdlerBatch*)arg;
    int y0 = (b->h * t) / b->nt;
    int y1 = (b->h * (t + 1)) / b->nt;
    b->adlers[t] = fast_adler32_band(b->pixels, y0, y1, b->row_bytes);
}

static uint32_t compute_adler_parallel(const uint8_t* pixels, int h, int row_bytes, int nt) {
    uint64_t filt_row = (uint64_t)(row_bytes + 1);
    AdlerBatch ab;
    ab.pixels = pixels;
    ab.h = h;
    ab.row_bytes = row_bytes;
    ab.nt = nt;
    pool_run(adler_task_fn, &ab, nt);
    uint32_t checksum = 1;
    for (int t = 0; t < nt; ++t) {
        int y0 = (h * t) / nt;
        int y1 = (h * (t + 1)) / nt;
        checksum = adler32_combine_c(checksum, ab.adlers[t], (uint64_t)(y1 - y0) * filt_row);
    }
    return checksum;
}

typedef struct {
    const uint8_t* pixels;
    uint8_t* out;
    int row_bytes, ni;
    uint64_t raw_size, blocks, trailer_at, stream_size, idat_cap, count;
    uint8_t trailer[4];
} IdatBatch;

static void idat_task_fn(void* arg, int t) {
    IdatBatch* b = (IdatBatch*)arg;
    uint64_t i0 = (b->count * (uint64_t)t) / (uint64_t)b->ni;
    uint64_t i1 = (b->count * (uint64_t)(t + 1)) / (uint64_t)b->ni;
    for (uint64_t i = i0; i < i1; ++i) {
        uint64_t pos = i * b->idat_cap;
        uint64_t stop = pos + b->idat_cap;
        if (stop > b->stream_size) stop = b->stream_size;
        uint64_t payload_len = stop - pos;
        uint8_t* chunk = b->out + 33ULL + i * (b->idat_cap + 12ULL);
        put_be32(chunk, (uint32_t)payload_len);
        memcpy(chunk + 4, "IDAT", 4);
        fill_stream_slice(
            chunk + 8, b->pixels, b->row_bytes,
            b->raw_size, b->blocks, b->trailer_at, b->trailer, pos, stop
        );
        uint32_t crc = hw_crc32(0, chunk + 4, 4 + payload_len);
        put_be32(chunk + 8 + payload_len, crc);
    }
}

void encode_png_fast(const uint8_t* pixels, int w, int h, int channels, int color_type, uint8_t* out, int n_threads) {
    pthread_once(&crc_once, init_crc_table_once);
    int row_bytes = w * channels;
    uint64_t filt_row = (uint64_t)(row_bytes + 1);
    uint64_t raw_size = (uint64_t)h * filt_row;
    uint64_t blocks = (raw_size + 65534ULL) / 65535ULL;
    if (blocks == 0) blocks = 1;
    uint64_t trailer_at = 2ULL + raw_size + 5ULL * blocks;
    uint64_t stream_size = trailer_at + 4ULL;
    uint64_t idat_cap = 8ULL << 20;
    uint64_t count = (stream_size + idat_cap - 1ULL) / idat_cap;

    int nt = n_threads > 0 ? n_threads : 8;
    if (nt > 32) nt = 32;
    if (nt > h) nt = h;
    if (raw_size < 262144ULL) nt = 1;

    uint32_t checksum = compute_adler_parallel(pixels, h, row_bytes, nt);
    uint8_t trailer[4];
    put_be32(trailer, checksum);

    static const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    memcpy(out, sig, 8);
    put_be32(out + 8, 13);
    memcpy(out + 12, "IHDR", 4);
    put_be32(out + 16, (uint32_t)w);
    put_be32(out + 20, (uint32_t)h);
    out[24] = 8; out[25] = (uint8_t)color_type; out[26] = 0; out[27] = 0; out[28] = 0;
    put_be32(out + 29, hw_crc32(0, out + 12, 17));

    uint64_t total_size = 33ULL + stream_size + 12ULL * count + 12ULL;
    uint8_t* iend = out + total_size - 12ULL;
    put_be32(iend, 0);
    memcpy(iend + 4, "IEND", 4);
    put_be32(iend + 8, hw_crc32(0, iend + 4, 4));

    int ni = (int)count < nt ? (int)count : nt;
    if (ni < 1) ni = 1;
    IdatBatch ib;
    ib.pixels = pixels; ib.out = out; ib.row_bytes = row_bytes; ib.ni = ni;
    ib.raw_size = raw_size; ib.blocks = blocks; ib.trailer_at = trailer_at;
    ib.stream_size = stream_size; ib.idat_cap = idat_cap; ib.count = count;
    memcpy(ib.trailer, trailer, 4);
    pool_run(idat_task_fn, &ib, ni);
}

static const char B64_LUT[64] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

static inline void b64_encode_triples(const uint8_t* src, uint64_t triples, uint8_t* dst) {
    uint64_t t = 0;
#if defined(__aarch64__)
    if (triples >= 16ULL) {
        const uint8x16x4_t lut = {{
            vld1q_u8((const uint8_t*)B64_LUT),
            vld1q_u8((const uint8_t*)B64_LUT + 16),
            vld1q_u8((const uint8_t*)B64_LUT + 32),
            vld1q_u8((const uint8_t*)B64_LUT + 48),
        }};
        const uint8x16_t m63 = vdupq_n_u8(63);
        for (; t + 16ULL <= triples; t += 16ULL) {
            uint8x16x3_t in = vld3q_u8(src + t * 3ULL);
            uint8x16_t i0 = vshrq_n_u8(in.val[0], 2);
            uint8x16_t i1 = vandq_u8(vorrq_u8(vshlq_n_u8(in.val[0], 4), vshrq_n_u8(in.val[1], 4)), m63);
            uint8x16_t i2 = vandq_u8(vorrq_u8(vshlq_n_u8(in.val[1], 2), vshrq_n_u8(in.val[2], 6)), m63);
            uint8x16_t i3 = vandq_u8(in.val[2], m63);
            uint8x16x4_t out;
            out.val[0] = vqtbl4q_u8(lut, i0);
            out.val[1] = vqtbl4q_u8(lut, i1);
            out.val[2] = vqtbl4q_u8(lut, i2);
            out.val[3] = vqtbl4q_u8(lut, i3);
            vst4q_u8(dst + t * 4ULL, out);
        }
    }
#endif
    for (; t + 4ULL <= triples; t += 4ULL) {
        const uint8_t* s = src + t * 3ULL;
        uint8_t* d = dst + t * 4ULL;
        uint32_t v0 = ((uint32_t)s[0] << 16) | ((uint32_t)s[1] << 8) | (uint32_t)s[2];
        uint32_t v1 = ((uint32_t)s[3] << 16) | ((uint32_t)s[4] << 8) | (uint32_t)s[5];
        uint32_t v2 = ((uint32_t)s[6] << 16) | ((uint32_t)s[7] << 8) | (uint32_t)s[8];
        uint32_t v3 = ((uint32_t)s[9] << 16) | ((uint32_t)s[10] << 8) | (uint32_t)s[11];
        d[0]  = (uint8_t)B64_LUT[(v0 >> 18) & 63U]; d[1]  = (uint8_t)B64_LUT[(v0 >> 12) & 63U];
        d[2]  = (uint8_t)B64_LUT[(v0 >> 6) & 63U];  d[3]  = (uint8_t)B64_LUT[v0 & 63U];
        d[4]  = (uint8_t)B64_LUT[(v1 >> 18) & 63U]; d[5]  = (uint8_t)B64_LUT[(v1 >> 12) & 63U];
        d[6]  = (uint8_t)B64_LUT[(v1 >> 6) & 63U];  d[7]  = (uint8_t)B64_LUT[v1 & 63U];
        d[8]  = (uint8_t)B64_LUT[(v2 >> 18) & 63U]; d[9]  = (uint8_t)B64_LUT[(v2 >> 12) & 63U];
        d[10] = (uint8_t)B64_LUT[(v2 >> 6) & 63U];  d[11] = (uint8_t)B64_LUT[v2 & 63U];
        d[12] = (uint8_t)B64_LUT[(v3 >> 18) & 63U]; d[13] = (uint8_t)B64_LUT[(v3 >> 12) & 63U];
        d[14] = (uint8_t)B64_LUT[(v3 >> 6) & 63U];  d[15] = (uint8_t)B64_LUT[v3 & 63U];
    }
    for (; t < triples; ++t) {
        const uint8_t* s = src + t * 3ULL;
        uint8_t* d = dst + t * 4ULL;
        uint32_t v = ((uint32_t)s[0] << 16) | ((uint32_t)s[1] << 8) | (uint32_t)s[2];
        d[0] = (uint8_t)B64_LUT[(v >> 18) & 63U];
        d[1] = (uint8_t)B64_LUT[(v >> 12) & 63U];
        d[2] = (uint8_t)B64_LUT[(v >> 6) & 63U];
        d[3] = (uint8_t)B64_LUT[v & 63U];
    }
}

typedef struct {
    const uint8_t* src;
    uint8_t* dst;
    uint64_t triples;
    int nt;
} B64Batch;

static void b64_task_fn(void* arg, int t) {
    B64Batch* b = (B64Batch*)arg;
    uint64_t t0 = (b->triples * (uint64_t)t) / (uint64_t)b->nt;
    uint64_t t1 = (b->triples * (uint64_t)(t + 1)) / (uint64_t)b->nt;
    b64_encode_triples(b->src + t0 * 3ULL, t1 - t0, b->dst + t0 * 4ULL);
}

void base64_encode_fast(const uint8_t* src, uint64_t n, uint8_t* dst, int n_threads) {
    uint64_t triples = n / 3ULL;
    uint64_t n3 = triples * 3ULL;
    int nt = n_threads > 0 ? n_threads : 8;
    if (nt > 32) nt = 32;
    if (n < 262144ULL) nt = 1;
    B64Batch bb;
    bb.src = src; bb.dst = dst; bb.triples = triples; bb.nt = nt;
    pool_run(b64_task_fn, &bb, nt);

    uint64_t rem = n - n3;
    uint64_t di = triples * 4ULL;
    if (rem == 1) {
        uint32_t v = (uint32_t)src[n3] << 16;
        dst[di] = (uint8_t)B64_LUT[(v >> 18) & 63U];
        dst[di + 1] = (uint8_t)B64_LUT[(v >> 12) & 63U];
        dst[di + 2] = '='; dst[di + 3] = '=';
    } else if (rem == 2) {
        uint32_t v = ((uint32_t)src[n3] << 16) | ((uint32_t)src[n3 + 1] << 8);
        dst[di] = (uint8_t)B64_LUT[(v >> 18) & 63U];
        dst[di + 1] = (uint8_t)B64_LUT[(v >> 12) & 63U];
        dst[di + 2] = (uint8_t)B64_LUT[(v >> 6) & 63U];
        dst[di + 3] = '=';
    }
}

/* =========================================================================
 * Fused L1-hot PNG + HW CRC32 + Base64 directly into destination buffer:
 * zero intermediate 50 MB PNG scratch buffer, single pixel read pass.
 * ========================================================================= */
typedef struct {
    uint8_t* b64_out;
    uint64_t chunk_start;
    uint64_t head_rem;
    uint64_t png_off;
    uint8_t* head_buf;
    uint8_t carry[3];
    int carry_len;
} ChunkB64Emitter;

static inline void emitter_init(ChunkB64Emitter* em, uint8_t* b64_out, uint64_t chunk_start, uint8_t* head_buf) {
    em->b64_out = b64_out;
    em->chunk_start = chunk_start;
    em->head_rem = (3ULL - (chunk_start % 3ULL)) % 3ULL;
    em->png_off = chunk_start;
    em->head_buf = head_buf;
    em->carry_len = 0;
}

static inline void emitter_feed(ChunkB64Emitter* em, const uint8_t* data, uint64_t len) {
    uint64_t aligned_start = em->chunk_start + em->head_rem;
    while (len > 0 && em->png_off < aligned_start) {
        em->head_buf[em->png_off - em->chunk_start] = *data++;
        em->png_off++;
        len--;
    }
    if (len == 0) return;
    if (em->carry_len > 0) {
        while (len > 0 && em->carry_len < 3) {
            em->carry[em->carry_len++] = *data++;
            len--;
        }
        if (em->carry_len == 3) {
            b64_encode_triples(em->carry, 1ULL, em->b64_out + (em->png_off / 3ULL) * 4ULL);
            em->png_off += 3ULL;
            em->carry_len = 0;
        }
        if (len == 0) return;
    }
    uint64_t triples = len / 3ULL;
    if (triples > 0) {
        b64_encode_triples(data, triples, em->b64_out + (em->png_off / 3ULL) * 4ULL);
        uint64_t take = triples * 3ULL;
        data += take;
        em->png_off += take;
        len -= take;
    }
    while (len > 0) {
        em->carry[em->carry_len++] = *data++;
        len--;
    }
}

typedef struct {
    const uint8_t* pixels;
    uint8_t* b64_out;
    uint8_t (*heads)[4];
    uint8_t (*tails)[4];
    int row_bytes, ni;
    uint64_t raw_size, blocks, trailer_at, stream_size, idat_cap, count;
    uint8_t trailer[4];
} FusedIdatBatch;

static void fused_idat_b64_task_fn(void* arg, int t) {
    FusedIdatBatch* b = (FusedIdatBatch*)arg;
    uint64_t i0 = (b->count * (uint64_t)t) / (uint64_t)b->ni;
    uint64_t i1 = (b->count * (uint64_t)(t + 1)) / (uint64_t)b->ni;
    /* 48 KB L1-hot strip buffer on stack (multiple of 3). */
    uint8_t strip[49152];
    for (uint64_t i = i0; i < i1; ++i) {
        uint64_t pos = i * b->idat_cap;
        uint64_t stop = pos + b->idat_cap;
        if (stop > b->stream_size) stop = b->stream_size;
        uint64_t payload_len = stop - pos;
        uint64_t chunk_start = 33ULL + i * (b->idat_cap + 12ULL);

        ChunkB64Emitter em;
        emitter_init(&em, b->b64_out, chunk_start, b->heads[i]);

        uint8_t chdr[8];
        put_be32(chdr, (uint32_t)payload_len);
        memcpy(chdr + 4, "IDAT", 4);
        uint32_t crc = hw_crc32(0, chdr + 4, 4);
        emitter_feed(&em, chdr, 8ULL);

        while (pos < stop) {
            uint64_t take = (stop - pos) < (uint64_t)sizeof(strip) ? (stop - pos) : (uint64_t)sizeof(strip);
            fill_stream_slice(
                strip, b->pixels, b->row_bytes,
                b->raw_size, b->blocks, b->trailer_at, b->trailer, pos, pos + take
            );
            crc = hw_crc32(crc, strip, (size_t)take);
            emitter_feed(&em, strip, take);
            pos += take;
        }

        uint8_t crc_b[4];
        put_be32(crc_b, crc);
        emitter_feed(&em, crc_b, 4ULL);

        for (int k = 0; k < em.carry_len; ++k) {
            b->tails[i][k] = em.carry[k];
        }
    }
}

typedef struct {
    uint64_t idat_idx;
    uint64_t sub_pos;
    uint64_t sub_stop;
    uint64_t png_start;
    uint64_t payload_len;
    int is_first_sub;
    int is_last_sub;
    uint32_t out_adler;
    uint64_t out_raw_len;
    uint32_t out_crc;
    uint64_t out_crc_len;
    uint8_t out_carry[3];
    int out_carry_len;
    uint64_t out_png_off;
} SinglePassSubTask;

typedef struct {
    const uint8_t* pixels;
    uint8_t* b64_out;
    uint8_t (*heads)[4];
    int row_bytes;
    uint64_t raw_size, blocks, trailer_at;
    SinglePassSubTask* tasks;
} SinglePassBatch;

static void single_pass_sub_fn(void* arg, int idx) {
    SinglePassBatch* b = (SinglePassBatch*)arg;
    SinglePassSubTask* tk = &b->tasks[idx];
    uint8_t strip[49152];
    static const uint8_t zero_trailer[4] = {0, 0, 0, 0};

    ChunkB64Emitter em;
    emitter_init(&em, b->b64_out, tk->png_start, tk->is_first_sub ? b->heads[tk->idat_idx] : NULL);

    uint32_t crc = 0U;
    uint64_t crc_len = 0ULL;
    if (tk->is_first_sub) {
        uint8_t chdr[8];
        put_be32(chdr, (uint32_t)tk->payload_len);
        memcpy(chdr + 4, "IDAT", 4);
        crc = hw_crc32(0U, chdr + 4, 4U);
        crc_len = 4ULL;
        emitter_feed(&em, chdr, 8ULL);
    }

    uint32_t adl = 1U;
    uint64_t rlen = 0ULL;
    uint64_t pos = tk->sub_pos;
    uint64_t stop = tk->sub_stop;
    while (pos < stop) {
        uint64_t take = (stop - pos) < (uint64_t)sizeof(strip) ? (stop - pos) : (uint64_t)sizeof(strip);
        fill_stream_slice_adler(
            strip, b->pixels, b->row_bytes,
            b->raw_size, b->blocks, b->trailer_at, zero_trailer,
            pos, pos + take, &adl, &rlen
        );
        crc = hw_crc32(crc, strip, (size_t)take);
        crc_len += take;
        emitter_feed(&em, strip, take);
        pos += take;
    }

    tk->out_adler = adl;
    tk->out_raw_len = rlen;
    tk->out_crc = crc;
    tk->out_crc_len = crc_len;
    tk->out_carry_len = em.carry_len;
    tk->out_png_off = em.png_off;
    for (int k = 0; k < em.carry_len; ++k) tk->out_carry[k] = em.carry[k];
}

typedef struct {
    const uint8_t* pixels;
    uint8_t* b64_buf;
    uint64_t base_png_off;
    int row_bytes;
    uint64_t raw_size, blocks, trailer_at;
    uint64_t sub_pos[32];
    uint64_t sub_stop[32];
    uint64_t sub_png_off[32];
    uint32_t sub_adler[32];
    uint64_t sub_raw_len[32];
    uint32_t sub_crc[32];
    uint64_t sub_crc_len[32];
    uint8_t last_carry[3];
    int last_carry_len;
    uint64_t last_png_off;
    int n_sub;
    int first_has_prefix;
    uint8_t prefix_buf[64];
    int prefix_len;
} StreamChunkBatch;

static void stream_chunk_sub_fn(void* arg, int s) {
    StreamChunkBatch* b = (StreamChunkBatch*)arg;
    uint8_t strip[49152];
    static const uint8_t zero_trailer[4] = {0, 0, 0, 0};

    ChunkB64Emitter em;
    uint64_t start_off = b->sub_png_off[s];
    em.b64_out = b->b64_buf;
    em.chunk_start = start_off;
    em.head_rem = 0ULL;
    em.png_off = start_off - b->base_png_off;
    em.head_buf = NULL;
    em.carry_len = 0;
    /* Note: base_png_off is guaranteed % 3 == 0 and start_off >= base_png_off is % 3 == 0! */

    uint32_t crc = 0U;
    uint64_t crc_len = 0ULL;
    if (s == 0 && b->first_has_prefix) {
        emitter_feed(&em, b->prefix_buf, (uint64_t)b->prefix_len);
        /* The last 4 bytes of prefix_buf are always "IDAT". */
        crc = hw_crc32(0U, b->prefix_buf + (b->prefix_len - 4), 4U);
        crc_len = 4ULL;
    }

    uint32_t adl = 1U;
    uint64_t rlen = 0ULL;
    uint64_t pos = b->sub_pos[s];
    uint64_t stop = b->sub_stop[s];
    while (pos < stop) {
        uint64_t take = (stop - pos) < (uint64_t)sizeof(strip) ? (stop - pos) : (uint64_t)sizeof(strip);
        fill_stream_slice_adler(
            strip, b->pixels, b->row_bytes,
            b->raw_size, b->blocks, b->trailer_at, zero_trailer,
            pos, pos + take, &adl, &rlen
        );
        crc = hw_crc32(crc, strip, (size_t)take);
        crc_len += take;
        emitter_feed(&em, strip, take);
        pos += take;
    }

    b->sub_adler[s] = adl;
    b->sub_raw_len[s] = rlen;
    b->sub_crc[s] = crc;
    b->sub_crc_len[s] = crc_len;
    if (s == b->n_sub - 1) {
        b->last_carry_len = em.carry_len;
        b->last_png_off = em.png_off;
        for (int k = 0; k < em.carry_len; ++k) b->last_carry[k] = em.carry[k];
    }
}

/*
 * Encode one 8 MiB IDAT chunk (chunk_idx in 0..count-1) using up to nt threads in a single pass,
 * emitting exact contiguous Base64 bytes into b64_buf while advancing (io_adler, io_carry).
 * Requires trailer_at / idat_cap == (stream_size - 1) / idat_cap (checked by caller).
 * Returns number of Base64 bytes written, or -1 on unsupported geometry.
 */
int64_t encode_png_b64_chunk(
    const uint8_t* pixels, int w, int h, int channels, int color_type,
    uint64_t chunk_idx, uint8_t* b64_buf, int n_threads,
    uint32_t* io_adler, uint8_t* io_carry, int* io_carry_len
) {
    pthread_once(&crc_once, init_crc_table_once);
    int row_bytes = w * channels;
    uint64_t filt_row = (uint64_t)(row_bytes + 1);
    uint64_t raw_size = (uint64_t)h * filt_row;
    uint64_t blocks = (raw_size + 65534ULL) / 65535ULL;
    if (blocks == 0) blocks = 1;
    uint64_t trailer_at = 2ULL + raw_size + 5ULL * blocks;
    uint64_t stream_size = trailer_at + 4ULL;
    uint64_t idat_cap = 8ULL << 20;
    uint64_t count = (stream_size + idat_cap - 1ULL) / idat_cap;
    if (chunk_idx >= count) return -1;
    if ((trailer_at / idat_cap) != ((stream_size - 1ULL) / idat_cap)) return -1;

    uint64_t pos = chunk_idx * idat_cap;
    uint64_t stop = pos + idat_cap;
    if (stop > stream_size) stop = stream_size;
    int is_last_chunk = (chunk_idx == count - 1ULL);
    uint64_t data_end = is_last_chunk ? trailer_at : stop;
    uint64_t payload_len = stop - pos;
    uint64_t data_len = data_end - pos;

    int nt = n_threads > 0 ? n_threads : 8;
    if (nt > 16) nt = 16;
    if (data_len < 262144ULL) nt = 1;

    StreamChunkBatch sc;
    memset(&sc, 0, sizeof(sc));
    sc.pixels = pixels;
    sc.b64_buf = b64_buf;
    sc.row_bytes = row_bytes;
    sc.raw_size = raw_size;
    sc.blocks = blocks;
    sc.trailer_at = trailer_at;

    int in_clen = *io_carry_len;
    int plen = 0;
    for (int k = 0; k < in_clen; ++k) sc.prefix_buf[plen++] = io_carry[k];
    if (chunk_idx == 0ULL) {
        static const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
        memcpy(sc.prefix_buf + plen, sig, 8);
        put_be32(sc.prefix_buf + plen + 8, 13);
        memcpy(sc.prefix_buf + plen + 12, "IHDR", 4);
        put_be32(sc.prefix_buf + plen + 16, (uint32_t)w);
        put_be32(sc.prefix_buf + plen + 20, (uint32_t)h);
        sc.prefix_buf[plen + 24] = 8;
        sc.prefix_buf[plen + 25] = (uint8_t)color_type;
        sc.prefix_buf[plen + 26] = 0;
        sc.prefix_buf[plen + 27] = 0;
        sc.prefix_buf[plen + 28] = 0;
        put_be32(sc.prefix_buf + plen + 29, hw_crc32(0U, sc.prefix_buf + plen + 12, 17U));
        plen += 33;
    }
    put_be32(sc.prefix_buf + plen, (uint32_t)payload_len);
    memcpy(sc.prefix_buf + plen + 4, "IDAT", 4);
    plen += 8;
    sc.first_has_prefix = 1;
    sc.prefix_len = plen;
    sc.base_png_off = 0ULL;

    int n_sub = nt;
    if (n_sub > 16) n_sub = 16;
    if (data_len < (uint64_t)n_sub * 65536ULL) {
        n_sub = (int)(data_len / 65536ULL);
        if (n_sub < 1) n_sub = 1;
    }

    /* Partition [pos, data_end) into n_sub slices with every internal cut at (plen + rel) % 3 == 0. */
    uint64_t cuts[17];
    cuts[0] = 0ULL;
    int actual_sub = 0;
    for (int s = 1; s < n_sub; ++s) {
        uint64_t target = (data_len * (uint64_t)s) / (uint64_t)n_sub;
        uint64_t rem = ((uint64_t)plen + target) % 3ULL;
        if (rem != 0ULL) target += (3ULL - rem);
        if (target > cuts[actual_sub] && target < data_len) {
            cuts[++actual_sub] = target;
        }
    }
    cuts[++actual_sub] = data_len;
    sc.n_sub = actual_sub;
    for (int s = 0; s < actual_sub; ++s) {
        sc.sub_pos[s] = pos + cuts[s];
        sc.sub_stop[s] = pos + cuts[s + 1];
        sc.sub_png_off[s] = (s == 0) ? 0ULL : ((uint64_t)plen + cuts[s]);
    }

    pool_run(stream_chunk_sub_fn, &sc, actual_sub);

    uint32_t adl = *io_adler;
    uint32_t crc = sc.sub_crc[0];
    for (int s = 0; s < actual_sub; ++s) {
        adl = adler32_combine_c(adl, sc.sub_adler[s], sc.sub_raw_len[s]);
        if (s > 0) crc = crc32_combine_c(crc, sc.sub_crc[s], sc.sub_crc_len[s]);
    }
    *io_adler = adl;

    ChunkB64Emitter tail_em;
    tail_em.b64_out = b64_buf;
    tail_em.chunk_start = 0ULL;
    tail_em.head_rem = 0ULL;
    tail_em.png_off = sc.last_png_off;
    tail_em.head_buf = NULL;
    int clen_clamped = sc.last_carry_len;
    if (clen_clamped < 0) clen_clamped = 0;
    if (clen_clamped > 2) clen_clamped = 2;
    tail_em.carry_len = clen_clamped;
    for (int k = 0; k < clen_clamped; ++k) tail_em.carry[k] = sc.last_carry[k];

    if (is_last_chunk) {
        uint8_t trailer[4];
        put_be32(trailer, adl);
        crc = hw_crc32(crc, trailer, 4U);
        emitter_feed(&tail_em, trailer, 4ULL);
    }
    uint8_t crc_b[4];
    put_be32(crc_b, crc);
    emitter_feed(&tail_em, crc_b, 4ULL);

    if (is_last_chunk) {
        uint8_t iend12[12];
        put_be32(iend12, 0U);
        memcpy(iend12 + 4, "IEND", 4);
        put_be32(iend12 + 8, hw_crc32(0U, iend12 + 4, 4U));
        emitter_feed(&tail_em, iend12, 12ULL);
        uint64_t out_n = (tail_em.png_off / 3ULL) * 4ULL;
        if (tail_em.carry_len == 1) {
            uint32_t v = (uint32_t)tail_em.carry[0] << 16;
            b64_buf[out_n++] = (uint8_t)B64_LUT[(v >> 18) & 63U];
            b64_buf[out_n++] = (uint8_t)B64_LUT[(v >> 12) & 63U];
            b64_buf[out_n++] = '=';
            b64_buf[out_n++] = '=';
        } else if (tail_em.carry_len == 2) {
            uint32_t v = ((uint32_t)tail_em.carry[0] << 16) | ((uint32_t)tail_em.carry[1] << 8);
            b64_buf[out_n++] = (uint8_t)B64_LUT[(v >> 18) & 63U];
            b64_buf[out_n++] = (uint8_t)B64_LUT[(v >> 12) & 63U];
            b64_buf[out_n++] = (uint8_t)B64_LUT[(v >> 6) & 63U];
            b64_buf[out_n++] = '=';
        }
        *io_carry_len = 0;
        return (int64_t)out_n;
    }

    *io_carry_len = tail_em.carry_len;
    for (int k = 0; k < tail_em.carry_len; ++k) io_carry[k] = tail_em.carry[k];
    return (int64_t)((tail_em.png_off / 3ULL) * 4ULL);
}

int encode_png_b64_fast(const uint8_t* pixels, int w, int h, int channels, int color_type, uint8_t* b64_out, int n_threads) {
    pthread_once(&crc_once, init_crc_table_once);
    int row_bytes = w * channels;
    uint64_t filt_row = (uint64_t)(row_bytes + 1);
    uint64_t raw_size = (uint64_t)h * filt_row;
    uint64_t blocks = (raw_size + 65534ULL) / 65535ULL;
    if (blocks == 0) blocks = 1;
    uint64_t trailer_at = 2ULL + raw_size + 5ULL * blocks;
    uint64_t stream_size = trailer_at + 4ULL;
    uint64_t idat_cap = 8ULL << 20;
    uint64_t count = (stream_size + idat_cap - 1ULL) / idat_cap;
    uint64_t total_png = 33ULL + stream_size + 12ULL * count + 12ULL;

    int nt = n_threads > 0 ? n_threads : 8;
    if (nt > 32) nt = 32;
    if (nt > h) nt = h;
    if (raw_size < 262144ULL) nt = 1;

    /* Single-pass multi-thread fast path: 1 pixel read pass + 14..24 threads via GF(2) crc32_combine. */
    if (
        count >= 2ULL && count <= 64ULL
        && raw_size >= 262144ULL
        && (trailer_at / idat_cap) == ((stream_size - 1ULL) / idat_cap)
        && (stream_size - (count - 1ULL) * idat_cap) >= 4ULL
    ) {
        uint8_t hdr33[33];
        static const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
        memcpy(hdr33, sig, 8);
        put_be32(hdr33 + 8, 13);
        memcpy(hdr33 + 12, "IHDR", 4);
        put_be32(hdr33 + 16, (uint32_t)w);
        put_be32(hdr33 + 20, (uint32_t)h);
        hdr33[24] = 8; hdr33[25] = (uint8_t)color_type; hdr33[26] = 0; hdr33[27] = 0; hdr33[28] = 0;
        put_be32(hdr33 + 29, hw_crc32(0U, hdr33 + 12, 17U));
        b64_encode_triples(hdr33, 11ULL, b64_out);

        uint8_t heads[65][4];
        uint8_t tails[64][4];
        SinglePassSubTask tasks[256];
        int chunk_first_task[64];
        int chunk_num_tasks[64];
        int n_tasks = 0;

        int target_sub = (nt > (int)count) ? ((nt + (int)count - 1) / (int)count) : 1;
        if (target_sub < 2 && nt >= (int)count * 2) target_sub = 2;
        if (target_sub > 4) target_sub = 4;

        for (uint64_t i = 0; i < count; ++i) {
            uint64_t pos = i * idat_cap;
            uint64_t stop = pos + idat_cap;
            if (stop > stream_size) stop = stream_size;
            uint64_t payload_len = stop - pos;
            uint64_t data_end = (i == count - 1ULL) ? trailer_at : stop;
            uint64_t data_len = data_end - pos;
            uint64_t chunk_start = 33ULL + i * (idat_cap + 12ULL);

            int s_cnt = (data_len >= (1ULL << 20)) ? target_sub : 1;
            if (n_tasks + s_cnt + (int)(count - 1ULL - i) > 256) s_cnt = 1;

            uint64_t cuts[5];
            cuts[0] = 0ULL;
            int actual_s = 0;
            for (int s = 1; s < s_cnt; ++s) {
                uint64_t c = (data_len * (uint64_t)s) / (uint64_t)s_cnt;
                uint64_t rem = (chunk_start + 8ULL + c) % 3ULL;
                if (rem != 0ULL) c += (3ULL - rem);
                if (c > cuts[actual_s] && c < data_len) cuts[++actual_s] = c;
            }
            cuts[++actual_s] = data_len;

            chunk_first_task[i] = n_tasks;
            chunk_num_tasks[i] = actual_s;
            for (int s = 0; s < actual_s; ++s) {
                SinglePassSubTask* tk = &tasks[n_tasks++];
                tk->idat_idx = i;
                tk->sub_pos = pos + cuts[s];
                tk->sub_stop = pos + cuts[s + 1];
                tk->png_start = (s == 0) ? chunk_start : (chunk_start + 8ULL + cuts[s]);
                tk->payload_len = payload_len;
                tk->is_first_sub = (s == 0);
                tk->is_last_sub = (s == actual_s - 1);
            }
        }

        SinglePassBatch spb;
        spb.pixels = pixels;
        spb.b64_out = b64_out;
        spb.heads = heads;
        spb.row_bytes = row_bytes;
        spb.raw_size = raw_size;
        spb.blocks = blocks;
        spb.trailer_at = trailer_at;
        spb.tasks = tasks;
        pool_run(single_pass_sub_fn, &spb, n_tasks);

        uint32_t checksum = 1U;
        for (int j = 0; j < n_tasks; ++j) {
            checksum = adler32_combine_c(checksum, tasks[j].out_adler, tasks[j].out_raw_len);
        }
        uint8_t trailer[4];
        put_be32(trailer, checksum);

        for (uint64_t i = 0; i < count; ++i) {
            int f = chunk_first_task[i];
            int ns = chunk_num_tasks[i];
            uint32_t crc = tasks[f].out_crc;
            for (int s = 1; s < ns; ++s) {
                crc = crc32_combine_c(crc, tasks[f + s].out_crc, tasks[f + s].out_crc_len);
            }
            SinglePassSubTask* last_tk = &tasks[f + ns - 1];
            ChunkB64Emitter em;
            em.b64_out = b64_out;
            em.chunk_start = 0ULL;
            em.head_rem = 0ULL;
            em.png_off = last_tk->out_png_off;
            em.head_buf = NULL;
            int lclen = last_tk->out_carry_len;
            if (lclen < 0) lclen = 0;
            if (lclen > 2) lclen = 2;
            em.carry_len = lclen;
            for (int k = 0; k < lclen; ++k) em.carry[k] = last_tk->out_carry[k];

            if (i == count - 1ULL) {
                crc = hw_crc32(crc, trailer, 4U);
                emitter_feed(&em, trailer, 4ULL);
            }
            uint8_t crc_b[4];
            put_be32(crc_b, crc);
            emitter_feed(&em, crc_b, 4ULL);
            for (int k = 0; k < em.carry_len; ++k) tails[i][k] = em.carry[k];
        }

        uint8_t iend12[12];
        put_be32(iend12, 0U);
        memcpy(iend12 + 4, "IEND", 4);
        put_be32(iend12 + 8, hw_crc32(0U, iend12 + 4, 4U));
        uint64_t iend_start = total_png - 12ULL;
        uint64_t iend_head_rem = (3ULL - (iend_start % 3ULL)) % 3ULL;
        for (uint64_t k = 0; k < iend_head_rem; ++k) heads[count][k] = iend12[k];

        for (uint64_t i = 0; i < count; ++i) {
            uint64_t pos = i * idat_cap;
            uint64_t stop = pos + idat_cap;
            if (stop > stream_size) stop = stream_size;
            uint64_t boundary = 33ULL + i * (idat_cap + 12ULL) + 12ULL + (stop - pos);
            uint64_t tail_rem = boundary % 3ULL;
            if (tail_rem != 0ULL) {
                uint64_t head_rem = 3ULL - tail_rem;
                uint8_t tri[3];
                for (uint64_t k = 0; k < tail_rem; ++k) tri[k] = tails[i][k];
                for (uint64_t k = 0; k < head_rem; ++k) tri[tail_rem + k] = heads[i + 1ULL][k];
                uint64_t tri_png_off = boundary - tail_rem;
                b64_encode_triples(tri, 1ULL, b64_out + (tri_png_off / 3ULL) * 4ULL);
            }
        }

        uint64_t iend_aligned = iend_start + iend_head_rem;
        uint64_t iend_rem = 12ULL - iend_head_rem;
        uint64_t iend_triples = iend_rem / 3ULL;
        if (iend_triples > 0ULL) {
            b64_encode_triples(iend12 + iend_head_rem, iend_triples, b64_out + (iend_aligned / 3ULL) * 4ULL);
        }
        uint64_t rem = iend_rem - iend_triples * 3ULL;
        uint64_t di = ((iend_aligned / 3ULL) + iend_triples) * 4ULL;
        const uint8_t* tail_src = iend12 + iend_head_rem + iend_triples * 3ULL;
        if (rem == 1ULL) {
            uint32_t v = (uint32_t)tail_src[0] << 16;
            b64_out[di]     = (uint8_t)B64_LUT[(v >> 18) & 63U];
            b64_out[di + 1] = (uint8_t)B64_LUT[(v >> 12) & 63U];
            b64_out[di + 2] = '=';
            b64_out[di + 3] = '=';
        } else if (rem == 2ULL) {
            uint32_t v = ((uint32_t)tail_src[0] << 16) | ((uint32_t)tail_src[1] << 8);
            b64_out[di]     = (uint8_t)B64_LUT[(v >> 18) & 63U];
            b64_out[di + 1] = (uint8_t)B64_LUT[(v >> 12) & 63U];
            b64_out[di + 2] = (uint8_t)B64_LUT[(v >> 6) & 63U];
            b64_out[di + 3] = '=';
        }
        return 0;
    }

    uint32_t checksum = compute_adler_parallel(pixels, h, row_bytes, nt);
    uint8_t trailer[4];
    put_be32(trailer, checksum);

    /* PNG signature (8B) + IHDR (25B) = 33B = 11 Base64 triples. */
    uint8_t hdr33[33];
    static const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    memcpy(hdr33, sig, 8);
    put_be32(hdr33 + 8, 13);
    memcpy(hdr33 + 12, "IHDR", 4);
    put_be32(hdr33 + 16, (uint32_t)w);
    put_be32(hdr33 + 20, (uint32_t)h);
    hdr33[24] = 8; hdr33[25] = (uint8_t)color_type; hdr33[26] = 0; hdr33[27] = 0; hdr33[28] = 0;
    put_be32(hdr33 + 29, hw_crc32(0, hdr33 + 12, 17));
    b64_encode_triples(hdr33, 11ULL, b64_out);

    uint8_t stack_heads[65][4];
    uint8_t stack_tails[64][4];
    uint8_t (*heads)[4] = stack_heads;
    uint8_t (*tails)[4] = stack_tails;
    if (count > 64ULL) {
        heads = (uint8_t (*)[4])malloc((size_t)(count + 1ULL) * 4U);
        tails = (uint8_t (*)[4])malloc((size_t)count * 4U);
        if (!heads || !tails) {
            free(heads);
            free(tails);
            return -2;
        }
    }

    int ni = (int)count < nt ? (int)count : nt;
    if (ni < 1) ni = 1;
    FusedIdatBatch fb;
    fb.pixels = pixels; fb.b64_out = b64_out; fb.heads = heads; fb.tails = tails;
    fb.row_bytes = row_bytes; fb.ni = ni;
    fb.raw_size = raw_size; fb.blocks = blocks; fb.trailer_at = trailer_at;
    fb.stream_size = stream_size; fb.idat_cap = idat_cap; fb.count = count;
    memcpy(fb.trailer, trailer, 4);
    pool_run(fused_idat_b64_task_fn, &fb, ni);

    /* IEND chunk (12B). */
    uint8_t iend12[12];
    put_be32(iend12, 0);
    memcpy(iend12 + 4, "IEND", 4);
    put_be32(iend12 + 8, hw_crc32(0, iend12 + 4, 4));
    uint64_t iend_start = total_png - 12ULL;
    uint64_t iend_head_rem = (3ULL - (iend_start % 3ULL)) % 3ULL;
    for (uint64_t k = 0; k < iend_head_rem; ++k) {
        heads[count][k] = iend12[k];
    }

    /* Splice the 0..2 leftover bytes at each IDAT chunk boundary. */
    for (uint64_t i = 0; i < count; ++i) {
        uint64_t pos = i * idat_cap;
        uint64_t stop = pos + idat_cap;
        if (stop > stream_size) stop = stream_size;
        uint64_t boundary = 33ULL + i * (idat_cap + 12ULL) + 12ULL + (stop - pos);
        uint64_t tail_rem = boundary % 3ULL;
        if (tail_rem != 0ULL) {
            uint64_t head_rem = 3ULL - tail_rem;
            uint8_t tri[3];
            for (uint64_t k = 0; k < tail_rem; ++k) tri[k] = tails[i][k];
            for (uint64_t k = 0; k < head_rem; ++k) tri[tail_rem + k] = heads[i + 1ULL][k];
            uint64_t tri_png_off = boundary - tail_rem;
            b64_encode_triples(tri, 1ULL, b64_out + (tri_png_off / 3ULL) * 4ULL);
        }
    }

    /* Encode remainder of IEND (plus optional '=' / '==' Base64 padding). */
    uint64_t iend_aligned = iend_start + iend_head_rem;
    uint64_t iend_rem = 12ULL - iend_head_rem;
    uint64_t iend_triples = iend_rem / 3ULL;
    if (iend_triples > 0ULL) {
        b64_encode_triples(iend12 + iend_head_rem, iend_triples, b64_out + (iend_aligned / 3ULL) * 4ULL);
    }
    uint64_t rem = iend_rem - iend_triples * 3ULL;
    uint64_t di = ((iend_aligned / 3ULL) + iend_triples) * 4ULL;
    const uint8_t* tail_src = iend12 + iend_head_rem + iend_triples * 3ULL;
    if (rem == 1ULL) {
        uint32_t v = (uint32_t)tail_src[0] << 16;
        b64_out[di]     = (uint8_t)B64_LUT[(v >> 18) & 63U];
        b64_out[di + 1] = (uint8_t)B64_LUT[(v >> 12) & 63U];
        b64_out[di + 2] = '=';
        b64_out[di + 3] = '=';
    } else if (rem == 2ULL) {
        uint32_t v = ((uint32_t)tail_src[0] << 16) | ((uint32_t)tail_src[1] << 8);
        b64_out[di]     = (uint8_t)B64_LUT[(v >> 18) & 63U];
        b64_out[di + 1] = (uint8_t)B64_LUT[(v >> 12) & 63U];
        b64_out[di + 2] = (uint8_t)B64_LUT[(v >> 6) & 63U];
        b64_out[di + 3] = '=';
    }

    if (count > 64ULL) {
        free(heads);
        free(tails);
    }
    return 0;
}
"""


def _get_pybytes_api():
    global _PYBYTES_API
    if _PYBYTES_API is not None:
        return _PYBYTES_API or None
    if os.environ.get("H3_PNG_ZEROCOPY_BYTES", "1") == "0":
        _PYBYTES_API = False
        return None
    try:
        from_size = ctypes.pythonapi.PyBytes_FromStringAndSize
        from_size.argtypes = [ctypes.c_char_p, ctypes.c_ssize_t]
        from_size.restype = ctypes.py_object
        as_str = ctypes.pythonapi.PyBytes_AsString
        as_str.argtypes = [ctypes.py_object]
        as_str.restype = ctypes.c_void_p
        probe = from_size(None, 8)
        if not isinstance(probe, bytes) or len(probe) != 8 or sys.getrefcount(probe) != 2:
            raise RuntimeError("PyBytes probe failed")
        ptr = int(as_str(probe))
        if ptr == 0:
            raise RuntimeError("PyBytes_AsString returned NULL")
        _PYBYTES_API = (from_size, as_str)
    except Exception:  # noqa: BLE001 - safe fallback to bytearray
        _PYBYTES_API = False
        return None
    return _PYBYTES_API


def _alloc_uninit_bytes(total: int):
    """Allocate an exclusively owned uninitialized Python bytes object (zero fill, zero copy)."""
    if total < 2:
        return None
    api = _get_pybytes_api()
    if api is None:
        return None
    from_size, as_str = api
    try:
        obj = from_size(None, total)
        if not isinstance(obj, bytes) or len(obj) != total or sys.getrefcount(obj) != 2:
            return None
        ptr = int(as_str(obj))
        if ptr == 0:
            return None
        return obj, ptr
    except Exception:  # noqa: BLE001
        return None


def _get_encode_sem():
    global _ENCODE_SEM, _ENCODE_SEM_CAP
    if os.environ.get("H3_PNG_CONCURRENT", "1") == "0":
        return _ENCODE_LOCK
    try:
        cap = max(1, min(8, int(os.environ.get("H3_PNG_MAX_CONCURRENT", "4"))))
    except ValueError:
        cap = 4
    if _ENCODE_SEM is not None and _ENCODE_SEM_CAP == cap:
        return _ENCODE_SEM
    with _ENCODE_SEM_LOCK:
        if _ENCODE_SEM is None or _ENCODE_SEM_CAP != cap:
            _ENCODE_SEM = threading.Semaphore(cap)
            _ENCODE_SEM_CAP = cap
        return _ENCODE_SEM


def _borrow_scratch(min_size: int):
    import numpy as np

    with _SCRATCH_POOL_LOCK:
        for i, buf in enumerate(_SCRATCH_POOL):
            if buf.size >= min_size:
                return _SCRATCH_POOL.pop(i)
        if _SCRATCH_POOL:
            _SCRATCH_POOL.pop()
    return np.empty(min_size, dtype=np.uint8)


def _return_scratch(buf):
    if buf is None:
        return
    with _SCRATCH_POOL_LOCK:
        if len(_SCRATCH_POOL) < _MAX_SCRATCH_POOL:
            _SCRATCH_POOL.append(buf)


def _image_pixels_u8(image):
    """Return a C-contiguous uint8 pixel array, reusing zero-copy _h3_backing when present."""
    import numpy as np

    backing = getattr(image, "_h3_backing", None)
    if isinstance(backing, np.ndarray) and backing.dtype == np.uint8 and backing.flags.c_contiguous:
        w, h = image.size
        _, channels = _MODES[image.mode]
        expected = (h, w) if channels == 1 else (h, w, channels)
        if backing.shape == expected:
            return backing
    return np.ascontiguousarray(np.asarray(image, dtype=np.uint8))


def _load_c_png_lib():
    if os.name != "posix" or os.environ.get("H3_FAST_PNG_C", "1") == "0":
        return None
    cc = shutil.which("gcc") or shutil.which("cc")
    if not cc:
        return None
    import base64
    import fcntl

    import numpy as np

    arch = platform.machine()
    flags = ["-O3", "-pthread", "-shared", "-fPIC"]
    if arch in ("aarch64", "arm64"):
        flags.append("-march=armv8-a+crc")
    key = hashlib.sha256((_FAST_PNG_C_SRC + "|" + cc + "|" + arch).encode()).hexdigest()[:16]
    out_dir = Path(os.environ.get("H3_FAST_PNG_CACHE_DIR", "/tmp/h3_fast_png_cache")) / key
    out_dir.mkdir(parents=True, exist_ok=True)
    so_path = out_dir / "libh3_fast_png.so"
    lock_path = out_dir / ".build.lock"
    with lock_path.open("w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            if not so_path.is_file():
                with tempfile.TemporaryDirectory(prefix=".png-build-", dir=out_dir) as tmp:
                    c_file = Path(tmp) / "fast_png.c"
                    staged = Path(tmp) / so_path.name
                    c_file.write_text(_FAST_PNG_C_SRC, encoding="utf-8")
                    res = subprocess.run(
                        [cc, *flags, str(c_file), "-o", str(staged)], check=False, capture_output=True, text=True
                    )
                    if res.returncode != 0 and "-march=armv8-a+crc" in flags:
                        fallback_flags = [f for f in flags if f != "-march=armv8-a+crc"]
                        res = subprocess.run(
                            [cc, *fallback_flags, str(c_file), "-o", str(staged)],
                            check=False,
                            capture_output=True,
                            text=True,
                        )
                    if res.returncode != 0:
                        raise RuntimeError((res.stderr or res.stdout or "").strip()[:500])
                    staged.replace(so_path)
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    lib = ctypes.CDLL(str(so_path))
    lib.png_stored_size.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.png_stored_size.restype = ctypes.c_uint64
    lib.encode_png_fast.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    lib.base64_encode_fast.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int]
    lib.encode_png_b64_fast.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    lib.encode_png_b64_fast.restype = ctypes.c_int
    lib.encode_png_b64_chunk.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.encode_png_b64_chunk.restype = ctypes.c_int64
    # Byte-for-byte parity self-check against Python reference on odd + multi-IDAT geometries.
    rng = np.random.default_rng(7)
    from PIL import Image

    for w_t, h_t in ((37, 29), (3000, 1000)):
        arr = rng.integers(0, 256, (h_t, w_t, 3), dtype=np.uint8)
        im = Image.fromarray(arr, mode="RGB")
        ref_png = bytes(_encode_png_python(im))
        ref_b64 = base64.b64encode(ref_png)
        sz = int(lib.png_stored_size(w_t, h_t, 3))
        if sz != len(ref_png):
            raise RuntimeError(f"C PNG size mismatch ({w_t}x{h_t}): {sz} != {len(ref_png)}")
        out_p = np.empty(sz, dtype=np.uint8)
        lib.encode_png_fast(arr.ctypes.data, w_t, h_t, 3, 2, out_p.ctypes.data, 4)
        if bytes(out_p) != ref_png:
            raise RuntimeError(f"C PNG byte parity self-check failed ({w_t}x{h_t})")
        b64_n = ((sz + 2) // 3) * 4
        out_b = bytearray(b64_n)
        b64_ptr = ctypes.addressof((ctypes.c_char * b64_n).from_buffer(out_b))
        lib.base64_encode_fast(out_p.ctypes.data, sz, b64_ptr, 4)
        if bytes(out_b) != ref_b64:
            raise RuntimeError(f"C Base64 byte parity self-check failed ({w_t}x{h_t})")
        out_fused = bytearray(b64_n)
        fused_ptr = ctypes.addressof((ctypes.c_char * b64_n).from_buffer(out_fused))
        rc_fused = int(lib.encode_png_b64_fast(arr.ctypes.data, w_t, h_t, 3, 2, fused_ptr, 4))
        if rc_fused != 0:
            raise RuntimeError(f"C fused PNG+B64 returned {rc_fused} ({w_t}x{h_t})")
        if bytes(out_fused) != ref_b64:
            raise RuntimeError(f"C fused PNG+B64 byte parity self-check failed ({w_t}x{h_t})")
        if w_t >= 2000:
            raw_sz_t = h_t * (1 + w_t * 3)
            blks_t = max(1, (raw_sz_t + 65534) // 65535)
            strm_t = 2 + raw_sz_t + 5 * blks_t + 4
            cnt_t = (strm_t + _IDAT - 1) // _IDAT
            chunk_buf = bytearray(((min(strm_t, _IDAT) + 128 + 2) // 3) * 4)
            c_ptr = ctypes.addressof((ctypes.c_char * len(chunk_buf)).from_buffer(chunk_buf))
            adl_v = ctypes.c_uint32(1)
            carry_b = (ctypes.c_uint8 * 4)()
            carry_n = ctypes.c_int(0)
            parts_t = []
            for ci in range(cnt_t):
                n_out = int(
                    lib.encode_png_b64_chunk(
                        arr.ctypes.data,
                        w_t,
                        h_t,
                        3,
                        2,
                        ci,
                        c_ptr,
                        4,
                        ctypes.byref(adl_v),
                        carry_b,
                        ctypes.byref(carry_n),
                    )
                )
                if n_out < 0:
                    raise RuntimeError(f"C chunked PNG+B64 returned {n_out} ({w_t}x{h_t}, ci={ci})")
                parts_t.append(bytes(chunk_buf[:n_out]))
            if b"".join(parts_t) != ref_b64:
                raise RuntimeError(f"C chunked PNG+B64 byte parity self-check failed ({w_t}x{h_t})")
    if os.name == "posix" and os.environ.get("H3_PNG_MALLOPT", "1") != "0":
        # Keep 67.12 MiB 4K JSON PyBytes blocks in glibc heap arena instead of mmap/munmap page-fault storms.
        try:
            libc = ctypes.CDLL(None)
            libc.mallopt.argtypes = [ctypes.c_int, ctypes.c_int]
            libc.mallopt.restype = ctypes.c_int
            libc.mallopt(-3, 128 * 1024 * 1024)  # M_MMAP_THRESHOLD = 128 MiB
            libc.mallopt(-1, 256 * 1024 * 1024)  # M_TRIM_THRESHOLD = 256 MiB
        except Exception:  # noqa: BLE001
            pass
    config.log(f"Loaded and self-tested persistent-pool fused PNG+B64 extension ({so_path.name})")
    return lib


def _get_c_png_lib():
    global _C_LIB_LOADED, _C_LIB
    if _C_LIB_LOADED:
        return _C_LIB
    with _C_LIB_LOCK:
        if _C_LIB_LOADED:
            return _C_LIB
        try:
            _C_LIB = _load_c_png_lib()
        except Exception as exc:  # noqa: BLE001 - safe fallback to Python encoder
            config.log(f"Fast C PNG extension unavailable, using Python encoder: {exc!r}")
            _C_LIB = None
        _C_LIB_LOADED = True
        return _C_LIB


@lru_cache(maxsize=1)
def _pool():
    return ThreadPoolExecutor(max_workers=_PNG_THREADS, thread_name_prefix="h3-png")


def adler32_combine(first, second, length):
    """Combine checksums of two independently seeded (Adler seed 1) strings."""
    if length < 0:
        raise ValueError("negative Adler suffix length")
    prime = 65521
    a = ((first & 65535) + (second & 65535) - 1) % prime
    b = ((first >> 16) + (second >> 16) + (length % prime) * ((first & 65535) - 1)) % prime
    return (b << 16) | a


def _chunk(tag, payload):
    crc = zlib.crc32(payload, zlib.crc32(tag))
    return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)


def _encode_png_python(image):
    import numpy as np

    color, channels = _MODES[image.mode]
    w, h = image.size
    pixels = _image_pixels_u8(image).reshape(h, w * channels)
    raw = np.empty((h, 1 + w * channels), dtype=np.uint8)

    def filter_rows(bounds):
        start, stop = bounds
        part = raw[start:stop]
        part[:, 0] = 0
        part[:, 1:] = pixels[start:stop]
        return zlib.adler32(part), part.nbytes

    stride = max(1, (h + _PNG_THREADS - 1) // _PNG_THREADS)
    bands = [(start, min(h, start + stride)) for start in range(0, h, stride)]
    parts = _pool().map(filter_rows, bands) if raw.nbytes >= 262144 else map(filter_rows, bands)
    checksum = 1
    for part, length in parts:
        checksum = adler32_combine(checksum, part, length)
    source = memoryview(raw).cast("B")
    size = source.nbytes
    blocks = max(1, (size + _BLOCK - 1) // _BLOCK)
    trailer_at = 2 + size + 5 * blocks
    trailer = struct.pack(">I", checksum)
    stream_size = trailer_at + 4
    head = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, color, 0, 0, 0))
    end = _chunk(b"IEND", b"")
    count = (stream_size + _IDAT - 1) // _IDAT
    out = memoryview(np.empty(len(head) + stream_size + 12 * count + len(end), dtype=np.uint8))
    out[: len(head)], out[-len(end) :] = head, end

    def write_idat(i):
        # Write stored blocks directly into their final IDAT ranges, including
        # when a chunk boundary bisects a DEFLATE header or the Adler trailer.
        pos = i * _IDAT
        stop = min(pos + _IDAT, stream_size)
        offset = len(head) + i * (_IDAT + 12)
        struct.pack_into(">I4s", out, offset, stop - pos, b"IDAT")
        payload = out[offset + 8 : offset + 8 + stop - pos]
        written = 0
        while pos < stop:
            if pos < 2:
                part = b"\x78\x01"[pos:]
            elif pos >= trailer_at:
                part = trailer[pos - trailer_at :]
            else:
                block, local = divmod(pos - 2, _BLOCK + 5)
                start = block * _BLOCK
                length = min(_BLOCK, size - start)
                if local < 5:
                    part = struct.pack("<BHH", int(block == blocks - 1), length, length ^ 65535)[local:]
                else:
                    part = source[start + local - 5 : start + length]
            n = min(stop - pos, len(part))
            payload[written : written + n] = part[:n]
            written += n
            pos += n
        struct.pack_into(">I", out, offset + 8 + written, zlib.crc32(payload, zlib.crc32(b"IDAT")))

    if count == 1:
        write_idat(0)
    else:
        list(_pool().map(write_idat, range(count)))
    return out


def encode_png_uncompressed(image):
    lib = _get_c_png_lib()
    if lib is not None and image.mode in _MODES:
        import numpy as np

        color, channels = _MODES[image.mode]
        w, h = image.size
        pixels = _image_pixels_u8(image)
        sz = int(lib.png_stored_size(w, h, channels))
        out = np.empty(sz, dtype=np.uint8)
        lib.encode_png_fast(pixels.ctypes.data, w, h, channels, color, out.ctypes.data, _PNG_THREADS)
        return memoryview(out)
    return _encode_png_python(image)


def _encode_json_body_c(metadata, images, lib):
    """Encode stored PNG + Base64 directly into an uninitialized Python bytes JSON body (concurrent-safe)."""
    left, marker, right = _dumps(metadata).partition(b'"data":[]')
    if not marker:
        raise ValueError("Image response schema lacks an empty data array")
    item_pre = b'{"b64_json":"'
    item_suf = b'","url":null,"revised_prompt":null}'
    specs = []
    total = len(left) + len(b'"data":[') + len(b"]") + len(right)
    max_png = 0
    for idx, im in enumerate(images):
        color, channels = _MODES[im.mode]
        w, h = im.size
        png_sz = int(lib.png_stored_size(w, h, channels))
        b64_sz = ((png_sz + 2) // 3) * 4
        max_png = max(max_png, png_sz)
        if idx:
            total += 1
        total += len(item_pre) + b64_sz + len(item_suf)
        specs.append((im, w, h, channels, color, png_sz, b64_sz))

    use_fused = os.environ.get("H3_PNG_FUSED_B64", "1") != "0" and hasattr(lib, "encode_png_b64_fast")
    scratch = None if (use_fused or max_png == 0) else _borrow_scratch(max_png)
    try:
        zc = _alloc_uninit_bytes(total)
        if zc is not None:
            out_bytes, base_ptr = zc
            pos = 0

            def _put(chunk_b: bytes):
                nonlocal pos
                n = len(chunk_b)
                if n:
                    ctypes.memmove(base_ptr + pos, chunk_b, n)
                    pos += n

            _put(left)
            _put(b'"data":[')
            for idx, (im, w, h, channels, color, png_sz, b64_sz) in enumerate(specs):
                if idx:
                    _put(b",")
                _put(item_pre)
                pixels = _image_pixels_u8(im)
                if use_fused:
                    rc = int(
                        lib.encode_png_b64_fast(
                            pixels.ctypes.data, w, h, channels, color, base_ptr + pos, _PNG_THREADS
                        )
                    )
                    if rc != 0:
                        raise RuntimeError(f"encode_png_b64_fast failed with rc={rc}")
                else:
                    lib.encode_png_fast(pixels.ctypes.data, w, h, channels, color, scratch.ctypes.data, _PNG_THREADS)
                    lib.base64_encode_fast(scratch.ctypes.data, png_sz, base_ptr + pos, _PNG_THREADS)
                pos += b64_sz
                _put(item_suf)
            _put(b"]")
            _put(right)
            return out_bytes

        buf = bytearray(total)
        pos = 0
        buf[pos : pos + len(left)] = left
        pos += len(left)
        buf[pos : pos + 8] = b'"data":['
        pos += 8
        c_arr = (ctypes.c_char * total).from_buffer(buf) if total > 0 else None
        base_ptr = ctypes.addressof(c_arr) if c_arr is not None else 0
        for idx, (im, w, h, channels, color, png_sz, b64_sz) in enumerate(specs):
            if idx:
                buf[pos] = ord(",")
                pos += 1
            buf[pos : pos + len(item_pre)] = item_pre
            pos += len(item_pre)
            pixels = _image_pixels_u8(im)
            if use_fused:
                rc = int(
                    lib.encode_png_b64_fast(
                        pixels.ctypes.data, w, h, channels, color, base_ptr + pos, _PNG_THREADS
                    )
                )
                if rc != 0:
                    raise RuntimeError(f"encode_png_b64_fast failed with rc={rc}")
            else:
                lib.encode_png_fast(pixels.ctypes.data, w, h, channels, color, scratch.ctypes.data, _PNG_THREADS)
                lib.base64_encode_fast(scratch.ctypes.data, png_sz, base_ptr + pos, _PNG_THREADS)
            pos += b64_sz
            buf[pos : pos + len(item_suf)] = item_suf
            pos += len(item_suf)
        buf[pos] = ord("]")
        pos += 1
        buf[pos : pos + len(right)] = right
        del c_arr
        return bytes(buf)
    finally:
        _return_scratch(scratch)


def _dumps(value):
    try:
        import orjson

        return orjson.dumps(value)
    except ImportError:
        import json

        return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


_B64_LUT = None


def _b64_lut():
    global _B64_LUT
    if _B64_LUT is None:
        import numpy as np

        _B64_LUT = np.frombuffer(
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/",
            dtype=np.uint8,
        )
    return _B64_LUT


def _b64_chunks(payload, b64encode_fn, *, parallel_c):
    """Encode payload into 3-byte-aligned Base64 chunks across _pool() without full intermediate copies."""
    mv = memoryview(payload).cast("B")
    n = mv.nbytes
    if n < 262144:
        return (b64encode_fn(mv),)
    rem = n % 3
    n3 = n - rem
    chunk = ((n3 // _PNG_THREADS) // 3) * 3
    if chunk == 0:
        return (b64encode_fn(mv),)
    ranges = [(i * chunk, (i + 1) * chunk if i < _PNG_THREADS - 1 else n3) for i in range(_PNG_THREADS)]
    if parallel_c:
        pieces = list(_pool().map(lambda r: b64encode_fn(mv[r[0] : r[1]]), ranges))
        if rem:
            pieces.append(b64encode_fn(mv[n3:]))
        return pieces

    import numpy as np

    src = np.frombuffer(mv, dtype=np.uint8)
    lut = _b64_lut()

    def enc_np(r):
        s, e = r
        a = src[s:e].reshape(-1, 3)
        d = np.empty((a.shape[0], 4), dtype=np.uint8)
        b0, b1, b2 = a[:, 0], a[:, 1], a[:, 2]
        d[:, 0] = lut[b0 >> 2]
        d[:, 1] = lut[((b0 & 3) << 4) | (b1 >> 4)]
        d[:, 2] = lut[((b1 & 15) << 2) | (b2 >> 6)]
        d[:, 3] = lut[b2 & 63]
        return memoryview(d).cast("B")

    pieces = list(_pool().map(enc_np, ranges))
    if rem:
        pieces.append(b64encode_fn(mv[n3:]))
    return pieces


def json_body(metadata, encoded):
    # Serialize only the small, Pydantic-normalized metadata. Base64 alphabet
    # is ASCII and contains no JSON escape characters. Join all spans once.
    left, marker, right = _dumps(metadata).partition(b'"data":[]')
    if not marker:
        raise ValueError("Image response schema lacks an empty data array")
    pieces = [left, b'"data":[']
    for index, value in enumerate(encoded):
        if index:
            pieces.append(b",")
        pieces.append(b'{"b64_json":"')
        if isinstance(value, (bytes, bytearray, memoryview)):
            pieces.append(value)
        else:
            pieces.extend(value)
        pieces.append(b'","url":null,"revised_prompt":null}')
    pieces.extend((b"]", right))
    return b"".join(pieces)


_ORIG_ENCODE_PNG = encode_png_uncompressed
_ORIG_JSON_BODY = json_body


def media(m, p):
    def wrap(orig):
        def encode(image):
            if config.current().api_fast_png and image.mode in _MODES:
                return encode_png_uncompressed(image)
            return orig(image)

        return encode

    p.wrap(m, "encode_png_uncompressed", wrap)


def server(m, p):
    try:
        from pybase64 import b64encode

        parallel_c = True
    except ImportError:
        from base64 import b64encode

        parallel_c = False

    class ThreadedPNGResponse(m.Response):
        # Both upstream route branches return an ASGI Response unchanged.
        # Starlette awaits this method in the request task before sending headers.
        def __init__(self, encode, stream_spec=None):
            super().__init__(media_type="application/json")
            self._encode = encode
            self._stream_spec = stream_spec

        async def __call__(self, scope, receive, send):
            spec = self._stream_spec
            self._stream_spec = None
            if (
                spec is not None
                and os.environ.get("H3_PNG_STREAMING", "0") == "1"
                and encode_png_uncompressed is _ORIG_ENCODE_PNG
                and json_body is _ORIG_JSON_BODY
            ):
                lib = _get_c_png_lib()
                if lib is not None and hasattr(lib, "encode_png_b64_chunk"):
                    shell, im = spec
                    left, marker, right = _dumps(shell).partition(b'"data":[]')
                    color, channels = _MODES[im.mode]
                    w, h = im.size
                    raw_sz = h * (1 + w * channels)
                    blocks = max(1, (raw_sz + 65534) // 65535)
                    trailer_at = 2 + raw_sz + 5 * blocks
                    stream_sz = trailer_at + 4
                    count = (stream_sz + _IDAT - 1) // _IDAT
                    png_sz = int(lib.png_stored_size(w, h, channels))
                    b64_sz = ((png_sz + 2) // 3) * 4
                    item_pre = b'{"b64_json":"'
                    item_suf = b'","url":null,"revised_prompt":null}'
                    prefix_json = left + b'"data":[' + item_pre
                    suffix_json = item_suf + b"]" + right
                    total = len(prefix_json) + b64_sz + len(suffix_json)
                    if (
                        marker
                        and total >= (16 << 20)
                        and count >= 2
                        and (trailer_at // _IDAT) == ((stream_sz - 1) // _IDAT)
                    ):
                        self._encode = None
                        self.headers["content-length"] = str(total)
                        pixels = _image_pixels_u8(im)
                        adl_v = ctypes.c_uint32(1)
                        carry_b = (ctypes.c_uint8 * 4)()
                        carry_n = ctypes.c_int(0)

                        def _enc_chunk(ci: int, _pixels, _im_owner) -> bytes:
                            pix_ptr = _pixels.ctypes.data
                            pre = prefix_json if ci == 0 else b""
                            suf = suffix_json if ci == count - 1 else b""
                            c_pos = ci * _IDAT
                            c_stop = min(c_pos + _IDAT, stream_sz)
                            c_raw = int(carry_n.value) + (33 if ci == 0 else 0) + 8 + (c_stop - c_pos) + 4
                            if ci == count - 1:
                                c_raw += 12
                                exact_b64 = ((c_raw + 2) // 3) * 4
                            else:
                                exact_b64 = (c_raw // 3) * 4
                            cap = len(pre) + exact_b64 + len(suf)
                            zc = _alloc_uninit_bytes(cap)
                            with _get_encode_sem():
                                if zc is not None:
                                    out_obj, base_ptr = zc
                                    if pre:
                                        ctypes.memmove(base_ptr, pre, len(pre))
                                    n_out = int(
                                        lib.encode_png_b64_chunk(
                                            pix_ptr,
                                            w,
                                            h,
                                            channels,
                                            color,
                                            ci,
                                            base_ptr + len(pre),
                                            _PNG_THREADS,
                                            ctypes.byref(adl_v),
                                            carry_b,
                                            ctypes.byref(carry_n),
                                        )
                                    )
                                    if n_out != exact_b64:
                                        raise RuntimeError(
                                            f"encode_png_b64_chunk size mismatch got={n_out} expected={exact_b64} ci={ci}"
                                        )
                                    if suf:
                                        ctypes.memmove(base_ptr + len(pre) + n_out, suf, len(suf))
                                    return out_obj
                                buf = bytearray(cap)
                                if pre:
                                    buf[: len(pre)] = pre
                                c_arr = (ctypes.c_char * cap).from_buffer(buf)
                                base_ptr = ctypes.addressof(c_arr)
                                n_out = int(
                                    lib.encode_png_b64_chunk(
                                        pix_ptr,
                                        w,
                                        h,
                                        channels,
                                        color,
                                        ci,
                                        base_ptr + len(pre),
                                        _PNG_THREADS,
                                        ctypes.byref(adl_v),
                                        carry_b,
                                        ctypes.byref(carry_n),
                                    )
                                )
                                del c_arr
                                if n_out != exact_b64:
                                    raise RuntimeError(
                                        f"encode_png_b64_chunk size mismatch got={n_out} expected={exact_b64} ci={ci}"
                                    )
                                if suf:
                                    buf[len(pre) + n_out : len(pre) + n_out + len(suf)] = suf
                                return bytes(buf)

                        first_chunk = await asyncio.to_thread(_enc_chunk, 0, pixels, im)
                        await send(
                            {
                                "type": "http.response.start",
                                "status": self.status_code,
                                "headers": self.raw_headers,
                            }
                        )
                        for ci in range(count):
                            chunk_body = first_chunk if ci == 0 else await asyncio.to_thread(_enc_chunk, ci, pixels, im)
                            if ci == 0:
                                first_chunk = None
                            await send(
                                {
                                    "type": "http.response.body",
                                    "body": chunk_body,
                                    "more_body": ci < count - 1,
                                }
                            )
                        return

            def _run_encode(fn):
                with _get_encode_sem():
                    return fn()

            fn = self._encode
            self._encode = None
            self.body = await asyncio.to_thread(_run_encode, fn)
            self.headers["content-length"] = str(len(self.body))
            await super().__call__(scope, receive, send)

    def wrap(orig):
        def build(*, images, request, stage_durations, peak_memory_mb, response_metrics=None):
            cfg = config.current()
            if config.CTRL:
                cfg = config.api_snapshot.get() or config.reload_from_ctrl_file()
                config.api_snapshot.set(None)
            fmt = m._choose_output_format(request.output_format or "png", None)
            if (
                not cfg.api_fast_png
                or request.response_format == m.ResponseFormat.FILE
                or fmt != "png"
                or max(0, min(9, 9 - request.output_compression // 11)) != 0
                or any(image.mode not in _MODES for image in images)
            ):
                # Other in-flight HTTP requests can already have read a newer
                # control file. The public PNG helper must see this request's
                # snapshot even when the original response builder handles it.
                token = config._request.set(cfg)
                try:
                    return orig(
                        images=images,
                        request=request,
                        stage_durations=stage_durations,
                        peak_memory_mb=peak_memory_mb,
                        response_metrics=response_metrics,
                    )
                finally:
                    config._request.reset(token)
            kw = {
                "created": int(m.time.time()),
                "output_format": fmt,
                "data": [],
                "metrics": m._build_image_response_metrics(
                    response_metrics=response_metrics,
                    stage_durations=stage_durations,
                    peak_memory_mb=peak_memory_mb,
                ),
            }
            size = m._generated_size_str(images, request.size)
            if size is not None:
                kw["size"] = size
            shell = m.ImageGenerationResponse(**kw).model_dump(mode="json")

            def encode():
                if encode_png_uncompressed is _ORIG_ENCODE_PNG and json_body is _ORIG_JSON_BODY:
                    lib = _get_c_png_lib()
                    if lib is not None:
                        return _encode_json_body_c(shell, images, lib)
                return json_body(
                    shell,
                    (_b64_chunks(encode_png_uncompressed(im), b64encode, parallel_c=parallel_c) for im in images),
                )

            try:
                asyncio.get_running_loop()
            except RuntimeError:
                with _get_encode_sem():
                    return m.Response(content=encode(), media_type="application/json")
            stream_spec = (shell, images[0]) if len(images) == 1 else None
            return ThreadedPNGResponse(encode, stream_spec=stream_spec)

        return build

    p.wrap(m, "_build_image_generation_response", wrap)
    if (
        os.name == "posix"
        and config.BOOT.api_fast_png
        and os.environ.get("H3_FAST_PNG_C", "1") != "0"
        and os.environ.get("H3_PNG_PREWARM", "1") != "0"
    ):
        # Compile/self-test the C PNG+Base64 shared library and warm the encoder pool
        # in the background during model load so Wave 1 pays zero first-call compile cost.
        def _bg_prewarm_png():
            try:
                _get_c_png_lib()
                _pool()
            except Exception as exc:  # noqa: BLE001
                config.log(f"Background C PNG pre-warm skipped: {exc!r}")

        threading.Thread(target=_bg_prewarm_png, name="h3-png-prewarm", daemon=True).start()
