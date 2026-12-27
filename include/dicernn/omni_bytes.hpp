#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace dicernn {
namespace omni {

/* ============================================================================
 * 100% Pure C++20 Spec-Compliant Multi-Modal Raw Byte Dataset Generator
 * Produces real, valid, parseable binary & ASCII files across 6 modalities:
 *   1. 3D_OBJ    : Wavefront .obj 3D meshes (icospheres, tori, gears, arches)
 *   2. 3D_STL    : Binary .stl 3D meshes (50-byte IEEE-754 triangle records!)
 *   3. AUDIO_WAV : RIFF/WAVE .wav PCM audio (8-bit & 16-bit chords/FM/drums)
 *   4. IMAGE_BMP : 24-bit RGB .bmp raster images (3-byte BGR geometric scenes)
 *   5. CODE_CPP  : Real C11/C++20/CUDA source code files
 *   6. TEXT_UTF8 : Real WikiText-2 / English UTF-8 prose
 * ============================================================================ */

enum Modality {
    MOD_3D_OBJ    = 0,
    MOD_3D_STL    = 1,
    MOD_AUDIO_WAV = 2,
    MOD_IMAGE_BMP = 3,
    MOD_CODE_CPP  = 4,
    MOD_TEXT_UTF8 = 5,
    MOD_COUNT     = 6
};

inline const char* modality_name(int m) {
    switch (m) {
        case MOD_3D_OBJ:    return "3D_OBJ";
        case MOD_3D_STL:    return "3D_STL_BIN";
        case MOD_AUDIO_WAV: return "AUDIO_WAV";
        case MOD_IMAGE_BMP: return "IMAGE_BMP";
        case MOD_CODE_CPP:  return "CODE_CPP";
        case MOD_TEXT_UTF8: return "TEXT_UTF8";
        default:            return "UNKNOWN";
    }
}

struct Vec3 { float x, y, z; };
struct Tri  { Vec3 n, a, b, c; };

inline Vec3 vsub(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 vcross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline Vec3 vnorm(Vec3 v) {
    float l = sqrtf(v.x * v.x + v.y * v.y + v.z * v.z);
    if (l < 1e-8f) return {0.0f, 0.0f, 1.0f};
    return {v.x / l, v.y / l, v.z / l};
}

inline void append_u16(std::vector<uint8_t>& out, uint16_t v) {
    out.push_back((uint8_t)(v & 0xFFu));
    out.push_back((uint8_t)((v >> 8) & 0xFFu));
}
inline void append_u32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back((uint8_t)(v & 0xFFu));
    out.push_back((uint8_t)((v >> 8) & 0xFFu));
    out.push_back((uint8_t)((v >> 16) & 0xFFu));
    out.push_back((uint8_t)((v >> 24) & 0xFFu));
}
inline void append_f32(std::vector<uint8_t>& out, float f) {
    uint32_t u = 0;
    memcpy(&u, &f, 4);
    append_u32(out, u);
}
inline void append_str(std::vector<uint8_t>& out, const std::string& s) {
    out.insert(out.end(), (const uint8_t*)s.data(), (const uint8_t*)s.data() + s.size());
}

/* Generate a procedural 3D mesh (torus, sphere, twisted gear, or cone-tower) */
inline void make_procedural_mesh(std::mt19937& rng, std::vector<Vec3>& verts, std::vector<int>& faces) {
    verts.clear();
    faces.clear();
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    int shape = (int)(rng() % 4);
    float scale = 0.5f + 2.0f * u01(rng);
    float ox = (u01(rng) - 0.5f) * 2.0f;
    float oy = (u01(rng) - 0.5f) * 2.0f;
    float oz = (u01(rng) - 0.5f) * 2.0f;
    const float PI = 3.14159265359f;

    int nu = 10 + (int)(rng() % 8);
    int nv = 8  + (int)(rng() % 6);
    float R = scale * (0.8f + 0.6f * u01(rng));
    float r = scale * (0.22f + 0.28f * u01(rng));
    float teeth = (float)(5 + (rng() % 7));
    float twist = (u01(rng) - 0.5f) * 3.0f;

    for (int iu = 0; iu < nu; ++iu) {
        float u = (float)iu / (float)nu;
        float theta = 2.0f * PI * u;
        for (int iv = 0; iv < nv; ++iv) {
            float v = (float)iv / (float)nv;
            float phi = 2.0f * PI * v;
            Vec3 p{0, 0, 0};
            if (shape == 0) {
                /* Torus */
                p.x = (R + r * cosf(phi)) * cosf(theta);
                p.y = (R + r * cosf(phi)) * sinf(theta);
                p.z = r * sinf(phi);
            } else if (shape == 1) {
                /* UV Sphere */
                float lat = PI * ((float)(iv + 1) / (float)(nv + 1) - 0.5f);
                p.x = R * cosf(lat) * cosf(theta);
                p.y = R * cosf(lat) * sinf(theta);
                p.z = R * sinf(lat);
            } else if (shape == 2) {
                /* Twisted Mechanical Gear */
                float rad = R * (1.0f + 0.18f * sinf(teeth * theta + twist * v));
                p.x = rad * cosf(theta);
                p.y = rad * sinf(theta);
                p.z = scale * (v - 0.5f) * 1.4f;
            } else {
                /* Tapered Architectural Spire / Vase */
                float rad = R * (0.35f + 0.65f * (1.0f - v) + 0.15f * sinf(3.0f * PI * v));
                p.x = rad * cosf(theta + twist * v);
                p.y = rad * sinf(theta + twist * v);
                p.z = scale * (v - 0.5f) * 2.2f;
            }
            verts.push_back({p.x + ox, p.y + oy, p.z + oz});
        }
    }
    for (int iu = 0; iu < nu; ++iu) {
        int iu1 = (iu + 1) % nu;
        for (int iv = 0; iv < nv; ++iv) {
            int iv1 = (shape == 0) ? ((iv + 1) % nv) : (iv + 1);
            if (iv1 >= nv) continue;
            int a = iu * nv + iv;
            int b = iu1 * nv + iv;
            int c = iu1 * nv + iv1;
            int d = iu * nv + iv1;
            faces.push_back(a); faces.push_back(b); faces.push_back(c);
            faces.push_back(a); faces.push_back(c); faces.push_back(d);
        }
    }
}

/* 1. Valid ASCII Wavefront .obj 3D Mesh stream */
inline std::vector<uint8_t> generate_3d_obj_bytes(size_t target_bytes, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> out;
    out.reserve(target_bytes + 4096);
    std::vector<Vec3> verts;
    std::vector<int> faces;
    char buf[128];
    int mesh_id = 0;
    while (out.size() < target_bytes) {
        make_procedural_mesh(rng, verts, faces);
        snprintf(buf, sizeof(buf), "# DiceRNN 3D Mesh %d\no mesh_%04d\n", mesh_id, mesh_id);
        append_str(out, buf);
        for (const auto& v : verts) {
            snprintf(buf, sizeof(buf), "v %.3f %.3f %.3f\n", v.x, v.y, v.z);
            append_str(out, buf);
        }
        for (size_t i = 0; i + 2 < faces.size(); i += 3) {
            snprintf(buf, sizeof(buf), "f %d %d %d\n", faces[i] + 1, faces[i + 1] + 1, faces[i + 2] + 1);
            append_str(out, buf);
        }
        out.push_back('\n');
        mesh_id += 1;
    }
    out.resize(target_bytes);
    return out;
}

/* 2. Valid Binary .stl 3D Mesh stream (80B header + u32 count + 50-byte IEEE-754 triangles!) */
inline std::vector<uint8_t> generate_3d_stl_bytes(size_t target_bytes, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> out;
    out.reserve(target_bytes + 8192);
    std::vector<Vec3> verts;
    std::vector<int> faces;
    int mesh_id = 0;
    while (out.size() < target_bytes) {
        make_procedural_mesh(rng, verts, faces);
        uint32_t n_tri = (uint32_t)(faces.size() / 3);
        char hdr[80];
        memset(hdr, 0, sizeof(hdr));
        snprintf(hdr, sizeof(hdr), "BINARY STL DICERNN MESH %05d", mesh_id++);
        out.insert(out.end(), (const uint8_t*)hdr, (const uint8_t*)hdr + 80);
        append_u32(out, n_tri);
        for (uint32_t t = 0; t < n_tri; ++t) {
            Vec3 a = verts[faces[t * 3 + 0]];
            Vec3 b = verts[faces[t * 3 + 1]];
            Vec3 c = verts[faces[t * 3 + 2]];
            Vec3 n = vnorm(vcross(vsub(b, a), vsub(c, a)));
            /* Quantize lightly to 1e-2 grid so binary IEEE-754 bytes have genuine learnable 3D structure */
            auto qf = [](float x) { return roundf(x * 64.0f) / 64.0f; };
            append_f32(out, qf(n.x)); append_f32(out, qf(n.y)); append_f32(out, qf(n.z));
            append_f32(out, qf(a.x)); append_f32(out, qf(a.y)); append_f32(out, qf(a.z));
            append_f32(out, qf(b.x)); append_f32(out, qf(b.y)); append_f32(out, qf(b.z));
            append_f32(out, qf(c.x)); append_f32(out, qf(c.y)); append_f32(out, qf(c.z));
            append_u16(out, 0);
        }
    }
    out.resize(target_bytes);
    return out;
}

/* 3. Valid RIFF/WAVE .wav Raw PCM Audio stream (chords, arpeggios, FM synth, drums, sweeps) */
inline std::vector<uint8_t> generate_audio_wav_bytes(size_t target_bytes, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::vector<uint8_t> out;
    out.reserve(target_bytes + 8192);
    const float PI2 = 6.28318530718f;
    const uint32_t sr = 8000;
    const float notes[12] = {261.63f, 293.66f, 329.63f, 349.23f, 392.00f, 440.00f,
                             493.88f, 523.25f, 587.33f, 659.25f, 698.46f, 783.99f};

    while (out.size() < target_bytes) {
        uint32_t n_samp = 1024 + (uint32_t)(rng() % 1024);
        bool is_16bit = ((rng() % 2) == 0);
        uint16_t bps = is_16bit ? 16 : 8;
        uint32_t data_bytes = n_samp * (bps / 8);

        /* Genuine 44-byte RIFF/WAVE PCM header */
        append_str(out, "RIFF");
        append_u32(out, 36 + data_bytes);
        append_str(out, "WAVEfmt ");
        append_u32(out, 16);
        append_u16(out, 1); /* PCM */
        append_u16(out, 1); /* mono */
        append_u32(out, sr);
        append_u32(out, sr * (bps / 8));
        append_u16(out, bps / 8);
        append_u16(out, bps);
        append_str(out, "data");
        append_u32(out, data_bytes);

        int mode = (int)(rng() % 4);
        float f0 = notes[rng() % 12];
        float f1 = notes[rng() % 12];
        float f2 = f0 * 1.5f;
        float mod_idx = 0.5f + 2.5f * u01(rng);
        float fm_rate = 15.0f + 80.0f * u01(rng);

        for (uint32_t i = 0; i < n_samp; ++i) {
            float t = (float)i / (float)sr;
            float env = std::min(1.0f, t * 40.0f) * expf(-2.2f * t);
            float sig = 0.0f;
            if (mode == 0) {
                /* Multi-harmonic musical triad */
                sig = 0.45f * sinf(PI2 * f0 * t) + 0.30f * sinf(PI2 * f1 * t) + 0.25f * sinf(PI2 * f2 * t);
                sig *= (0.4f + 0.6f * env);
            } else if (mode == 1) {
                /* Arpeggio with abrupt note onsets every 256 samples */
                int step = (int)(i / 256);
                float fn = notes[(step * 2 + (int)(f0)) % 12];
                float lt = (float)(i % 256) / (float)sr;
                sig = sinf(PI2 * fn * lt) * expf(-12.0f * lt);
            } else if (mode == 2) {
                /* FM Synthesizer sweep */
                sig = sinf(PI2 * f0 * t + mod_idx * sinf(PI2 * fm_rate * t)) * (0.3f + 0.7f * env);
            } else {
                /* Sawtooth + formant filter resonance */
                float ph = fmodf(f0 * t, 1.0f);
                sig = (2.0f * ph - 1.0f) * 0.5f + 0.4f * sinf(PI2 * (f0 * 3.0f) * t);
                sig *= env;
            }
            sig = std::max(-0.98f, std::min(0.98f, sig));
            if (is_16bit) {
                int16_t s16 = (int16_t)lrintf(sig * 32000.0f);
                append_u16(out, (uint16_t)s16);
            } else {
                uint8_t s8 = (uint8_t)lrintf((sig * 0.5f + 0.5f) * 255.0f);
                out.push_back(s8);
            }
        }
    }
    out.resize(target_bytes);
    return out;
}

/* 4. Valid 24-bit RGB .bmp 2D Image stream (54B BMP header + 3-byte BGR scanlines!) */
inline std::vector<uint8_t> generate_image_bmp_bytes(size_t target_bytes, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> out;
    out.reserve(target_bytes + 8192);

    const int W = 32, H = 32; /* 32*3 = 96 bytes/row (divisible by 4, zero BMP row pad) */
    const uint32_t pixel_bytes = (uint32_t)(W * H * 3);
    const uint32_t file_bytes  = 54 + pixel_bytes;

    while (out.size() < target_bytes) {
        /* Valid 54-byte BITMAPFILEHEADER + BITMAPINFOHEADER */
        out.push_back('B'); out.push_back('M');
        append_u32(out, file_bytes);
        append_u32(out, 0);
        append_u32(out, 54);
        append_u32(out, 40);
        append_u32(out, (uint32_t)W);
        append_u32(out, (uint32_t)H);
        append_u16(out, 1);
        append_u16(out, 24);
        append_u32(out, 0);
        append_u32(out, pixel_bytes);
        append_u32(out, 2835);
        append_u32(out, 2835);
        append_u32(out, 0);
        append_u32(out, 0);

        int bg_r = (int)(rng() % 256), bg_g = (int)(rng() % 256), bg_b = (int)(rng() % 256);
        int fg_r = (int)(rng() % 256), fg_g = (int)(rng() % 256), fg_b = (int)(rng() % 256);
        int cx = 6 + (int)(rng() % 20), cy = 6 + (int)(rng() % 20), rad = 4 + (int)(rng() % 9);
        int bx0 = (int)(rng() % 16), by0 = (int)(rng() % 16), bw = 6 + (int)(rng() % 12), bh = 6 + (int)(rng() % 12);
        int scene = (int)(rng() % 4);
        int chk = 4 + (int)(rng() % 5);

        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                int r = bg_r, g = bg_g, b = bg_b;
                if (scene == 0) {
                    /* Smooth 2D linear gradient + circle sprite */
                    r = (bg_r * (W - x) + fg_r * x) / W;
                    g = (bg_g * (H - y) + fg_g * y) / H;
                    b = (bg_b + (x + y) * 3) & 255;
                    int dx = x - cx, dy = y - cy;
                    if (dx * dx + dy * dy <= rad * rad) { r = fg_r; g = fg_g; b = fg_b; }
                } else if (scene == 1) {
                    /* Checkerboard + inset rectangle */
                    bool odd = (((x / chk) + (y / chk)) & 1) != 0;
                    if (odd) { r = fg_r; g = fg_g; b = fg_b; }
                    if (x >= bx0 && x < bx0 + bw && y >= by0 && y < by0 + bh) { r = 255 - r; g = 255 - g; }
                } else if (scene == 2) {
                    /* Concentric rings */
                    int dist = (int)sqrtf((float)((x - cx) * (x - cx) + (y - cy) * (y - cy)));
                    if ((dist / 3) & 1) { r = fg_r; g = fg_g; b = fg_b; }
                } else {
                    /* Diagonal stripes + solid box */
                    if (((x + y) / chk) & 1) { r = fg_r; g = fg_g; b = fg_b; }
                    if (x >= bx0 && x < bx0 + bw && y >= by0 && y < by0 + bh) { r = fg_b; g = bg_r; b = fg_g; }
                }
                out.push_back((uint8_t)b);
                out.push_back((uint8_t)g);
                out.push_back((uint8_t)r);
            }
        }
    }
    out.resize(target_bytes);
    return out;
}

inline bool load_file_raw(const std::string& path, std::vector<uint8_t>& out, size_t max_bytes = 0) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    ifs.seekg(0, std::ios::end);
    size_t sz = (size_t)ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    if (max_bytes > 0 && sz > max_bytes) sz = max_bytes;
    size_t old_sz = out.size();
    out.resize(old_sz + sz);
    ifs.read((char*)(out.data() + old_sz), (std::streamsize)sz);
    return true;
}

struct OmniDataset {
    std::vector<uint8_t> train_mod[MOD_COUNT];
    std::vector<uint8_t> test_mod[MOD_COUNT];
    std::vector<uint8_t> train_mix;
};

inline OmniDataset build_omni_dataset(size_t train_per_mod, size_t test_per_mod,
                                      const std::string& text_train_path,
                                      const std::string& text_test_path,
                                      const std::vector<std::string>& code_train_paths,
                                      const std::vector<std::string>& code_test_paths) {
    OmniDataset ds;
    ds.train_mod[MOD_3D_OBJ]    = generate_3d_obj_bytes(train_per_mod, 1001);
    ds.test_mod[MOD_3D_OBJ]     = generate_3d_obj_bytes(test_per_mod,  2001);

    ds.train_mod[MOD_3D_STL]    = generate_3d_stl_bytes(train_per_mod, 1002);
    ds.test_mod[MOD_3D_STL]     = generate_3d_stl_bytes(test_per_mod,  2002);

    ds.train_mod[MOD_AUDIO_WAV] = generate_audio_wav_bytes(train_per_mod, 1003);
    ds.test_mod[MOD_AUDIO_WAV]  = generate_audio_wav_bytes(test_per_mod,  2003);

    ds.train_mod[MOD_IMAGE_BMP] = generate_image_bmp_bytes(train_per_mod, 1004);
    ds.test_mod[MOD_IMAGE_BMP]  = generate_image_bmp_bytes(test_per_mod,  2004);

    /* Real C/C++/CUDA code */
    for (const auto& p : code_train_paths) load_file_raw(p, ds.train_mod[MOD_CODE_CPP]);
    for (const auto& p : code_test_paths)  load_file_raw(p, ds.test_mod[MOD_CODE_CPP]);
    auto pad_repeat = [](std::vector<uint8_t>& v, size_t target, const char* fallback) {
        if (v.empty()) append_str(v, fallback);
        size_t base_n = v.size();
        while (v.size() < target) {
            size_t add = std::min(base_n, target - v.size());
            v.insert(v.end(), v.begin(), v.begin() + (ptrdiff_t)add);
        }
        v.resize(target);
    };
    pad_repeat(ds.train_mod[MOD_CODE_CPP], train_per_mod,
               "void step(int t, float* x, float* s) { for (int i=0;i<64;++i) s[i]=0.95f*s[i]+x[i]; }\n");
    pad_repeat(ds.test_mod[MOD_CODE_CPP], test_per_mod,
               "int main() { float a[64]={0}; return (int)a[0]; }\n");

    /* Real UTF-8 English prose */
    load_file_raw(text_train_path, ds.train_mod[MOD_TEXT_UTF8], train_per_mod);
    load_file_raw(text_test_path,  ds.test_mod[MOD_TEXT_UTF8],  test_per_mod);
    pad_repeat(ds.train_mod[MOD_TEXT_UTF8], train_per_mod,
               "The pure recurrent neural network reads raw bytes without any tokenizer or attention.\n");
    pad_repeat(ds.test_mod[MOD_TEXT_UTF8], test_per_mod,
               "Hierarchical event-driven sequence models compress raw bytes dynamically.\n");

    /* Build interleaved 2048-byte chunk unified Omni-Byte stream (ZERO modality labels!) */
    const size_t block = 2048;
    ds.train_mix.reserve(train_per_mod * MOD_COUNT);
    for (size_t off = 0; off < train_per_mod; off += block) {
        for (int m = 0; m < MOD_COUNT; ++m) {
            size_t len = std::min(block, ds.train_mod[m].size() - off);
            ds.train_mix.insert(ds.train_mix.end(),
                                ds.train_mod[m].begin() + (ptrdiff_t)off,
                                ds.train_mod[m].begin() + (ptrdiff_t)(off + len));
        }
    }
    return ds;
}

} // namespace omni
} // namespace dicernn
