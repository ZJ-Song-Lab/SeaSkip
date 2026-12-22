// SeaSkip configurable-window evaluator: TinyGate(160) + YOLO11n(320/640)
// Supports gate, full (always-on gate + detector), skip, and detonly modes.
// Build (Ascend 310B):
//   g++ -O2 -std=c++17 seaskip_eval.cpp -o seaskip_eval \
//     -I/usr/local/Ascend/ascend-toolkit/latest/runtime/include \
//     -L/usr/local/Ascend/ascend-toolkit/latest/runtime/lib64 -lascendcl
// Run:
//   ./seaskip_eval gate.om det.om patches/ out.csv skip [patch=640] [empty_threshold=-1]
// empty_threshold < 0: argmax; otherwise skip iff p_empty > empty_threshold.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <string>
#include <vector>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <dirent.h>
#include "acl/acl.h"

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

namespace {
constexpr int kGate = 160;
constexpr float kConf = 0.25f;
constexpr float kNMS = 0.45f;
constexpr int kMaxDet = 300;
}

static double now_ms() {
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline unsigned char getGatePixel(const unsigned char *rgb, int w, int h,
                                  int gy, int gx, int c, int decim) {
    int sy = std::min(h - 1, gy * decim);
    int sx = std::min(w - 1, gx * decim);
    return rgb[(sy * w + sx) * 3 + c];
}

struct Box { float x1, y1, x2, y2, score; };

struct Model {
    uint32_t id;
    aclmdlDesc *desc;
    aclDataBuffer *in_buf, *out_buf;
    aclmdlDataset *in_ds, *out_ds;
    void *in_ptr, *out_ptr;
    size_t in_size, out_size;

    bool open(const char *path) {
        aclError e = aclmdlLoadFromFile(path, &id);
        if (e != ACL_SUCCESS) { fprintf(stderr, "load %s: %d\n", path, e); return false; }
        desc = aclmdlCreateDesc();
        aclmdlGetDesc(desc, id);
        in_size = aclmdlGetInputSizeByIndex(desc, 0);
        out_size = aclmdlGetOutputSizeByIndex(desc, 0);
        aclrtMalloc(&in_ptr, in_size, ACL_MEM_MALLOC_HUGE_FIRST);
        aclrtMalloc(&out_ptr, out_size, ACL_MEM_MALLOC_HUGE_FIRST);
        in_buf = aclCreateDataBuffer(in_ptr, in_size);
        out_buf = aclCreateDataBuffer(out_ptr, out_size);
        in_ds = aclmdlCreateDataset();
        out_ds = aclmdlCreateDataset();
        aclmdlAddDatasetBuffer(in_ds, in_buf);
        aclmdlAddDatasetBuffer(out_ds, out_buf);
        return true;
    }
    void close() {
        aclmdlDestroyDataset(in_ds); aclmdlDestroyDataset(out_ds);
        aclDestroyDataBuffer(in_buf); aclDestroyDataBuffer(out_buf);
        aclrtFree(in_ptr); aclrtFree(out_ptr);
        aclmdlDestroyDesc(desc); aclmdlUnload(id);
    }
};

static unsigned char *readJPEG(const std::string &path, int &w, int &h) {
    int c;
    return stbi_load(path.c_str(), &w, &h, &c, 3);
}

static bool run_model(Model &m, const std::vector<float> &input) {
    if (aclrtMemcpy(m.in_ptr, m.in_size, input.data(), m.in_size,
                    ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) return false;
    if (aclmdlExecute(m.id, m.in_ds, m.out_ds) != ACL_SUCCESS) return false;
    return aclrtMemcpy(m.out_ptr, m.out_size, m.out_ptr, m.out_size,
                       ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS;
}

static float iou(const Box &a, const Box &b) {
    float ix = std::max(0.f, std::min(a.x2, b.x2) - std::max(a.x1, b.x1));
    float iy = std::max(0.f, std::min(a.y2, b.y2) - std::max(a.y1, b.y1));
    float inter = ix * iy;
    float aa = (a.x2 - a.x1) * (a.y2 - a.y1);
    float bb = (b.x2 - b.x1) * (b.y2 - b.y1);
    return inter / (aa + bb - inter + 1e-6f);
}

static int decode_nms(const float *out, int n_anc, int patch, std::vector<Box> &boxes) {
    std::vector<Box> cands;
    cands.reserve(256);
    for (int i = 0; i < n_anc; ++i) {
        float sc = out[4 * n_anc + i];
        if (sc < kConf) continue;
        float cx = out[i], cy = out[n_anc + i];
        float w = out[2 * n_anc + i], h = out[3 * n_anc + i];
        Box b{cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, sc};
        b.x1 = std::max(0.f, std::min((float)patch, b.x1));
        b.y1 = std::max(0.f, std::min((float)patch, b.y1));
        b.x2 = std::max(0.f, std::min((float)patch, b.x2));
        b.y2 = std::max(0.f, std::min((float)patch, b.y2));
        if (b.x2 > b.x1 && b.y2 > b.y1) cands.push_back(b);
    }
    std::sort(cands.begin(), cands.end(), [](const Box &a, const Box &b) { return a.score > b.score; });
    boxes.clear();
    for (auto &b : cands) {
        if ((int)boxes.size() >= kMaxDet) break;
        bool keep = true;
        for (auto &k : boxes) if (iou(b, k) > kNMS) { keep = false; break; }
        if (keep) boxes.push_back(b);
    }
    return (int)boxes.size();
}

int main(int argc, char **argv) {
    if (argc < 6 || argc > 8) {
        fprintf(stderr, "usage: %s gate.om det.om patches_dir out.csv [gate|full|skip|detonly] [patch=640] [empty_threshold=-1]\n", argv[0]);
        return 1;
    }
    std::string gate_path = argv[1], det_path = argv[2], patch_dir = argv[3], out_csv = argv[4];
    std::string mode = argc >= 6 ? argv[5] : "skip";
    int patch = argc >= 7 ? atoi(argv[6]) : 640;
    float empty_threshold = argc >= 8 ? (float)atof(argv[7]) : -1.f;
    if (mode != "gate" && mode != "full" && mode != "skip" && mode != "detonly") {
        fprintf(stderr, "bad mode: %s\n", mode.c_str()); return 1;
    }
    if (patch != 320 && patch != 640) {
        fprintf(stderr, "patch must be 320 or 640, got %d\n", patch); return 1;
    }
    if (empty_threshold >= 0.f && empty_threshold <= 1.f && mode != "skip") {
        fprintf(stderr, "empty_threshold is only valid in skip mode\n"); return 1;
    }
    int decim = patch / kGate;
    bool use_gate = mode != "detonly";
    bool use_det = mode != "gate";

    aclrtContext ctx;
    if (aclInit(nullptr) != ACL_SUCCESS) { fprintf(stderr, "aclInit fail\n"); return 1; }
    if (aclrtSetDevice(0) != ACL_SUCCESS) { fprintf(stderr, "setDevice fail\n"); return 1; }
    aclrtCreateContext(&ctx, 0);
    Model gate{}, det{};
    if (use_gate && !gate.open(gate_path.c_str())) return 1;
    if (use_det && !det.open(det_path.c_str())) return 1;
    printf("[model] mode=%s patch=%d decim=%d gate_in=%zu det_in=%zu det_out=%zu\n",
           mode.c_str(), patch, decim, use_gate ? gate.in_size : 0,
           use_det ? det.in_size : 0, use_det ? det.out_size : 0);
    if (use_gate && gate.in_size != (size_t)kGate * kGate * 3 * 4) {
        fprintf(stderr, "gate input size mismatch\n"); return 1;
    }
    if (use_det && det.in_size != (size_t)patch * patch * 3 * 4) {
        fprintf(stderr, "det input size mismatch\n"); return 1;
    }
    if (use_det && (det.out_size % (4 * 5) != 0)) {
        fprintf(stderr, "det output size mismatch\n"); return 1;
    }

    std::vector<std::string> files;
    DIR *d = opendir(patch_dir.c_str());
    struct dirent *ent;
    while (d && (ent = readdir(d))) {
        std::string n = ent->d_name;
        if (n.size() > 4 && n.substr(n.size() - 4) == ".jpg") files.push_back(n);
    }
    if (d) closedir(d);
    std::sort(files.begin(), files.end());
    printf("[data] %zu patches from %s\n", files.size(), patch_dir.c_str());

    std::vector<float> gate_in((size_t)kGate * kGate * 3);
    std::vector<float> det_in((size_t)patch * patch * 3);
    if (use_gate) run_model(gate, gate_in);
    if (use_det) run_model(det, det_in);

    std::ofstream csv(out_csv);
    csv << "idx,file,gate_pred,p_empty,p_simple,p_complex,ran_det,n_det,boxes,prep_ms,gate_ms,det_ms,decode_ms,gprep_ms\n";
    csv.precision(4); csv << std::fixed;
    double sum_prep = 0, sum_gate = 0, sum_det = 0, sum_decode = 0, sum_gprep = 0;
    int n_det = 0, n = 0;
    double wall_start = now_ms();
    for (auto &fn : files) {
        double t0 = now_ms();
        int w = 0, h = 0;
        unsigned char *rgb = readJPEG(patch_dir + "/" + fn, w, h);
        if (!rgb || w != patch || h != patch) {
            fprintf(stderr, "[FATAL] decode/size idx=%d file=%s got=%dx%d expected=%dx%d\n",
                    n, fn.c_str(), w, h, patch, patch);
            if (rgb) stbi_image_free(rgb);
            csv.close();
            return 2;
        }
        double t1 = now_ms();
        double ms_decode = t1 - t0;

        int gate_pred = -1;
        float p0 = 0.f, p1 = 0.f, p2 = 0.f;
        double ms_gprep = 0.0, ms_gate = 0.0;
        if (use_gate) {
            for (int gy = 0; gy < kGate; ++gy)
                for (int gx = 0; gx < kGate; ++gx) {
                    int o = gy * kGate + gx;
                    gate_in[o] = getGatePixel(rgb, w, h, gy, gx, 0, decim) / 255.f;
                    gate_in[kGate * kGate + o] = getGatePixel(rgb, w, h, gy, gx, 1, decim) / 255.f;
                    gate_in[2 * kGate * kGate + o] = getGatePixel(rgb, w, h, gy, gx, 2, decim) / 255.f;
                }
            double t2 = now_ms();
            if (!run_model(gate, gate_in)) { fprintf(stderr, "[FATAL] gate idx=%d\n", n); return 3; }
            double t3 = now_ms();
            ms_gprep = t2 - t1;
            ms_gate = t3 - t2;
            float *g = (float *)gate.out_ptr;
            float mx = std::max({g[0], g[1], g[2]});
            float e0 = expf(g[0] - mx), e1 = expf(g[1] - mx), e2 = expf(g[2] - mx);
            float se = e0 + e1 + e2;
            p0 = e0 / se; p1 = e1 / se; p2 = e2 / se;
            gate_pred = (p0 > p1 && p0 > p2) ? 0 : (p1 > p2 ? 1 : 2);
        }

        bool skip_empty = mode == "skip" &&
            (empty_threshold >= 0.f ? p0 > empty_threshold : gate_pred == 0);
        bool need_det = use_det && !skip_empty;
        std::vector<Box> boxes;
        double ms_prep = 0.0, ms_det = 0.0;
        if (need_det) {
            double t4 = now_ms();
            for (int y = 0; y < patch; ++y)
                for (int x = 0; x < patch; ++x) {
                    int o = y * patch + x;
                    det_in[o] = rgb[3 * o] / 255.f;
                    det_in[patch * patch + o] = rgb[3 * o + 1] / 255.f;
                    det_in[2 * patch * patch + o] = rgb[3 * o + 2] / 255.f;
                }
            double t5 = now_ms();
            if (!run_model(det, det_in)) { fprintf(stderr, "[FATAL] det idx=%d\n", n); return 4; }
            double t6 = now_ms();
            ms_prep = t5 - t4;
            int n_anc = (int)(det.out_size / 4 / 5);
            decode_nms((float *)det.out_ptr, n_anc, patch, boxes);
            ms_det = t6 - t5;
            n_det++;
        }
        stbi_image_free(rgb);
        sum_prep += ms_prep; sum_gate += ms_gate; sum_det += ms_det;
        sum_decode += ms_decode; sum_gprep += ms_gprep;

        csv << n << "," << fn << "," << gate_pred << ","
            << std::setprecision(9) << p0 << "," << p1 << "," << p2 << std::setprecision(4)
            << "," << (need_det ? 1 : 0) << "," << boxes.size() << ",\"";
        for (size_t bi = 0; bi < boxes.size(); ++bi) {
            auto &b = boxes[bi];
            char bb[160];
            snprintf(bb, sizeof(bb), "%.1f,%.1f,%.1f,%.1f,%.3f", b.x1, b.y1, b.x2, b.y2, b.score);
            csv << bb << (bi + 1 < boxes.size() ? "|" : "");
        }
        csv << "\"," << ms_prep << "," << ms_gate << "," << ms_det << ","
            << ms_decode << "," << ms_gprep << "\n";
        n++;
        if (n % 500 == 0) { printf("[progress] %d/%zu\n", n, files.size()); fflush(stdout); }
    }
    double wall_ms = now_ms() - wall_start;
    csv.close();
    printf("[avg ms] decode=%.3f gprep=%.3f gate=%.3f prep/exec=%.3f det/exec=%.3f | total=%.3f (n=%d, det=%d)\n",
           sum_decode / n, sum_gprep / n, sum_gate / n,
           n_det ? sum_prep / n_det : 0.0, n_det ? sum_det / n_det : 0.0,
           (sum_decode + sum_gprep + sum_gate + sum_prep + sum_det) / n, n, n_det);
    printf("[wall] stream_ms=%.3f wall_ms_per_patch=%.4f output=%s\n",
           wall_ms, wall_ms / n, out_csv.c_str());

    std::ofstream js(out_csv + ".json");
    js.precision(6);
    js << "{\n"
       << "  \"status\": \"complete\",\n"
       << "  \"mode\": \"" << mode << "\",\n"
       << "  \"patch_size\": " << patch << ",\n"
       << "  \"gate_size\": " << (use_gate ? kGate : 0) << ",\n"
       << "  \"gate_decimation\": " << (use_gate ? decim : 0) << ",\n"
       << "  \"empty_threshold\": " << empty_threshold << ",\n"
       << "  \"threshold_policy\": \"" << (empty_threshold >= 0.f ? "p_empty_gt_threshold" : "argmax") << "\",\n"
       << "  \"n_patches\": " << n << ",\n"
       << "  \"n_detector_executed\": " << n_det << ",\n"
       << "  \"n_skipped\": " << n - n_det << ",\n"
       << "  \"run_rate\": " << (double)n_det / n << ",\n"
       << "  \"skip_rate\": " << 1.0 - (double)n_det / n << ",\n"
       << "  \"stream_wall_ms\": " << wall_ms << ",\n"
       << "  \"wall_ms_per_patch\": " << wall_ms / n << ",\n"
       << "  \"stage_total_ms\": {\"decode\": " << sum_decode << ", \"gprep\": " << sum_gprep
       << ", \"gate\": " << sum_gate << ", \"prep\": " << sum_prep << ", \"det\": " << sum_det << "},\n"
       << "  \"stage_mean_ms_per_patch\": {\"decode\": " << sum_decode / n << ", \"gprep\": " << sum_gprep / n
       << ", \"gate\": " << sum_gate / n << ", \"prep\": " << sum_prep / n << ", \"det\": " << sum_det / n << "},\n"
       << "  \"stage_mean_ms_per_executed\": {\"prep\": " << (n_det ? sum_prep / n_det : 0.0)
       << ", \"det\": " << (n_det ? sum_det / n_det : 0.0) << "}\n"
       << "}\n";
    js.close();

    if (use_gate) gate.close();
    if (use_det) det.close();
    aclrtDestroyContext(ctx); aclrtResetDevice(0); aclFinalize();
    return 0;
}
