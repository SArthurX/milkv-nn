/*
 * face_pipeline.cpp
 *
 * SCRFD 人臉偵測 + ArcFace 特徵提取 整合管線
 *
 * 流程:
 *   1. 使用 OpenCV 讀取輸入圖片
 *   2. Letterbox 縮放至 SCRFD 模型輸入大小
 *   3. SCRFD 推理 → 偵測人臉 (bounding box + 5 個關鍵點)
 *   4. 對每個偵測到的人臉，使用 5 點關鍵點做 similarity transform 對齊
 *   5. ArcFace 推理 → 提取 512 維特徵向量
 *   6. 輸出結果 (bbox, landmarks, feature vector)
 *   7. (可選) 儲存偵測結果的標註圖片
 *
 * 用法:
 *   ./face_pipeline <scrfd.cvimodel> <arcface.cvimodel> <image> [output.jpg] [score_thresh]
 *
 * 範例:
 *   ./face_pipeline scrfd_500m_bnkps_432_768.cvimodel arcface.cvimodel test.jpg
 *   ./face_pipeline scrfd_500m_bnkps_432_768.cvimodel arcface.cvimodel test.jpg result.jpg
 *   ./face_pipeline scrfd_500m_bnkps_432_768.cvimodel arcface.cvimodel test.jpg result.jpg 0.6
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <vector>
#include <algorithm>
#include <string>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>

#include "cviruntime.h"

/* ============================================================
 * 常數
 * ============================================================ */
static const float DEFAULT_SCORE_THRESH = 0.5f;
static const float NMS_THRESH           = 0.4f;
static const int   STRIDES[]            = {8, 16, 32};
static const int   NUM_STRIDES          = 3;

/* ArcFace 112x112 標準 5 點參考座標 */
static const float REF_PTS[5][2] = {
    {38.2946f, 51.6963f},   /* 左眼 */
    {73.5318f, 51.5014f},   /* 右眼 */
    {56.0252f, 71.7366f},   /* 鼻尖 */
    {41.5493f, 92.3655f},   /* 左嘴角 */
    {70.7299f, 92.2041f}    /* 右嘴角 */
};

/* ============================================================
 * 資料結構
 * ============================================================ */
struct FaceInfo {
    float x1, y1, x2, y2;      /* 原圖座標的 bounding box */
    float score;
    float landmarks[10];        /* 5 個關鍵點 (x0,y0,...,x4,y4) */
    std::vector<float> feature; /* ArcFace 特徵向量 */
};

struct LetterboxInfo {
    float scale;
    int   pad_x, pad_y;
    int   new_w, new_h;
};

struct StrideOutput {
    int stride;
    int grid_h, grid_w;
    int num_anchors;
    CVI_TENSOR *score_t;
    CVI_TENSOR *bbox_t;
    CVI_TENSOR *kps_t;          /* 可為 NULL */
};

/* ============================================================
 * 輔助函數: tensor 資訊列印
 * ============================================================ */
static void print_tensor(const char *tag, CVI_TENSOR *t) {
    CVI_SHAPE s = CVI_NN_TensorShape(t);
    printf("  [%s] \"%s\" shape=[", tag, CVI_NN_TensorName(t));
    for (size_t i = 0; i < s.dim_size; i++)
        printf("%d%s", s.dim[i], i + 1 < s.dim_size ? "," : "");
    printf("] fmt=%d pixel_fmt=%d qscale=%.6f count=%zu\n",
           t->fmt, t->pixel_format, t->qscale, CVI_NN_TensorCount(t));
}

/* ============================================================
 * 輔助函數: 取得 tensor float 資料 (自動處理量化)
 * ============================================================ */
static void get_float_data(CVI_TENSOR *t, std::vector<float> &out) {
    size_t n = CVI_NN_TensorCount(t);
    out.resize(n);
    void *p = CVI_NN_TensorPtr(t);

    switch (t->fmt) {
    case CVI_FMT_FP32:
        memcpy(out.data(), p, n * sizeof(float));
        break;
    case CVI_FMT_INT8: {
        int8_t *ip = (int8_t *)p;
        float qs = CVI_NN_TensorQuantScale(t);
        if (qs == 0.0f) qs = 1.0f;
        for (size_t i = 0; i < n; i++) out[i] = ip[i] * qs;
        break;
    }
    case CVI_FMT_UINT8: {
        uint8_t *up = (uint8_t *)p;
        float qs = CVI_NN_TensorQuantScale(t);
        if (qs == 0.0f) qs = 1.0f;
        for (size_t i = 0; i < n; i++) out[i] = up[i] * qs;
        break;
    }
    case CVI_FMT_BF16: {
        uint16_t *bp = (uint16_t *)p;
        for (size_t i = 0; i < n; i++) {
            uint32_t tmp = (uint32_t)bp[i] << 16;
            memcpy(&out[i], &tmp, sizeof(float));
        }
        break;
    }
    default:
        fprintf(stderr, "警告: 未知 tensor 格式 %d, 假設 FP32\n", t->fmt);
        memcpy(out.data(), p, n * sizeof(float));
        break;
    }
}

/* ============================================================
 * Letterbox 等比縮放 + 灰色邊界填充
 * ============================================================ */
static cv::Mat letterbox(const cv::Mat &img, int tw, int th, LetterboxInfo &info) {
    float sw = (float)tw / img.cols;
    float sh = (float)th / img.rows;
    info.scale = std::min(sw, sh);
    info.new_w = (int)(img.cols * info.scale);
    info.new_h = (int)(img.rows * info.scale);
    info.pad_x = (tw - info.new_w) / 2;
    info.pad_y = (th - info.new_h) / 2;

    cv::Mat resized;
    cv::resize(img, resized, cv::Size(info.new_w, info.new_h));

    cv::Mat padded(th, tw, CV_8UC3, cv::Scalar(0, 0, 0));
    resized.copyTo(padded(cv::Rect(info.pad_x, info.pad_y, info.new_w, info.new_h)));
    return padded;
}

/* ============================================================
 * 判斷 tensor 是 NCHW 還是 NHWC
 *
 * 啟發式: 如果 dim[3] 是小數 (1,3,4) 且 dim[1] 比較大 → NHWC
 *         否則 → NCHW
 * ============================================================ */
static bool is_nhwc(const CVI_SHAPE &shape) {
    if (shape.dim_size != 4) return false;
    /* NHWC: dim=[N, H, W, C] — C 通常是 1 或 3 */
    /* NCHW: dim=[N, C, H, W] — C 通常是 1 或 3 */
    return (shape.dim[3] <= 4 && shape.dim[1] > 4);
}

static void get_tensor_dims(const CVI_SHAPE &shape, int &N, int &C, int &H, int &W) {
    if (is_nhwc(shape)) {
        N = shape.dim[0]; H = shape.dim[1]; W = shape.dim[2]; C = shape.dim[3];
    } else {
        N = shape.dim[0]; C = shape.dim[1]; H = shape.dim[2]; W = shape.dim[3];
    }
}

/* ============================================================
 * 將 OpenCV 圖片填入 CVI tensor
 *
 * 根據 tensor 的 pixel_format 決定 RGB/BGR 順序，
 * 根據 tensor 的 fmt 決定是否需要手動做 normalize。
 * 自動偵測 NCHW / NHWC 格式並正確排列資料。
 * ============================================================ */
static void fill_tensor(CVI_TENSOR *t, const cv::Mat &img_bgr) {
    CVI_SHAPE shape = CVI_NN_TensorShape(t);
    int N, C, H, W;
    get_tensor_dims(shape, N, C, H, W);
    bool nhwc = is_nhwc(shape);

    /* 確保尺寸一致 */
    cv::Mat resized = img_bgr;
    if (img_bgr.cols != W || img_bgr.rows != H)
        cv::resize(img_bgr, resized, cv::Size(W, H));

    /* 根據 pixel_format 決定色彩通道順序 */
    cv::Mat converted;
    switch (t->pixel_format) {
    case CVI_NN_PIXEL_BGR_PACKED:
    case CVI_NN_PIXEL_BGR_PLANAR:
        converted = resized;
        break;
    case CVI_NN_PIXEL_RGB_PACKED:
    case CVI_NN_PIXEL_RGB_PLANAR:
    default:
        /* 大多數 InsightFace 模型預期 RGB */
        cv::cvtColor(resized, converted, cv::COLOR_BGR2RGB);
        break;
    }

    void *ptr = CVI_NN_TensorPtr(t);

    if (t->fmt == CVI_FMT_UINT8 || t->fmt == CVI_FMT_INT8) {
        uint8_t *dst = (uint8_t *)ptr;
        if (nhwc) {
            /* NHWC: 直接逐行拷貝 (OpenCV 本身就是 HWC) */
            for (int h = 0; h < H; h++) {
                const uint8_t *row = converted.ptr<uint8_t>(h);
                memcpy(dst + h * W * C, row, W * C);
            }
        } else {
            /* NCHW: 拆成 planar */
            for (int c = 0; c < C; c++)
                for (int h = 0; h < H; h++) {
                    const uint8_t *row = converted.ptr<uint8_t>(h);
                    for (int w = 0; w < W; w++)
                        dst[c * H * W + h * W + w] = row[w * C + c];
                }
        }
    } else {
        /* FP32: 需手動 normalize → (pixel - mean) * scale */
        float *dst = (float *)ptr;
        float m[3] = {t->mean[0], t->mean[1], t->mean[2]};
        float s[3] = {t->scale[0], t->scale[1], t->scale[2]};

        /* 若模型未設定 mean/scale，使用常見人臉預設值 */
        if (s[0] == 0.0f && s[1] == 0.0f && s[2] == 0.0f) {
            m[0] = m[1] = m[2] = 127.5f;
            s[0] = s[1] = s[2] = 1.0f / 128.0f;
        }
        if (nhwc) {
            /* NHWC FP32 */
            for (int h = 0; h < H; h++) {
                const uint8_t *row = converted.ptr<uint8_t>(h);
                for (int w = 0; w < W; w++)
                    for (int c = 0; c < C; c++)
                        dst[h * W * C + w * C + c] =
                            ((float)row[w * C + c] - m[c]) * s[c];
            }
        } else {
            /* NCHW FP32 */
            for (int c = 0; c < C; c++)
                for (int h = 0; h < H; h++) {
                    const uint8_t *row = converted.ptr<uint8_t>(h);
                    for (int w = 0; w < W; w++)
                        dst[c * H * W + h * W + w] =
                            ((float)row[w * C + c] - m[c]) * s[c];
            }
        }
    }
}

/* ============================================================
 * NMS (Non-Maximum Suppression)
 * ============================================================ */
static float calc_iou(const FaceInfo &a, const FaceInfo &b) {
    float xx1 = std::max(a.x1, b.x1), yy1 = std::max(a.y1, b.y1);
    float xx2 = std::min(a.x2, b.x2), yy2 = std::min(a.y2, b.y2);
    float inter = std::max(0.f, xx2 - xx1) * std::max(0.f, yy2 - yy1);
    float ua = (a.x2 - a.x1) * (a.y2 - a.y1);
    float ub = (b.x2 - b.x1) * (b.y2 - b.y1);
    return inter / (ua + ub - inter + 1e-6f);
}

static void nms(std::vector<FaceInfo> &faces, float thresh) {
    std::sort(faces.begin(), faces.end(),
              [](const FaceInfo &a, const FaceInfo &b) {
                  return a.score > b.score;
              });
    std::vector<bool> skip(faces.size(), false);
    std::vector<FaceInfo> res;
    for (size_t i = 0; i < faces.size(); i++) {
        if (skip[i]) continue;
        res.push_back(faces[i]);
        for (size_t j = i + 1; j < faces.size(); j++)
            if (!skip[j] && calc_iou(faces[i], faces[j]) > thresh)
                skip[j] = true;
    }
    faces = res;
}

/* ============================================================
 * 匹配 SCRFD 輸出 tensor → stride 分組
 *
 * 策略:
 *   1. 根據模型輸入 H/W 計算每個 stride 的預期 grid 大小
 *   2. 將每個輸出 tensor 的 (dim[2], dim[3]) 與預期 grid 匹配
 *   3. 同一 stride 群組內，按 dim[1] (channel) 大小排序:
 *      最小 → score (num_anchors)
 *      中等 → bbox  (num_anchors × 4)
 *      最大 → kps   (num_anchors × 10)
 * ============================================================ */
static bool match_outputs(CVI_TENSOR *outs, int n,
                          int input_h, int input_w,
                          std::vector<StrideOutput> &so_list) {
    struct Expected { int stride, h, w; };
    Expected expected[NUM_STRIDES];
    for (int i = 0; i < NUM_STRIDES; i++) {
        expected[i].stride = STRIDES[i];
        expected[i].h = (input_h + STRIDES[i] - 1) / STRIDES[i];
        expected[i].w = (input_w + STRIDES[i] - 1) / STRIDES[i];
    }

    /* 分組: tensor_ids[stride_idx] */
    std::vector<int> groups[NUM_STRIDES];
    int actual_h[NUM_STRIDES], actual_w[NUM_STRIDES];
    for (int i = 0; i < NUM_STRIDES; i++) {
        actual_h[i] = expected[i].h;
        actual_w[i] = expected[i].w;
    }

    for (int i = 0; i < n; i++) {
        CVI_SHAPE s = CVI_NN_TensorShape(&outs[i]);
        if (s.dim_size != 4) continue;

        bool matched = false;
        for (int g = 0; g < NUM_STRIDES; g++) {
            /* NCHW: dim[2]=H, dim[3]=W */
            if (s.dim[2] == expected[g].h && s.dim[3] == expected[g].w) {
                groups[g].push_back(i);
                matched = true;
                break;
            }
            /* 允許 H 有 ±1 誤差 (ceil vs floor) */
            if (abs(s.dim[2] - expected[g].h) <= 1 && s.dim[3] == expected[g].w) {
                actual_h[g] = s.dim[2];
                groups[g].push_back(i);
                matched = true;
                break;
            }
        }
        if (!matched) {
            printf("  警告: 輸出 tensor %d (shape %d,%d,%d,%d) 無法匹配任何 stride\n",
                   i, s.dim[0], s.dim[1], s.dim[2], s.dim[3]);
        }
    }

    /* 各群組內識別 score/bbox/kps */
    for (int g = 0; g < NUM_STRIDES; g++) {
        if (groups[g].empty()) {
            printf("  警告: stride %d 沒有匹配的 tensor\n", STRIDES[g]);
            continue;
        }

        /* 按 channel 數 (dim[1]) 由小到大排序 */
        std::sort(groups[g].begin(), groups[g].end(),
                  [&](int a, int b) {
                      return CVI_NN_TensorShape(&outs[a]).dim[1] <
                             CVI_NN_TensorShape(&outs[b]).dim[1];
                  });

        StrideOutput so;
        so.stride = STRIDES[g];
        so.grid_h = actual_h[g];
        so.grid_w = actual_w[g];
        so.num_anchors = 0;
        so.score_t = so.bbox_t = so.kps_t = NULL;

        for (int idx : groups[g]) {
            int ch = CVI_NN_TensorShape(&outs[idx]).dim[1];
            if (!so.score_t) {
                so.score_t = &outs[idx];
                so.num_anchors = ch;
            } else if (!so.bbox_t && ch == so.num_anchors * 4) {
                so.bbox_t = &outs[idx];
            } else if (!so.kps_t && ch == so.num_anchors * 10) {
                so.kps_t = &outs[idx];
            } else {
                printf("  警告: stride %d 有未預期的 tensor (ch=%d)\n", so.stride, ch);
            }
        }

        if (so.score_t && so.bbox_t) {
            so_list.push_back(so);
        } else {
            printf("  警告: stride %d 不完整 (score=%s, bbox=%s)\n",
                   so.stride, so.score_t ? "有" : "缺", so.bbox_t ? "有" : "缺");
        }
    }

    return !so_list.empty();
}

/* ============================================================
 * 解碼 SCRFD 輸出
 *
 * SCRFD 的 bbox 格式: [left, top, right, bottom] — 距 anchor 中心的距離
 *   x1 = cx - left * stride
 *   y1 = cy - top * stride
 *   x2 = cx + right * stride
 *   y2 = cy + bottom * stride
 *
 * SCRFD 的 kps 格式: [dx0, dy0, dx1, dy1, ..., dx4, dy4]
 *   point_x = cx + dx * stride
 *   point_y = cy + dy * stride
 * ============================================================ */
static void decode_scrfd(const std::vector<StrideOutput> &outputs,
                         float score_thresh,
                         const LetterboxInfo &lb,
                         int orig_w, int orig_h,
                         std::vector<FaceInfo> &faces) {
    for (const auto &so : outputs) {
        std::vector<float> sd, bd, kd;
        get_float_data(so.score_t, sd);
        get_float_data(so.bbox_t, bd);
        bool has_kps = (so.kps_t != NULL);
        if (has_kps) get_float_data(so.kps_t, kd);

        int H = so.grid_h, W = so.grid_w;
        int stride = so.stride;
        int na = so.num_anchors;

        for (int a = 0; a < na; a++) {
            for (int y = 0; y < H; y++) {
                for (int x = 0; x < W; x++) {
                    float score = sd[a * H * W + y * W + x];
                    if (score < score_thresh) continue;

                    float cx = (float)x * stride;
                    float cy = (float)y * stride;

                    /* 解碼 bbox */
                    int bi = a * 4;
                    float l = bd[(bi + 0) * H * W + y * W + x] * stride;
                    float t = bd[(bi + 1) * H * W + y * W + x] * stride;
                    float r = bd[(bi + 2) * H * W + y * W + x] * stride;
                    float b = bd[(bi + 3) * H * W + y * W + x] * stride;

                    FaceInfo f;
                    f.score = score;

                    /* letterbox 座標 → 原圖座標 */
                    f.x1 = std::max(0.f, std::min((cx - l - lb.pad_x) / lb.scale, (float)orig_w));
                    f.y1 = std::max(0.f, std::min((cy - t - lb.pad_y) / lb.scale, (float)orig_h));
                    f.x2 = std::max(0.f, std::min((cx + r - lb.pad_x) / lb.scale, (float)orig_w));
                    f.y2 = std::max(0.f, std::min((cy + b - lb.pad_y) / lb.scale, (float)orig_h));

                    /* 過濾無效的 bbox */
                    if (f.x2 - f.x1 < 1.0f || f.y2 - f.y1 < 1.0f) continue;

                    /* 解碼 landmarks */
                    memset(f.landmarks, 0, sizeof(f.landmarks));
                    if (has_kps) {
                        int ki = a * 10;
                        for (int p = 0; p < 5; p++) {
                            float kx = cx + kd[(ki + 2 * p) * H * W + y * W + x] * stride;
                            float ky = cy + kd[(ki + 2 * p + 1) * H * W + y * W + x] * stride;
                            f.landmarks[2 * p]     = (kx - lb.pad_x) / lb.scale;
                            f.landmarks[2 * p + 1] = (ky - lb.pad_y) / lb.scale;
                        }
                    }

                    faces.push_back(f);
                }
            }
        }
    }
}

/* ============================================================
 * 計算 Similarity Transform (旋轉 + 等比縮放 + 平移)
 *
 * 給定 5 對 src/dst 點，用最小二乘法求解:
 *   dst_x = a * src_x - b * src_y + tx
 *   dst_y = b * src_x + a * src_y + ty
 *
 * 10 方程 4 未知數，SVD 求解
 * ============================================================ */
static cv::Mat similarity_transform(const float src[5][2],
                                    const float dst[5][2]) {
    cv::Mat A(10, 4, CV_64F);
    cv::Mat B(10, 1, CV_64F);

    for (int i = 0; i < 5; i++) {
        A.at<double>(2 * i, 0) = src[i][0];
        A.at<double>(2 * i, 1) = -src[i][1];
        A.at<double>(2 * i, 2) = 1.0;
        A.at<double>(2 * i, 3) = 0.0;
        B.at<double>(2 * i)    = dst[i][0];

        A.at<double>(2 * i + 1, 0) = src[i][1];
        A.at<double>(2 * i + 1, 1) = src[i][0];
        A.at<double>(2 * i + 1, 2) = 0.0;
        A.at<double>(2 * i + 1, 3) = 1.0;
        B.at<double>(2 * i + 1)    = dst[i][1];
    }

    cv::Mat X;
    cv::solve(A, B, X, cv::DECOMP_SVD);

    double a  = X.at<double>(0);
    double b  = X.at<double>(1);
    double tx = X.at<double>(2);
    double ty = X.at<double>(3);

    return (cv::Mat_<double>(2, 3) << a, -b, tx,
                                       b,  a, ty);
}

/* ============================================================
 * 人臉對齊: 使用偵測到的 5 個關鍵點 → warp 至標準 112×112
 * ============================================================ */
static cv::Mat align_face(const cv::Mat &img, const float lm[10], int size) {
    float src[5][2];
    for (int i = 0; i < 5; i++) {
        src[i][0] = lm[2 * i];
        src[i][1] = lm[2 * i + 1];
    }

    cv::Mat M = similarity_transform(src, REF_PTS);
    cv::Mat aligned;
    cv::warpAffine(img, aligned, M, cv::Size(size, size));
    return aligned;
}

/* ============================================================
 * 餘弦相似度
 * ============================================================ */
static float cosine_sim(const float *a, const float *b, int n) {
    float dot = 0, na2 = 0, nb2 = 0;
    for (int i = 0; i < n; i++) {
        dot += a[i] * b[i];
        na2 += a[i] * a[i];
        nb2 += b[i] * b[i];
    }
    return (na2 > 0 && nb2 > 0) ? dot / (sqrtf(na2) * sqrtf(nb2)) : 0.0f;
}

/* ============================================================
 * 在圖片上繪製偵測結果 (bbox + landmarks)
 * ============================================================ */
static void draw_results(cv::Mat &img, const std::vector<FaceInfo> &faces) {
    for (size_t i = 0; i < faces.size(); i++) {
        const FaceInfo &f = faces[i];
        /* 畫 bounding box */
        cv::rectangle(img,
                      cv::Point((int)f.x1, (int)f.y1),
                      cv::Point((int)f.x2, (int)f.y2),
                      cv::Scalar(0, 255, 0), 2);

        /* 畫 score 文字 */
        char buf[64];
        snprintf(buf, sizeof(buf), "#%zu %.2f", i + 1, f.score);
        cv::putText(img, buf,
                    cv::Point((int)f.x1, (int)f.y1 - 5),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5,
                    cv::Scalar(0, 255, 0), 1);

        /* 畫 5 個關鍵點 */
        cv::Scalar colors[] = {
            {0, 0, 255},     /* 左眼: 紅 */
            {0, 255, 0},     /* 右眼: 綠 */
            {255, 0, 0},     /* 鼻尖: 藍 */
            {0, 255, 255},   /* 左嘴角: 黃 */
            {255, 0, 255}    /* 右嘴角: 紫 */
        };
        for (int k = 0; k < 5; k++) {
            cv::circle(img,
                       cv::Point((int)f.landmarks[2 * k],
                                 (int)f.landmarks[2 * k + 1]),
                       3, colors[k], -1);
        }
    }
}

/* ============================================================
 * Main
 * ============================================================ */
int main(int argc, char *argv[]) {
    if (argc < 4) {
        printf("用法: %s <scrfd.cvimodel> <arcface.cvimodel> <image> "
               "[output.jpg] [score_thresh]\n\n", argv[0]);
        printf("  scrfd.cvimodel   - SCRFD 人臉偵測模型\n");
        printf("  arcface.cvimodel - ArcFace 特徵提取模型\n");
        printf("  image            - 輸入圖片路徑 (jpg/png)\n");
        printf("  output.jpg       - (可選) 儲存標註後的圖片\n");
        printf("  score_thresh     - (可選) 信心分數閾值, 預設 %.2f\n",
               DEFAULT_SCORE_THRESH);
        return 1;
    }

    const char *scrfd_path   = argv[1];
    const char *arcface_path = argv[2];
    const char *image_path   = argv[3];
    const char *output_path  = NULL;
    float score_thresh       = DEFAULT_SCORE_THRESH;

    /* 智慧解析第 4~5 個參數: 數字 → score_thresh, 否則 → output_path */
    for (int i = 4; i < argc && i <= 5; i++) {
        char *endp = NULL;
        float val = strtof(argv[i], &endp);
        if (endp != argv[i] && *endp == '\0' && val > 0.0f && val < 1.0f) {
            score_thresh = val;
        } else {
            output_path = argv[i];
        }
    }

    CVI_RC ret;

    /* ================================================================
     * 步驟 1: 讀取圖片
     * ================================================================ */
    printf("=== 步驟 1: 讀取圖片 ===\n");
    cv::Mat img = cv::imread(image_path, cv::IMREAD_COLOR);
    if (img.empty()) {
        printf("錯誤: 無法讀取圖片 %s\n", image_path);
        return 1;
    }
    printf("圖片: %s (%d x %d)\n", image_path, img.cols, img.rows);

    /* ================================================================
     * 步驟 2: 載入 SCRFD 模型
     * ================================================================ */
    printf("\n=== 步驟 2: 載入 SCRFD 模型 ===\n");
    CVI_MODEL_HANDLE scrfd_model = NULL;
    ret = CVI_NN_RegisterModel(scrfd_path, &scrfd_model);
    if (ret != CVI_RC_SUCCESS) {
        printf("錯誤: 無法載入 SCRFD 模型 (err=%d)\n", ret);
        return 1;
    }
    printf("SCRFD 模型載入成功: %s\n", scrfd_path);

    CVI_TENSOR *scrfd_in = NULL, *scrfd_out = NULL;
    int32_t scrfd_in_num = 0, scrfd_out_num = 0;
    ret = CVI_NN_GetInputOutputTensors(scrfd_model,
                                       &scrfd_in, &scrfd_in_num,
                                       &scrfd_out, &scrfd_out_num);
    if (ret != CVI_RC_SUCCESS) {
        printf("錯誤: CVI_NN_GetInputOutputTensors 失敗\n");
        CVI_NN_CleanupModel(scrfd_model);
        return 1;
    }

    printf("SCRFD 輸入 tensor (%d):\n", scrfd_in_num);
    for (int i = 0; i < scrfd_in_num; i++) print_tensor("in", &scrfd_in[i]);
    printf("SCRFD 輸出 tensor (%d):\n", scrfd_out_num);
    for (int i = 0; i < scrfd_out_num; i++) print_tensor("out", &scrfd_out[i]);

    /* 從模型取得輸入大小 */
    CVI_SHAPE in_shape = CVI_NN_TensorShape(&scrfd_in[0]);
    int model_h = in_shape.dim[2], model_w = in_shape.dim[3];
    printf("SCRFD 輸入大小: %d x %d (HxW)\n", model_h, model_w);

    /* ================================================================
     * 步驟 3: 前處理 — Letterbox 縮放
     * ================================================================ */
    printf("\n=== 步驟 3: 前處理 (Letterbox) ===\n");
    LetterboxInfo lb;
    cv::Mat padded = letterbox(img, model_w, model_h, lb);
    printf("Letterbox: scale=%.4f, pad=(%d,%d), resized=(%d,%d)\n",
           lb.scale, lb.pad_x, lb.pad_y, lb.new_w, lb.new_h);

    /* 填入 SCRFD 輸入 tensor */
    fill_tensor(&scrfd_in[0], padded);

    /* ================================================================
     * 步驟 4: SCRFD 推理
     * ================================================================ */
    printf("\n=== 步驟 4: SCRFD 推理 ===\n");
    ret = CVI_NN_Forward(scrfd_model, scrfd_in, scrfd_in_num,
                         scrfd_out, scrfd_out_num);
    if (ret != CVI_RC_SUCCESS) {
        printf("錯誤: SCRFD 推理失敗 (err=%d)\n", ret);
        CVI_NN_CleanupModel(scrfd_model);
        return 1;
    }
    printf("SCRFD 推理完成\n");

    /* ================================================================
     * 步驟 5: SCRFD 後處理 — 解碼 + NMS
     * ================================================================ */
    printf("\n=== 步驟 5: SCRFD 後處理 ===\n");

    std::vector<StrideOutput> stride_outputs;
    if (!match_outputs(scrfd_out, scrfd_out_num, model_h, model_w, stride_outputs)) {
        printf("錯誤: 無法匹配 SCRFD 輸出 tensor\n");
        CVI_NN_CleanupModel(scrfd_model);
        return 1;
    }

    printf("成功匹配 %zu 個 stride 層:\n", stride_outputs.size());
    for (const auto &so : stride_outputs)
        printf("  stride=%d  grid=%dx%d  anchors=%d  kps=%s\n",
               so.stride, so.grid_h, so.grid_w, so.num_anchors,
               so.kps_t ? "有" : "無");

    std::vector<FaceInfo> faces;
    decode_scrfd(stride_outputs, score_thresh, lb, img.cols, img.rows, faces);
    printf("NMS 前: %zu 個候選框\n", faces.size());

    nms(faces, NMS_THRESH);
    printf("NMS 後: %zu 張人臉\n", faces.size());

    if (faces.empty()) {
        printf("\n未偵測到人臉 (嘗試降低 score_thresh)\n");
        CVI_NN_CleanupModel(scrfd_model);
        return 0;
    }

    /* ================================================================
     * 步驟 6: 釋放 SCRFD 模型, 騰出記憶體給 ArcFace
     *         (Duo 板 ION 記憶體有限, 無法同時載入兩個模型)
     * ================================================================ */
    printf("\n=== 步驟 6: 釋放 SCRFD 模型 (騰出記憶體) ===\n");
    CVI_NN_CleanupModel(scrfd_model);
    scrfd_model = NULL;
    printf("SCRFD 模型已釋放\n");

    /* ================================================================
     * 步驟 7: 載入 ArcFace 模型
     * ================================================================ */
    printf("\n=== 步驟 7: 載入 ArcFace 模型 ===\n");
    CVI_MODEL_HANDLE arcface_model = NULL;
    ret = CVI_NN_RegisterModel(arcface_path, &arcface_model);
    if (ret != CVI_RC_SUCCESS) {
        printf("錯誤: 無法載入 ArcFace 模型 (err=%d)\n", ret);
        return 1;
    }
    printf("ArcFace 模型載入成功: %s\n", arcface_path);

    CVI_TENSOR *arc_in = NULL, *arc_out = NULL;
    int32_t arc_in_num = 0, arc_out_num = 0;
    ret = CVI_NN_GetInputOutputTensors(arcface_model,
                                       &arc_in, &arc_in_num,
                                       &arc_out, &arc_out_num);
    if (ret != CVI_RC_SUCCESS) {
        printf("錯誤: ArcFace GetInputOutputTensors 失敗\n");
        CVI_NN_CleanupModel(arcface_model);
        return 1;
    }

    printf("ArcFace 輸入 tensor (%d):\n", arc_in_num);
    for (int i = 0; i < arc_in_num; i++) print_tensor("in", &arc_in[i]);
    printf("ArcFace 輸出 tensor (%d):\n", arc_out_num);
    for (int i = 0; i < arc_out_num; i++) print_tensor("out", &arc_out[i]);

    CVI_SHAPE arc_shape = CVI_NN_TensorShape(&arc_in[0]);
    int arc_N, arc_C, face_h, face_w;
    get_tensor_dims(arc_shape, arc_N, arc_C, face_h, face_w);
    int feature_dim = (int)CVI_NN_TensorCount(&arc_out[0]);
    printf("ArcFace 輸入: %s [%d,%d,%d,%d] → %dx%d, C=%d, 特徵維度: %d\n",
           is_nhwc(arc_shape) ? "NHWC" : "NCHW",
           arc_shape.dim[0], arc_shape.dim[1], arc_shape.dim[2], arc_shape.dim[3],
           face_h, face_w, arc_C, feature_dim);

    /* ================================================================
     * 步驟 8: 逐張人臉 — 對齊 + ArcFace 特徵提取
     * ================================================================ */
    printf("\n=== 步驟 8: 人臉特徵提取 ===\n");
    for (size_t i = 0; i < faces.size(); i++) {
        FaceInfo &face = faces[i];

        /* 判斷是否有有效的 landmarks */
        bool has_lm = false;
        for (int k = 0; k < 10; k++) {
            if (face.landmarks[k] != 0.0f) { has_lm = true; break; }
        }

        cv::Mat face_crop;
        if (has_lm) {
            /* 使用 5 點 landmarks 做 similarity transform 對齊 */
            face_crop = align_face(img, face.landmarks, face_h);
        } else {
            /* 無 landmarks → 直接裁切 bbox 並 resize */
            int x1 = std::max(0, (int)face.x1);
            int y1 = std::max(0, (int)face.y1);
            int x2 = std::min(img.cols, (int)face.x2);
            int y2 = std::min(img.rows, (int)face.y2);
            if (x2 <= x1 || y2 <= y1) {
                printf("  人臉 #%zu: bbox 無效, 跳過\n", i + 1);
                continue;
            }
            cv::Mat roi = img(cv::Rect(x1, y1, x2 - x1, y2 - y1));
            cv::resize(roi, face_crop, cv::Size(face_w, face_h));
        }

        if (face_crop.empty()) {
            printf("  人臉 #%zu: 對齊失敗, 跳過\n", i + 1);
            continue;
        }

        /* 填入 ArcFace 輸入 tensor */
        fill_tensor(&arc_in[0], face_crop);

        /* ArcFace 推理 */
        ret = CVI_NN_Forward(arcface_model, arc_in, arc_in_num,
                             arc_out, arc_out_num);
        if (ret != CVI_RC_SUCCESS) {
            printf("  人臉 #%zu: ArcFace 推理失敗 (err=%d)\n", i + 1, ret);
            continue;
        }

        /* 取得特徵向量 */
        get_float_data(&arc_out[0], face.feature);
        printf("  人臉 #%zu: 特徵提取完成 (dim=%zu)\n", i + 1, face.feature.size());
    }

    /* ================================================================
     * 步驟 9: 輸出結果
     * ================================================================ */
    printf("\n");
    printf("========================================\n");
    printf("  偵測結果: 共 %zu 張人臉\n", faces.size());
    printf("========================================\n");

    for (size_t i = 0; i < faces.size(); i++) {
        const FaceInfo &f = faces[i];
        printf("\n--- 人臉 #%zu ---\n", i + 1);
        printf("  BBox: (%.1f, %.1f) - (%.1f, %.1f)  score=%.4f\n",
               f.x1, f.y1, f.x2, f.y2, f.score);
        printf("  大小: %.0f x %.0f pixels\n", f.x2 - f.x1, f.y2 - f.y1);

        printf("  關鍵點:");
        for (int k = 0; k < 5; k++)
            printf(" (%.1f, %.1f)", f.landmarks[2 * k], f.landmarks[2 * k + 1]);
        printf("\n");

        if (!f.feature.empty()) {
            int show = std::min((int)f.feature.size(), 10);
            printf("  特徵向量[0..%d]:", show - 1);
            for (int j = 0; j < show; j++) printf(" %.4f", f.feature[j]);
            if ((int)f.feature.size() > show)
                printf(" ... (共 %zu 維)", f.feature.size());
            printf("\n");

            float norm = 0;
            for (float v : f.feature) norm += v * v;
            printf("  L2 Norm: %.6f\n", sqrtf(norm));
        }
    }

    /* 多張人臉時印出相似度矩陣 */
    if (faces.size() > 1) {
        printf("\n=== 人臉相似度矩陣 (cosine) ===\n");
        for (size_t i = 0; i < faces.size(); i++) {
            for (size_t j = i + 1; j < faces.size(); j++) {
                if (!faces[i].feature.empty() && !faces[j].feature.empty()) {
                    float sim = cosine_sim(
                        faces[i].feature.data(),
                        faces[j].feature.data(),
                        std::min(faces[i].feature.size(), faces[j].feature.size()));
                    printf("  Face#%zu vs Face#%zu: %.4f\n", i + 1, j + 1, sim);
                }
            }
        }
    }

    /* ================================================================
     * (可選) 儲存標註圖片
     * ================================================================ */
    if (output_path) {
        printf("\n=== 儲存標註圖片: %s ===\n", output_path);
        cv::Mat vis = img.clone();
        draw_results(vis, faces);
        if (cv::imwrite(output_path, vis))
            printf("已儲存\n");
        else
            printf("儲存失敗\n");
    }

    /* ================================================================
     * 步驟 10: 清理
     * ================================================================ */
    printf("\n=== 清理資源 ===\n");
    CVI_NN_CleanupModel(arcface_model);
    printf("完成!\n");

    return 0;
}
