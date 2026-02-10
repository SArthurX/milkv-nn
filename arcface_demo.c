  /*
 * arcface_demo.c
 *
 * 使用 cviruntime API 載入 arcface.cvimodel 並進行推理的範例程式。
 * 此範例展示完整的 API 流程：
 *   1. RegisterModel   - 載入模型
 *   2. GetInputOutputTensors - 取得輸入/輸出 tensor
 *   3. 填入輸入資料 (預處理)
 *   4. Forward          - 執行推理
 *   5. 讀取輸出資料 (後處理)
 *   6. CleanupModel     - 釋放模型資源
 *
 * 編譯: make
 * 用法: ./arcface_demo arcface.cvimodel
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "cviruntime.h"

/* ---- 輔助函數：印出 tensor 資訊 ---- */
static void print_tensor_info(const char *label, CVI_TENSOR *tensor) {
    CVI_SHAPE shape = CVI_NN_TensorShape(tensor);
    printf("  %s: name=\"%s\", shape=[", label, CVI_NN_TensorName(tensor));
    for (size_t i = 0; i < shape.dim_size; i++) {
        printf("%d%s", shape.dim[i], (i + 1 < shape.dim_size) ? "," : "");
    }
    printf("], fmt=%d, count=%zu, size=%zu bytes\n",
           tensor->fmt, CVI_NN_TensorCount(tensor), CVI_NN_TensorSize(tensor));
}

/* ---- 輔助函數：計算兩個特徵向量的餘弦相似度 ---- */
static float cosine_similarity(const float *a, const float *b, int len) {
    float dot = 0.0f, norm_a = 0.0f, norm_b = 0.0f;
    for (int i = 0; i < len; i++) {
        dot    += a[i] * b[i];
        norm_a += a[i] * a[i];
        norm_b += b[i] * b[i];
    }
    if (norm_a == 0.0f || norm_b == 0.0f) return 0.0f;
    return dot / (sqrtf(norm_a) * sqrtf(norm_b));
}

/* ---- 輔助函數：印出特徵向量 (前 N 個元素) ---- */
static void print_feature(const float *feature, int total, int show_n) {
    if (show_n > total) show_n = total;
    printf("  Feature[0..%d]: ", show_n - 1);
    for (int i = 0; i < show_n; i++) {
        printf("%.4f ", feature[i]);
    }
    if (show_n < total) printf("... (%d total)", total);
    printf("\n");
}

int main(int argc, char *argv[]) {
    if (argc < 2) {
        printf("用法: %s <model.cvimodel> [raw_input.bin]\n", argv[0]);
        printf("\n");
        printf("  model.cvimodel  - cvimodel 模型檔案路徑\n");
        printf("  raw_input.bin   - (可選) 原始輸入二進位檔案\n");
        printf("                    若未提供，將使用全零資料進行測試推理\n");
        return 1;
    }

    const char *model_file = argv[1];
    const char *input_file = (argc >= 3) ? argv[2] : NULL;
    CVI_MODEL_HANDLE model = NULL;
    CVI_RC ret;

    /* ================================================================
     * 步驟 1: 載入模型 (RegisterModel)
     * ================================================================ */
    printf("=== 步驟 1: 載入模型 ===\n");
    ret = CVI_NN_RegisterModel(model_file, &model);
    if (ret != CVI_RC_SUCCESS) {
        printf("錯誤: CVI_NN_RegisterModel 失敗, err=%d\n", ret);
        return 1;
    }
    printf("模型載入成功: %s\n", model_file);

    /* 取得模型版本 */
    int32_t major, minor;
    ret = CVI_NN_GetModelVersion(model, &major, &minor);
    if (ret == CVI_RC_SUCCESS) {
        printf("模型版本: %d.%d\n", major, minor);
    }

    /* ================================================================
     * 步驟 2: 取得輸入/輸出 Tensor
     * ================================================================ */
    printf("\n=== 步驟 2: 取得輸入/輸出 Tensor ===\n");
    CVI_TENSOR *input_tensors = NULL;
    CVI_TENSOR *output_tensors = NULL;
    int32_t input_num = 0;
    int32_t output_num = 0;

    ret = CVI_NN_GetInputOutputTensors(model,
                                        &input_tensors, &input_num,
                                        &output_tensors, &output_num);
    if (ret != CVI_RC_SUCCESS) {
        printf("錯誤: CVI_NN_GetInputOutputTensors 失敗, err=%d\n", ret);
        CVI_NN_CleanupModel(model);
        return 1;
    }

    printf("輸入 Tensor 數量: %d\n", input_num);
    for (int i = 0; i < input_num; i++) {
        print_tensor_info("input", &input_tensors[i]);
    }

    printf("輸出 Tensor 數量: %d\n", output_num);
    for (int i = 0; i < output_num; i++) {
        print_tensor_info("output", &output_tensors[i]);
    }

    /* 取得第一個輸入 tensor 的形狀 (通常為 NCHW: 1x3x112x112) */
    CVI_TENSOR *input = CVI_NN_GetTensorByName(CVI_NN_DEFAULT_TENSOR,
                                                 input_tensors, input_num);
    CVI_TENSOR *output = CVI_NN_GetTensorByName(CVI_NN_DEFAULT_TENSOR,
                                                  output_tensors, output_num);
    if (!input || !output) {
        printf("錯誤: 無法取得預設 tensor\n");
        CVI_NN_CleanupModel(model);
        return 1;
    }

    CVI_SHAPE in_shape = CVI_NN_TensorShape(input);
    size_t input_size = CVI_NN_TensorSize(input);
    printf("\n輸入 shape: N=%d, C=%d, H=%d, W=%d (共 %zu bytes)\n",
           in_shape.dim[0], in_shape.dim[1], in_shape.dim[2], in_shape.dim[3],
           input_size);

    /* ================================================================
     * 步驟 3: 填入輸入資料 (預處理)
     * ================================================================ */
    printf("\n=== 步驟 3: 填入輸入資料 ===\n");
    void *input_ptr = CVI_NN_TensorPtr(input);

    if (input_file) {
        /* 從檔案載入原始資料 */
        FILE *fp = fopen(input_file, "rb");
        if (!fp) {
            printf("錯誤: 無法開啟輸入檔案 %s\n", input_file);
            CVI_NN_CleanupModel(model);
            return 1;
        }
        fseek(fp, 0, SEEK_END);
        long fsize = ftell(fp);
        fseek(fp, 0, SEEK_SET);

        if ((size_t)fsize != input_size) {
            printf("警告: 檔案大小 (%ld) 與 tensor 大小 (%zu) 不符\n",
                   fsize, input_size);
        }

        size_t read_size = (size_t)fsize < input_size ? (size_t)fsize : input_size;
        size_t nread = fread(input_ptr, 1, read_size, fp);
        fclose(fp);
        printf("已從 %s 載入 %zu bytes\n", input_file, nread);
    } else {
        /* 沒有提供輸入檔案，填入全零進行測試 */
        printf("未提供輸入檔案，使用全零資料進行測試推理...\n");
        memset(input_ptr, 0, input_size);
    }

    /* ================================================================
     * 步驟 4: 執行推理 (Forward)
     * ================================================================ */
    printf("\n=== 步驟 4: 執行推理 ===\n");
    ret = CVI_NN_Forward(model, input_tensors, input_num,
                          output_tensors, output_num);
    if (ret != CVI_RC_SUCCESS) {
        printf("錯誤: CVI_NN_Forward 失敗, err=%d\n", ret);
        CVI_NN_CleanupModel(model);
        return 1;
    }
    printf("推理完成!\n");

    /* ================================================================
     * 步驟 5: 讀取輸出 (後處理)
     * ================================================================ */
    printf("\n=== 步驟 5: 讀取輸出結果 ===\n");
    float *feature = (float *)CVI_NN_TensorPtr(output);
    int feature_dim = (int)CVI_NN_TensorCount(output);
    printf("特徵向量維度: %d\n", feature_dim);
    print_feature(feature, feature_dim, 10);

    /* 計算特徵向量的 L2 norm */
    float norm = 0.0f;
    for (int i = 0; i < feature_dim; i++) {
        norm += feature[i] * feature[i];
    }
    norm = sqrtf(norm);
    printf("  L2 Norm: %.6f\n", norm);

    /* ================================================================
     * 步驟 6: 清理模型資源
     * ================================================================ */
    printf("\n=== 步驟 6: 清理資源 ===\n");
    CVI_NN_CleanupModel(model);
    printf("模型資源已釋放\n");

    printf("\n完成! 模型推理流程正常。\n");
    return 0;
}
