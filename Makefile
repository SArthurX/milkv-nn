# Makefile — SCRFD 人臉偵測 + ArcFace 特徵提取 整合管線
#
# 使用方式:
#   make              - 編譯 face_pipeline (動態連結)
#   make STATIC=1     - 編譯 face_pipeline (靜態連結 cviruntime)
#   make demo         - 編譯舊的 arcface_demo (僅 ArcFace)
#   make clean        - 清除所有產物
#   make help         - 顯示用法說明
#

# ---- 工具鏈 ----
TOOLCHAIN_DIR := ../duo-buildroot-sdk-v2/host-tools/gcc/riscv64-linux-musl-x86_64
CC       := $(TOOLCHAIN_DIR)/bin/riscv64-unknown-linux-musl-gcc
CXX      := $(TOOLCHAIN_DIR)/bin/riscv64-unknown-linux-musl-g++



# ---- OpenCV 路徑 ----
# OPENCV_DIR  := lib/opencv/build/install
# OPENCV_INC  := $(OPENCV_DIR)/include/opencv4
# OPENCV_LIB  := $(OPENCV_DIR)/lib


# ---- SDK TPU 路徑 (含 OpenCV 3.2 + cviruntime) ----
SDK_TPU  := ../duo-buildroot-sdk-v2/install/soc_sg2002_milkv_duo256m_musl_riscv64_sd/tpu_musl_riscv64/cvitek_tpu_sdk

# ---- OpenCV 路徑 (使用 SDK 內的 OpenCV 3.2, 與目標板一致) ----
OPENCV_INC  := $(SDK_TPU)/include
OPENCV_LIB  := $(SDK_TPU)/lib

# ---- CVI Runtime 路徑 ----
CVI_LIB     := lib

# ---- 編譯旗標 ----
CXXFLAGS := -Wall -O2 -std=c++11 -I. -I$(OPENCV_INC)
CFLAGS   := -Wall -O2 -I.
LDFLAGS  := -L$(OPENCV_LIB) -L$(CVI_LIB) \
            -Wl,-rpath,'$$ORIGIN/lib' \
            -Wl,-rpath,'$$ORIGIN'

# ---- 連結函式庫 ----
# OpenCV (imgcodecs 依賴 imgproc 依賴 core, 順序很重要)
OPENCV_LIBS := -lopencv_imgcodecs -lopencv_imgproc -lopencv_core

# CVI Runtime
ifdef STATIC
  CVI_LIBS := -Wl,--whole-archive -lcviruntime-static -Wl,--no-whole-archive -lcvikernel
else
  CVI_LIBS := -lcviruntime -lcvikernel
endif

COMMON_LIBS := -lm -lpthread -ldl -lstdc++

# ---- 目標 ----
TARGET        := face_pipeline
TARGET_SRC    := face_pipeline.cpp
SCRFD_MODEL   := scrfd_500m_bnkps_432_768.cvimodel
ARCFACE_MODEL := arcface.cvimodel

DEMO_TARGET   := demo
DEMO_SRC      := arcface_demo.c

.PHONY: all clean demo help

all: $(TARGET)

# ---- face_pipeline: SCRFD + ArcFace + OpenCV ----
$(TARGET): $(TARGET_SRC) cviruntime.h cvitpu_debug.h
	$(CXX) $(CXXFLAGS) -o $@ $< $(LDFLAGS) $(OPENCV_LIBS) $(CVI_LIBS) $(COMMON_LIBS)
	@echo ""
	@echo "=== 編譯完成: $(TARGET) ==="
	@echo "用法: ./$(TARGET) $(SCRFD_MODEL) $(ARCFACE_MODEL) <image.jpg> [output.jpg] [score_thresh]"

# ---- demo: 舊的 arcface_demo (不需要 OpenCV) ----
demo: $(DEMO_TARGET)

$(DEMO_TARGET): $(DEMO_SRC) cviruntime.h cvitpu_debug.h
	$(CC) $(CFLAGS) -o $@ $< -L$(CVI_LIB) $(LDFLAGS) $(CVI_LIBS) $(COMMON_LIBS)

clean:
	rm -f $(TARGET) $(DEMO_TARGET)

help:
	@echo "=== SCRFD + ArcFace 人臉管線 ==="
	@echo ""
	@echo "編譯:"
	@echo "  make              - 編譯 face_pipeline (動態連結)"
	@echo "  make STATIC=1     - 編譯 face_pipeline (靜態連結)"
	@echo "  make demo         - 編譯舊的 arcface_demo"
	@echo "  make clean        - 清除"
	@echo ""
	@echo "執行 (在目標板上):"
	@echo "  ./face_pipeline $(SCRFD_MODEL) $(ARCFACE_MODEL) photo.jpg"
	@echo "  ./face_pipeline $(SCRFD_MODEL) $(ARCFACE_MODEL) photo.jpg 0.6 result.jpg"
	@echo ""
	@echo "部署:"
	@echo "  需要複製到目標板: face_pipeline, *.cvimodel,"
	@echo "  以及 lib/ 目錄下的 .so 檔案 (cviruntime, cvikernel, opencv)"
