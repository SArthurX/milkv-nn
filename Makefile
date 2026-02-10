# Makefile for arcface_demo
#
# 使用方式:
#   make              - 編譯 (動態連結)
#   make STATIC=1     - 編譯 (靜態連結 libcviruntime-static.a)
#   make clean        - 清除
#   make run          - 編譯並執行測試
#

TOOLCHAIN = ../duo-buildroot-sdk-v2/host-tools/gcc/riscv64-linux-musl-x86_64/bin/riscv64-unknown-linux-musl-
CC       := $(TOOLCHAIN)gcc
CFLAGS   := -Wall -O2 -I.
LDFLAGS  := -Wl,-rpath,'$$ORIGIN'

LIBS     := -lm -lpthread -ldl -lstdc++

TARGET   := demo
SRC      := arcface_demo.c
MODEL    := arcface.cvimodel

ifdef STATIC
  LIBS += -Llib_riscv64 -Wl,--whole-archive -lcviruntime-static -Wl,--no-whole-archive -lcvikernel
else
  LIBS += -Llib_riscv64 -lcviruntime -lcvikernel
endif

.PHONY: all clean run

all: $(TARGET)

$(TARGET): $(SRC) cviruntime.h cvitpu_debug.h
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS) $(LIBS)

run: $(TARGET)
	./$(TARGET) $(MODEL)

clean:
	rm -f $(TARGET)
