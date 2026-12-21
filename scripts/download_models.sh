#!/bin/bash
# 下载预训练模型脚本

set -e

MODEL_DIR="${MODEL_DIR:-/opt/ai-box/models}"

PROTOTXT_URL="https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/deploy.prototxt"
CAFFEMODEL_URL="https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/mobilenet_iter_73000.caffemodel"

echo "创建模型目录..."
mkdir -p "$MODEL_DIR"
cd "$MODEL_DIR"

echo "下载MobileNet SSD模型..."

# 先下到 .part，成功后才改名：下载中断不会留下残缺文件，
# 否则下次运行会把 0 字节文件当成"已存在"直接跳过，最后在加载模型时才报错。
fetch() {
    local url="$1" target="$2"
    if wget -q --tries=3 --timeout=30 --retry-connrefused "$url" -O "$target.part"; then
        mv -f "$target.part" "$target"
    else
        rm -f "$target.part"
        echo "✗ 下载失败: $target（检查网络后重跑本脚本）" >&2
        exit 1
    fi
}

# 非空才算已下载
present() {
    [ -s "$1" ]
}

# 下载MobileNet-SSD prototxt文件
if present "MobileNetSSD_deploy.prototxt"; then
    echo "- 模型已存在: MobileNetSSD_deploy.prototxt"
else
    fetch "$PROTOTXT_URL" "MobileNetSSD_deploy.prototxt"
    echo "✓ 下载完成: MobileNetSSD_deploy.prototxt"
fi

# 下载MobileNet-SSD caffemodel文件
if present "mobilenet_iter_73000.caffemodel"; then
    echo "- 模型已存在: mobilenet_iter_73000.caffemodel"
else
    echo "正在下载模型文件(约23MB)..."
    fetch "$CAFFEMODEL_URL" "mobilenet_iter_73000.caffemodel"
    echo "✓ 下载完成: mobilenet_iter_73000.caffemodel"
fi

echo ""
echo "=========================================="
echo "模型下载完成！"
echo "模型目录: $MODEL_DIR"
echo "=========================================="
