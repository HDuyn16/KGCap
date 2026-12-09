#!/bin/bash
set -e

echo "=============================="
echo " Upgrade pip & setuptools"
echo "=============================="
pip install --upgrade pip setuptools

echo "=============================="
echo " Core scientific packages"
echo "=============================="
pip install numpy pandas matplotlib

echo "=============================="
echo " NLP & Vietnamese processing"
echo "=============================="
pip install underthesea stanza pyvi

echo "=============================="
echo " Evaluation & utilities"
echo "=============================="
pip install pycocotools tqdm==4.66.1 ftfy regex

echo "=============================="
echo " Transformers & HuggingFace"
echo "=============================="
pip uninstall -y transformers tokenizers || true
pip install transformers tokenizers sentencepiece huggingface-hub==0.16.2

echo "=============================="
echo " Vision & CLIP"
echo "=============================="
pip install git+https://github.com/openai/CLIP.git@a9b1bf5920416aaeaec965c25dd9e8f98c864f16
pip install -U open_clip_torch

echo "=============================="
echo " YOLO / Ultralytics"
echo "=============================="
pip install ultralytics

echo "=============================="
echo " Setup completed successfully!"
echo "=============================="
