# Retinal Disease Detection Using Deep Learning on OCT Images

Classifies retinal OCT scans into four categories (CNV, DME, DRUSEN, NORMAL)
using a PyTorch ResNet18 model with transfer learning, with a Streamlit app.

**Disclaimer:** educational prototype, not a clinical diagnostic tool.

## Results (test set, 1,000 images)
| Model | Test accuracy |
|---|---|
| ResNet18 | 97.6% |
| DenseNet121 | 97.1% |
| VGG16 | 96.0% |
| MobileNetV2 | 95.2% |

A repeat ResNet18 run scored 96.3%, showing natural variation between runs.

## Setup
    pip install -r requirements.txt
    streamlit run app.py

Model weights (.pth) are not included in this repository.

## Dataset
OCT2017 from Hugging Face: zacharielegault/Kermany2017-OCT
