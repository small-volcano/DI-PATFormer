# DI-PATFormer

Training code for **DI-PATFormer: ECG-PPG Transformer Conditioned on Demographic Information for Cuffless Blood Pressure Estimation**.

## Method

Separate encoders process ECG and peripheral PPG. Four of the eight cross-attention heads use a learned Gaussian lag bias to favor ECG features preceding each PPG query. The other four use unrestricted attention. Demographic variables modulate intermediate features through FiLM. The regression head predicts systolic and diastolic blood pressure in mmHg.

## Installation

Use Python 3.10 or later with PyTorch installed for your hardware.

```bash
python -m pip install -r requirements.txt
```

## Data

Obtain the MATLAB v7.3 development subsets from [PulseDB](https://github.com/pulselabteam/PulseDB) under the providers' access terms. Each 10-second window has 1,250 samples per channel. MIMIC-III uses age and sex. VitalDB also supplies weight and BMI.

## Train

```bash
python scripts/train.py --cohort mimic --train /path/to/MIMIC_Train_Subset.mat --out runs/mimic
python scripts/train.py --cohort vitaldb --train /path/to/VitalDB_Train_Subset.mat --out runs/vital
```

The training script writes the checkpoint with the lowest validation MAE and a JSON file containing model settings and demographic normalization statistics. See [training protocol](docs/TRAINING.md) for the repeat-run settings.

## Citation

```bibtex
@misc{huang_di_patformer,
  title={DI-PATFormer: ECG-PPG Transformer Conditioned on Demographic Information for Cuffless Blood Pressure Estimation},
  author={Huang, Yongming and Bu, Can and Fan, Peiyu and Li, Zhuorong and Yin, Zixuan and Yang, Zhiyuan and Sun, Zhiyuan},
  note={Manuscript}
}
```
