# Fuzzy SVM-CNN Intrusion Detection System

A dual-layered intrusion detection system combining Fuzzy SVM and CNN with temporal logic for network security.

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- Git

### Setup

1. **Clone the repository**
```bash
git clone <your-repo-url>
cd fuzzy-svm-cnn-ids
```

2. **Create virtual environment**
```bash
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Download CICIDS2017 dataset**
- Create `data/CICIDS2017/` folder
- Download CSV files from [CICIDS2017 dataset](https://www.unb.ca/cic/datasets/ids-2017.html)
- Place CSV files in `data/CICIDS2017/`

## 📁 Project Structure

```
fuzzy-svm-cnn-ids/
├── config.py              # Configuration settings
├── utils.py               # Utility functions
├── data_loader.py         # Data loading and preprocessing
├── feature_engineering.py # Feature selection algorithm
├── fuzzy_svm.py           # Fuzzy SVM implementation
├── fuzzy_cnn.py           # Fuzzy CNN implementation
├── complete_evaluation.py # Full evaluation pipeline
├── multiclass_roc.py      # ROC analysis tools
├── data/                  # Dataset files (ignored)
├── results/               # Generated outputs (ignored)
├── logs/                  # Log files (ignored)
└── models/                # Saved models (ignored)
```

## 🔧 Usage

### 1. Quick Test
```bash
python quick_test_cicids.py
```

### 2. Feature Engineering Only
```bash
python feature_engineering.py
```

### 3. Train Individual Models
```bash
# Fuzzy SVM
python fuzzy_svm.py

# Fuzzy CNN
python fuzzy_cnn.py
```

### 4. Complete Evaluation Pipeline
```bash
python complete_evaluation.py
```

### 5. ROC Analysis
```bash
python multiclass_roc.py
```

## 📊 Outputs

The system generates:
- **Confusion matrices** (PNG)
- **ROC curves** (PNG)
- **Precision-Recall curves** (PNG)
- **Feature rankings** (CSV)
- **Performance metrics** (CSV, TXT)
- **Model comparison tables** (CSV, TXT)

All outputs are saved in the `results/` folder.

## ⚙️ Configuration

Edit `config.py` to modify:
- Dataset parameters
- Feature selection settings
- SVM hyperparameters
- CNN architecture
- Training parameters

## 🔍 Key Features

- **Dual-layered architecture**: Fuzzy SVM + CNN
- **Advanced feature engineering**: Information Gain + CRF ranking
- **Temporal modeling**: CNN with sequence learning
- **Comprehensive evaluation**: Multiple metrics and visualizations
- **Configurable parameters**: Easy customization

## 📈 Performance Metrics

The system evaluates:
- Accuracy, Precision, Recall, F1-Score
- ROC-AUC (per-class and averaged)
- Confusion matrices
- Runtime performance
- Feature importance rankings

## 🛠️ Troubleshooting

### Common Issues

1. **Missing dependencies**
```bash
pip install tensorflow scikit-learn pandas numpy matplotlib
```

2. **CICIDS2017 data not found**
- Ensure CSV files are in `data/CICIDS2017/`
- Check file permissions

3. **Memory issues**
- Reduce dataset size in config
- Use smaller batch sizes

4. **TensorFlow not found**
```bash
pip install tensorflow
```

## 📝 Development

### Adding New Features
1. Update configuration in `config.py`
2. Implement in respective modules
3. Update evaluation pipeline
4. Test with sample data

### Running Tests
```bash
python test_real_data.py
python test_fuzzy_svm_real.py
python test_cnn_real.py
```

## 📄 License

This project is for research purposes. Please cite appropriately if used in academic work.

## 🤝 Contributing

1. Fork the repository
2. Create feature branch
3. Make changes
4. Test thoroughly
5. Submit pull request

## 📞 Support

For issues or questions:
1. Check troubleshooting section
2. Review configuration settings
3. Ensure proper dataset format
4. Check system requirements