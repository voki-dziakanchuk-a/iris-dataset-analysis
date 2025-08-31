# Iris Dataset Analysis

This project provides comprehensive analysis of the classical iris dataset with beautiful visualizations using pastel colormaps.

## Features

- **Label Distribution Analysis**: Bar plots and pie charts showing the distribution of iris species
- **Feature Distribution Analysis**: Box plots and histograms for each feature across species
- **Correlation Analysis**: Heatmap showing relationships between features
- **Scatter Plot Analysis**: Pair plots and focused scatter plots
- **Statistical Summary**: Detailed statistics for each species
- **Pastel Colormaps**: All visualizations use beautiful pastel color schemes

## Files

- `iris_analysis.py` - Python script version of the analysis
- `iris_analysis.ipynb` - Jupyter notebook version
- `requirements.txt` - Python package dependencies
- `README.md` - This file

## Installation

1. Install the required packages:
```bash
pip install -r requirements.txt
```

## Usage

### Option 1: Run the Python Script
```bash
python iris_analysis.py
```

### Option 2: Use the Jupyter Notebook
1. Start Jupyter:
```bash
jupyter notebook
```

2. Open `iris_analysis.ipynb`

## Dataset Information

The iris dataset contains:
- **150 samples** of iris flowers
- **4 features**: sepal length, sepal width, petal length, petal width (all in cm)
- **3 species**: Setosa, Versicolor, Virginica
- **Balanced classes**: 50 samples per species

## Key Insights

1. **Balanced Dataset**: Equal representation of all three species
2. **Feature Relationships**: Strong correlation between petal length and width
3. **Species Separation**: Clear separation based on petal measurements
4. **Classification Potential**: Excellent dataset for machine learning

## Visualizations

All plots use pastel colormaps and include:
- Bar plots and pie charts for distributions
- Box plots for feature analysis
- Histograms for frequency distributions
- Correlation heatmaps
- Scatter plots and pair plots

## Requirements

- Python 3.7+
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- jupyter (for notebook version)

## License

This project is open source and available under the MIT License.

