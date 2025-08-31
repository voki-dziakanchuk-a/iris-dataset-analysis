#!/usr/bin/env python3
"""
Iris Dataset Analysis

This script analyzes the classical iris dataset with comprehensive visualizations
including bar plots and pie charts with pastel colormaps.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

def main():
    # Set style and colors
    plt.style.use('default')
    sns.set_palette("pastel")
    plt.rcParams['figure.figsize'] = (12, 8)
    plt.rcParams['font.size'] = 12
    
    print("Iris Dataset Analysis")
    print("=" * 50)
    
    # Load the iris dataset
    iris = load_iris()
    
    # Create a DataFrame
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df['target'] = iris.target
    df['species'] = iris.target_names[iris.target]
    
    print(f"Dataset shape: {df.shape}")
    print(f"Feature names: {iris.feature_names}")
    print(f"Target names: {iris.target_names}")
    
    # Basic dataset information
    print("\nDataset Info:")
    print(df.info())
    
    print("\n" + "="*50)
    print("DESCRIPTIVE STATISTICS")
    print("="*50)
    print(df.describe())
    
    print("\n" + "="*50)
    print("MISSING VALUES")
    print("="*50)
    print(df.isnull().sum())
    
    # Label Distribution Analysis
    print("\n" + "="*50)
    print("LABEL DISTRIBUTION ANALYSIS")
    print("="*50)
    
    species_counts = df['species'].value_counts()
    print("Species distribution:")
    print(species_counts)
    
    # Create a figure with two subplots side by side
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Bar plot
    colors = plt.cm.Pastel1(np.linspace(0, 1, len(species_counts)))
    bars = ax1.bar(species_counts.index, species_counts.values, 
                   color=colors, alpha=0.8, edgecolor='black', linewidth=1)
    ax1.set_title('Iris Species Distribution - Bar Plot', fontsize=16, fontweight='bold')
    ax1.set_xlabel('Species', fontsize=14)
    ax1.set_ylabel('Count', fontsize=14)
    ax1.grid(axis='y', alpha=0.3)
    
    # Add value labels on top of bars
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 1,
                 f'{int(height)}', ha='center', va='bottom', fontweight='bold')
    
    # Pie chart
    wedges, texts, autotexts = ax2.pie(species_counts.values, 
                                       labels=species_counts.index, 
                                       autopct='%1.1f%%',
                                       colors=colors, startangle=90, 
                                       explode=(0.05, 0.05, 0.05))
    ax2.set_title('Iris Species Distribution - Pie Chart', fontsize=16, fontweight='bold')
    
    # Enhance pie chart text
    for autotext in autotexts:
        autotext.set_color('black')
        autotext.set_fontweight('bold')
        autotext.set_fontsize(12)
    
    plt.tight_layout()
    plt.show()
    
    print(f"\nTotal samples: {len(df)}")
    print(f"Samples per species: {dict(species_counts)}")
    
    # Feature Distribution Analysis
    print("\n" + "="*50)
    print("FEATURE DISTRIBUTION ANALYSIS")
    print("="*50)
    
    # Create subplots for each feature
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.ravel()
    
    features = iris.feature_names
    colors = plt.cm.Pastel1(np.linspace(0, 1, 3))
    
    for i, feature in enumerate(features):
        ax = axes[i]
        
        # Create box plots for each species
        for j, species in enumerate(iris.target_names):
            data = df[df['species'] == species][feature]
            ax.boxplot(data, positions=[j+1], patch_artist=True, 
                      boxprops=dict(facecolor=colors[j], alpha=0.7),
                      medianprops=dict(color='black', linewidth=2))
        
        ax.set_title(f'{feature.replace("_", " ").title()} Distribution by Species', 
                    fontsize=14, fontweight='bold')
        ax.set_xlabel('Species')
        ax.set_ylabel(feature.replace('_', ' ').title() + ' (cm)')
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels(iris.target_names)
        ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # Histogram distribution for each feature
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.ravel()
    
    for i, feature in enumerate(features):
        ax = axes[i]
        
        for j, species in enumerate(iris.target_names):
            data = df[df['species'] == species][feature]
            ax.hist(data, bins=15, alpha=0.7, label=species, 
                   color=colors[j], edgecolor='black')
        
        ax.set_title(f'{feature.replace("_", " ").title()} Histogram by Species', 
                    fontsize=14, fontweight='bold')
        ax.set_xlabel(feature.replace('_', ' ').title() + ' (cm)')
        ax.set_ylabel('Frequency')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # Correlation Analysis
    print("\n" + "="*50)
    print("CORRELATION ANALYSIS")
    print("="*50)
    
    correlation_matrix = df[iris.feature_names].corr()
    
    plt.figure(figsize=(10, 8))
    mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
    sns.heatmap(correlation_matrix, mask=mask, annot=True, cmap='Pastel1', center=0,
                square=True, linewidths=0.5, cbar_kws={"shrink": .8})
    plt.title('Feature Correlation Matrix', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.show()
    
    print("\nCorrelation insights:")
    print(f"Strongest positive correlation: Petal length vs Petal width ({correlation_matrix.iloc[2,3]:.3f})")
    print(f"Strongest negative correlation: Sepal width vs Petal length ({correlation_matrix.iloc[1,2]:.3f})")
    
    # Scatter Plot Analysis
    print("\n" + "="*50)
    print("SCATTER PLOT ANALYSIS")
    print("="*50)
    
    # Create a pairplot using seaborn
    plt.figure(figsize=(12, 10))
    sns.pairplot(df, hue='species', palette='pastel', diag_kind='hist', height=2.5)
    plt.suptitle('Pair Plot of Iris Features by Species', y=1.02, fontsize=16, fontweight='bold')
    plt.show()
    
    # Most informative scatter plot: Petal length vs Petal width
    plt.figure(figsize=(10, 8))
    
    for i, species in enumerate(iris.target_names):
        data = df[df['species'] == species]
        plt.scatter(data['petal length (cm)'], data['petal width (cm)'], 
                   c=[colors[i]], label=species, alpha=0.8, s=80, 
                   edgecolors='black', linewidth=0.5)
    
    plt.xlabel('Petal Length (cm)', fontsize=14)
    plt.ylabel('Petal Width (cm)', fontsize=14)
    plt.title('Petal Length vs Petal Width by Species', fontsize=16, fontweight='bold')
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    # Statistical Summary by Species
    print("\n" + "="*60)
    print("STATISTICAL SUMMARY BY SPECIES")
    print("="*60)
    
    for species in iris.target_names:
        print(f"\n{species.upper()}:")
        print("-" * 30)
        species_data = df[df['species'] == species][iris.feature_names]
        print(species_data.describe())
        print(f"\nTotal samples: {len(species_data)}")
    
    # Conclusion
    print("\n" + "="*60)
    print("CONCLUSION")
    print("="*60)
    print("\nThis analysis of the iris dataset reveals:")
    print("\n1. **Balanced Dataset**: The dataset contains 50 samples of each of the three iris species")
    print("2. **Feature Relationships**: Petal length and petal width show the strongest correlation")
    print("3. **Species Separation**: The species are well-separated based on petal measurements")
    print("4. **Clear Patterns**: Each species has distinct characteristics that make classification possible")
    print("\nThe iris dataset serves as an excellent example of a well-structured classification problem with clear feature separability between classes.")

if __name__ == "__main__":
    main()

