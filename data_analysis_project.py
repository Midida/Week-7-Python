"""
Data Analysis Project - Complete Implementation
==============================================

This script demonstrates:
1. Loading and exploring a dataset
2. Basic data analysis and statistics
3. Data visualization with multiple chart types
4. Error handling and data cleaning

Dataset: Iris dataset (available via sklearn)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
import warnings
import sys
import os

# Fix encoding issues on Windows
if sys.platform == "win32":
    import codecs
    sys.stdout = codecs.getwriter("utf-8")(sys.stdout.detach())

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Set style for better-looking plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def load_and_explore_dataset():
    """
    Task 1: Load and Explore the Dataset
    """
    print("=" * 60)
    print("TASK 1: LOADING AND EXPLORING THE DATASET")
    print("=" * 60)
    
    try:
        # Load the Iris dataset
        print("Loading Iris dataset...")
        iris = load_iris()
        
        # Create DataFrame
        df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
        df['species'] = iris.target_names[iris.target]
        
        print(f"Dataset loaded successfully!")
        print(f"Dataset shape: {df.shape}")
        
        # Display first few rows
        print("\nFirst 5 rows of the dataset:")
        print("-" * 40)
        print(df.head())
        
        # Display last few rows
        print("\nLast 5 rows of the dataset:")
        print("-" * 40)
        print(df.tail())
        
        # Explore structure
        print("\nDataset structure:")
        print("-" * 40)
        print(f"Data types:\n{df.dtypes}")
        
        # Check for missing values
        print("\nMissing values:")
        print("-" * 40)
        missing_values = df.isnull().sum()
        print(missing_values)
        
        if missing_values.sum() == 0:
            print("[OK] No missing values found in the dataset!")
        else:
            print("[WARNING] Missing values found. Cleaning data...")
            # Fill missing values with median for numerical columns
            for col in df.select_dtypes(include=[np.number]).columns:
                df[col].fillna(df[col].median(), inplace=True)
            
            # Fill missing values with mode for categorical columns
            for col in df.select_dtypes(include=['object']).columns:
                df[col].fillna(df[col].mode()[0], inplace=True)
            
            print("[OK] Missing values cleaned!")
        
        # Basic info about the dataset
        print("\nDataset information:")
        print("-" * 40)
        print(df.info())
        
        return df
        
    except Exception as e:
        print(f"[ERROR] Error loading dataset: {e}")
        return None

def basic_data_analysis(df):
    """
    Task 2: Basic Data Analysis
    """
    print("\n" + "=" * 60)
    print("TASK 2: BASIC DATA ANALYSIS")
    print("=" * 60)
    
    if df is None:
        print("[ERROR] Cannot perform analysis - no dataset available")
        return
    
    # Basic statistics for numerical columns
    print("Basic statistics for numerical columns:")
    print("-" * 50)
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    print(df[numerical_cols].describe())
    
    # Additional statistics
    print("\nAdditional statistics:")
    print("-" * 30)
    for col in numerical_cols:
        print(f"{col}:")
        print(f"  Mean: {df[col].mean():.3f}")
        print(f"  Median: {df[col].median():.3f}")
        print(f"  Mode: {df[col].mode().iloc[0]:.3f}")
        print(f"  Standard Deviation: {df[col].std():.3f}")
        print(f"  Variance: {df[col].var():.3f}")
        print(f"  Range: {df[col].max() - df[col].min():.3f}")
        print()
    
    # Grouping analysis
    print("Grouping analysis by species:")
    print("-" * 40)
    species_stats = df.groupby('species')[numerical_cols].agg(['mean', 'median', 'std'])
    print(species_stats)
    
    # Correlation analysis
    print("\nCorrelation matrix for numerical features:")
    print("-" * 45)
    correlation_matrix = df[numerical_cols].corr()
    print(correlation_matrix)
    
    # Interesting findings
    print("\n[ANALYSIS] INTERESTING FINDINGS:")
    print("-" * 30)
    
    # Find species with largest/smallest features
    for col in numerical_cols:
        max_species = df.loc[df[col].idxmax(), 'species']
        min_species = df.loc[df[col].idxmin(), 'species']
        print(f"• {col}:")
        print(f"  - Largest: {max_species} ({df[col].max():.2f})")
        print(f"  - Smallest: {min_species} ({df[col].min():.2f})")
    
    # Species distribution
    print(f"\n• Species distribution:")
    species_counts = df['species'].value_counts()
    for species, count in species_counts.items():
        percentage = (count / len(df)) * 100
        print(f"  - {species}: {count} samples ({percentage:.1f}%)")

def create_visualizations(df):
    """
    Task 3: Data Visualization
    """
    print("\n" + "=" * 60)
    print("TASK 3: DATA VISUALIZATION")
    print("=" * 60)
    
    if df is None:
        print("[ERROR] Cannot create visualizations - no dataset available")
        return
    
    # Create a figure with subplots
    fig = plt.figure(figsize=(20, 15))
    
    # 1. Line Chart - Trends over time (using index as time proxy)
    print("Creating Line Chart - Feature trends across samples...")
    plt.subplot(2, 3, 1)
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    
    for col in numerical_cols:
        plt.plot(df.index, df[col], label=col.replace(' (cm)', ''), linewidth=2)
    
    plt.title('Feature Trends Across Samples', fontsize=14, fontweight='bold')
    plt.xlabel('Sample Index')
    plt.ylabel('Measurement (cm)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 2. Bar Chart - Comparison across categories
    print("Creating Bar Chart - Average measurements by species...")
    plt.subplot(2, 3, 2)
    species_means = df.groupby('species')[numerical_cols].mean()
    
    x = np.arange(len(species_means.index))
    width = 0.2
    
    for i, col in enumerate(numerical_cols):
        plt.bar(x + i * width, species_means[col], width, 
                label=col.replace(' (cm)', ''), alpha=0.8)
    
    plt.title('Average Measurements by Species', fontsize=14, fontweight='bold')
    plt.xlabel('Species')
    plt.ylabel('Average Measurement (cm)')
    plt.xticks(x + width * 1.5, species_means.index)
    plt.legend()
    plt.grid(True, alpha=0.3, axis='y')
    
    # 3. Histogram - Distribution of numerical column
    print("Creating Histogram - Distribution of sepal length...")
    plt.subplot(2, 3, 3)
    plt.hist(df['sepal length (cm)'], bins=15, alpha=0.7, color='skyblue', 
             edgecolor='black', linewidth=0.5)
    plt.title('Distribution of Sepal Length', fontsize=14, fontweight='bold')
    plt.xlabel('Sepal Length (cm)')
    plt.ylabel('Frequency')
    plt.grid(True, alpha=0.3, axis='y')
    
    # 4. Scatter Plot - Relationship between two numerical columns
    print("Creating Scatter Plot - Sepal length vs Petal length...")
    plt.subplot(2, 3, 4)
    
    # Color points by species
    colors = {'setosa': 'red', 'versicolor': 'green', 'virginica': 'blue'}
    for species in df['species'].unique():
        subset = df[df['species'] == species]
        plt.scatter(subset['sepal length (cm)'], subset['petal length (cm)'], 
                   c=colors[species], label=species, alpha=0.7, s=60)
    
    plt.title('Sepal Length vs Petal Length', fontsize=14, fontweight='bold')
    plt.xlabel('Sepal Length (cm)')
    plt.ylabel('Petal Length (cm)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 5. Box Plot - Distribution by species
    print("Creating Box Plot - Feature distributions by species...")
    plt.subplot(2, 3, 5)
    df_melted = df.melt(id_vars=['species'], 
                       value_vars=numerical_cols,
                       var_name='feature', value_name='measurement')
    
    # Create box plot using seaborn for better styling
    sns.boxplot(data=df_melted, x='feature', y='measurement', hue='species')
    plt.title('Feature Distributions by Species', fontsize=14, fontweight='bold')
    plt.xlabel('Features')
    plt.ylabel('Measurement (cm)')
    plt.xticks(rotation=45)
    plt.legend(title='Species')
    
    # 6. Correlation Heatmap
    print("Creating Correlation Heatmap...")
    plt.subplot(2, 3, 6)
    correlation_matrix = df[numerical_cols].corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                square=True, fmt='.2f', cbar_kws={'shrink': 0.8})
    plt.title('Feature Correlation Matrix', fontsize=14, fontweight='bold')
    
    # Adjust layout and save
    plt.tight_layout()
    plt.savefig('data_analysis_visualizations.png', dpi=300, bbox_inches='tight')
    print("[OK] Visualizations saved as 'data_analysis_visualizations.png'")
    
    # Display the plot
    plt.show()
    
    # Additional individual plots with more customization
    create_individual_plots(df)

def create_individual_plots(df):
    """
    Create additional individual plots with enhanced customization
    """
    print("\nCreating additional customized plots...")
    
    # Enhanced scatter plot matrix
    plt.figure(figsize=(12, 10))
    pd.plotting.scatter_matrix(df[numerical_cols], 
                              c=df['species'].astype('category').cat.codes,
                              figsize=(12, 10), alpha=0.7, s=60)
    plt.suptitle('Scatter Plot Matrix of All Features', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('scatter_matrix.png', dpi=300, bbox_inches='tight')
    print("[OK] Scatter matrix saved as 'scatter_matrix.png'")
    plt.show()
    
    # Species distribution pie chart
    plt.figure(figsize=(8, 6))
    species_counts = df['species'].value_counts()
    colors = ['#ff9999', '#66b3ff', '#99ff99']
    
    plt.pie(species_counts.values, labels=species_counts.index, autopct='%1.1f%%',
            colors=colors, startangle=90, explode=(0.05, 0.05, 0.05))
    plt.title('Distribution of Species in Dataset', fontsize=14, fontweight='bold')
    plt.axis('equal')
    plt.savefig('species_distribution.png', dpi=300, bbox_inches='tight')
    print("[OK] Species distribution saved as 'species_distribution.png'")
    plt.show()

def main():
    """
    Main function to execute all tasks
    """
    print("STARTING DATA ANALYSIS PROJECT")
    print("Using Iris Dataset from sklearn.datasets")
    print("=" * 60)
    
    # Task 1: Load and explore dataset
    df = load_and_explore_dataset()
    
    # Task 2: Basic data analysis
    basic_data_analysis(df)
    
    # Task 3: Data visualization
    create_visualizations(df)
    
    print("\n" + "=" * 60)
    print("[SUCCESS] ALL TASKS COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    print("Generated files:")
    print("- data_analysis_visualizations.png")
    print("- scatter_matrix.png") 
    print("- species_distribution.png")
    print("\nThank you for using the Data Analysis Project!")

if __name__ == "__main__":
    main()
