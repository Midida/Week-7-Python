"""
Alternative CSV Data Analysis Implementation
==========================================

This script demonstrates data analysis with a CSV file.
It includes the same functionality as the main script but shows
how to work with external CSV datasets.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Set style for better-looking plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def create_sample_csv():
    """
    Create a sample CSV file for demonstration
    """
    print("Creating sample CSV dataset...")
    
    # Generate sample sales data
    np.random.seed(42)
    n_samples = 200
    
    # Create sample data
    data = {
        'date': pd.date_range('2023-01-01', periods=n_samples, freq='D'),
        'product_category': np.random.choice(['Electronics', 'Clothing', 'Books', 'Home'], n_samples),
        'sales_amount': np.random.normal(1000, 300, n_samples),
        'quantity_sold': np.random.poisson(10, n_samples),
        'customer_rating': np.random.uniform(1, 5, n_samples),
        'region': np.random.choice(['North', 'South', 'East', 'West'], n_samples)
    }
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    # Add some missing values for demonstration
    missing_indices = np.random.choice(df.index, size=10, replace=False)
    df.loc[missing_indices, 'customer_rating'] = np.nan
    
    # Save to CSV
    df.to_csv('sample_sales_data.csv', index=False)
    print("✅ Sample CSV file 'sample_sales_data.csv' created!")
    
    return df

def load_csv_dataset(filename):
    """
    Load dataset from CSV file with error handling
    """
    print("=" * 60)
    print("TASK 1: LOADING AND EXPLORING CSV DATASET")
    print("=" * 60)
    
    try:
        # Check if file exists
        if not os.path.exists(filename):
            print(f"❌ File '{filename}' not found!")
            print("Creating sample dataset instead...")
            return create_sample_csv()
        
        # Load CSV file
        print(f"Loading dataset from '{filename}'...")
        df = pd.read_csv(filename)
        
        print(f"✅ Dataset loaded successfully!")
        print(f"Dataset shape: {df.shape}")
        
        return df
        
    except Exception as e:
        print(f"❌ Error loading CSV file: {e}")
        print("Creating sample dataset instead...")
        return create_sample_csv()

def explore_dataset(df):
    """
    Explore the loaded dataset
    """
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
        print("✅ No missing values found in the dataset!")
    else:
        print("⚠️ Missing values found. Cleaning data...")
        # Fill missing values with median for numerical columns
        for col in df.select_dtypes(include=[np.number]).columns:
            df[col].fillna(df[col].median(), inplace=True)
        
        # Fill missing values with mode for categorical columns
        for col in df.select_dtypes(include=['object']).columns:
            df[col].fillna(df[col].mode()[0], inplace=True)
        
        print("✅ Missing values cleaned!")
    
    # Basic info about the dataset
    print("\nDataset information:")
    print("-" * 40)
    print(df.info())
    
    return df

def analyze_dataset(df):
    """
    Task 2: Basic Data Analysis
    """
    print("\n" + "=" * 60)
    print("TASK 2: BASIC DATA ANALYSIS")
    print("=" * 60)
    
    # Basic statistics for numerical columns
    print("Basic statistics for numerical columns:")
    print("-" * 50)
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    print(df[numerical_cols].describe())
    
    # Grouping analysis by product category
    if 'product_category' in df.columns:
        print("\nGrouping analysis by product category:")
        print("-" * 45)
        category_stats = df.groupby('product_category')[numerical_cols].agg(['mean', 'median', 'std'])
        print(category_stats)
    
    # Grouping analysis by region
    if 'region' in df.columns:
        print("\nGrouping analysis by region:")
        print("-" * 35)
        region_stats = df.groupby('region')[numerical_cols].agg(['mean', 'median', 'std'])
        print(region_stats)
    
    # Correlation analysis
    print("\nCorrelation matrix for numerical features:")
    print("-" * 45)
    correlation_matrix = df[numerical_cols].corr()
    print(correlation_matrix)
    
    # Interesting findings
    print("\n🔍 INTERESTING FINDINGS:")
    print("-" * 30)
    
    # Find categories with highest/lowest values
    for col in numerical_cols:
        if col != 'date':  # Skip date column
            max_idx = df[col].idxmax()
            min_idx = df[col].idxmin()
            print(f"• {col}:")
            print(f"  - Highest: {df[col].max():.2f}")
            print(f"  - Lowest: {df[col].min():.2f}")
            print(f"  - Average: {df[col].mean():.2f}")

def create_visualizations(df):
    """
    Task 3: Data Visualization
    """
    print("\n" + "=" * 60)
    print("TASK 3: DATA VISUALIZATION")
    print("=" * 60)
    
    # Create a figure with subplots
    fig = plt.figure(figsize=(20, 15))
    
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    
    # 1. Line Chart - Trends over time
    print("Creating Line Chart - Sales trends over time...")
    plt.subplot(2, 3, 1)
    if 'date' in df.columns and 'sales_amount' in df.columns:
        df_sorted = df.sort_values('date')
        plt.plot(df_sorted['date'], df_sorted['sales_amount'], 
                linewidth=2, color='blue', alpha=0.7)
        plt.title('Sales Trends Over Time', fontsize=14, fontweight='bold')
        plt.xlabel('Date')
        plt.ylabel('Sales Amount')
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)
    
    # 2. Bar Chart - Comparison across categories
    print("Creating Bar Chart - Average sales by product category...")
    plt.subplot(2, 3, 2)
    if 'product_category' in df.columns and 'sales_amount' in df.columns:
        category_sales = df.groupby('product_category')['sales_amount'].mean()
        bars = plt.bar(category_sales.index, category_sales.values, 
                      color=['skyblue', 'lightgreen', 'lightcoral', 'lightyellow'])
        plt.title('Average Sales by Product Category', fontsize=14, fontweight='bold')
        plt.xlabel('Product Category')
        plt.ylabel('Average Sales Amount')
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'${height:.0f}', ha='center', va='bottom')
    
    # 3. Histogram - Distribution of numerical column
    print("Creating Histogram - Distribution of sales amount...")
    plt.subplot(2, 3, 3)
    if 'sales_amount' in df.columns:
        plt.hist(df['sales_amount'], bins=20, alpha=0.7, color='lightblue', 
                 edgecolor='black', linewidth=0.5)
        plt.title('Distribution of Sales Amount', fontsize=14, fontweight='bold')
        plt.xlabel('Sales Amount ($)')
        plt.ylabel('Frequency')
        plt.grid(True, alpha=0.3, axis='y')
    
    # 4. Scatter Plot - Relationship between two numerical columns
    print("Creating Scatter Plot - Sales amount vs Quantity sold...")
    plt.subplot(2, 3, 4)
    if 'sales_amount' in df.columns and 'quantity_sold' in df.columns:
        # Color points by region if available
        if 'region' in df.columns:
            colors = {'North': 'red', 'South': 'green', 'East': 'blue', 'West': 'orange'}
            for region in df['region'].unique():
                subset = df[df['region'] == region]
                plt.scatter(subset['quantity_sold'], subset['sales_amount'], 
                           c=colors.get(region, 'gray'), label=region, alpha=0.7, s=60)
            plt.legend()
        else:
            plt.scatter(df['quantity_sold'], df['sales_amount'], alpha=0.7, s=60)
        
        plt.title('Sales Amount vs Quantity Sold', fontsize=14, fontweight='bold')
        plt.xlabel('Quantity Sold')
        plt.ylabel('Sales Amount ($)')
        plt.grid(True, alpha=0.3)
    
    # 5. Box Plot - Distribution by category
    print("Creating Box Plot - Sales distributions by category...")
    plt.subplot(2, 3, 5)
    if 'product_category' in df.columns and 'sales_amount' in df.columns:
        df.boxplot(column='sales_amount', by='product_category', ax=plt.gca())
        plt.title('Sales Distribution by Product Category', fontsize=14, fontweight='bold')
        plt.xlabel('Product Category')
        plt.ylabel('Sales Amount ($)')
        plt.xticks(rotation=45)
        plt.suptitle('')  # Remove automatic title
    
    # 6. Correlation Heatmap
    print("Creating Correlation Heatmap...")
    plt.subplot(2, 3, 6)
    numerical_cols_clean = [col for col in numerical_cols if col != 'date']
    correlation_matrix = df[numerical_cols_clean].corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                square=True, fmt='.2f', cbar_kws={'shrink': 0.8})
    plt.title('Feature Correlation Matrix', fontsize=14, fontweight='bold')
    
    # Adjust layout and save
    plt.tight_layout()
    plt.savefig('csv_data_analysis_visualizations.png', dpi=300, bbox_inches='tight')
    print("✅ Visualizations saved as 'csv_data_analysis_visualizations.png'")
    
    # Display the plot
    plt.show()

def main():
    """
    Main function to execute all tasks with CSV data
    """
    print("🚀 STARTING CSV DATA ANALYSIS PROJECT")
    print("=" * 60)
    
    # Load CSV dataset
    df = load_csv_dataset('sample_sales_data.csv')
    
    # Explore dataset
    df = explore_dataset(df)
    
    # Analyze dataset
    analyze_dataset(df)
    
    # Create visualizations
    create_visualizations(df)
    
    print("\n" + "=" * 60)
    print("✅ ALL CSV ANALYSIS TASKS COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    print("Generated files:")
    print("- sample_sales_data.csv")
    print("- csv_data_analysis_visualizations.png")
    print("\nThank you for using the CSV Data Analysis Project! 🎉")

if __name__ == "__main__":
    main()
