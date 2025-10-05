# Data Analysis Project

This project demonstrates comprehensive data analysis using Python, covering data loading, exploration, statistical analysis, and visualization.

## 🎯 Project Overview

The project includes two main implementations:

1. **`data_analysis_project.py`** - Uses the Iris dataset from sklearn
2. **`csv_data_analysis.py`** - Works with CSV files (creates sample data if none provided)

## 📋 Tasks Completed

### Task 1: Load and Explore the Dataset
- ✅ Load dataset using pandas
- ✅ Display first few rows using `.head()`
- ✅ Explore dataset structure and data types
- ✅ Check for missing values
- ✅ Clean dataset by handling missing values

### Task 2: Basic Data Analysis
- ✅ Compute basic statistics using `.describe()`
- ✅ Perform groupings on categorical columns
- ✅ Calculate mean, median, standard deviation for each group
- ✅ Identify patterns and interesting findings

### Task 3: Data Visualization
- ✅ Line chart showing trends over time
- ✅ Bar chart comparing values across categories
- ✅ Histogram showing distribution of numerical data
- ✅ Scatter plot visualizing relationships between variables
- ✅ Additional visualizations: box plots, correlation heatmaps
- ✅ Customized plots with titles, labels, and legends

### Additional Features
- ✅ Comprehensive error handling
- ✅ Professional plot styling using seaborn
- ✅ Multiple output formats (PNG files)
- ✅ Detailed statistical analysis

## 🚀 Getting Started

### Prerequisites

Install the required packages:

```bash
pip install -r requirements.txt
```

### Running the Analysis

#### Option 1: Iris Dataset Analysis
```bash
python data_analysis_project.py
```

#### Option 2: CSV Dataset Analysis
```bash
python csv_data_analysis.py
```

## 📊 Generated Outputs

### Visualizations Created:
- **Main Analysis**: `data_analysis_visualizations.png`
- **Scatter Matrix**: `scatter_matrix.png`
- **Species Distribution**: `species_distribution.png`
- **CSV Analysis**: `csv_data_analysis_visualizations.png`

### Sample Data:
- **Sales Dataset**: `sample_sales_data.csv` (auto-generated)

## 🔍 Key Features

### Data Loading & Exploration
- Automatic dataset loading with error handling
- Comprehensive data structure analysis
- Missing value detection and cleaning
- Data type identification

### Statistical Analysis
- Descriptive statistics for all numerical columns
- Grouping analysis by categorical variables
- Correlation analysis between features
- Pattern identification and insights

### Visualizations
- **Line Charts**: Time series trends
- **Bar Charts**: Category comparisons
- **Histograms**: Distribution analysis
- **Scatter Plots**: Relationship visualization
- **Box Plots**: Distribution by groups
- **Heatmaps**: Correlation matrices

### Error Handling
- File not found exceptions
- Data type validation
- Missing value handling
- Graceful fallbacks

## 📈 Sample Output

The scripts provide detailed console output including:
- Dataset information and structure
- Statistical summaries
- Missing value reports
- Interesting findings and insights
- Visualization generation status

## 🛠️ Customization

### Adding Your Own Dataset
To use your own CSV dataset:

1. Place your CSV file in the project directory
2. Modify the filename in `csv_data_analysis.py`:
   ```python
   df = load_csv_dataset('your_dataset.csv')
   ```

### Modifying Visualizations
The visualization functions can be easily customized:
- Change colors using seaborn palettes
- Modify chart sizes and layouts
- Add additional plot types
- Customize titles and labels

## 📚 Libraries Used

- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computations
- **matplotlib**: Basic plotting
- **seaborn**: Statistical data visualization
- **scikit-learn**: Dataset loading (Iris dataset)

## 🎨 Visualization Examples

The project creates multiple types of visualizations:

1. **Trend Analysis**: Line charts showing feature trends
2. **Category Comparison**: Bar charts comparing groups
3. **Distribution Analysis**: Histograms and box plots
4. **Relationship Analysis**: Scatter plots and correlation heatmaps

## 🔧 Error Handling

The scripts include comprehensive error handling for:
- File loading errors
- Missing data scenarios
- Invalid data types
- Memory issues with large datasets

## 📝 Notes

- The Iris dataset is automatically loaded from sklearn
- Sample CSV data is generated if no CSV file is found
- All visualizations are saved as high-resolution PNG files
- Console output provides detailed analysis results

## 🤝 Contributing

Feel free to extend this project by:
- Adding more visualization types
- Implementing additional statistical tests
- Supporting more data formats
- Adding interactive plots

---

**Happy Analyzing! 🎉**
