# Mall Customer Analysis Project

## Overview
This project provides a comprehensive analysis of the mall_Customers.csv dataset, including customer segmentation, demographic insights, and actionable business recommendations.

## Files Included
- `mall_Customers.csv` - The dataset containing 200 customer records
- `mall_analysis.py` - Complete Python analysis script with visualizations
- `requirements.txt` - Required Python packages
- `README.md` - This documentation

## Dataset Structure
The dataset contains the following columns:
- **CustomerID**: Unique identifier for each customer
- **Gender**: Male/Female
- **Age**: Customer age in years
- **Annual Income (k$)**: Annual income in thousands of dollars
- **Spending Score (1-100)**: Score assigned based on customer behavior and spending nature

## Features
- **Customer Segmentation**: K-means clustering to identify distinct customer groups
- **Demographic Analysis**: Age, gender, and income distribution insights
- **Visualizations**: Comprehensive charts and plots for data exploration
- **Business Insights**: Actionable recommendations based on analysis
- **Export Results**: Save processed data and summary reports

## How to Run

### Option 1: Using Python (Recommended)
```bash
# Install required packages
pip install -r requirements.txt

# Run the analysis
python mall_analysis.py
```

### Option 2: Using Jupyter Notebook
You can also copy the code into a Jupyter notebook for interactive analysis.

## Analysis Output
The script will generate:
1. **Console Output**: Basic statistics and insights
2. **Visualizations**: 
   - Customer segmentation dashboard
   - Gender-based analysis
   - Customer segments visualization
3. **Files**:
   - `mall_customers_with_segments.csv` - Original data with cluster assignments
   - `analysis_summary.txt` - Detailed summary report
   - PNG files for all visualizations

## Customer Segments Identified
- **High Value Customers**: High income + high spending
- **Average Customers**: Moderate income + moderate spending
- **Budget Conscious**: Low income + low spending
- **High Spenders, Low Income**: Low income + high spending

## Business Insights
- Gender-based spending patterns
- Age group analysis
- Income vs spending correlations
- Target marketing opportunities

## Customization
You can easily modify the script to:
- Change clustering parameters
- Add new features for analysis
- Adjust visualization styles
- Export results in different formats

## Troubleshooting
- Ensure all required packages are installed
- Check that the CSV file is in the same directory
- Verify Python version compatibility (3.7+ recommended)
