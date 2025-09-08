import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Set up plotting style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class MallCustomerAnalyzer:
    def __init__(self, csv_file):
        """Initialize the analyzer with the dataset."""
        self.df = pd.read_csv(csv_file)
        self.scaler = StandardScaler()
        
    def basic_info(self):
        """Display basic information about the dataset."""
        print("=" * 60)
        print("MALL CUSTOMERS DATASET ANALYSIS")
        print("=" * 60)
        print(f"\nDataset Shape: {self.df.shape}")
        print(f"\nColumn Names: {list(self.df.columns)}")
        print(f"\nData Types:\n{self.df.dtypes}")
        print(f"\nMissing Values:\n{self.df.isnull().sum()}")
        print(f"\nBasic Statistics:\n{self.df.describe()}")
        
    def demographic_analysis(self):
        """Analyze customer demographics."""
        print("\n" + "=" * 60)
        print("DEMOGRAPHIC ANALYSIS")
        print("=" * 60)
        
        # Gender distribution
        gender_counts = self.df['Gender'].value_counts()
        print(f"\nGender Distribution:\n{gender_counts}")
        
        # Age distribution
        print(f"\nAge Statistics:")
        print(f"Mean Age: {self.df['Age'].mean():.2f}")
        print(f"Median Age: {self.df['Age'].median():.2f}")
        print(f"Age Range: {self.df['Age'].min()} - {self.df['Age'].max()}")
        
        # Income distribution
        print(f"\nAnnual Income Statistics:")
        print(f"Mean Income: ${self.df['Annual Income (k$)'].mean():.2f}k")
        print(f"Median Income: ${self.df['Annual Income (k$)'].median():.2f}k")
        print(f"Income Range: ${self.df['Annual Income (k$)'].min()}k - ${self.df['Annual Income (k$)'].max()}k")
        
        # Spending Score distribution
        print(f"\nSpending Score Statistics:")
        print(f"Mean Score: {self.df['Spending Score (1-100)'].mean():.2f}")
        print(f"Median Score: {self.df['Spending Score (1-100)'].median():.2f}")
        print(f"Score Range: {self.df['Spending Score (1-100)'].min()} - {self.df['Spending Score (1-100)'].max()}")
        
    def create_visualizations(self):
        """Create comprehensive visualizations."""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Mall Customer Analysis Dashboard', fontsize=16, fontweight='bold')
        
        # 1. Gender Distribution
        gender_counts = self.df['Gender'].value_counts()
        axes[0,0].pie(gender_counts.values, labels=gender_counts.index, autopct='%1.1f%%')
        axes[0,0].set_title('Gender Distribution')
        
        # 2. Age Distribution
        axes[0,1].hist(self.df['Age'], bins=20, edgecolor='black', alpha=0.7)
        axes[0,1].set_title('Age Distribution')
        axes[0,1].set_xlabel('Age')
        axes[0,1].set_ylabel('Frequency')
        
        # 3. Annual Income Distribution
        axes[0,2].hist(self.df['Annual Income (k$)'], bins=20, edgecolor='black', alpha=0.7)
        axes[0,2].set_title('Annual Income Distribution')
        axes[0,2].set_xlabel('Annual Income (k$)')
        axes[0,2].set_ylabel('Frequency')
        
        # 4. Spending Score Distribution
        axes[1,0].hist(self.df['Spending Score (1-100)'], bins=20, edgecolor='black', alpha=0.7)
        axes[1,0].set_title('Spending Score Distribution')
        axes[1,0].set_xlabel('Spending Score (1-100)')
        axes[1,0].set_ylabel('Frequency')
        
        # 5. Income vs Spending Score
        scatter = axes[1,1].scatter(self.df['Annual Income (k$)'], 
                                   self.df['Spending Score (1-100)'],
                                   c=self.df['Age'], cmap='viridis', alpha=0.6)
        axes[1,1].set_title('Income vs Spending Score (colored by Age)')
        axes[1,1].set_xlabel('Annual Income (k$)')
        axes[1,1].set_ylabel('Spending Score (1-100)')
        plt.colorbar(scatter, ax=axes[1,1])
        
        # 6. Age vs Spending Score
        scatter2 = axes[1,2].scatter(self.df['Age'], 
                                    self.df['Spending Score (1-100)'],
                                    c=self.df['Annual Income (k$)'], cmap='plasma', alpha=0.6)
        axes[1,2].set_title('Age vs Spending Score (colored by Income)')
        axes[1,2].set_xlabel('Age')
        axes[1,2].set_ylabel('Spending Score (1-100)')
        plt.colorbar(scatter2, ax=axes[1,2])
        
        plt.tight_layout()
        plt.savefig('mall_analysis_dashboard.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    def gender_analysis(self):
        """Analyze patterns by gender."""
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Age by Gender
        self.df.boxplot(column='Age', by='Gender', ax=axes[0])
        axes[0].set_title('Age Distribution by Gender')
        axes[0].set_xlabel('Gender')
        axes[0].set_ylabel('Age')
        
        # Income by Gender
        self.df.boxplot(column='Annual Income (k$)', by='Gender', ax=axes[1])
        axes[1].set_title('Annual Income by Gender')
        axes[1].set_xlabel('Gender')
        axes[1].set_ylabel('Annual Income (k$)')
        
        # Spending Score by Gender
        self.df.boxplot(column='Spending Score (1-100)', by='Gender', ax=axes[2])
        axes[2].set_title('Spending Score by Gender')
        axes[2].set_xlabel('Gender')
        axes[2].set_ylabel('Spending Score (1-100)')
        
        plt.suptitle('Gender-based Analysis', fontsize=14)
        plt.tight_layout()
        plt.savefig('gender_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    def customer_segmentation(self):
        """Perform customer segmentation using K-means clustering."""
        # Select features for clustering
        features = ['Annual Income (k$)', 'Spending Score (1-100)']
        X = self.df[features]
        
        # Standardize the features
        X_scaled = self.scaler.fit_transform(X)
        
        # Find optimal number of clusters using elbow method
        inertias = []
        K_range = range(1, 11)
        
        for k in K_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(X_scaled)
            inertias.append(kmeans.inertia_)
        
        # Plot elbow curve
        plt.figure(figsize=(10, 6))
        plt.subplot(1, 2, 1)
        plt.plot(K_range, inertias, 'bo-')
        plt.xlabel('Number of Clusters (k)')
        plt.ylabel('Inertia')
        plt.title('Elbow Method for Optimal k')
        plt.grid(True)
        
        # Perform clustering with k=4
        optimal_k = 4
        kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
        self.df['Cluster'] = kmeans.fit_predict(X_scaled)
        
        # Visualize clusters
        plt.subplot(1, 2, 2)
        scatter = plt.scatter(self.df['Annual Income (k$)'], 
                            self.df['Spending Score (1-100)'],
                            c=self.df['Cluster'], cmap='viridis', alpha=0.6)
        plt.xlabel('Annual Income (k$)')
        plt.ylabel('Spending Score (1-100)')
        plt.title('Customer Segments')
        plt.colorbar(scatter)
        
        # Add cluster centers
        centers = self.scaler.inverse_transform(kmeans.cluster_centers_)
        plt.scatter(centers[:, 0], centers[:, 1], c='red', s=200, alpha=0.8, marker='X')
        
        plt.tight_layout()
        plt.savefig('customer_segments.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Analyze clusters
        print("\n" + "=" * 60)
        print("CUSTOMER SEGMENTATION RESULTS")
        print("=" * 60)
        
        cluster_summary = self.df.groupby('Cluster').agg({
            'Annual Income (k$)': ['mean', 'min', 'max'],
            'Spending Score (1-100)': ['mean', 'min', 'max'],
            'Age': 'mean',
            'Gender': lambda x: x.value_counts().to_dict()
        }).round(2)
        
        print("\nCluster Summary:")
        print(cluster_summary)
        
        # Define segment names based on characteristics
        segment_names = {
            0: 'High Value Customers',
            1: 'Average Customers',
            2: 'Budget Conscious',
            3: 'High Spenders, Low Income'
        }
        
        self.df['Segment'] = self.df['Cluster'].map(segment_names)
        
        return cluster_summary
        
    def generate_insights(self):
        """Generate actionable business insights."""
        print("\n" + "=" * 60)
        print("BUSINESS INSIGHTS")
        print("=" * 60)
        
        # High-value customers
        high_value = self.df[self.df['Cluster'] == 0]
        print(f"\n1. High-Value Customers: {len(high_value)} customers")
        print(f"   - Average Income: ${high_value['Annual Income (k$)'].mean():.2f}k")
        print(f"   - Average Spending Score: {high_value['Spending Score (1-100)'].mean():.2f}")
        
        # Target marketing opportunities
        young_high_spenders = self.df[(self.df['Age'] < 30) & 
                                     (self.df['Spending Score (1-100)'] > 70)]
        print(f"\n2. Young High Spenders: {len(young_high_spenders)} customers")
        print(f"   - Target for premium products and loyalty programs")
        
        # Gender-based insights
        gender_insights = self.df.groupby('Gender').agg({
            'Annual Income (k$)': 'mean',
            'Spending Score (1-100)': 'mean'
        }).round(2)
        print(f"\n3. Gender-based Insights:")
        print(gender_insights)
        
        # Age group analysis
        self.df['Age_Group'] = pd.cut(self.df['Age'], 
                                     bins=[0, 25, 35, 45, 55, 100],
                                     labels=['<25', '25-35', '35-45', '45-55', '55+'])
        
        age_analysis = self.df.groupby('Age_Group').agg({
            'Annual Income (k$)': 'mean',
            'Spending Score (1-100)': 'mean'
        }).round(2)
        print(f"\n4. Age Group Analysis:")
        print(age_analysis)
        
    def save_results(self):
        """Save analysis results to files."""
        # Save processed data with clusters
        self.df.to_csv('mall_customers_with_segments.csv', index=False)
        
        # Create summary report
        with open('analysis_summary.txt', 'w') as f:
            f.write("MALL CUSTOMERS ANALYSIS SUMMARY\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Total Customers: {len(self.df)}\n")
            f.write(f"Average Age: {self.df['Age'].mean():.2f}\n")
            f.write(f"Average Income: ${self.df['Annual Income (k$)'].mean():.2f}k\n")
            f.write(f"Average Spending Score: {self.df['Spending Score (1-100)'].mean():.2f}\n")
            f.write(f"\nGender Distribution:\n{self.df['Gender'].value_counts().to_string()}\n")
            f.write(f"\nCustomer Segments:\n{self.df['Segment'].value_counts().to_string()}\n")
        
        print("\nResults saved to:")
        print("- mall_customers_with_segments.csv")
        print("- analysis_summary.txt")
        print("- mall_analysis_dashboard.png")
        print("- gender_analysis.png")
        print("- customer_segments.png")

# Main execution
if __name__ == "__main__":
    # Initialize analyzer
    analyzer = MallCustomerAnalyzer('mall_Customers.csv')
    
