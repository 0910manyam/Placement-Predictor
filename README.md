# 🎓 Student Placement Prediction - Data Science Project

![Python](https://img.shields.io/badge/Python-3.9+-blue)
![Machine Learning](https://img.shields.io/badge/Machine-Learning-Random%20Forest-green)
![Streamlit](https://img.shields.io/badge/Web-App-Streamlit-red)

A comprehensive data science project that analyzes student placement data, builds a machine learning model to predict placement outcomes, and provides an interactive web application for real-time predictions.

## 📁 Project Structure

```
placement-data-science-project/
├── data/
│   └── placement.csv           # Campus recruitment dataset
├── notebooks/
│   └── analysis.ipynb           # Jupyter notebook with EDA & ML
├── models/
│   ├── placement_model.pkl     # Trained Random Forest model
│   └── label_encoder.pkl       # Label encoder for categorical variables
├── app/
│   └── app.py                  # Streamlit web application
├── images/                     # Generated visualizations
├── README.md                   # Project documentation
└── requirements.txt            # Python dependencies
```

## 🚀 Features

- **Data Analysis**: Comprehensive exploratory data analysis (EDA) with visualizations
- **Machine Learning**: Random Forest Classifier for placement prediction
- **Interactive Web App**: Streamlit-based real-time prediction interface
- **Feature Insights**: Understanding which factors impact placement the most

## 📊 Key Insights from Analysis

| Metric | Value |
|--------|-------|
| Overall Placement Rate | ~70% |
| Most Important Feature | Degree Percentage |
| Work Experience Impact | Positive correlation with placement |
| Average Salary (Placed) | ₹300,000+ |

## 🛠️ Tech Stack

- **Python**: Programming language
- **Pandas & NumPy**: Data manipulation
- **Matplotlib & Seaborn**: Data visualization
- **Scikit-learn**: Machine learning
- **Streamlit**: Web application framework

## 📈 Model Performance

- **Algorithm**: Random Forest Classifier
- **Accuracy**: ~88%
- **Features Used**: 6 (Gender, SSC %, HSC %, Degree %, Work Experience, MBA %)

## 🎯 How to Use This Project

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/placement-prediction-data-science.git
cd placement-prediction-data-science
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Jupyter Notebook

```bash
jupyter notebook notebooks/analysis.ipynb
```

This will:
- Load and explore the dataset
- Perform exploratory data analysis
- Train the machine learning model
- Evaluate model performance
- Save the trained model

### 4. Run the Streamlit Web App

```bash
streamlit run app/app.py
```

The web application will open in your browser where you can:
- Input student academic scores
- Get real-time placement predictions
- View probability scores

## 💡 Sample Resume Line

> Built a machine learning model predicting student placements using Random Forest with 88% accuracy and developed a Streamlit web app for real-time predictions.

## 📝 Project Highlights

### Exploratory Data Analysis
- Placement status distribution
- Gender distribution analysis
- Academic score comparisons (SSC, HSC, Degree, MBA)
- Work experience impact
- Salary distribution for placed students
- Correlation heatmap
- Feature importance visualization

### Machine Learning Pipeline
- Data preprocessing
- Feature engineering
- Model training with Random Forest
- Model evaluation with accuracy, precision, recall
- Confusion matrix visualization
- Feature importance analysis

### Web Application
- User-friendly interface
- Real-time predictions
- Probability scores
- Personalized suggestions

## 🔧 Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
streamlit
```

## 📖 Dataset Features

| Column | Description |
|--------|-------------|
| sl_no | Serial Number |
| gender | Gender (M/F) |
| ssc_p | SSC (10th) Percentage |
| hsc_p | HSC (12th) Percentage |
| degree_p | Degree Percentage |
| workex | Work Experience (Yes/No) |
| mba_p | MBA Percentage |
| salary | Salary Offered (for placed students) |
| status | Placement Status (Placed/Not Placed) |

## 🤝 Contributing

Feel free to fork this project and make improvements. Some ideas:
- Try different ML algorithms (XGBoost, Neural Networks)
- Add more features
- Improve the web app UI
- Deploy to cloud platforms

## 📄 License

This project is for educational purposes.

## 👨‍💻 Author

Your Name - Data Science Enthusiast

---

⭐ Don't forget to star this repo if you found it helpful!

## 🎓 What You'll Learn

By completing this project, you'll gain hands-on experience with:
1. Data loading and preprocessing
2. Exploratory Data Analysis (EDA)
3. Data visualization
4. Machine learning model building
5. Model evaluation and optimization
6. Building web applications with Streamlit
7. Creating a professional portfolio project

Happy Learning! 🚀

