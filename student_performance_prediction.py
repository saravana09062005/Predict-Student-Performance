# 1️⃣ Import main libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

# 2️⃣ Load dataset
DATA_PATH = r"C:\Users\maniv\SPPTASK\StudentsPerformance.csv"
df = pd.read_csv(DATA_PATH)

# 3️⃣ Basic info
print("Rows, Columns:", df.shape)
print(df.info())

# 4️⃣ Create average score & target (1 = pass, 0 = fail)
df['avg_score'] = df[['math score', 'reading score', 'writing score']].mean(axis=1)
df['pass'] = (df['avg_score'] >= 50).astype(int)

# 5️⃣ Split data
X = df[['gender', 'race/ethnicity', 'parental level of education', 'lunch', 'test preparation course', 'avg_score']]
y = df['pass']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 6️⃣ Preprocessing
num_features = ['avg_score']
cat_features = ['gender', 'race/ethnicity', 'parental level of education', 'lunch', 'test preparation course']

preprocessor = ColumnTransformer([
    ('num', StandardScaler(), num_features),
    ('cat', OneHotEncoder(), cat_features)
])

# 7️⃣ Model pipeline
model = Pipeline(steps=[
    ('preprocess', preprocessor),
    ('classifier', RandomForestClassifier(random_state=42))
])

# 8️⃣ Train & Test
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("✅ Model Accuracy:", round(accuracy_score(y_test, y_pred)*100, 2), "%")

# 9️⃣ Generate insights and improvement suggestions
df['prediction'] = model.predict(X)
df['suggestion'] = df['avg_score'].apply(
    lambda x: "Great performance! Keep it up 🎯" if x >= 70 else
              "Good effort! Focus a bit more on weak subjects 📘" if x >= 50 else
              "Needs improvement! Spend more time on studies 📚"
)

# 🔟 Show a few examples
print("\n📊 Sample Predictions with Suggestions:")
print(df[['gender', 'avg_score', 'prediction', 'suggestion']].head())
