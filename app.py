import utils.session
import opendatasets as od 
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import matplotlib
import plotly.express as px
import os




pd.set_option('display.max_columns',None)
pd.set_option('display.max_rows',150)
sns.set_style('darkgrid')
matplotlib.rcParams['font.size']==14
matplotlib.rcParams['figure.figsize']=(10,6)
matplotlib.rcParams['figure.facecolor']='#00000000'


#DOWNLOAD THE DATASET FROM KAGGLE 
#od.download('https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package')

#os.listdir('weather-dataset-rattle-package')

#KAGGLE API KEY
#KGAT_4827438c98dbc3d0d9f47e2d38d051b9
raw_df=pd.read_csv('weather-dataset-rattle-package/weatherAUS.csv')
raw_df.info()
#print(raw_df)

#Drop Incosistent Data 
raw_df.dropna(subset=['RainTomorrow'],inplace=True)

#EXPLAROTORY DATA ANALYSIS 
"""
fx=px.histogram(raw_df,
                 x='Pressure9am',
                 y='Cloud9am',
                 color='RainToday',
                 title='Rain Today ')
fx.show()

fx1=px.scatter(raw_df,
               y='Temp9am',
               x='Temp3pm',
               color='RainToday',
               title='Rain Today vs Temperatue')
fx1.show()

# Boxplot comparing Humidity at 3pm with RainTomorrow
plt.figure(figsize=(8, 5))
sns.boxplot(x='RainTomorrow', y='Humidity3pm', data=raw_df)
plt.title('Humidity at 3pm vs Rain Tomorrow')
plt.show()

plt.figure(figsize=(8,5))
sns.boxplot(x='RainTomorrow',y='MinTemp',data=raw_df)
plt.title('Temperature at 3pm vs RainTomorrow')
plt.show()

#Check Number of rows per year
plt.title('No of rows per year')
sns.countplot(x=pd.to_datetime(raw_df.Date).dt.year)
plt.show()


"""


#Create a Train Data frame where Year is > 2015 <2015 and 2015
year=pd.to_datetime(raw_df.Date).dt.year
train_df=raw_df[year<2015]
val_df=raw_df[year==2015]
test_df=raw_df[year>2015]

print(f'Train df : {train_df.shape}')
print(f'Val df : {val_df.shape}')
print(f'Test df: {test_df.shape}')

#Identify input and Target Columns
input_cols=list(train_df.columns)[1:-1]
target_cols='RainTomorrow'

#Train Inputs
train_inputs=train_df[input_cols].copy()
train_targets=train_df[target_cols].copy()

#Validation Inputs
val_inputs=val_df[input_cols].copy()
val_targets=val_df[target_cols].copy()


#Test inputs
test_inputs=test_df[input_cols].copy()
test_targets=test_df[target_cols].copy()

numeric_cols=train_inputs.select_dtypes(include=np.number).columns.tolist()
categorical_cols=train_inputs.select_dtypes('object').columns.tolist()

#print(f'Numerical columns: {numeric_cols}')
#print(f'Categorical columns :{categorical_cols}')


#Impute missing values
from sklearn.impute import SimpleImputer

imputer=SimpleImputer(strategy='mean').fit(raw_df[numeric_cols])
train_inputs[numeric_cols]=imputer.transform(train_inputs[numeric_cols])
val_inputs[numeric_cols]=imputer.transform(val_inputs[numeric_cols])
test_inputs[numeric_cols]=imputer.transform(test_inputs[numeric_cols])


#Scaling Numerical features
from sklearn.preprocessing import MinMaxScaler
scaler=MinMaxScaler().fit(raw_df[numeric_cols])

train_inputs[numeric_cols]=scaler.transform(train_inputs[numeric_cols])
val_inputs[numeric_cols]=scaler.transform(val_inputs[numeric_cols])
test_inputs[numeric_cols]=scaler.transform(test_inputs[numeric_cols])

#print(val_inputs.describe().loc[['min','max']])

#Encoding the Categrical Data 


from sklearn.preprocessing import OneHotEncoder

# 1. Fit the encoder ONLY on train_inputs (Never fit on raw_df!)
encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore').fit(train_inputs[categorical_cols])

# 2. Get the new column names
encoded_cols = list(encoder.get_feature_names_out(categorical_cols))

# 3. Transform the data for all three sets
encoded_train = encoder.transform(train_inputs[categorical_cols])
encoded_val = encoder.transform(val_inputs[categorical_cols])
encoded_test = encoder.transform(test_inputs[categorical_cols])

# 4. Convert the encoded arrays into DataFrames
train_encoded_df = pd.DataFrame(encoded_train, columns=encoded_cols, index=train_inputs.index)
val_encoded_df = pd.DataFrame(encoded_val, columns=encoded_cols, index=val_inputs.index)
test_encoded_df = pd.DataFrame(encoded_test, columns=encoded_cols, index=test_inputs.index)

# 5. Create x_train, x_val, x_test by combining numeric columns with the new encoded columns
x_train = pd.concat([train_inputs[numeric_cols], train_encoded_df], axis=1)
x_val = pd.concat([val_inputs[numeric_cols], val_encoded_df], axis=1)
x_test = pd.concat([test_inputs[numeric_cols], test_encoded_df], axis=1)

#print(encoded_cols)

from sklearn.tree import DecisionTreeClassifier

model=DecisionTreeClassifier(max_depth=12,random_state=42)

model.fit(x_train,train_targets)

#Evaluate Accuracy

train_preds=model.predict(x_train)
#print(train_preds)


pd.Series(train_preds).value_counts

from sklearn.metrics import accuracy_score,confusion_matrix
train_probs=model.predict_proba(x_train)

print(train_probs)
print(f"Accuracy Score: {accuracy_score(train_preds,train_targets) *100 :.4f}%")
print(f"Model score: {model.score(x_val,val_targets) * 100:.2f}%")

#Visualization 
from sklearn.tree import plot_tree, export_text

"""
#THE DECISION TREEE FIGURE
plt.figure(figsize=(30,30))
plot_tree(model,feature_names=x_train.columns,max_depth=3,filled=True)
plt.show()

#Display the tree as Text
tree_text=export_text(model,max_depth=10,feature_names=list(x_train.columns),)
print(tree_text[:5000])
"""
#Feature Importance

importance_df=pd.DataFrame({
    'feature':x_train.columns,
    'importance':model.feature_importances_

}).sort_values('importance',ascending=False)

importance_df.head(10)


"""
plt.title('Feature Importance')
sns.barplot(data=importance_df.head(10),x='importance',y='feature')
plt.show()
"""
#Experiment Using depth  Functions on model Score 

def max_depth_error(md):
    model=DecisionTreeClassifier(max_depth=md,random_state=42)
    model.fit(x_train,train_targets)
    train_error=1-model.score(x_train,train_targets)
    val_error=1-model.score(x_val,val_targets)
    return {'Max Depth':md, 'Training Error': train_error,'Validation Error': val_error}

#Plot figure to visualize
"""
errors_df=pd.DataFrame([max_depth_error(md) for md in range(1,21)])
plt.figure()
plt.plot(errors_df['Max Depth'],errors_df['Training Error'])
plt.plot(errors_df['Max Depth'],errors_df['Validation Error'])
plt.title('Training vs Validation Error')
plt.xticks(range(0,21,2))
plt.xlabel('Max Depth')
plt.ylabel('Prediction Error (1-Accuracy)')
plt.legend(['Training','Validation'])
plt.show()
"""
#Training using Random Forest
from sklearn.ensemble import RandomForestClassifier
model=RandomForestClassifier(n_jobs=-1,random_state=42)

model.fit(x_train,train_targets)
print("Random Forest Accuracy Models")
print(f"Training score : {model.score(x_train,train_targets) * 100:.2f} %")
print(f"Validation score : {model.score(x_val,val_targets)* 100:.3f} %")




#Assigning Importance Features 


"""
importance_df=pd.DataFrame({
    'feature':x_train.columns,
    'Importance':model.feature_importance_

}).sort_values('importance',ascending=False)

importance_df.head(10)

plt.title('Feature Importance')
sns.barplot(data=importance_df.head(10),x='importance',y='feature')
plt.show()
"""

#Creating A basemodel to Compare Models Accuracy

base_model=RandomForestClassifier(random_state=42,n_jobs=-1,n_estimators=500).fit(x_train,train_targets)

base_train_acc=base_model.score(x_train,train_targets)
base_val_acc=base_model.score(x_val,val_targets)

print(f"Train Accuracy {base_train_acc * 100:.2f}")
print(f"Validation Accuracy {base_val_acc * 100:.2f} ")




# --- THE FINAL TEST ---
print("\n--- FINAL TEST SET EVALUATION ---")
test_score = base_model.score(x_test, test_targets)
print(f"Test Set Accuracy: {test_score * 100:.2f}%")

# --- GENERATE THE FEATURE IMPORTANCE CHART (Fixed Typo) ---
print("\n--- TOP 10 MOST IMPORTANT FEATURES ---")
importance_df = pd.DataFrame({
    'feature': x_train.columns,
    'importance': base_model.feature_importances_ # Fixed typo!
}).sort_values('importance', ascending=False)

print(importance_df.head(10))

plt.figure(figsize=(10, 6))
plt.title('Feature Importance (Random Forest)')
sns.barplot(data=importance_df.head(10), x='importance', y='feature')
plt.show()