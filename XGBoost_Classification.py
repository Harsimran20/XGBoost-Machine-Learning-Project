#!/usr/bin/env python
# coding: utf-8

# In[6]:


# Install XGBoost library for gradient boosting machine learning algorithms
get_ipython().system('pip install xgboost')


# In[10]:


# Import XGBoost library for gradient boosting algorithms
import xgboost as xgb
# Import function to generate synthetic classification datasets
from sklearn.datasets import make_classification
# Import function to split data into training and testing sets
from sklearn.model_selection import train_test_split
# Import metrics for evaluating model performance
from sklearn.metrics import accuracy_score, classification_report


# In[30]:


# Generate a synthetic binary classification dataset
X,y = make_classification(
    n_samples = 500,        # Create 500 samples
    n_features = 20,        # Each sample has 20 features
    n_informative = 10,     # 10 features are informative for classification
    n_redundant = 2,        # 2 features are redundant (linear combinations of informative features)
    random_state = 42       # Set random seed for reproducibility
)

# Split the dataset into training and testing sets
X_train,X_test,y_train,y_test = train_test_split(
    X, y, test_size = 0.3,  # Use 30% of data for testing, 70% for training
    random_state = 42       # Set random seed for reproducible splits
)


# In[32]:


# Initialize XGBoost classifier with specific hyperparameters
xgb_clf = xgb.XGBClassifier(
    n_estimators = 100,      # Number of boosting rounds (trees to build)
    max_depth = 3,           # Maximum depth of each tree to prevent overfitting
    learning_rate = 0.1,     # Step size shrinkage to prevent overfitting
    eval_metric = "logloss", # Evaluation metric for binary classification
    random_state = 42        # Seed for reproducible results
)


# In[34]:


# Train the XGBoost classifier on the training data
xgb_clf.fit(X_train, y_train)


# In[40]:


# Make predictions on the test set using the trained XGBoost classifier
y_pred = xgb_clf.predict(X_test)
# Calculate and display the accuracy score by comparing predictions to actual test labels
print("Accuracy:", accuracy_score(y_pred,y_test))


# In[42]:


# Generate and print a detailed classification report comparing predicted labels to actual test labels
print("Classification Report:", classification_report(y_pred,y_test))


# In[ ]:




