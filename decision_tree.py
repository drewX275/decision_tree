#-------------------------------------------------------------------------
# AUTHOR: Andrew Mazmanian
# FILENAME: decision_tree.py
# SPECIFICATION: This program implements a decision tree to predict if lens' are recommended based on age, spectacle prescription, astigmatism, and tear production rate.
# FOR: CS 4210- Assignment #1
# TIME SPENT: 1 Day
#-----------------------------------------------------------*/

#IMPORTANT NOTE: DO NOT USE ANY ADVANCED PYTHON LIBRARY TO COMPLETE THIS CODE SUCH AS numpy OR pandas. You have to work here only with standard
# dictionaries, lists, and arrays

#importing some Python libraries
from sklearn import tree
import matplotlib.pyplot as plt
import csv
db = []
X = []
Y = []

#reading the data in a csv file
with open('contact_lens.csv', 'r') as csvfile:
  reader = csv.reader(csvfile)
  for i, row in enumerate(reader):
      if i > 0: #skipping the header
         db.append (row)

#encode the original categorical training features into numbers and add to the 4D array X.
#encode the original categorical training classes into numbers and add to the vector Y.

#categorizing each instance numerically
age = {'Young': 0, 'Prepresbyopic': 1, 'Presbyopic': 2}
spectacle = {'Myope': 0, 'Hypermetrope': 1}
astigmatism = {'No': 0, 'Yes': 1}
tear = {'Reduced': 0, 'Normal': 1}
recommended = {'No': 1, 'Yes': 0}

for instance in db:
    X.append([age[instance[0]], spectacle[instance[1]], astigmatism[instance[2]], tear[instance[3]]])
    Y.append(recommended[instance[4]])

#fitting the depth-2 decision tree to the data using entropy as your impurity measure
clf = tree.DecisionTreeClassifier(criterion='entropy', max_depth=2)
clf = clf.fit(X, Y)

#plotting decision tree
tree.plot_tree(clf, feature_names=['Age', 'Spectacle', 'Astigmatism', 'Tear'], class_names=['Yes','No'], filled=True, rounded=True)
plt.show()